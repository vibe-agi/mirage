"""Prepare still images and fetch their rows from a persistent local vision worker."""

import base64
import hashlib
import io
import math
import subprocess

from pipeline import HIDDEN
from tokenizer import MEDIA_BEGIN, MEDIA_CONTENT, MEDIA_END

ROW = 4 * HIDDEN


def decode_block(block):
    if block.get("type") == "image":
        src = block.get("source", {})
        if src.get("type") != "base64":
            raise ValueError("K3 requires an inline base64 image")
        encoded = src["data"]
    else:
        src = block["image_url"]
        url = src.get("url") if isinstance(src, dict) else src
        if (
            not isinstance(url, str)
            or not url.startswith("data:image/")
            or ";base64," not in url
        ):
            raise ValueError("K3 image_url requires a data:image/...;base64 URI")
        encoded = url.split(";base64,", 1)[1]
    return base64.b64decode(encoded, validate=True)


def geometry(w, h):
    scale = min(
        1.0, math.sqrt(65536 / (max(1, w // 14) * max(1, h // 14))), 7168 / w, 7168 / h
    )
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return nw, nh, ((nw + 27) // 28) * 2, ((nh + 27) // 28) * 2


def pixels(data):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as src:
        w, h, gw, gh = geometry(*src.size)
        if "transparency" in src.info or "A" in src.getbands():
            rgba = src.convert("RGBA").resize((w, h), Image.Resampling.BICUBIC)
            # Eight-pixel checkerboard. Composite after resizing.
            band = bytes([255] * 8 + [180] * 8) * ((w + 15) // 16)
            alt = bytes([180] * 8 + [255] * 8) * ((w + 15) // 16)
            tile = (band[:w] * 8 + alt[:w] * 8) * ((h + 15) // 16)
            bg = Image.frombytes("L", (w, h), tile[: w * h]).convert("RGB")
            bg.paste(rgba, mask=rgba.getchannel("A"))
            img = bg
        else:
            img = src.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
        padded = Image.new("RGB", (gw * 14, gh * 14))
        padded.paste(img)
    return gh, gw, padded.tobytes()


class Vision:
    def __init__(self, directory):
        self.proc = subprocess.Popen(
            ["./experiments/kimi_k31/k31_vision", "raw"],
            cwd=directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        if self.proc.stdout.readline() != b"ready\n":
            self.close()
            raise RuntimeError("vision initialization failed")

    def image(self, gh, gw, rgb):
        if len(rgb) != gh * gw * 14 * 14 * 3:
            raise ValueError("bad vision grid")
        self.proc.stdin.write(f"{gh} {gw}\n".encode("ascii"))
        self.proc.stdin.write(rgb)
        self.proc.stdin.flush()
        size = gh * gw // 4 * ROW
        rows = self.proc.stdout.read(size)
        if len(rows) != size:
            raise RuntimeError("truncated image embeddings")
        return rows

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"Q\n")
                self.proc.stdin.close()
                self.proc.wait(timeout=15)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self.proc.stdout.close()


class Images:
    """Use image identity in prefix comparisons. Encode only uncached images."""

    def __init__(self, vision):
        self.vision = vision
        self.sources = {}
        self.last = None
        self.rows = None

    def add(self, part, tokenizer):
        from PIL import Image

        data = decode_block(part)
        digest = hashlib.sha256(data).digest()
        try:
            with Image.open(io.BytesIO(data)) as image:
                w, h = image.size
                if w * h > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("image too large")
                image.verify()
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("invalid image") from exc
        _, _, gw, gh = geometry(w, h)
        self.sources[digest] = data
        return [
            MEDIA_BEGIN,
            *tokenizer.encode(f"image {w}x{h}"),
            MEDIA_CONTENT,
            *((digest, i) for i in range(gh * gw // 4)),
            MEDIA_END,
        ]

    def __getitem__(self, key):
        digest, i = key
        if digest != self.last:
            self.rows = self.vision.image(*pixels(self.sources[digest]))
            self.last = digest
        return self.rows[i * ROW : (i + 1) * ROW]
