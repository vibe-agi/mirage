"""Prepare still images and fetch their rows from a persistent local vision worker."""

import base64
import hashlib
import io
import math
import os
import subprocess
import threading
import time
from pathlib import Path

from pipeline import HIDDEN
from tokenizer import MEDIA_BEGIN, MEDIA_CONTENT, MEDIA_END
from worker_pipe import WorkerError, WorkerPipe

ROW = 4 * HIDDEN
MAX_PATCHES = 20480


class VisionError(RuntimeError):
    pass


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
    if w <= 0 or h <= 0:
        raise ValueError("image dimensions must be positive")
    scale = min(
        1.0, math.sqrt(65536 / (max(1, w // 14) * max(1, h // 14))), 7168 / w, 7168 / h
    )
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return nw, nh, ((nw + 27) // 28) * 2, ((nh + 27) // 28) * 2


def pixels(src):
    from PIL import Image

    with src:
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
    def __init__(self, directory, container=None):
        self.directory = Path(directory).resolve()
        self.cmd = ["./experiments/kimi_k31/k31_vision", "raw"]
        self.container = container
        self._lock = threading.Lock()
        self.pipe = None
        if container:
            image = subprocess.check_output(
                ["docker", "inspect", "-f", "{{.Config.Image}}", container],
                text=True,
                timeout=10,
            ).strip()
            self.cmd = [
                "docker",
                "run",
                "--rm",
                "-i",
                "--pull=never",
                "--init",
                "--gpus",
                "all",
                "--network",
                "none",
                "--log-driver",
                "none",
                "--read-only",
                "--name",
                container + "-vision",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-v",
                f"{self.directory}/experiments/kimi_k31/k31_vision:/vision:ro",
                "-v",
                "/usr/local/cuda/targets/sbsa-linux/lib:/cuda:ro",
                "-e",
                "LD_LIBRARY_PATH=/cuda",
                "-e",
                "CUDA_CACHE_DISABLE=1",
            ]
            for index in (95, 96):
                name = f"model-{index:05d}-of-00096.safetensors"
                self.cmd += [
                    "-v",
                    f"{(self.directory / 'raw' / name).resolve()}:/raw/{name}:ro",
                ]
            self.cmd += ["--entrypoint", "/vision", image, "/raw"]

    @property
    def ready(self):
        with self._lock:
            return self.pipe is not None and self.pipe.p.poll() is None

    def start(self):
        self.pipe = WorkerPipe(
            self.cmd, cwd=self.directory, env={**os.environ, "CUDA_CACHE_DISABLE": "1"}
        )
        if self.pipe.line(time.monotonic() + 60) != b"ready":
            raise WorkerError("vision initialization failed")

    def image(self, gh, gw, rgb):
        if (
            min(gh, gw) < 2
            or max(gh, gw) > 512
            or gh % 2
            or gw % 2
            or gh * gw > MAX_PATCHES
            or len(rgb) != gh * gw * 14 * 14 * 3
        ):
            raise ValueError("bad vision grid")
        with self._lock:
            try:
                if self.pipe is None or self.pipe.p.poll() is not None:
                    self._close_locked()
                    self.start()
                deadline = time.monotonic() + 120
                self.pipe.send(f"{gh} {gw}\n".encode("ascii"), deadline)
                self.pipe.send(rgb, deadline)
                status = self.pipe.line(deadline)
                if status == b"error":
                    raise VisionError(
                        "image encoder could not allocate or process this image"
                    )
                if status != b"ok":
                    raise WorkerError("invalid image reply")
                return self.pipe.read(gh * gw // 4 * ROW, deadline)
            except (WorkerError, OSError) as e:
                self._close_locked()
                raise VisionError("vision worker unavailable") from e

    def _close_locked(self):
        if self.pipe is not None:
            pipe, self.pipe = self.pipe, None
            try:
                pipe.close()
            finally:
                if self.container and pipe.p.returncode != 0:
                    subprocess.run(
                        ["docker", "stop", "-t", "3", self.container + "-vision"],
                        timeout=10,
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )

    def close(self):
        with self._lock:
            self._close_locked()


class Images:
    """Use image identity in prefix comparisons. Encode only uncached images."""

    def __init__(self, vision, *, prepare=True):
        self.vision = vision
        self.prepare = prepare
        self.sources = {}
        self.prepared_bytes = 0
        self.last = None
        self.rows = None

    def add(self, part, tokenizer):
        from PIL import Image

        data = decode_block(part)
        digest = hashlib.sha256(data).digest()
        try:
            with Image.open(io.BytesIO(data)) as image:
                w, h = image.size
                _, _, gw, gh = geometry(w, h)
                if w * h > 16_777_216 or gw * gh > MAX_PATCHES:
                    raise ValueError("image exceeds 16M pixels or 20480 patches")
                if digest not in self.sources:
                    self.prepared_bytes += gw * gh * 14 * 14 * 3
                    if self.prepared_bytes > 128 << 20:
                        raise ValueError("decoded image batch exceeds 128 MiB")
                    if self.prepare:
                        image.load()
                        self.sources[digest] = pixels(image)
                    else:
                        self.sources[digest] = None
        except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError("invalid image") from exc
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
            self.rows = self.vision.image(*self.sources[digest])
            self.last = digest
        return self.rows[i * ROW : (i + 1) * ROW]
