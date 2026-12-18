"""Image input for the native GLM engine's front (roadmap #4 phase 0/1, vision-design.md §2, §3, §6.9): torch-free
preprocessing (Pillow + numpy, imported lazily so the arithmetic runs anywhere), the prompt expansion and the media
identity keys. glm_front.py uses it; vision_ref.py (the CPU reference tower) and the gate tooling import the same code,
so the canvas a request produces is the canvas the reference rows were computed from.

Preprocessing = transformers 5.19 Glm5NextImageProcessor (image_processing_glm5_next.py, the processor_config.json the
model ships: patch 14, merge 2, temporal 2, min/max_image_tokens 16 / 8000, OpenAI CLIP mean / std, rescale 1/255)
preceded by sglang's loader (ImageOps.exif_transpose, alpha composited by smart_to_rgb, else convert("RGB")):
  canvas = smart_resize: within [16, 8000] tokens the image is NOT resized, only zero-padded bottom / right to the
           28-px grid (tokens = ceil(H/28) * ceil(W/28)); above the budget a bicubic downscale (aspect kept) into the
           largest 28-aligned canvas within 8000 tokens; below 12,544 px an upscale (also when the aligned canvas would
           already reach 16 tokens: HF caps the scale at 1 only for larger images).
  pixels = (float32(u8) - fl32(fl32(mean) * 255)) / fl32(fl32(std) * 255), the torchvision backend's fused rescale +
           normalize (pixel_values() below; the engine's native tower will do it on the GPU from the uint8 canvas).
  patches: grid [1, H/14, W/14], merged token m = (bh, bw) row-major over (H/28, W/28), patch p = 4m + 2 mh + mw,
           element c * 392 + t * 196 + ph * 14 + pw (the frame duplicated for t = 0, 1).
Parity notes (vision-design §2, §7.1): on the pad-only path the canvas equals HF's bit for bit given the same decoded
pixels. Differences that remain: (a) the resize path (> ~6.3 MP, or < 12,544 px): Pillow bicubic here and in HF's
own torch-free Glm5NextImageProcessorPil, torchvision antialiased bicubic in the default backend (+-1 LSB on some
pixels; sglang additionally ran torchvision on the GPU); (b) decoding: sglang decodes JPEGs with nvJPEG on the GPU and
then skips smart_to_rgb, so no EXIF transpose and another IDCT than libjpeg; a PNG is decoded identically everywhere.

Prompt: the chat template renders an image part as <|begin_of_image|><|image|><|end_of_image|> (154830, 154854,
154831); each <|image|> becomes the image's T rows. Identity tokens (vision-design §6.2): the engine assigns each
media item a base; row r of an image is IDENTITY_BASE + base + r, so equal tokens mean equal pixels and prefix reuse /
digests / snapshots need nothing new.
"""
import base64
import binascii
import hashlib
import json
import math
import os

IMAGE_TOKEN = 154854         # <|image|>
VIDEO_TOKEN = 154855         # <|video|>
BEGIN_IMAGE = 154830         # <|begin_of_image|>
END_IMAGE = 154831           # <|end_of_image|>
PATCH, MERGE, TEMPORAL = 14, 2, 2
FACTOR = PATCH * MERGE       # 28: one merged token per 28 x 28 canvas pixels
MIN_TOKENS, MAX_TOKENS = 16, 8000
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IDENTITY_BASE = 1 << 31      # identity tokens: [2^31, 2^32)
HIDDEN = 4096                # the text model's width: one BF16 row per image token (embed_bf16)
CANVAS_TAG = b"glm5next-canvas-v1"


class MediaError(ValueError):
    """A request's media the front refuses (HTTP 400)."""


# ------------------------------------------------------------------------------------------------ canvas arithmetic
def smart_resize(num_frames, height, width, temporal_factor=2, factor=28, min_pixels=16, max_pixels=8000):
    """transformers image_processing_glm5_next.smart_resize, verbatim: the aligned canvas within the token budget
    (min_pixels / max_pixels are token counts; the budget is in tokens x temporal_factor x factor^2 'pixels')."""
    pixels_per_token = temporal_factor * factor ** 2
    min_pixels *= pixels_per_token
    max_pixels *= pixels_per_token

    def align(value, factor):
        return math.ceil(value / factor) * factor

    def fit_within_budget(aligned_frames):
        minimum_pixels = aligned_frames * factor ** 2
        if max_pixels < minimum_pixels:
            raise ValueError("max_pixels=%d is too small. At least %d pixels are required for one aligned patch."
                             % (max_pixels, minimum_pixels))
        low, high = 1, height
        best_height, best_width = factor, factor
        while low <= high:
            content_height = (low + high) // 2
            content_width = max(1, math.floor(width * content_height / height))
            candidate_height = align(content_height, factor)
            candidate_width = align(content_width, factor)
            pixel_budget = aligned_frames * candidate_height * candidate_width
            if pixel_budget <= max_pixels:
                best_height, best_width = candidate_height, candidate_width
                low = content_height + 1
            else:
                high = content_height - 1
        return best_height, best_width

    aligned_frames = max(temporal_factor, round(num_frames / temporal_factor) * temporal_factor)
    aligned_height = align(height, factor)
    aligned_width = align(width, factor)
    aligned_pixel_budget = aligned_frames * aligned_height * aligned_width
    if aligned_pixel_budget < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        aligned_height = align(max(1, math.ceil(height * scale)), factor)
        aligned_width = align(max(1, math.ceil(width * scale)), factor)
        aligned_pixel_budget = aligned_frames * aligned_height * aligned_width
    if aligned_pixel_budget > max_pixels:
        aligned_height, aligned_width = fit_within_budget(aligned_frames)
    return aligned_height, aligned_width


def canvas_plan(height, width, max_tokens=MAX_TOKENS, min_tokens=MIN_TOKENS):
    """Glm5NextImageProcessor.resize's arithmetic -> (canvas_h, canvas_w, content_h, content_w): the image is resized to
    content_h x content_w (when that differs from height x width) and zero-padded bottom / right to the canvas."""
    if height < 1 or width < 1:
        raise MediaError("an image has no pixels")
    th, tw = smart_resize(TEMPORAL, height, width, TEMPORAL, FACTOR, min_tokens, max_tokens)
    pixels_per_token = TEMPORAL * FACTOR ** 2
    scale = min(th / height, tw / width)
    if TEMPORAL * height * width >= pixels_per_token * min_tokens:
        scale = min(1.0, scale)
    ch = max(1, min(th, math.floor(height * scale)))
    cw = max(1, min(tw, math.floor(width * scale)))
    return th, tw, ch, cw


def image_tokens(height, width, max_tokens=MAX_TOKENS, min_tokens=MIN_TOKENS):
    """Tokens of an image of height x width: (canvas_h / 28) * (canvas_w / 28) = ceil(H/28) * ceil(W/28) inside the
    budget (get_number_of_image_patches / merge_size^2)."""
    th, tw, _, _ = canvas_plan(height, width, max_tokens, min_tokens)
    return (th // FACTOR) * (tw // FACTOR)


def grid_thw(canvas_h, canvas_w):
    return [1, canvas_h // PATCH, canvas_w // PATCH]


# ------------------------------------------------------------------------------------------------ decoding
def decode_data_url(url, max_bytes):
    """data:image/<type>;base64,<payload> -> bytes. Other URLs are refused (http(s) fetching is phase 3, behind a
    flag: an SSRF risk on a public port; file paths never)."""
    if not isinstance(url, str) or not url.startswith("data:"):
        raise MediaError("only data: image URLs are supported (base64)")
    head, sep, payload = url.partition(",")
    if not sep or not head.endswith(";base64") or not head[5:].startswith("image/"):
        raise MediaError("an image data URL must be data:image/<type>;base64,<payload>")
    if len(payload) > (max_bytes * 4) // 3 + 8:
        raise MediaError("an image is larger than %d bytes" % max_bytes)
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise MediaError("an image data URL is not valid base64")
    if len(data) > max_bytes:
        raise MediaError("an image is larger than %d bytes" % max_bytes)
    return data


def smart_to_rgb(image):
    """sglang srt/utils/common.py smart_to_rgb (the CPU decode path): EXIF orientation applied, transparency
    composited onto a background chosen from the opaque edge pixels' brightness, else convert('RGB')."""
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        image = image.convert("RGBA")
        width, height = image.size
        edge_pixels = []
        for x in range(0, width, max(1, width // 20)):
            for y in (0, height - 1):
                pixel = image.getpixel((x, y))
                if pixel[3] > 128:
                    edge_pixels.append(pixel[:3])
        for y in range(0, height, max(1, height // 20)):
            for x in (0, width - 1):
                pixel = image.getpixel((x, y))
                if pixel[3] > 128:
                    edge_pixels.append(pixel[:3])
        if edge_pixels:
            avg_brightness = sum(sum(pixel) for pixel in edge_pixels) / (len(edge_pixels) * 3)
            background_color = (32, 32, 32) if avg_brightness > 128 else (240, 240, 240)
        else:
            background_color = (255, 255, 255)
        background = Image.new("RGB", image.size, background_color)
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.convert("RGB")


def load_image(data, max_pixels):
    """Encoded bytes -> a PIL RGB image (smart_to_rgb). The pixel count is checked before decoding (decompression
    bombs); animated images take their first frame."""
    import io
    from PIL import Image
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > max_pixels:
            raise MediaError("an image has %d x %d pixels, more than %d" % (image.width, image.height, max_pixels))
        image.load()
    except MediaError:
        raise
    except Exception as ex:  # PIL raises many types for a bad file
        raise MediaError("could not decode an image: %s" % type(ex).__name__)
    return smart_to_rgb(image)


# ------------------------------------------------------------------------------------------------ canvas
class Canvas:
    """The preprocessed image: rgb (numpy uint8 [height][width][3]), its tokens, grid and identity key."""

    def __init__(self, rgb, content_h, content_w, source_h, source_w):
        self.rgb = rgb
        self.height, self.width = int(rgb.shape[0]), int(rgb.shape[1])
        self.content_h, self.content_w = content_h, content_w
        self.source_h, self.source_w = source_h, source_w
        self.tokens = (self.height // FACTOR) * (self.width // FACTOR)
        self.grid = grid_thw(self.height, self.width)
        self.resized = (content_h, content_w) != (source_h, source_w)
        self.key = canvas_key(self.height, self.width, rgb.tobytes())


def canvas_of(image, max_tokens=MAX_TOKENS, min_tokens=MIN_TOKENS):
    """A PIL RGB image -> Canvas: Pillow bicubic when the budget resizes (HF's Glm5NextImageProcessorPil), then zeros
    bottom / right to the 28-px grid."""
    import numpy as np
    from PIL import Image
    w, h = image.size
    th, tw, ch, cw = canvas_plan(h, w, max_tokens, min_tokens)
    if (ch, cw) != (h, w):
        image = image.resize((cw, ch), resample=Image.Resampling.BICUBIC)
    rgb = np.zeros((th, tw, 3), dtype=np.uint8)
    rgb[:ch, :cw, :] = np.asarray(image, dtype=np.uint8)
    return Canvas(rgb, ch, cw, h, w)


def canvas_key(height, width, rgb_bytes):
    """The front's key of a canvas (oracle rows are filed under it): SHA-256 of a tagged header and the RGB bytes."""
    h = hashlib.sha256(b"%s|%d|%d|" % (CANVAS_TAG, height, width))
    h.update(rgb_bytes)
    return h.hexdigest()


def media_key(fmt, tokens, height, width, grid, payload):
    """The engine's media key (media_core.h key_header): SHA-256 over 'mirage-media-v1|fmt|T|H|W|gt|gh|gw|' and the
    payload. The engine recomputes it from the file it reads and refuses a mismatch."""
    h = hashlib.sha256(b"mirage-media-v1|%s|%d|%d|%d|%d|%d|%d|" % (fmt.encode(), tokens, height, width, grid[0],
                                                                  grid[1], grid[2]))
    h.update(payload)
    return h.hexdigest()


def pixel_values(rgb):
    """The torchvision backend's pixel_values for a canvas (numpy float32 [patches][1176]): fused rescale + normalize
    (float32 IEEE subtract / divide by fl32(fl32(mean) * 255), fl32(fl32(std) * 255)), then patchify. The CPU spec of the
    native tower's first kernel; the G0 gate compares it with transformers' output."""
    import numpy as np
    m = (np.asarray(CLIP_MEAN, dtype=np.float32) * np.float32(255.0)).astype(np.float32)
    s = (np.asarray(CLIP_STD, dtype=np.float32) * np.float32(255.0)).astype(np.float32)
    x = (rgb.astype(np.float32) - m) / s                 # [H][W][3] float32
    h, w = x.shape[0], x.shape[1]
    gh, gw = h // PATCH, w // PATCH
    p = x.transpose(2, 0, 1).reshape(3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    p = p.transpose(1, 4, 2, 5, 0, 3, 6)                 # (bh, bw, mh, mw, c, ph, pw)
    p = np.broadcast_to(p[:, :, :, :, :, None], p.shape[:5] + (TEMPORAL,) + p.shape[5:])
    return np.ascontiguousarray(p.reshape(gh * gw, 3 * TEMPORAL * PATCH * PATCH))


class MediaItem:
    """One image of a request as the engine receives it: rgb8 (the canvas, for an engine with the native tower) or,
    until then, embed_bf16 (precomputed tower rows filed under the canvas key in an oracle directory, test-only)."""

    def __init__(self, canvas, oracle_dir=None):
        self.canvas = canvas
        self.key, self.tokens = canvas.key, canvas.tokens
        self.height, self.width, self.grid = canvas.height, canvas.width, list(canvas.grid)
        self.oracle_dir = oracle_dir

    def rows_path(self):
        return os.path.join(self.oracle_dir, self.key + ".bf16") if self.oracle_dir else None

    def check(self, formats):
        """The format this item will be sent in; raises MediaError when the engine cannot take it (a 400 before any
        engine work)."""
        if "rgb8" in formats:
            return "rgb8"
        if "embed_bf16" in formats:
            path = self.rows_path()
            if path is None:
                raise MediaError("this engine takes precomputed tower rows only (test mode) and the front has no "
                                 "--media-oracle-dir")
            try:
                size = os.path.getsize(path)
            except OSError:
                raise MediaError("no reference tower rows for this image (canvas %s)" % self.key[:16])
            if size != self.tokens * HIDDEN * 2:
                raise MediaError("the reference tower rows of canvas %s have %d bytes, not %d"
                                 % (self.key[:16], size, self.tokens * HIDDEN * 2))
            return "embed_bf16"
        raise MediaError("the engine takes no image format this front produces")

    def payload(self, formats):
        fmt = self.check(formats)
        if fmt == "rgb8":
            return fmt, self.canvas.rgb.tobytes()
        with open(self.rows_path(), "rb") as fh:
            data = fh.read()
        if len(data) != self.tokens * HIDDEN * 2:
            raise MediaError("the reference tower rows changed size")
        return fmt, data


def clean_media_dir(d):
    """Remove the payload files a crashed front left in the engine's media directory: regular files named like the
    ones media_put uses (64 hex digits, or that + '.tmp-<pid>'), nothing else. Returns how many were removed."""
    import re
    try:
        names = os.listdir(d)
    except OSError:
        return 0
    removed = 0
    for name in names:
        if re.fullmatch(r"[0-9a-f]{64}(\.tmp-[0-9]+)?", name):
            path = os.path.join(d, name)
            try:
                if os.path.isfile(path) and not os.path.islink(path):
                    os.unlink(path)
                    removed += 1
            except OSError:
                pass
    return removed


# ------------------------------------------------------------------------------------------------ chat messages
def _part_image(part):
    """An OpenAI / sglang image part -> (url, max_image_tokens or None); None when the part is not an image."""
    kind = part.get("type")
    if kind == "image_url":
        v = part.get("image_url")
        url = v.get("url") if isinstance(v, dict) else v
        opt = v.get("max_image_tokens") if isinstance(v, dict) else None
    elif kind == "input_image":
        v = part.get("image_url")
        url = v.get("url") if isinstance(v, dict) else v
        opt = part.get("max_image_tokens")
    elif kind == "image":
        url = part.get("image") or part.get("url")
        opt = part.get("max_image_tokens")
    else:
        return None
    if opt is None:
        opt = part.get("max_image_tokens")
    if not isinstance(url, str) or not url:
        raise MediaError("an image part has no URL")
    if opt is not None and (isinstance(opt, bool) or not isinstance(opt, int) or opt < MIN_TOKENS):
        raise MediaError("max_image_tokens must be an integer >= %d" % MIN_TOKENS)
    return url, opt


def _finite(text):
    """json.loads' parse_float for strict JSON: a number that overflows to infinity is refused."""
    v = float(text)
    if v != v or v in (float("inf"), float("-inf")):
        raise ValueError("a number out of range")
    return v


def _no_constant(name):
    raise ValueError("%s is not JSON" % name)


def strict_object(text):
    """text as a JSON object under strict JSON, else None: no NaN / Infinity and no number that overflows to one
    (Python's json.loads takes them; Go's and Claude Code's parsers refuse them)."""
    try:
        value = json.loads(text, parse_constant=_no_constant, parse_float=_finite)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _template_call(call):
    fn = call.get("function") if isinstance(call, dict) else None
    if not isinstance(fn, dict):
        raise MediaError("tool_calls must contain function objects")
    args = fn.get("arguments", {})
    if isinstance(args, str):
        args = strict_object(args)
    if not isinstance(args, dict):
        raise MediaError("tool_calls.function.arguments must be a JSON object")
    return dict(call, function=dict(fn, arguments=args))


def convert_messages(messages):
    """OpenAI chat messages -> (messages for the chat template, images in order). Image parts ('image_url',
    'input_image', 'image') become {'type': 'image'} (sglang's Jinja content conversion), every other part is kept as
    it is, video parts are refused (phase 5). Normalize assistant tool arguments before Jinja. A plain
    text request keeps the original message list. images: [(url, max_image_tokens or None)]."""
    out, images = [], []
    has_calls = False
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("tool_calls"):
            if not isinstance(msg["tool_calls"], list):
                raise MediaError("tool_calls must be an array")
            msg = dict(msg, tool_calls=[_template_call(call) for call in msg["tool_calls"]])
            has_calls = True
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            out.append(msg)
            continue
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("video", "video_url", "input_video"):
                raise MediaError("video input is not supported")
            img = _part_image(part) if isinstance(part, dict) else None
            if img is not None:
                images.append(img)
                parts.append({"type": "image"})
            else:
                parts.append(part)
        out.append(dict(msg, content=parts))
    return (out if images or has_calls else messages), images


# ------------------------------------------------------------------------------------------------ prompt expansion
def expand_prompt(ids, tokens_per_image):
    """Rendered ids with one <|image|> per image -> (ids with each <|image|> repeated T times, spans [(start, T)]).
    The <|image|> count must equal the number of image parts (a literal '<|image|>' typed in a text part tokenizes
    to the same id, as HF's processor this refuses the mismatch)."""
    found = [i for i, t in enumerate(ids) if t == IMAGE_TOKEN]
    if len(found) != len(tokens_per_image):
        raise MediaError("the prompt has %d image placeholders for %d images (is '<|image|>' in the text?)"
                         % (len(found), len(tokens_per_image)))
    if any(t == VIDEO_TOKEN for t in ids):
        raise MediaError("video placeholders are not supported")
    out, spans, prev = [], [], 0
    for idx, n in zip(found, tokens_per_image):
        out.extend(ids[prev:idx])
        spans.append((len(out), n))
        out.extend([IMAGE_TOKEN] * n)
        prev = idx + 1
    out.extend(ids[prev:])
    return out, spans


def image_end_points(ids, spans, min_tokens=256):
    """Rollback points after each image's <|end_of_image|> (history lengths) for images of >= min_tokens rows: a
    follow-up that changes only the question restores there instead of re-prefilling the image (vision-design §6.5)."""
    pts = []
    for start, n in spans:
        end = start + n
        if n >= min_tokens and end < len(ids) and ids[end] == END_IMAGE:
            pts.append(end + 1)
    return pts


def fill_identity(ids, spans, bases):
    """The expanded prompt with each span's placeholders replaced by its image's identity tokens."""
    out = list(ids)
    for (start, n), base in zip(spans, bases):
        out[start:start + n] = range(IDENTITY_BASE + base, IDENTITY_BASE + base + n)
    return out
