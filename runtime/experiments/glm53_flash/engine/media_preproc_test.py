#!/usr/bin/env python3
"""Host test of the front's image loading (glm_media.py) against what sglang did before the HF processor, in the
serving image on CPU (Pillow, numpy and sglang are imported here, a test; the front itself imports no sglang):

  docker run --rm --network none --runtime runc -e CUDA_VISIBLE_DEVICES= -v DIR:/t:ro IMAGE \\
    python3 /t/media_preproc_test.py         -> "media preproc: ALL PASS"

  1. glm_media.smart_to_rgb == sglang.srt.utils.common.smart_to_rgb pixel for pixel: RGBA with opaque bright edges
     (dark background), with transparent edges (white), LA, a palette image with a transparent index, plain RGB, L;
  2. EXIF orientation: a JPEG whose EXIF says "rotate 90" decodes rotated (the CPU path; sglang's GPU nvJPEG path
     skips it, the parity note of glm_media.py), and the canvas follows the rotated size;
  3. load_image refuses an image above the pixel cap before decoding it (a 20,000 x 20,000 PNG header);
  4. canvas_of on the resize path (> 8000 tokens) and the upscale path (64 x 64) keeps the aspect and the budget,
     and pixel_values' padding equals -mean / std (the zero padding after normalization)."""
import io
import os
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glm_media as gm  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

failures = []


def expect(ok, what):
    if not ok:
        failures.append(what)
        print("FAIL", what, flush=True)


def sglang_smart_to_rgb():
    try:
        from sglang.srt.utils.common import smart_to_rgb
        return smart_to_rgb
    except Exception as ex:  # the image's sglang must import on CPU; report instead of skipping silently
        expect(False, "sglang smart_to_rgb import: %s" % ex)
        return None


def images():
    out = {}
    a = Image.new("RGBA", (64, 48), (250, 250, 250, 255))
    for x in range(20, 44):
        for y in range(10, 38):
            a.putpixel((x, y), (10, 20, 200, 90))
    out["rgba-bright-edges"] = a
    b = Image.new("RGBA", (64, 48), (0, 0, 0, 0))
    for x in range(16, 48):
        for y in range(8, 40):
            b.putpixel((x, y), (200, 30, 30, 255))
    out["rgba-transparent-edges"] = b
    out["la"] = Image.new("LA", (40, 30), (90, 200))
    p = Image.new("P", (32, 32), 1)
    p.putpalette([0, 0, 0, 255, 0, 0, 0, 255, 0] + [0] * (256 * 3 - 9))
    p.info["transparency"] = 1
    out["palette-transparency"] = p
    out["rgb"] = Image.new("RGB", (30, 20), (1, 2, 3))
    out["l"] = Image.new("L", (30, 20), 77)
    return out


def main():
    ref = sglang_smart_to_rgb()
    for name, im in images().items():
        ours = np.asarray(gm.smart_to_rgb(im.copy()))
        if ref is not None:
            theirs = np.asarray(ref(im.copy()))
            expect(ours.shape == theirs.shape and np.array_equal(ours, theirs), "smart_to_rgb == sglang's: %s" % name)
    # EXIF rotate: orientation 6 = rotate 90 CW on display
    base = Image.new("RGB", (60, 20), (255, 0, 0))
    for x in range(30, 60):
        for y in range(20):
            base.putpixel((x, y), (0, 0, 255))
    exif = Image.Exif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    base.save(buf, "JPEG", quality=95, exif=exif.tobytes())
    im = gm.load_image(buf.getvalue(), 10 ** 7)
    expect(im.size == (20, 60), "EXIF orientation applied (size %s)" % (im.size,))
    c = gm.canvas_of(im)
    expect((c.source_h, c.source_w) == (60, 20), "the canvas follows the rotated size")
    # pixel cap before decoding: a PNG header announcing 20,000 x 20,000
    def chunk(k, d):
        return struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d) & 0xFFFFFFFF)
    bomb = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(b"\0" * 100)) + chunk(b"IEND", b"")
    try:
        gm.load_image(bomb, 64_000_000)
        expect(False, "a 400 MP image header was not refused")
    except gm.MediaError:
        pass
    # resize and upscale paths
    big = Image.new("RGB", (4032, 3024), (10, 200, 30))
    c = gm.canvas_of(big)
    expect(c.resized and c.tokens <= 8000 and abs(c.content_w / c.content_h - 4032 / 3024) < 0.01,
           "12 MP downscale: %d tokens, content %dx%d" % (c.tokens, c.content_w, c.content_h))
    small = Image.new("RGB", (64, 64), (200, 0, 0))
    c = gm.canvas_of(small)
    expect(c.resized and c.tokens >= 16 and c.content_w == c.content_h, "64 x 64 upscaled: %d tokens" % c.tokens)
    tall = Image.new("RGB", (100, 300), (255, 255, 255))
    c = gm.canvas_of(tall)
    pv = gm.pixel_values(c.rgb)
    m = np.asarray(gm.CLIP_MEAN, np.float32) * np.float32(255)
    s = np.asarray(gm.CLIP_STD, np.float32) * np.float32(255)
    pad = (np.float32(0) - m) / s
    last = pv[-1].reshape(3, 2, 14, 14)[:, 0, -1, -1]  # bottom-right pixel of the canvas: padding
    expect(c.width > 100 and np.array_equal(last, pad.astype(np.float32)), "padding normalizes to -mean / std")
    expect(pv.shape == (c.tokens * 4, 1176) and pv.dtype == np.float32, "pixel_values shape")
    if failures:
        print("media preproc: %d FAILED" % len(failures))
        return 1
    print("media preproc: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
