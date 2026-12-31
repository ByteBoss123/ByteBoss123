"""Deterministic image degradations used to build hard test slices.

These mimic what real uploads look like: a phone photo that isn't square to the
page, motion/focus blur, a low-resolution scan, and heavy JPEG compression.
"""
import io

from PIL import Image, ImageFilter


def _rotate(img: Image.Image) -> Image.Image:
    return img.convert("RGB").rotate(4, expand=True, fillcolor=(255, 255, 255))


def _blur(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=1.5))


def _lowres(img: Image.Image) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, w // 3), max(1, h // 3)), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def _jpeg(img: Image.Image) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=10)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


PERTURBATIONS = {
    "clean": lambda img: img,
    "rotate4": _rotate,
    "blur1.5": _blur,
    "lowres3x": _lowres,
    "jpeg10": _jpeg,
}
