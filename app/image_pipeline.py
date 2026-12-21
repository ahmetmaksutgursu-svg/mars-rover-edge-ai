from __future__ import annotations

import io
import math
from dataclasses import dataclass

from . import config

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False
    Image = None
    ImageDraw = None


def advanced_image_compress(img, quality_level: int = 60, image_format: str = "WEBP") -> tuple[bytes, str]:
    buffer = io.BytesIO()
    rgb_img = img.convert("RGB")
    fmt = image_format.upper()

    if fmt == "PNG":
        rgb_img.save(buffer, format="PNG", optimize=True)
        return buffer.getvalue(), "PNG"

    if fmt == "WEBP":
        try:
            rgb_img.save(buffer, format="WEBP", quality=quality_level, method=4)
            return buffer.getvalue(), "WEBP"
        except Exception:
            pass

    buffer = io.BytesIO()
    rgb_img.save(buffer, format="JPEG", quality=quality_level)
    return buffer.getvalue(), "JPEG"


def resize_for_analysis(img, max_dimension: int = config.ANALYSIS_MAX_DIMENSION):
    if max(img.size) <= max_dimension:
        return img
    resized = img.copy()
    resized.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    return resized


@dataclass
class PixelView:
    image: "Image.Image"
    grid_size: tuple[int, int]
    zoom: int
    thinning_step: int = 1

    @property
    def is_lossless(self) -> bool:
        return self.thinning_step == 1

    def summary(self) -> str:
        w, h = self.grid_size
        metin = f"{w}x{h} piksel - {self.zoom}x piksel görünümü"
        if not self.is_lossless:
            metin += f" - 1/{self.thinning_step} seyreltme"
        return metin


@dataclass
class TransmittedCrop:
    box: tuple[int, int, int, int]
    compressed_bytes: bytes
    display_image: "Image.Image"
    format_used: str = "WEBP"
    original_bytes_count: int = 0
    savings_pct: float = 0.0
    pixel_view: "PixelView | None" = None


def crop_with_padding(img, ymin, xmin, ymax, xmax, *, motion: bool = False):
    w, h = img.size
    r_xmin = int((min(xmin, xmax) / 1000.0) * w)
    r_ymin = int((min(ymin, ymax) / 1000.0) * h)
    r_xmax = int((max(xmin, xmax) / 1000.0) * w)
    r_ymax = int((max(ymin, ymax) / 1000.0) * h)

    if r_xmax <= r_xmin or r_ymax <= r_ymin:
        return None

    box_w, box_h = r_xmax - r_xmin, r_ymax - r_ymin
    center_x = (r_xmin + r_xmax) // 2
    center_y = (r_ymin + r_ymax) // 2

    if motion:
        pad_x = int(box_w * config.MOTION_PADDING_RATIO) + config.MOTION_PADDING_EXTRA_PX
        pad_y = int(box_h * config.MOTION_PADDING_RATIO) + config.MOTION_PADDING_EXTRA_PX
    else:
        pad_x = int(box_w * config.CROP_PADDING_RATIO)
        pad_y = int(box_h * config.CROP_PADDING_RATIO)

    min_half_dim = getattr(config, "MIN_CROP_DIMENSION", 140) // 2
    half_w = max(box_w // 2 + pad_x, min_half_dim)
    half_h = max(box_h // 2 + pad_y, min_half_dim)

    final_xmin = max(0, center_x - half_w)
    final_ymin = max(0, center_y - half_h)
    final_xmax = min(w, center_x + half_w)
    final_ymax = min(h, center_y + half_h)
    return final_xmin, final_ymin, final_xmax, final_ymax


def make_pixel_view(img, *, grid_max: int | None = None, max_px: int | None = None,
                    grid: bool | None = None) -> PixelView:
    grid_max = config.PIXEL_VIEW_GRID_MAX if grid_max is None else grid_max
    max_px = config.PIXEL_VIEW_MAX_PX if max_px is None else max_px
    grid = config.PIXEL_VIEW_GRID if grid is None else grid

    base = img.convert("RGB")
    w, h = base.size

    step = max(1, math.ceil(max(w, h) / grid_max))
    if step > 1:
        w, h = max(1, w // step), max(1, h // step)
        base = base.resize((w, h), Image.Resampling.NEAREST)

    zoom = max(1, max_px // max(w, h))
    view = base.resize((w * zoom, h * zoom), Image.Resampling.NEAREST) if zoom > 1 else base.copy()

    if grid and zoom >= config.PIXEL_VIEW_GRID_MIN_ZOOM:
        draw = ImageDraw.Draw(view)
        renk = config.PIXEL_VIEW_GRID_COLOR
        for gx in range(1, w):
            draw.line([(gx * zoom, 0), (gx * zoom, view.height)], fill=renk)
        for gy in range(1, h):
            draw.line([(0, gy * zoom), (view.width, gy * zoom)], fill=renk)

    return PixelView(image=view, grid_size=(w, h), zoom=zoom, thinning_step=step)


def make_transmission_preview(img, box, target_format: str = config.IMAGE_TRANSMIT_FORMAT) -> TransmittedCrop:
    cropped = img.crop(box)

    original_raw_bytes = cropped.width * cropped.height * 3

    if max(cropped.width, cropped.height) > 250:
        new_w = max(140, int(cropped.width * config.DOWNSCALE_RATIO))
        new_h = max(140, int(cropped.height * config.DOWNSCALE_RATIO))
        downscaled = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        downscaled = cropped

    fmt = target_format.upper()
    quality = config.WEBP_QUALITY_TRANSMIT if fmt == "WEBP" else config.JPEG_QUALITY_TRANSMIT
    compressed, actual_fmt = advanced_image_compress(downscaled, quality_level=quality, image_format=fmt)

    comp_size = len(compressed)
    savings = round(max(0.0, (1.0 - (comp_size / original_raw_bytes)) * 100), 1) if original_raw_bytes > 0 else 0.0

    decompressed = Image.open(io.BytesIO(compressed)).convert("RGB")
    pixel_view = make_pixel_view(decompressed)

    return TransmittedCrop(
        box=box,
        compressed_bytes=compressed,
        display_image=pixel_view.image,
        format_used=actual_fmt,
        original_bytes_count=original_raw_bytes,
        savings_pct=savings,
        pixel_view=pixel_view,
    )
