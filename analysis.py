"""Image validation, measurements, visualization and exports."""
import io
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageDraw
from skimage.measure import regionprops_table

from patch_inference import MAX_DIM, PATCH_SIZE

DETAIL_COLUMNS = ["label", "area", "mean_intensity", "Status"]


def load_image(f):
    """Decode supported 8-bit images; never silently clip scientific TIFFs."""
    f.seek(0)
    with Image.open(f) as image:
        width, height = image.size
        if not (PATCH_SIZE <= width <= MAX_DIM and PATCH_SIZE <= height <= MAX_DIM):
            raise ValueError(f"Image dimensions must be {PATCH_SIZE}–{MAX_DIM}px per side; got {width}x{height}.")
        if image.format == "TIFF":
            f.seek(0)
            with tifffile.TiffFile(f) as tif:
                if len(tif.pages) != 1:
                    raise ValueError("Only single-page TIFF images are supported.")
                page = tif.pages[0]
                if page.dtype != np.dtype("uint8") or page.bitspersample != 8:
                    raise ValueError("Only 8-bit TIFF images are supported. Convert using a calibrated intensity range first.")
            f.seek(0)
        elif image.format == "PNG":
            # PNG IHDR stores the original sample bit depth at byte 24.
            f.seek(24)
            if f.read(1) == bytes([16]):
                raise ValueError("Only 8-bit PNG images are supported.")
            f.seek(0)
        if image.mode in ("I", "F") or image.mode.startswith("I;16"):
            raise ValueError("Only 8-bit input images are supported.")
        return np.array(image.convert("RGB"))


def compute_stats(instances, img, threshold=50):
    # Keep the existing intensity definition and float64 precision.
    gray = np.mean(img, axis=2)
    props = regionprops_table(
        instances,
        intensity_image=gray,
        properties=("label", "area", "mean_intensity", "bbox"),
    )
    df = pd.DataFrame(props)
    df["Status"] = np.where(df["mean_intensity"] >= threshold, "Live", "Dead")
    return df


@lru_cache(maxsize=1)
def label_colors(n):
    rng = np.random.default_rng(42)
    colors = rng.integers(64, 256, size=(n, 3), dtype=np.uint8)
    colors[0] = 0
    return colors


def render_instance_mask(inst):
    return label_colors(int(inst.max()) + 1)[inst]


def draw_classified_outlines(img, stats):
    overlay = Image.fromarray(img)
    draw = ImageDraw.Draw(overlay)
    for y0, x0, y1, x1, status in stats[
        ["bbox-0", "bbox-1", "bbox-2", "bbox-3", "Status"]
    ].itertuples(index=False, name=None):
        color = (0, 255, 0) if status == "Live" else (255, 0, 0)
        # regionprops bounding boxes are half-open; PIL rectangles are inclusive.
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color,
                       width=min(2, x1 - x0, y1 - y0))
    return np.array(overlay)


def build_summary_row(name, df):
    live = df[df["Status"] == "Live"]
    dead = df[df["Status"] == "Dead"]
    return {
        "Image": name,
        "Organoids": len(df),
        "Total area (px²)": round(df["area"].sum()),
        "Live": len(live),
        "Dead": len(dead),
        "Mean live area (px²)": round(live["area"].mean()) if len(live) else None,
        "Mean dead area (px²)": round(dead["area"].mean()) if len(dead) else None,
        "Mean area (px²)": round(df["area"].mean()) if len(df) else None,
    }


def mask_to_bytes(mask):
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.int32, copy=False)).save(buf, format="TIFF")
    return buf.getvalue()


def mask_filename(name, index=None):
    stem = Path(name.replace(chr(92), "/")).stem or "image"
    prefix = f"{index:02d}_" if index is not None else ""
    return f"{prefix}{stem}_instance_mask.tif"


def export_details(name, df):
    details = df[DETAIL_COLUMNS].copy()
    details.insert(0, "Image", name)
    return details
