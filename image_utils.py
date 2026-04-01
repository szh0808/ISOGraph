"""
Image processing utilities for VE-MDP Zoom action.

Handles cropping and resizing image patches given polygon coordinates.
Coordinates follow the oracle graph convention: [0, 1000] normalized space.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore

import math


def polygon_to_bbox(polygon: List[float]) -> Tuple[float, float, float, float]:
    """Convert an 8-point polygon to an axis-aligned bounding box.

    Args:
        polygon: [x1,y1, x2,y2, x3,y3, x4,y4] — 4 corner points.

    Returns:
        (x_min, y_min, x_max, y_max)
    """
    xs = polygon[0::2]
    ys = polygon[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def normalize_coords(
    bbox: Tuple[float, float, float, float],
    img_width: int,
    img_height: int,
    coord_range: int = 1000,
) -> Tuple[int, int, int, int]:
    """Map coordinates from [0, coord_range] space to pixel space.

    Returns:
        (px_x1, px_y1, px_x2, px_y2) clamped to image dimensions.
    """
    x1, y1, x2, y2 = bbox
    scale_x = img_width / coord_range
    scale_y = img_height / coord_range
    px_x1 = max(0, min(int(x1 * scale_x), img_width - 1))
    px_y1 = max(0, min(int(y1 * scale_y), img_height - 1))
    px_x2 = max(px_x1 + 1, min(int(x2 * scale_x), img_width))
    px_y2 = max(px_y1 + 1, min(int(y2 * scale_y), img_height))
    return px_x1, px_y1, px_x2, px_y2


def crop_and_resize(
    image: "Image.Image",
    polygon: List[float],
    target_size: Tuple[int, int] = (448, 448),
    coord_range: int = 1000,
) -> "Image.Image":
    """Crop a region from *image* defined by *polygon* and resize it.

    Args:
        image: PIL Image (the global image I_global).
        polygon: 8-point polygon or 4-value bbox in [0, coord_range].
        target_size: (width, height) of the output patch.
        coord_range: Coordinate normalization range (default 1000).

    Returns:
        Cropped and resized PIL Image.
    """
    if Image is None:
        raise ImportError("Pillow is required: pip install Pillow")

    if len(polygon) == 4:
        bbox = tuple(polygon)
    elif len(polygon) >= 8:
        bbox = polygon_to_bbox(polygon[:8])
    else:
        raise ValueError(f"polygon must have 4 or 8 values, got {len(polygon)}")

    w, h = image.size
    px_box = normalize_coords(bbox, w, h, coord_range)
    patch = image.crop(px_box)
    return patch.resize(target_size, Image.LANCZOS)


def describe_patch(
    polygon: List[float],
    image_width: int = 1000,
    image_height: int = 1000,
    coord_range: int = 1000,
) -> str:
    """Return a textual description of a cropped patch without an actual image.

    Used as fallback when no image file is loaded.
    """
    if len(polygon) >= 8:
        bbox = polygon_to_bbox(polygon[:8])
    elif len(polygon) == 4:
        bbox = tuple(polygon)
    else:
        return "[VE-MDP Zoom] Invalid polygon."

    x1, y1, x2, y2 = bbox
    area_ratio = ((x2 - x1) * (y2 - y1)) / (coord_range * coord_range) * 100

    quadrant_x = "left" if (x1 + x2) / 2 < coord_range / 2 else "right"
    quadrant_y = "top" if (y1 + y2) / 2 < coord_range / 2 else "bottom"

    return (
        f"[VE-MDP Zoom] Cropped region bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}), "
        f"located at {quadrant_y}-{quadrant_x}, "
        f"covering {area_ratio:.1f}% of the full image. "
        f"Local patch ready for SVM analysis."
    )
