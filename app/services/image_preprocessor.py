from dataclasses import dataclass
from io import BytesIO
import warnings
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

@dataclass
class PreparedImage:
    original_bgr: np.ndarray
    inference_bgr: np.ndarray
    original_width: int
    original_height: int
    inference_width: int
    inference_height: int
    scale_x: float
    scale_y: float
    format: str = "decoded"

    def metadata(self):
        return {
            "original_width": self.original_width,
            "original_height": self.original_height,
            "inference_width": self.inference_width,
            "inference_height": self.inference_height,
            "resized_for_inference": (
                self.original_width != self.inference_width
                or self.original_height != self.inference_height
            ),
            "format": self.format,
        }

def decode_image_bytes(raw: bytes, max_pixels: int = 40_000_000):
    if not raw:
        raise ValueError("Uploaded image is empty.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = Image.open(BytesIO(raw))
            image_format = (image.format or "unknown").upper()
            # Reject oversized images from the header dimensions *before* any
            # pixel data is decoded into memory.
            header_width, header_height = image.size
            if header_width * header_height > max_pixels:
                raise ValueError(
                    f"Image has {header_width * header_height:,} pixels; limit is {max_pixels:,}."
                )
            image = ImageOps.exif_transpose(image)
            image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError(f"Image is invalid or unsafe to decode: {exc}") from exc
    width, height = image.size
    if width < 2 or height < 2:
        raise ValueError("Image dimensions are too small.")
    if width * height > max_pixels:
        raise ValueError(f"Image has {width * height:,} pixels; limit is {max_pixels:,}.")
    rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), image_format

def prepare_for_inference(
    image_bgr: np.ndarray,
    max_side: int = 1280,
    image_format: str = "decoded",
):
    if image_bgr is None or not isinstance(image_bgr, np.ndarray):
        raise ValueError("Expected a decoded OpenCV image.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a three-channel BGR image.")
    original_height, original_width = image_bgr.shape[:2]
    if min(original_width, original_height) < 2:
        raise ValueError("Image dimensions are too small.")
    scale = min(1.0, float(max_side) / max(original_width, original_height))
    new_width = max(2, int(round(original_width * scale)))
    new_height = max(2, int(round(original_height * scale)))
    inference = (
        cv2.resize(image_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)
        if scale < 1.0 else image_bgr.copy()
    )
    return PreparedImage(
        original_bgr=image_bgr, inference_bgr=inference,
        original_width=original_width, original_height=original_height,
        inference_width=new_width, inference_height=new_height,
        scale_x=original_width / new_width, scale_y=original_height / new_height,
        format=image_format or "decoded",
    )

def map_detections_to_original(detections, prepared: PreparedImage):
    mapped = []
    for source in detections:
        item = dict(source)
        b = dict(item["bounding_box"])
        b["x1"] = max(0.0, min(float(prepared.original_width), b["x1"] * prepared.scale_x))
        b["x2"] = max(0.0, min(float(prepared.original_width), b["x2"] * prepared.scale_x))
        b["y1"] = max(0.0, min(float(prepared.original_height), b["y1"] * prepared.scale_y))
        b["y2"] = max(0.0, min(float(prepared.original_height), b["y2"] * prepared.scale_y))
        item["bounding_box"] = b
        mapped.append(item)
    return mapped


@dataclass
class ImageTile:
    tile_bgr: np.ndarray
    offset_x: int
    offset_y: int
    scale_x: float
    scale_y: float


def generate_overlapping_tiles(
    image_bgr: np.ndarray,
    *,
    grid: int = 2,
    overlap: float = 0.20,
    max_tile_side: int = 640,
) -> list[ImageTile]:
    """Split a large image into overlapping grid tiles for small-object recovery."""
    height, width = image_bgr.shape[:2]
    grid = max(2, int(grid))
    overlap = max(0.0, min(0.45, float(overlap)))

    tile_w = max(2, int(round(width / (grid - (grid - 1) * overlap))))
    tile_h = max(2, int(round(height / (grid - (grid - 1) * overlap))))
    stride_x = max(1, int(round(tile_w * (1.0 - overlap))))
    stride_y = max(1, int(round(tile_h * (1.0 - overlap))))

    xs = [min(max(0, width - tile_w), c * stride_x) for c in range(grid)]
    ys = [min(max(0, height - tile_h), r * stride_y) for r in range(grid)]

    tiles: list[ImageTile] = []
    for y0 in dict.fromkeys(ys):
        y1 = min(height, y0 + tile_h)
        for x0 in dict.fromkeys(xs):
            x1 = min(width, x0 + tile_w)
            crop = image_bgr[y0:y1, x0:x1]
            prep = prepare_for_inference(crop, max_side=max_tile_side)
            tiles.append(
                ImageTile(
                    tile_bgr=prep.inference_bgr,
                    offset_x=x0,
                    offset_y=y0,
                    scale_x=prep.scale_x,
                    scale_y=prep.scale_y,
                )
            )
    return tiles


def extract_padded_crop(
    image_bgr: np.ndarray,
    bbox: dict,
    *,
    pad_ratio: float = 0.18,
    min_side: int = 64,
) -> tuple[np.ndarray, int, int] | None:
    """Return (crop_bgr, offset_x, offset_y) from image_bgr or None if box invalid."""
    height, width = image_bgr.shape[:2]
    x1 = max(0, min(width - 1, int(round(float(bbox.get("x1", 0.0))))))
    y1 = max(0, min(height - 1, int(round(float(bbox.get("y1", 0.0))))))
    x2 = max(x1 + 1, min(width, int(round(float(bbox.get("x2", x1 + 1))))))
    y2 = max(y1 + 1, min(height, int(round(float(bbox.get("y2", y1 + 1))))))

    bw, bh = x2 - x1, y2 - y1
    pad_x = max(8, int(round(bw * pad_ratio)))
    pad_y = max(8, int(round(bh * pad_ratio)))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(width, x2 + pad_x)
    cy2 = min(height, y2 + pad_y)
    if (cx2 - cx1) < 16 or (cy2 - cy1) < 16:
        return None
    crop = image_bgr[cy1:cy2, cx1:cx2]
    if min(crop.shape[0], crop.shape[1]) < min_side:
        scale = float(min_side) / max(1, min(crop.shape[0], crop.shape[1]))
        new_w = max(crop.shape[1], int(round(crop.shape[1] * scale)))
        new_h = max(crop.shape[0], int(round(crop.shape[0] * scale)))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return crop, cx1, cy1
    