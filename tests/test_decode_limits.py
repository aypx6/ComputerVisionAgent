from io import BytesIO

import pytest
from PIL import Image, ImageOps

from app.services.image_preprocessor import decode_image_bytes


def png_bytes(width: int, height: int) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), (1, 2, 3)).save(buffer, "PNG")
    return buffer.getvalue()


def test_oversized_image_is_rejected_before_pixels_are_decoded(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("pixel decoding started before the size check")

    monkeypatch.setattr(ImageOps, "exif_transpose", must_not_run)
    with pytest.raises(ValueError, match="pixels; limit is"):
        decode_image_bytes(png_bytes(400, 300), max_pixels=100_000)


def test_image_within_limit_still_decodes():
    image, image_format = decode_image_bytes(png_bytes(40, 30), max_pixels=100_000)
    assert image.shape == (30, 40, 3)
    assert image_format == "PNG"
