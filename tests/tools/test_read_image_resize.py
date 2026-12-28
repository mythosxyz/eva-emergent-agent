import base64
import io
import os

import pytest
from PIL import Image
from pydantic import ValidationError

from kon import get_config
from kon.config import VisionConfig
from kon.tools._read_image import MAX_BYTES, MAX_DIMENSION, read_and_process_image, resize_image


def _write_image(path, size: tuple[int, int], color: str = "red") -> None:
    img = Image.new("RGB", size, color=color)
    img.save(path)


def _write_noise_image(path, size: tuple[int, int]) -> None:
    # Incompressible random noise: PNG payload ~= raw RGB size, so a
    # 1400x1050 image is ~4.4 MB — over the 4 MiB default byte cap while
    # staying inside the 2000 px dimension cap.
    img = Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3))
    img.save(path)


def _decoded_size(base64_data: str) -> tuple[int, int]:
    data = base64.b64decode(base64_data)
    with Image.open(io.BytesIO(data)) as img:
        return img.size


def test_read_image_downsizes_large_images(tmp_path):
    image_path = tmp_path / "large.png"
    _write_image(image_path, (2520, 842))

    base64_data, mime_type, resize_note = read_and_process_image(str(image_path))

    assert mime_type == "image/png"
    assert _decoded_size(base64_data) == (MAX_DIMENSION, 668)
    assert resize_note == f"[{MAX_DIMENSION}x668, resized from 2520x842]"


def test_read_image_keeps_small_images(tmp_path):
    image_path = tmp_path / "small.png"
    _write_image(image_path, (100, 100))

    base64_data, mime_type, resize_note = read_and_process_image(str(image_path))

    assert mime_type == "image/png"
    assert _decoded_size(base64_data) == (100, 100)
    assert resize_note == "[100x100]"


# ---------------------------------------------------------------------------
# Configurable reduction ([vision].max_dimension / [vision].max_bytes)
# ---------------------------------------------------------------------------


def test_vision_config_reduction_defaults_match_guard():
    vision = VisionConfig()
    assert vision.max_dimension == MAX_DIMENSION == 2000
    assert vision.max_bytes == MAX_BYTES == 4 * 1024 * 1024


def test_vision_config_reduction_zero_is_allowed():
    vision = VisionConfig(max_dimension=0, max_bytes=0)
    assert vision.max_dimension == 0
    assert vision.max_bytes == 0


@pytest.mark.parametrize("field", ["max_dimension", "max_bytes"])
def test_vision_config_rejects_negative_reduction(field):
    with pytest.raises(ValidationError):
        VisionConfig.model_validate({field: -1})


def test_read_image_honors_configured_dimension_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(get_config().vision, "max_dimension", 800)
    image_path = tmp_path / "large.png"
    _write_image(image_path, (2520, 842))

    base64_data, mime_type, resize_note = read_and_process_image(str(image_path))

    assert mime_type == "image/png"
    assert _decoded_size(base64_data) == (800, 267)
    assert resize_note == "[800x267, resized from 2520x842]"


def test_read_image_dimension_cap_zero_keeps_original(tmp_path, monkeypatch):
    monkeypatch.setattr(get_config().vision, "max_dimension", 0)
    image_path = tmp_path / "large.png"
    _write_image(image_path, (2520, 842))

    base64_data, mime_type, resize_note = read_and_process_image(str(image_path))

    assert mime_type == "image/png"
    assert _decoded_size(base64_data) == (2520, 842)
    assert resize_note == "[2520x842]"


def test_read_image_byte_cap_reencodes_noise(tmp_path):
    # Default byte cap: a >4 MiB PNG within the dimension cap is re-encoded
    # as JPEG (the reduction that keeps multi-image request bodies under
    # provider limits like OpenRouter's 30 MB).
    image_path = tmp_path / "noise.png"
    _write_noise_image(image_path, (1400, 1050))

    base64_data, mime_type, resize_note = read_and_process_image(str(image_path))

    assert mime_type == "image/jpeg"
    assert len(base64.b64decode(base64_data)) <= MAX_BYTES
    assert resize_note is not None and "quality=" in resize_note


def test_read_image_byte_cap_zero_keeps_png(tmp_path, monkeypatch):
    monkeypatch.setattr(get_config().vision, "max_bytes", 0)
    image_path = tmp_path / "noise.png"
    _write_noise_image(image_path, (1400, 1050))

    base64_data, mime_type, resize_note = read_and_process_image(str(image_path))

    assert mime_type == "image/png"
    assert _decoded_size(base64_data) == (1400, 1050)
    assert resize_note == "[1400x1050]"


def test_read_image_lower_byte_cap_shrinks_payload(tmp_path):
    # A cap between the JPEG q85 size (~1.05 MB for this noise image) and
    # the PNG size (~4.4 MB) must land on a JPEG that fits the cap.
    image_path = tmp_path / "noise.png"
    _write_noise_image(image_path, (1400, 1050))
    with open(image_path, "rb") as f:
        data = f.read()

    resized, mime_type, resize_note = resize_image(data, "image/png", 1400, 1_500_000)

    assert mime_type == "image/jpeg"
    assert len(resized) <= 1_500_000
    assert resize_note is not None and "quality=85" in resize_note
