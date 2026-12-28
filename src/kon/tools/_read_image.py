import base64
import io
import os

IMAGE_EXTENSIONS = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

MAX_DIMENSION = 2000
MAX_BYTES = 4 * 1024 * 1024
JPEG_QUALITY_STEPS = [85, 70, 55, 40]


def get_mime_type(path: str) -> str | None:
    ext = os.path.splitext(path)[1].lower()
    return IMAGE_EXTENSIONS.get(ext)


def is_image_file(path: str) -> bool:
    return get_mime_type(path) is not None


def _configured_limits() -> tuple[int, int]:
    """(max_dimension, max_bytes) from [vision] config; module defaults on failure."""
    try:
        from ..config import get_config

        vision = get_config().vision
        return vision.max_dimension, vision.max_bytes
    except Exception:
        return MAX_DIMENSION, MAX_BYTES


def resize_image(
    data: bytes, mime_type: str, max_dimension: int | None = None, max_bytes: int | None = None
) -> tuple[bytes, str, str | None]:
    """
    Resize image if needed to stay within limits.

    ``max_dimension`` caps each side in pixels, ``max_bytes`` the encoded
    payload size. Both default to the [vision] ``max_dimension`` /
    ``max_bytes`` settings from config.toml (module constants as the
    fallback); 0 disables a cap. The caps matter even for vision-capable
    main models: the base64 payload replays in every API request until
    compaction, and providers cap the whole request body (OpenRouter
    rejects >30 MB).

    Returns (data, mime_type, resize_note).
    If Pillow is not available, returns original image unchanged.
    """
    if max_dimension is None or max_bytes is None:
        cfg_dimension, cfg_bytes = _configured_limits()
        if max_dimension is None:
            max_dimension = cfg_dimension
        if max_bytes is None:
            max_bytes = cfg_bytes

    try:
        from PIL import Image
    except ImportError:
        return data, mime_type, None

    def fits_bytes(size: int) -> bool:
        return max_bytes <= 0 or size <= max_bytes

    if fits_bytes(len(data)):
        img = Image.open(io.BytesIO(data))
        width, height = img.size
        if max_dimension <= 0 or (width <= max_dimension and height <= max_dimension):
            return data, mime_type, f"[{width}x{height}]"

    img = Image.open(io.BytesIO(data))
    original_width, original_height = img.size

    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    width, height = original_width, original_height
    if max_dimension > 0 and width > max_dimension:
        height = int(height * max_dimension / width)
        width = max_dimension
    if max_dimension > 0 and height > max_dimension:
        width = int(width * max_dimension / height)
        height = max_dimension

    if (width, height) != (original_width, original_height):
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    def encode_image(fmt: str, quality: int | None = None) -> tuple[bytes, str]:
        buf = io.BytesIO()
        if fmt == "JPEG" and quality:
            img.save(buf, format=fmt, quality=quality, optimize=True)
        elif fmt == "PNG":
            img.save(buf, format=fmt, optimize=True)
        else:
            img.save(buf, format=fmt)
        return buf.getvalue(), f"image/{fmt.lower()}"

    png_data, png_mime = encode_image("PNG")
    if fits_bytes(len(png_data)):
        if (width, height) != (original_width, original_height):
            resize_note = f"[{width}x{height}, resized from {original_width}x{original_height}]"
        else:
            resize_note = f"[{width}x{height}]"
        return png_data, png_mime, resize_note

    jpeg_data, jpeg_mime = encode_image("JPEG")
    for quality in JPEG_QUALITY_STEPS:
        jpeg_data, jpeg_mime = encode_image("JPEG", quality)
        if fits_bytes(len(jpeg_data)):
            resize_note = (
                f"[{width}x{height}, resized from "
                f"{original_width}x{original_height}, quality={quality}]"
            )
            return jpeg_data, jpeg_mime, resize_note

    resize_note = (
        f"[{width}x{height}, resized from "
        f"{original_width}x{original_height}, may exceed size limit]"
    )
    return jpeg_data, jpeg_mime, resize_note


def read_and_process_image(path: str) -> tuple[str, str, str | None]:
    mime_type = get_mime_type(path)
    if not mime_type:
        raise ValueError(
            f"Unsupported image format. Supported: {', '.join(IMAGE_EXTENSIONS.keys())}"
        )
    with open(path, "rb") as f:
        data = f.read()
    data, mime_type, resize_note = resize_image(data, mime_type)
    return base64.b64encode(data).decode("utf-8"), mime_type, resize_note
