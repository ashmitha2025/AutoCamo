import os
import logging
from PIL import Image
 
# ─── Logging ──────────────────────────────────────────────────────────────────
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
 
# ─── Constants ────────────────────────────────────────────────────────────────
 
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}
MAX_FILE_SIZE_MB   = 200
MAX_FILE_SIZE_B    = MAX_FILE_SIZE_MB * 1024 * 1024   # 200 MB in bytes
 
# ─── Validation ───────────────────────────────────────────────────────────────
 
def validate_image_file(uploaded_file) -> bool:
    """
    Validate a Streamlit-uploaded image file for format and size.
 
    Args:
        uploaded_file: Streamlit ``UploadedFile`` object.
 
    Returns:
        True if the file passes all checks.
 
    Raises:
        ValueError: Unsupported extension or file exceeds size limit.
    """
    _, ext = os.path.splitext(uploaded_file.name)
    ext = ext.lower()
 
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format '{ext}'. "
            f"Accepted formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )
 
    if uploaded_file.size > MAX_FILE_SIZE_B:
        size_mb = uploaded_file.size / (1024 * 1024)
        raise ValueError(
            f"File too large ({size_mb:.1f} MB). "
            f"Maximum allowed: {MAX_FILE_SIZE_MB} MB."
        )
 
    return True
 
 
# ─── Save ─────────────────────────────────────────────────────────────────────
 
def save_uploaded_file(uploaded_file, save_folder: str) -> str:
    """
    Validate and save an uploaded image to *save_folder*.
 
    Creates two files:
    - ``<image_name>.jpg``  — JPEG copy for reference / display.
    - ``original.png``      — PNG copy required by the LaMa inpainting pipeline.
 
    Args:
        uploaded_file: Streamlit ``UploadedFile`` object.
        save_folder:   Destination directory (created if it does not exist).
 
    Returns:
        Absolute path to ``original.png``.
 
    Raises:
        ValueError: File validation failed.
        IOError:    Could not open or save the image.
    """
    validate_image_file(uploaded_file)
 
    image_name = os.path.splitext(uploaded_file.name)[0]
    os.makedirs(save_folder, exist_ok=True)
    logger.info("Save folder ready: %s", save_folder)
 
    # Open and normalise colour mode (handles RGBA, P, L, etc.)
    try:
        image = Image.open(uploaded_file).convert("RGB")
        logger.info("Opened '%s' — size %s, mode %s", uploaded_file.name, image.size, image.mode)
    except Exception as exc:
        raise IOError(f"Could not open image '{uploaded_file.name}': {exc}") from exc
 
    # ── Save JPEG reference copy ──────────────────────────────────────────────
    jpeg_path = os.path.join(save_folder, f"{image_name}.jpg")
    try:
        image.save(jpeg_path, "JPEG", quality=95, optimize=True)
        logger.info("Saved JPEG copy: %s", jpeg_path)
    except Exception as exc:
        raise IOError(f"Could not save JPEG copy to '{jpeg_path}': {exc}") from exc
 
    # ── Save PNG copy for LaMa ────────────────────────────────────────────────
    png_path = os.path.join(save_folder, "original.png")
    try:
        image.save(png_path, "PNG", optimize=True)
        logger.info("Saved PNG (LaMa input): %s", png_path)
    except Exception as exc:
        raise IOError(f"Could not save PNG copy to '{png_path}': {exc}") from exc
 
    return png_path
 
 
# ─── Metadata ─────────────────────────────────────────────────────────────────
 
def get_image_info(image_path: str) -> dict:
    """
    Return basic metadata about an image file.
 
    Args:
        image_path: Path to the image.
 
    Returns:
        Dictionary with keys: ``width``, ``height``, ``size`` (tuple),
        ``mode``, ``format``, ``file_size`` (bytes).
 
    Raises:
        IOError: Image cannot be opened.
    """
    try:
        with Image.open(image_path) as img:
            return {
                "size":      img.size,
                "width":     img.width,
                "height":    img.height,
                "mode":      img.mode,
                "format":    img.format or "unknown",
                "file_size": os.path.getsize(image_path),
            }
    except Exception as exc:
        raise IOError(f"Cannot read image info from '{image_path}': {exc}") from exc
 
 
# ─── Resize ───────────────────────────────────────────────────────────────────
 
def resize_image_if_needed(image_path: str, max_dimension: int = 2048) -> str:
    """
    Resize an image in-place if its largest dimension exceeds *max_dimension*,
    preserving the aspect ratio.
 
    Uses ``Image.Resampling.LANCZOS`` for high-quality downsampling.
 
    Args:
        image_path:    Path to the image (overwritten if resized).
        max_dimension: Maximum allowed width or height in pixels.
 
    Returns:
        The same *image_path* (whether or not a resize was performed).
 
    Raises:
        IOError: Image processing failed.
    """
    try:
        with Image.open(image_path) as img:
            if max(img.size) <= max_dimension:
                logger.info("No resize needed for '%s' (%s)", image_path, img.size)
                return image_path
 
            ratio    = max_dimension / max(img.size)
            new_size = tuple(int(d * ratio) for d in img.size)
            resized  = img.resize(new_size, Image.Resampling.LANCZOS)
 
            # Preserve original format when saving
            fmt = img.format or "PNG"
            save_kwargs = {"optimize": True}
            if fmt.upper() in ("JPEG", "JPG"):
                save_kwargs["quality"] = 95
 
            resized.save(image_path, fmt, **save_kwargs)
            logger.info("Resized '%s': %s → %s", image_path, img.size, new_size)
 
        return image_path
 
    except Exception as exc:
        raise IOError(f"Failed to resize '{image_path}': {exc}") from exc
 
 
# ─── Cleanup ──────────────────────────────────────────────────────────────────
 
def cleanup_temp_files(folder_path: str, keep_files: list | None = None) -> int:
    """
    Delete all files in *folder_path* except those listed in *keep_files*.
 
    Args:
        folder_path: Directory to clean.
        keep_files:  Filenames (not full paths) to keep.  Defaults to ``[]``.
 
    Returns:
        Number of files deleted.
    """
    if not os.path.isdir(folder_path):
        logger.warning("cleanup_temp_files: '%s' does not exist, skipping.", folder_path)
        return 0
 
    keep = set(keep_files or [])
    deleted = 0
 
    for filename in os.listdir(folder_path):
        if filename in keep:
            continue
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            try:
                os.remove(file_path)
                deleted += 1
                logger.info("Deleted temp file: %s", file_path)
            except OSError as exc:
                logger.error("Could not delete '%s': %s", file_path, exc)
 
    logger.info("Cleanup complete — %d file(s) deleted from '%s'.", deleted, folder_path)
    return deleted