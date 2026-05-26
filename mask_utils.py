import logging
import random
 
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
 
# ─── Logging ──────────────────────────────────────────────────────────────────
 
logger = logging.getLogger(__name__)
 
# ─── Model ────────────────────────────────────────────────────────────────────
 
# Loaded once at module level — avoids re-loading on every Streamlit re-run
_YOLO_MODEL: YOLO | None = None
 
def _get_model(weights: str = "yolov8s-seg.pt") -> YOLO:
    """
    Return a cached YOLO segmentation model, loading it on first call.
 
    Args:
        weights: Path or filename of the YOLOv8 segmentation weights.
 
    Returns:
        Loaded YOLO model instance.
    """
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        logger.info("Loading YOLO model from '%s'…", weights)
        _YOLO_MODEL = YOLO(weights)
        logger.info("YOLO model loaded successfully.")
    return _YOLO_MODEL
 
# ─── Drawing helpers ──────────────────────────────────────────────────────────
 
def _random_pastel() -> list[int]:
    """Return a random pastel RGB colour as a list of 3 ints."""
    return [random.randint(130, 255) for _ in range(3)]
 
 
def _draw_instance(
    overlay: np.ndarray,
    binary_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    color: list[int],
    alpha: float = 0.55,
) -> np.ndarray:
    """
    Alpha-blend a coloured mask onto *overlay*, draw a bounding box, and
    render a label with a filled background rectangle.
 
    Args:
        overlay:     HxWx3 uint8 image to draw onto (modified in-place).
        binary_mask: HxW uint8 mask (values 0 or 1, same spatial size as overlay).
        bbox:        (x1, y1, x2, y2) bounding box coordinates.
        label:       Text label to display.
        color:       BGR/RGB colour as [R, G, B].
        alpha:       Blend weight for the mask overlay (0 = transparent, 1 = opaque).
 
    Returns:
        The modified *overlay* array.
    """
    # Alpha-blend mask colour
    color_mask = np.stack([binary_mask * c for c in color], axis=-1).astype(np.uint8)
    overlay = np.where(
        color_mask > 0,
        ((1 - alpha) * overlay + alpha * color_mask).astype(np.uint8),
        overlay,
    )
 
    # Bounding box
    x1, y1, x2, y2 = bbox
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color=color, thickness=2)
 
    # Label background + text
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness  = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
 
    # Keep label inside the frame if near the top edge
    label_y = y1 - th - baseline if y1 - th - baseline > 0 else y1 + th + baseline
    bg_tl   = (x1, label_y)
    bg_br   = (x1 + tw + 6, y1)
    cv2.rectangle(overlay, bg_tl, bg_br, (0, 0, 0), cv2.FILLED)
 
    text_y = y1 - 5 if y1 - 5 > 10 else y1 + 15
    cv2.putText(overlay, label, (x1 + 3, text_y),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
 
    return overlay
 
 
# ─── Public API ───────────────────────────────────────────────────────────────
 
def get_masked_image_from_yolo(
    image_path: str,
    weights: str = "yolov8s-seg.pt",
    conf_threshold: float = 0.25,
) -> tuple[list[str], Image.Image | None, dict]:
    """
    Run YOLOv8 instance segmentation and return per-instance data.
 
    Args:
        image_path:     Path to the input image.
        weights:        YOLOv8 segmentation model weights file.
        conf_threshold: Minimum detection confidence to keep an instance.
 
    Returns:
        object_list (list[str]):
            Human-readable instance labels, e.g. ``["person #1", "car #2"]``.
        segmented_pil_image (PIL.Image | None):
            Original image overlaid with coloured masks and bounding boxes,
            or ``None`` if no instances were detected.
        object_masks (dict[str, tuple]):
            Mapping ``{instance_label: (mask_tensor, binary_mask_np)}``.
            *mask_tensor* is the raw YOLO output tensor; *binary_mask_np* is
            a uint8 ndarray of shape (H, W) with values 0/1 at the original
            image resolution.
    """
    model   = _get_model(weights)
    results = model(image_path, conf=conf_threshold)[0]
    names   = model.names
 
    # Nothing detected or no segmentation masks returned
    if results.masks is None or results.masks.data.shape[0] == 0:
        logger.info("No segmentation masks found in '%s'.", image_path)
        return [], None, {}
 
    # Load image for drawing
    bgr_image = cv2.imread(image_path)
    if bgr_image is None:
        raise FileNotFoundError(f"cv2 could not read image at '{image_path}'.")
 
    rgb_image         = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    overlay           = rgb_image.copy()
    height, width     = rgb_image.shape[:2]
 
    object_list:  list[str] = []
    object_masks: dict      = {}
 
    for i, mask_tensor in enumerate(results.masks.data):
        label_index    = int(results.boxes.cls[i].item())
        label_name     = names[label_index]
        confidence     = float(results.boxes.conf[i].item())
        instance_label = f"{label_name} #{i + 1}"
 
        object_list.append(instance_label)
        logger.debug("Instance %d — %s (conf %.2f)", i + 1, label_name, confidence)
 
        # Resize mask to original image resolution
        binary_mask = mask_tensor.cpu().numpy().astype(np.uint8)
        binary_mask = cv2.resize(binary_mask, (width, height),
                                 interpolation=cv2.INTER_NEAREST)
        object_masks[instance_label] = (mask_tensor, binary_mask)
 
        # Draw instance overlay
        color = _random_pastel()
        x1, y1, x2, y2 = map(int, results.boxes.xyxy[i].tolist())
        overlay = _draw_instance(overlay, binary_mask, (x1, y1, x2, y2),
                                 instance_label, color)
 
    segmented_pil_image = Image.fromarray(overlay)
    logger.info("Detected %d instance(s) in '%s'.", len(object_list), image_path)
    return object_list, segmented_pil_image, object_masks