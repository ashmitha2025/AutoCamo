import os
import sys
 
import cv2
import streamlit as st
from PIL import Image
 
# ── Portable path setup──
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
 
# LaMa internal modules
_lama_dir = os.path.join(PROJECT_ROOT, "lama")
if _lama_dir not in sys.path:
    sys.path.append(_lama_dir)
 
# Keep PyTorch model cache inside the project (no hardcoded drive letters)
_torch_cache = os.path.join(PROJECT_ROOT, "torch_cache")
os.makedirs(_torch_cache, exist_ok=True)
os.environ["TORCH_HOME"] = _torch_cache
 
# I/O directories (created on first run)
INPUT_BASE_DIR = os.path.join(PROJECT_ROOT, "lama_model", "streamlit_input", "input")
OUTPUT_DIR     = os.path.join(PROJECT_ROOT, "lama_model", "streamlit_input", "output")
os.makedirs(INPUT_BASE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR,     exist_ok=True)
 
# ── Local imports ────
from image_utils import save_uploaded_file, get_image_info, resize_image_if_needed
from mask_utils  import get_masked_image_from_yolo
from inference   import run_inpainting_wrapper
 
# ── Page config ───────
st.set_page_config(
    layout="wide",
    page_title="AutoCamo — Object Concealment",
    page_icon="🦎",
    initial_sidebar_state="expanded",
)
 
# ── CSS ───────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&display=swap');
 
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
 
.hero-title {
    font-family: 'Syne', sans-serif; font-weight: 800; font-size: 2.6rem;
    letter-spacing: -0.03em; line-height: 1.1;
    background: linear-gradient(135deg, #2dce89 0%, #11cdef 50%, #5e72e4 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.hero-sub { font-size: 0.95rem; color: #8898aa; margin-bottom: 1.8rem; }
 
.step-badge {
    display: inline-block; font-family: 'Syne', sans-serif; font-size: 0.7rem;
    font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;
    padding: 3px 10px; border-radius: 99px;
    background: linear-gradient(135deg, #2dce89, #11cdef); color: #fff; margin-bottom: 0.5rem;
}
 
.stat-row { display: flex; gap: 12px; margin-bottom: 1.2rem; flex-wrap: wrap; }
.stat-card {
    flex: 1; min-width: 110px; background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 12px 16px;
}
.stat-card .val { font-family: 'Syne', sans-serif; font-size: 1.25rem; font-weight: 700; color: #2dce89; }
.stat-card .lbl { font-size: 0.72rem; color: #8898aa; text-transform: uppercase; letter-spacing: 0.08em; }
 
.pipeline-steps { display: flex; gap: 8px; margin-bottom: 1.5rem; flex-wrap: wrap; }
.p-step {
    flex: 1; min-width: 80px; text-align: center; padding: 8px 6px;
    border-radius: 8px; font-size: 0.72rem; font-family: 'Syne', sans-serif;
    font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase;
    border: 1px solid rgba(255,255,255,0.1); color: #8898aa;
}
.p-step.done   { background: rgba(45,206,137,0.12); border-color: #2dce89; color: #2dce89; }
.p-step.active { background: rgba(17,205,239,0.15); border-color: #11cdef; color: #11cdef; }
 
.section-divider { border: none; border-top: 1px solid rgba(255,255,255,0.07); margin: 1.5rem 0; }
 
div.stButton > button {
    font-family: 'Syne', sans-serif !important; font-weight: 600 !important;
    letter-spacing: 0.04em !important; border-radius: 8px !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
div.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(45,206,137,0.25) !important;
}
section[data-testid="stSidebar"] {
    background: #0b0f19 !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
}
</style>
""", unsafe_allow_html=True)
 
# ── Sidebar ───────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")
 
    st.markdown("### 🎭 Mask Tuning")
    dilation_px   = st.slider("Dilation kernel (px)",        5,  30,  15, step=5,
                               help="Expands mask boundary outward — larger = more coverage.")
    dilation_iter = st.slider("Dilation iterations",         1,   6,   3,
                               help="How many times dilation is applied.")
    close_iter    = st.slider("Morphological close iters",   1,  12,   8,
                               help="Fills holes inside the mask for cleaner inpainting.")
 
    st.markdown("---")
    st.markdown("### 🖼️ Image")
    auto_resize = st.checkbox("Auto-resize images > 2048 px", value=True,
                               help="Resizes the longest side to 2048 px before processing.")
    show_stats  = st.checkbox("Show image stats",              value=True)
 
    st.markdown("---")
    st.markdown(
        "### ℹ️ About\n"
        "**AutoCamo** uses YOLOv8 instance segmentation + LaMa deep inpainting "
        "to seamlessly conceal selected objects in any photograph.\n\n"
        "🔗 [View on GitHub](https://github.com)"
    )
 
 
# ── UI helpers ───────
 
def _pipeline_progress(step: int) -> None:
    """Render a coloured 4-step pipeline bar. *step* is 1–4."""
    labels  = ["1 · Upload", "2 · Detect", "3 · Mask", "4 · Camouflage"]
    classes = [
        "done"   if i < step else
        "active" if i == step else ""
        for i in range(1, 5)
    ]
    html = '<div class="pipeline-steps">' + "".join(
        f'<div class="p-step {cls}">{lbl}</div>'
        for lbl, cls in zip(labels, classes)
    ) + "</div>"
    st.markdown(html, unsafe_allow_html=True)
 
 
def _show_image_stats(image_path: str) -> None:
    """Render width / height / mode / size cards below an image."""
    try:
        info = get_image_info(image_path)
        st.markdown(
            f'<div class="stat-row">'
            f'<div class="stat-card"><div class="val">{info["width"]}px</div><div class="lbl">Width</div></div>'
            f'<div class="stat-card"><div class="val">{info["height"]}px</div><div class="lbl">Height</div></div>'
            f'<div class="stat-card"><div class="val">{info["mode"]}</div><div class="lbl">Mode</div></div>'
            f'<div class="stat-card"><div class="val">{info["file_size"] // 1024} KB</div><div class="lbl">File size</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    except Exception:
        pass  # Non-critical; skip silently
 
 
# ── Core pipeline steps ────────
def _upload_image():
    """Handle image upload and return (img_path, image_name, image_folder)."""
    uploaded = st.file_uploader(
        "📤 Upload an image",
        type=["jpg", "jpeg", "png"],
        help="Supported: JPG / JPEG / PNG — max 200 MB",
    )
    if not uploaded:
        return None, None, None
 
    image_name   = os.path.splitext(uploaded.name)[0]
    image_folder = os.path.join(INPUT_BASE_DIR, image_name)
    os.makedirs(image_folder, exist_ok=True)
 
    img_path = save_uploaded_file(uploaded, image_folder)
    if auto_resize:
        img_path = resize_image_if_needed(img_path, max_dimension=2048)
 
    st.session_state.original_img_width = Image.open(img_path).width
    return img_path, image_name, image_folder
 
 
def _generate_mask(
    selected_objects: list,
    object_masks:     dict,
    original_img_path: str,
    image_name:        str,
    image_folder:      str,
) -> str:
    """
    Merge masks for *selected_objects*, apply dilation + morphological close,
    resize to original image dimensions, save to disk, and return the mask path.
    """
    _, combined = object_masks[selected_objects[0]]
    for obj in selected_objects[1:]:
        _, m = object_masks[obj]
        combined = combined | m
 
    # Dilation — push mask boundary outward
    k_dil    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_px, dilation_px))
    dilated  = cv2.dilate(combined.astype("uint8"), k_dil, iterations=dilation_iter)
 
    # Morphological close — fill internal gaps
    k_close  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
    combined = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, k_close, iterations=close_iter)
 
    # Resize to original image resolution
    orig_size = Image.open(original_img_path).convert("RGB").size  # (W, H)
    mask_u8   = cv2.resize((combined * 255).astype("uint8"), orig_size)
 
    mask_path = os.path.join(image_folder, f"{image_name}_mask000.png")
    Image.fromarray(mask_u8).save(mask_path)
    return mask_path
 
 
# ── Main app ────────
 
def main() -> None:
    # Hero header
    st.markdown('<div class="hero-title">🦎 AutoCamo</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Automated Object Concealment · '
        'YOLOv8 Segmentation + LaMa Inpainting</div>',
        unsafe_allow_html=True,
    )
 
    # Determine current pipeline stage for the progress bar
    step = 1
    if "object_list"       in st.session_state: step = 2
    if "mask_path"         in st.session_state: step = 3
    if "final_output_path" in st.session_state: step = 4
    _pipeline_progress(step)
 
    # ── Step 1: Upload ───────────
    st.markdown('<div class="step-badge">Step 1 — Upload Image</div>', unsafe_allow_html=True)
    img_path, image_name, image_folder = _upload_image()
 
    if not img_path:
        st.info("👆 Upload an image above to begin.")
        return
 
    # Persist to session state so later re-runs can access them
    st.session_state.original_img_path = img_path
    st.session_state.image_name        = image_name
    st.session_state.image_folder      = image_folder
 
    col1, col2 = st.columns(2)
    with col1:
        st.image(img_path, caption="📷 Original Image", use_container_width=True)
        if show_stats:
            _show_image_stats(img_path)
 
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
 
    # ── Step 2: Detection ───────
    st.markdown('<div class="step-badge">Step 2 — Object Detection</div>', unsafe_allow_html=True)
 
    if st.button("🔍 Run Object Detection", use_container_width=True):
        with st.spinner("Running YOLOv8 segmentation…"):
            obj_list, seg_img, obj_masks = get_masked_image_from_yolo(img_path)
 
        if not obj_list:
            st.warning("⚠️ No objects detected. Try a different image or lower the confidence threshold.")
        else:
            st.session_state.object_list     = obj_list
            st.session_state.segmented_image = seg_img
            st.session_state.object_masks    = obj_masks
            st.success(f"✅ Detected **{len(obj_list)}** object instance(s).")
 
    if "object_list" not in st.session_state:
        return
 
    with col2:
        st.image(st.session_state.segmented_image,
                 caption="🎯 YOLOv8 Segmentation", use_container_width=True)
 
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
 
    # ── Step 3: Mask generation ──────
    st.markdown('<div class="step-badge">Step 3 — Generate Mask</div>', unsafe_allow_html=True)
 
    selected = st.multiselect(
        "✅ Select object instances to camouflage",
        st.session_state.object_list,
        help="You can select multiple instances — masks are merged before inpainting.",
    )
 
    if selected and st.button("🖌️ Generate Mask", use_container_width=True):
        with st.spinner("Generating mask…"):
            mask_path = _generate_mask(
                selected,
                st.session_state.object_masks,
                st.session_state.original_img_path,
                st.session_state.image_name,
                st.session_state.image_folder,
            )
        st.session_state.mask_path = mask_path
        st.success("✅ Mask generated successfully.")
 
    # ── Always show mask + output side-by-side when available ─────────────────
    has_mask   = "mask_path"         in st.session_state
    has_output = "final_output_path" in st.session_state
 
    if has_mask or has_output:
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        m_col, o_col = st.columns(2)
        if has_mask:
            with m_col:
                st.image(st.session_state.mask_path,
                         caption="🖌️ Generated Mask", use_container_width=True)
        if has_output:
            with o_col:
                st.image(st.session_state.final_output_path,
                         caption="🦎 Camouflaged Output", use_container_width=True)
                with open(st.session_state.final_output_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download Result",
                        data=f,
                        file_name=f"{st.session_state.image_name}_camouflaged.png",
                        mime="image/png",
                        use_container_width=True,
                    )
 
    # ── Step 4: Inpainting ────
    if not has_mask:
        return
 
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown('<div class="step-badge">Step 4 — Generate Camouflage</div>',
                unsafe_allow_html=True)
 
    if st.button("🎨 Generate Camouflage (LaMa Inpainting)", use_container_width=True):
        with st.spinner("Running LaMa inpainting — this may take a moment ⏳"):
            try:
                final_path = run_inpainting_wrapper(
                    st.session_state.original_img_path,
                    st.session_state.mask_path,
                    OUTPUT_DIR,
                )
                if final_path and os.path.exists(final_path):
                    Image.open(final_path).convert("RGB")   # verify readable
                    st.session_state.final_output_path = final_path
                    st.success("✅ Camouflage complete! See the result above.")
                    st.balloons()
                else:
                    st.error("❌ Output file not found. Check that LaMa weights are present.")
 
            except FileNotFoundError as exc:
                st.error(f"❌ Missing file: {exc}")
            except RuntimeError as exc:
                st.error(f"❌ Model error: {exc}")
            except Exception as exc:
                st.error(f"❌ Unexpected error: {exc}")
 
 
if __name__ == "__main__":
    main()
 