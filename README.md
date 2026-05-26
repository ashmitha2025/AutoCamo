<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=30&pause=1000&color=2DCE89&center=true&vCenter=true&width=600&lines=🦎+AutoCamo;Automated+Object+Concealment;YOLOv8+%2B+LaMa+Inpainting" alt="AutoCamo" />

<br/>

**Detect any object. Select it. Make it disappear.**  
*Instance segmentation meets large-mask deep inpainting.*

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00BFFF?style=for-the-badge)
![LaMa](https://img.shields.io/badge/LaMa-Inpainting-2DCE89?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

</div>

---

## ✨ Result

> An airplane on a busy airport tarmac — selected, masked, and seamlessly erased by the pipeline.

<div align="center">
  <img src="docs/demo_8_comparison.png" alt="Before and after — airplane concealed" width="90%"/>
  <p><em>Left: original &nbsp;|&nbsp; Right: airplane concealed by AutoCamo</em></p>
</div>

---

## 🧠 What Is This?

**AutoCamo** is an end-to-end computer vision pipeline that conceals any object in a photograph — making it look like it was never there. It combines two powerful deep learning models:

| Model | Role |
|---|---|
| **YOLOv8-seg** | Detects every object instance with precise pixel-level masks |
| **LaMa** (Large Mask inpainting) | Fills the masked region with photorealistic background texture |

The result: selected objects are seamlessly erased and replaced by natural-looking background — **camouflage via adversarial generation**.

---

## 🎬 Pipeline Walkthrough

### Step 1 — Upload an image

<img src="docs/demo_1_upload.png" alt="Upload screen" width="80%"/>

---

### Step 2 — Image loaded, run detection

<img src="docs/demo_3_uploaded.png" alt="Image uploaded" width="80%"/>

---

### Step 3 — YOLOv8 labels every object instance

> 9 instances detected: *airplane #1 … #8, person #9, truck #6*

<img src="docs/demo_4_detection.png" alt="YOLOv8 detection overlay" width="80%"/>

---

### Step 4 — Generate mask for selected object(s)

> Morphological dilation + closing refines the raw segmentation mask for clean inpainting edges.

<img src="docs/demo_5_mask.png" alt="Generated mask" width="60%"/>

---

### Step 5 — LaMa inpainting runs

<img src="docs/demo_6_inpainting.png" alt="Inpainting in progress" width="50%"/>

---

### Step 6 — Camouflaged output

<img src="docs/demo_7_output.png" alt="Final camouflaged output" width="80%"/>

---

## ✨ Features

- 🔍 **Instance-level detection** — every object gets its own label (*"airplane #1"*, *"truck #6"*), so you pick exactly what to hide
- 🎯 **Multi-select concealment** — camouflage one object or several at once; masks are merged automatically
- 🖌️ **Smart mask refinement** — elliptical dilation + morphological closing fills boundary gaps for seamless inpainting
- 🎛️ **Tunable parameters** — dilation kernel, iterations, and closing strength exposed as sidebar sliders — no code edits needed
- ⬇️ **One-click download** — export the result directly from the app
- 📐 **Fully portable** — no hardcoded paths; runs on Windows, macOS, and Linux straight from the repo
- 📊 **Image stats panel** — live display of resolution, colour mode, and file size

---

## 🗂️ Project Structure

```
AutoCamo/
│
├── app.py                  # Streamlit UI & pipeline orchestration
├── image_utils.py          # Upload validation, saving, resizing, cleanup
├── mask_utils.py           # YOLOv8 inference & mask rendering
├── inference.py            # LaMa inpainting wrapper
│
├── lama/                   # LaMa submodule
├── lama_model/
│   └── streamlit_input/
│       ├── input/          # Per-image input folders (auto-created)
│       └── output/         # Inpainting results  (auto-created)
│
├── docs/                   # Screenshots used in this README
├── torch_cache/            # PyTorch model cache  (auto-created)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

### 1 — Clone

```bash
git clone https://github.com/<your-username>/AutoCamo.git
cd AutoCamo
```

### 2 — Virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate.bat       # Windows
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users:** swap the `torch` line in `requirements.txt` for the CUDA build:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### 4 — LaMa weights

Follow [`lama/README.md`](lama/README.md) to download pretrained weights into `lama_model/`.  
YOLOv8 weights (`yolov8s-seg.pt`) download **automatically** on first run.

### 5 — Run

```bash
streamlit run app.py
```

Open **http://localhost:8501**.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Object detection & segmentation | Ultralytics YOLOv8 (`yolov8s-seg`) |
| Inpainting | [LaMa — Resolution-robust Large Mask Inpainting](https://github.com/advimman/lama) |
| Image processing | OpenCV, Pillow |
| Deep learning | PyTorch |
| Language | Python 3.10+ |

---

## 🔬 How It Works

```
Upload image
     │
     ▼
YOLOv8-seg ──► per-instance binary masks + labels
     │
     ▼
User selects instances to conceal
     │
     ▼
Mask post-processing
  ├─ Elliptical dilation   (expands boundary outward)
  └─ Morphological close   (fills internal gaps)
     │
     ▼
LaMa inpainting ──► masked region filled with background texture
     │
     ▼
Download camouflaged image
```

**Why LaMa?** LaMa uses Fourier convolutions (very large effective receptive fields), which excel at repeating textures like tarmac, grass, and brickwork — exactly the backgrounds objects get camouflaged into. It consistently outperforms classical inpainting on structured scenes.

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">
Made with 🦎 and deep learning
</div>
