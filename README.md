# Water-Body-Segmentation-using-Deep-Learning-Techniques
# AquaVision – AI-Powered Satellite Water Body Detection

**AquaVision** is an end-to-end deep learning and geospatial web application that detects water bodies (rivers, lakes, reservoirs, ponds, and coastlines) from satellite images. It compares **7 model and loss-function combinations** on Sentinel-2 imagery and serves the best-performing **MobileNetV2 U-Net (BCE + Dice Loss)** model (`90.39%` held-out test accuracy) inside an interactive **React + FastAPI** workbench.


- **Author:**Sharvari Savardekar
- **License:** MIT

---

## 1. What Does This Project Do? (In Simple Words)

Given a satellite image, the AI model examines **every single pixel** (`256 × 256 = 65,536` pixels) and assigns a score from `0.00` to `1.00` representing how likely that pixel is to be **water**:

1. **Preprocess Image:** Resize the image to `256 × 256` RGB and scale pixel values from `0–255` to `0.0–1.0`.
2. **Run AI Model (Once per Image):** The active `MobileNetV2 U-Net` generates a `256 × 256` probability map and caches it in memory.
3. **Apply Water Sensitivity Threshold (`0.10` – `0.90`, default `0.50`):**
   - Pixel score `>= threshold` → **Water** (white `255`)
   - Pixel score `< threshold` → **Non-Water / Land** (black `0`)
4. **Generate Delineation Overlay (`0%` – `100%`, default `60%`):** Blends cyan (`RGB(6, 214, 240)`) over the detected water pixels using `Blended = Original × (1 - α) + Cyan × α`.
5. **Compute Analytics:** Calculates water coverage percentage, water vs. non-water pixel counts, inference time (`ms`), and—when a dataset ground-truth mask exists—**Dice Coefficient**, **IoU Score**, and **Pixel Accuracy**.

---

## 2. Dataset Information

- **Source:** Sentinel-2 Satellite Water Bodies Dataset (`Water Bodies Dataset/`)
- **Total Paired Samples:** **2,841** matching satellite image and mask pairs
- **Image Format:** RGB `.jpg` satellite images (`Water Bodies Dataset/Images/`)
- **Ground-Truth Mask Format:** Grayscale `.jpg` binary masks (`Water Bodies Dataset/Masks/`) where **white (`> 127`) = water** and **black (`<= 127`) = non-water**
- **Processed Input Size:** `256 × 256` pixels (images resized with bilinear interpolation; masks resized with nearest-neighbor interpolation)
- **Dataset Split (`SEED = 42`):**
  - **70% Training:** `1,988` pairs
  - **20% Validation:** `568` pairs
  - **10% Testing:** `285` pairs

---

## 3. All 7 Model Combinations & Accuracy Comparison

This project explores **3 neural network architectures** and **4 loss functions**, resulting in **7 distinct combinations** (6 original notebook experiments + 1 newly trained high-precision model used in AquaVision):

| Rank | Model Combination | Architecture | Loss Function | Final / Test Acc | Peak Val Acc | Final Loss | Dice | IoU | Status / Source |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | **MobileNetV2 U-Net + BCE & Dice** | MobileNetV2 U-Net | BCE (`0.4`) + Dice (`0.6`) | **90.39%** | **91.86%** | **0.2105** | **0.8307** | **0.7153** | **Active in AquaVision** (Held-out Test, 285 imgs) |
| 2 | **U-Net + Dice Loss** | U-Net | BCE + Dice | 89.73% | 90.37% | 0.4834 | 0.7942 | N/A | Recorded Notebook Benchmark |
| 3 | **U-Net + IoU Loss** | U-Net | IoU Loss | 89.34% | 89.34% | 0.2750 | 0.8371 | 0.7250 | Recorded Notebook Benchmark |
| 4 | **U-Net + Focal Loss** | U-Net | Focal Loss (`γ=2.0, α=0.25`) | 87.44% | 87.44% | 0.0289 | 0.6148 | N/A | Recorded Notebook Benchmark |
| 5 | **FCN + Binary CE** | FCN | Binary Crossentropy | 71.82% | 71.82% | 0.3455 | N/A | N/A | Recorded Notebook Benchmark |
| 6 | **FCN + Focal Loss** | FCN | Focal Loss (`γ=2.0, α=0.25`) | 64.65% | 69.89% | 0.0404 | 0.4737 | N/A | Recorded Notebook Benchmark |
| 7 | **FCN + Dice Loss** | FCN | Dice Loss | 21.21% | 21.21% | 0.5384 | 0.4637 | N/A | Recorded Notebook Benchmark (did not converge) |

### Plain-Language Explanation of Architectures & Losses
- **FCN (Fully Convolutional Network):** Simple encoder–decoder without skip connections (`~300×300` in Notebook 1). Lightweight, but loses fine shoreline details.
- **U-Net (`64 → 128 → 256 → 512 → 1024`):** Adds **skip connections** between encoder and decoder to preserve spatial edges (`31.03M` parameters, ~40–45 min/epoch on CPU).
- **MobileNetV2 U-Net (Active Model):** Uses an ImageNet-pretrained `MobileNetV2` encoder + skip decoder + a full-resolution `256×256` RGB edge refinement head (`2.28M` parameters, ~3 min/epoch on CPU). Faster, sharper on complex rivers, and achieves **90.39%** held-out test accuracy.
- **Binary Cross-Entropy (BCE):** Measures pixel-by-pixel probability error; keeps output probabilities well calibrated around `0.50`.
- **Dice Loss:** Directly optimizes the overlap between the predicted water mask and ground truth—great for thin rivers and class imbalance.
- **IoU (Jaccard) Loss:** Directly optimizes Intersection over Union (`|A ∩ B| / |A ∪ B|`).
- **Binary Focal Loss (`γ=2.0, α=0.25`):** Down-weights easy background pixels so training focuses on difficult boundary pixels. Note: with `α=0.25`, early checkpoints (like the 1-epoch `unet_checkpoint.h5`) output conservative probabilities below `0.50`, whereas `BCE + Dice` in `unet_precision_best.h5` produces calibrated `[0.00, 1.00]` masks.

### Saved Model Files in the Repository
- **`unet_precision_best.h5`** (`~27.1 MB`) — **Active model loaded by AquaVision.** `MobileNetV2 U-Net` trained with `0.4 × BCE + 0.6 × Dice Loss` and BatchNorm-locked fine-tuning (`90.39%` test accuracy, `0.8307` Dice, `0.7153` IoU).
- **`unet_checkpoint.h5`** (`~355 MB`) — Preserved 1-epoch checkpoint from `Notebook2_satellite_image_segmentation_tensorflow_Focal_loss.ipynb` (`val_accuracy: 68.45%`, `val_dice_coef: 0.3859`).
- **`finalized_model.sav`** (`~951 KB`) — Preserved legacy `FCN + Focal Loss` model (`300×300×3` input) from `Notebook1_satellite_images_segmentation_final_focal_loss.ipynb`.

---

## 4. AquaVision Web Application Features

### Pages in the UI
1. **Overview (`DashboardPage.jsx`):** Shows dataset size (`2,841`), active model details (`MobileNetV2 U-Net`, `2.28M` params, `90.39%` test accuracy), 70/20/10 dataset partition bar, and the 7-model accuracy comparison chart.
2. **Segmentation (`SegmentationPage.jsx`):**
   - **Option 1 — Upload Image:** Drag-and-drop or upload any custom `.jpg`, `.jpeg`, or `.png` satellite image. Uses manual threshold (starts at `0.50`); ground-truth masks, Dice, and IoU are never fabricated for custom uploads.
   - **Option 2 — Dataset Image:** Search and select any of the `2,841` images from `Water Bodies Dataset/Images` with its matching ground-truth mask.
   - **Water Sensitivity Threshold (`0.10` – `0.90`, step `0.05`):** Reuses the backend's cached raw probability map without re-running the U-Net model. Updates the binary mask, overlay, water/non-water pixel counts, coverage `%`, and (for dataset images) Dice & IoU.
   - **Automatic Threshold Selection (Dataset Images Only):** Sweeps all 17 thresholds (`0.10` to `0.90`) on the cached probability map to select the **per-image oracle threshold** with the highest Dice coefficient, with a one-click manual override/restore option and a collapsible Dice sweep grid.
     - *Tie-breaking rule:* If multiple thresholds achieve the exact same maximum Dice, the threshold closest to `0.50` is chosen; if still equidistant, the higher (stricter) threshold is chosen.
     - *Evaluation note:* Per-image oracle thresholds reflect best-case alignment against that single image's mask; unbiased test evaluation uses a fixed validation-calibrated threshold (`0.50` default).
   - **Delineation Overlay Opacity (`0%` – `100%`, step `5%`, default `60%`):** Adjusts cyan highlight transparency over the original image without modifying the binary mask, ground truth, or Dice/IoU metrics.
   - **Downloads:** Download the generated **Binary Mask** and **Delineation Overlay** as `.png` files.
3. **Dataset Gallery (`GalleryPage.jsx`):** Searchable, paginated viewer for all `2,841` image–mask pairs with an RGB/Mask toggle and one-click **Segment** launch.
4. **Model Info (`ModelInfoPage.jsx`):** Architecture breakdown, preprocessing/loss contract, checkpoint details, and the full 7-model comparative table.
5. **About (`AboutPage.jsx`):** Project summary, tech stack, author, MIT license, and GitHub link.

### FastAPI Endpoints (`backend/main.py`)
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Backend readiness, active model name, dataset count, inference call counter |
| `GET` | `/api/overview` | Project info, dataset split stats, active model specs, and all 7 benchmarks |
| `GET` | `/api/dataset/images` | Searchable, paginated list of matched dataset filenames |
| `GET` | `/api/dataset/image/{filename}` | Serves raw satellite image from `Water Bodies Dataset/Images` |
| `GET` | `/api/dataset/mask/{filename}` | Serves ground-truth mask from `Water Bodies Dataset/Masks` |
| `POST` | `/api/predict/dataset` | Runs 1 U-Net inference on dataset image + auto-threshold sweep, caches scores |
| `POST` | `/api/predict/upload` | Runs 1 U-Net inference on uploaded JPG/JPEG/PNG (no GT/Dice/IoU), caches scores |
| `POST` | `/api/predict/postprocess` | Re-thresholds cached scores and/or re-blends overlay with zero model re-inference |

---

## 5. Project Structure

```text
AIDL-Project/
├── README.md                                                    # Project documentation
├── requirements.txt                                             # Notebook / ML Python dependencies
├── analysis.md                                                  # Detailed written analysis of original 6 models
├── comprehensive_model_analysis.csv                             # Recorded metrics table for original 6 models
├── satellite_segmentation_analysis.pkl                          # Saved Python dictionary of benchmark results
├── comparision-analysis.ipynb                                   # Notebook generating comparative charts
│
├── unet_precision_best.h5                                       # Active trained MobileNetV2 U-Net (BCE + Dice)
├── unet_checkpoint.h5                                           # Preserved 1-epoch U-Net + Focal Loss checkpoint
├── finalized_model.sav                                          # Preserved legacy Notebook1 FCN + Focal Loss model
│
├── backend/
│   ├── main.py                                                  # FastAPI app & HTTP routes
│   └── model_service.py                                         # Preprocessing, U-Net inference, LRU cache & postprocessing
│
├── frontend/
│   ├── package.json                                             # React 18, Vite 6, Tailwind CSS 3, Lucide icons
│   ├── vite.config.js                                           # Dev server & /api proxy to 127.0.0.1:8000
│   ├── tailwind.config.js                                       # Custom dark navy & aqua palette
│   ├── index.html                                               # App HTML entry
│   └── src/
│       ├── api.js                                               # Fetch wrappers & AbortController support
│       ├── App.jsx                                              # Root layout, tab routing, footer
│       ├── index.css                                            # Tailwind imports & subtle geospatial grid
│       ├── main.jsx                                             # React mount
│       ├── components/
│       │   └── Navbar.jsx                                       # Top navigation & live model status
│       └── pages/
│           ├── DashboardPage.jsx                                # Overview, split bar, 7-model accuracy chart
│           ├── SegmentationPage.jsx                             # Upload/Dataset picker, sliders, masks, analytics
│           ├── GalleryPage.jsx                                  # 2,841-image searchable dataset gallery
│           ├── ModelInfoPage.jsx                                # Architecture specs & 7-model table
│           └── AboutPage.jsx                                    # Documentation, stack, author & license
│
├── scripts/
│   ├── train_precision_unet.py                                  # Trains MobileNetV2 U-Net (2 frozen + 6 fine-tune epochs)
│   ├── polish_unet_bn_frozen.py                                 # 4-epoch BatchNorm-frozen polish (90.39% test acc)
│   └── preprocess_data.py                                       # Data preprocessing script placeholder
│
├── Water Bodies Dataset/
│   ├── Images/                                                  # 2,841 Sentinel-2 RGB satellite images (.jpg)
│   └── Masks/                                                   # 2,841 binary ground-truth masks (.jpg)
│
└── Notebooks/ (root directory)
    ├── Notebook1_satellite_images_segmentation_final.ipynb            # FCN + Binary Crossentropy
    ├── Notebook1_satellite_images_segmentation_final copy.ipynb       # FCN + Dice Loss
    ├── Notebook1_satellite_images_segmentation_final_Dic_loss.ipynb   # FCN + Dice Loss (v2)
    ├── Notebook1_satellite_images_segmentation_final_focal_loss.ipynb # FCN + Focal Loss
    ├── Notebook2_satellite_image_segmentation_U_net_Diceloss.ipynb    # U-Net + BCE + Dice Loss
    ├── Notebook2_satellite_image_segmentation_U_net_IOU_loss.ipynb    # U-Net + IoU Loss
    └── Notebook2_satellite_image_segmentation_tensorflow_Focal_loss.ipynb # U-Net + Focal Loss
```

---

## 6. How to Run Locally (Windows PowerShell)

### Prerequisites
- **Python 3.10+** (virtual environment with `tensorflow==2.15.1`, `fastapi`, `uvicorn`, `python-multipart`, `pillow`, `numpy`)
- **Node.js 18+** and **npm**

### Step 1: Install Dependencies (First-Time Setup)
```powershell
# Python ML + Backend dependencies (inside your virtual environment)
pip install -r requirements.txt
pip install fastapi uvicorn python-multipart

# Frontend dependencies
cd frontend
npm install
cd ..
```

### Step 2: Start the FastAPI Backend (Terminal 1)
```powershell
& "c:\Users\HP\Downloads\AIDL-Project\.venv\Scripts\python.exe" -m uvicorn main:app --app-dir "c:\Users\HP\Downloads\AIDL-Project\AIDL-Project\backend" --host 127.0.0.1 --port 8000
```
Wait ~20–30 seconds until `Application startup complete.` appears. Check health at `http://127.0.0.1:8000/api/health`.

### Step 3: Start the React Frontend (Terminal 2)
```powershell
npm --prefix "c:\Users\HP\Downloads\AIDL-Project\AIDL-Project\frontend" run dev -- --host 127.0.0.1 --port 5173
```

Open **http://127.0.0.1:5173/** in your browser.

---

## 7. Verifying & Retraining the Model (Optional)

### Verify Held-Out Test Accuracy (285 Test Images)
```powershell
& "c:\Users\HP\Downloads\AIDL-Project\.venv\Scripts\python.exe" -c "import sys; sys.path.insert(0, r'c:\Users\HP\Downloads\AIDL-Project\AIDL-Project\scripts'); from tensorflow import keras; import train_precision_unet as t; pairs = t.load_pairs(); n = len(pairs); test_pairs = pairs[int(0.7*n)+int(0.2*n):]; x_test, y_test = t.preload_arrays(test_pairs); test_ds = t.make_tf_dataset(x_test, y_test, augment=False, shuffle=False); m = keras.models.load_model(str(t.OUTPUT_MODEL_PATH), compile=False); m.compile(loss=t.bce_dice_loss, metrics=[t.dice_coef, t.iou_coef, 'accuracy']); res = m.evaluate(test_ds, verbose=0); print(f'Test -> loss={res[0]:.4f}, dice={res[1]:.4f}, iou={res[2]:.4f}, accuracy={res[3]*100:.2f}%')"
```
Expected result: `loss=0.2105, dice=0.8307, iou=0.7153, accuracy=90.39%`.

### Retrain From Scratch (If Desired)
```powershell
& "c:\Users\HP\Downloads\AIDL-Project\.venv\Scripts\python.exe" "c:\Users\HP\Downloads\AIDL-Project\AIDL-Project\scripts\train_precision_unet.py"
& "c:\Users\HP\Downloads\AIDL-Project\.venv\Scripts\python.exe" "c:\Users\HP\Downloads\AIDL-Project\AIDL-Project\scripts\polish_unet_bn_frozen.py"
```

---

## 8. License

This project is licensed under the **MIT License**.
