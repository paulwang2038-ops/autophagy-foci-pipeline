# Autophagy Foci Detection Pipeline

An automated image analysis pipeline for detecting and quantifying autophagosome foci in fluorescence microscopy images of yeast. The pipeline segments individual cells using [Cellpose](https://github.com/MouseLand/cellpose), detects GFP-Atg8-labeled puncta using a trained Random Forest classifier, and produces per-cell foci counts with statistical comparisons across strains and conditions.

---

## Background

During autophagy induction in yeast, Atg8 (tagged with GFP) localizes to autophagosome membranes and appears as small, bright puncta (foci) against a diffuse cytoplasmic background. Counting these foci per cell is a standard readout of autophagy activity. This pipeline automates that process across large image datasets, replacing manual counting.

---

## Pipeline Overview

```
Raw z-stack TIFFs
      │
      ▼
z_project.py          — Max Z-projection across selected slice range
      │
      ▼
make_contrast.py      — Brightness/contrast enhancement for visualization
      │
      ▼
[Cellpose GUI/CLI]    — Cell segmentation → label masks
      │
      ▼
train_foci_model.py   — Train Random Forest classifier on annotated images
      │
      ▼
detect_foci_ml.py     — Detect foci per cell using trained ML model
      │
      ▼
detect_foci_multiexposure.py  — Run detection across multiple brightness
                                versions, take max foci per cell
      │
      ▼
batch_detect_foci.py  — Batch all of the above across a full experiment folder
      │
      ▼
calibrate_confidence.py  — Tune ML confidence threshold for new image sets
      │
      ▼
plot_foci_distribution.py  — Charts comparing strains and conditions
```

---

## Scripts

| Script | Description |
|--------|-------------|
| `z_project.py` | Max Z-projection from a selected slice range of a raw z-stack |
| `make_contrast.py` | Percentile stretch + CLAHE + gamma correction for visualization |
| `train_foci_model.py` | Train a Random Forest classifier from manually annotated images |
| `detect_foci_ml.py` | Detect foci in a single image using the trained ML model |
| `detect_foci_multiexposure.py` | Detect foci across multiple brightness versions of the same image, take max per cell |
| `batch_detect_foci.py` | Batch pipeline: auto-selects model and confidence per image type, merges results |
| `calibrate_confidence.py` | Find the best ML confidence threshold for a new image by comparing to annotations |
| `plot_foci_distribution.py` | Plot foci-per-cell distributions comparing WT vs mutant across conditions and days |

---

## Detection Method

Foci candidates are identified using a two-stage approach:

1. **Candidate generation** — bandpass filtering (Gaussian subtraction) to isolate punctate structures, followed by Laplacian of Gaussian (LoG) blob detection and local peak finding across the full image.

2. **ML classification** — a Random Forest classifier accepts or rejects each candidate based on 24 features: intensity metrics, morphological shape descriptors, local contrast measures, texture features, Gaussian fit quality, and distance to cell edge.

Three brightness-specific models handle the range of image conditions (bright, normal, dark/high-background). The multi-exposure approach runs all three and takes the maximum foci count per cell.

---

## Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Z-project your raw stacks
```bash
python3 z_project.py --input stack.tif --z_start 6 --z_end 31
```

### 3. Create contrast images for annotation
```bash
python3 make_contrast.py --input image_ZMAX.tif
```

### 4. Segment cells with Cellpose
Run Cellpose on a single z-slice or max projection to generate label masks (`.tif` format). The pipeline expects masks named `<image_stem>_cp_masks.tif`.

### 5. Train the ML model
Annotate foci as black dots on a copy of the image, then:
```bash
python3 train_foci_model.py \
  --gt_csv annotations1.csv annotations2.csv \
  --original img1.tif img2.tif \
  --mask mask1.tif mask2.tif \
  --out foci_model.pkl
```

### 6. Run batch detection
```bash
python3 batch_detect_foci.py \
  --image_dir ~/experiment/images \
  --mask_dir ~/experiment/masks \
  --model_dir ~/models \
  --out ~/experiment/results \
  --conf_bright 0.70 \
  --conf_normal 0.70 \
  --conf_dark 0.69
```

### 7. Calibrate confidence for new images
```bash
python3 calibrate_confidence.py \
  --annotated annotated.tiff \
  --clean clean.tif \
  --mask mask.tif \
  --model foci_model.pkl
```

### 8. Plot results
```bash
python3 plot_foci_distribution.py
```

---

## Output

Each run produces:
- `*_foci_per_cell_merged.csv` — foci count per cell
- `*_foci_detections_merged.csv` — individual foci coordinates and confidence scores
- `*_foci_overlay_merged.png` — QC overlay with foci marked on the image
- `foci_distribution_condition_*.png` — distribution charts per condition

---

## Dependencies

- [Cellpose](https://github.com/MouseLand/cellpose) — deep learning cell segmentation
- scikit-image — image processing and blob detection
- scikit-learn — Random Forest classifier
- OpenCV — image I/O and overlay rendering
- tifffile — TIFF stack reading/writing

See `requirements.txt` for full list.

---

## Notes

- Raw microscopy data and trained `.pkl` model files are not included in this repository.
- The pipeline was developed for yeast GFP-Atg8 fluorescence microscopy but can be adapted to other punctate fluorescence signals.
- Always verify Cellpose segmentation with the QC overlay before running foci detection.
- Do not compare fluorescence intensities across images acquired with different EPI power settings.
