#!/usr/bin/env python3
"""
detect_foci_ml.py — Foci detection with optional ML classifier.

Two modes:
  --model path.pkl : uses trained Random Forest for final accept/reject
  (no --model)     : falls back to rule-based thresholds (like v2.2)

The ML mode generates many candidates with loose thresholds, extracts
features, and lets the classifier decide. This is much more accurate
than hand-tuned thresholds.
"""

import argparse
import pickle
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd

import cv2
import tifffile as tiff
from skimage.io import imread
from skimage.util import img_as_float
from skimage.feature import blob_log, peak_local_max
from skimage.filters import gaussian
from skimage.measure import label as cc_label, regionprops


# ===================================================================
#  PREPROCESSING
# ===================================================================

def bandpass_filter(img, sigma_small=1.0, sigma_large=8.0):
    smooth = gaussian(img, sigma=sigma_small, preserve_range=True)
    bg = gaussian(img, sigma=sigma_large, preserve_range=True)
    bp = smooth - bg
    np.clip(bp, 0, None, out=bp)
    return bp


def preprocess(img, sigma_small=1.0, sigma_large=8.0):
    f = np.asarray(img)
    while f.ndim > 2:
        f = f.max(axis=0)
    f = img_as_float(f).astype(np.float32, copy=False)
    return bandpass_filter(f, sigma_small, sigma_large)


def to_gray(img_arr):
    """Convert to grayscale. Works with any fluorescence color."""
    img_arr = np.asarray(img_arr)
    if img_arr.ndim == 3 and img_arr.shape[-1] in (3, 4):
        return img_arr[..., :3].max(axis=-1).astype(np.float32)
    elif img_arr.ndim > 2:
        return img_arr.max(axis=0).astype(np.float32)
    return img_arr.astype(np.float32)


def normalise_roi(roi_img, roi_mask, plow=2.0, phigh=99.5):
    vals = roi_img[roi_mask]
    if vals.size == 0:
        return roi_img.copy()
    lo, hi = np.percentile(vals, [plow, phigh])
    span = hi - lo
    if span < 1e-8:
        return np.zeros_like(roi_img, dtype=np.float32)
    return np.clip((roi_img - lo) / span, 0, 1).astype(np.float32)


# ===================================================================
#  LOCAL BACKGROUND
# ===================================================================

def local_background(patch, mask, cy, cx, inner_r, outer_r, pct=25.0):
    yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ann = (rr > inner_r) & (rr <= outer_r) & mask
    if ann.sum() < 5:
        ann = (rr > inner_r * 0.5) & (rr <= outer_r * 1.5) & mask
    if ann.sum() < 3:
        return None
    return float(np.percentile(patch[ann], pct))


# ===================================================================
#  FEATURE EXTRACTION (same as training)
# ===================================================================

def extract_features(f_det, label_img, y, x, cell_id,
                     cell_median_map, cell_mad_map):
    """Extract features for a single candidate. Must match training."""
    H, W = f_det.shape
    y, x = int(y), int(x)
    if not (0 <= y < H and 0 <= x < W):
        return None

    center_int = float(f_det[y, x])
    feats = {}

    feats['intensity'] = center_int

    med = cell_median_map.get(cell_id, 0.0)
    mad = cell_mad_map.get(cell_id, 0.0)
    feats['intensity_vs_median'] = center_int - med
    feats['intensity_zscore_mad'] = (center_int - med) / (mad + 1e-6)

    rad = 3
    pad = rad + 5
    y1 = max(0, y - pad); y2 = min(H, y + pad + 1)
    x1 = max(0, x - pad); x2 = min(W, x + pad + 1)
    patch = f_det[y1:y2, x1:x2]
    cell_mask = (label_img[y1:y2, x1:x2] == cell_id) if cell_id > 0 else np.ones_like(patch, dtype=bool)
    cy_p, cx_p = y - y1, x - x1

    bg = local_background(patch, cell_mask, cy_p, cx_p,
                          inner_r=rad * 1.5, outer_r=rad * 4.0)
    if bg is None:
        bg = float(np.median(patch[cell_mask])) if cell_mask.any() else 0.0

    feats['prominence'] = center_int - bg
    feats['ratio_over_bg'] = center_int / (bg + 1e-6)
    feats['local_bg'] = bg

    thr = (center_int + bg) / 2.0
    bw = (patch >= thr) & cell_mask
    cc = cc_label(bw.astype(np.uint8))
    lv = cc[cy_p, cx_p] if (0 <= cy_p < cc.shape[0] and 0 <= cx_p < cc.shape[1]) else 0

    if lv > 0:
        regs = [r for r in regionprops(cc) if r.label == lv]
        if regs:
            r0 = regs[0]
            feats['blob_area'] = float(r0.area)
            feats['eccentricity'] = float(r0.eccentricity)
            feats['solidity'] = float(r0.solidity) if hasattr(r0, 'solidity') else 0.0
            maj = float(r0.major_axis_length)
            min_ax = float(r0.minor_axis_length)
            feats['axis_ratio'] = maj / (min_ax + 1e-6)
            feats['major_axis'] = maj
            feats['minor_axis'] = min_ax
        else:
            feats.update({k: 0.0 for k in
                          ['blob_area', 'eccentricity', 'solidity',
                           'axis_ratio', 'major_axis', 'minor_axis']})
    else:
        feats.update({k: 0.0 for k in
                      ['blob_area', 'eccentricity', 'solidity',
                       'axis_ratio', 'major_axis', 'minor_axis']})

    yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
    rr = np.sqrt((yy - cy_p) ** 2 + (xx - cx_p) ** 2)
    ring1 = cell_mask & (rr >= 1) & (rr < 2.5)
    ring2 = cell_mask & (rr >= 2.5) & (rr < 5)

    if ring1.any():
        feats['ring1_mean'] = float(patch[ring1].mean())
        feats['center_minus_ring1'] = center_int - feats['ring1_mean']
    else:
        feats['ring1_mean'] = 0.0
        feats['center_minus_ring1'] = center_int

    feats['ring2_mean'] = float(patch[ring2].mean()) if ring2.any() else 0.0

    return feats


# ===================================================================
#  CANDIDATE GENERATION
# ===================================================================

def merge_close_candidates(candidates, min_dist_px=1.5):
    """Merge truly overlapping candidates, keep brightest."""
    if not candidates:
        return candidates
    # sort by intensity descending
    candidates.sort(key=lambda c: -c[4])
    kept = []
    for c in candidates:
        y, x = c[0], c[1]
        is_dup = False
        for k in kept:
            if (y - k[0]) ** 2 + (x - k[1]) ** 2 < min_dist_px ** 2:
                is_dup = True
                break
        if not is_dup:
            kept.append(c)
    return kept


def generate_candidates_for_cell(f_det, label_img, prop,
                                 roi_pad=6,
                                 log_threshold=0.005,
                                 peak_threshold_rel=0.15,
                                 min_dist_px=1.5,
                                 max_radius_cell_frac=0.08):
    """Generate candidates for one cell. Returns list of
    (y_global, x_global, sigma, cell_id, intensity)."""
    H, W = f_det.shape
    cid = int(prop.label)
    area = float(prop.area)
    if area <= 0:
        return []

    d_eq = 2.0 * np.sqrt(area / np.pi)
    if d_eq <= 0:
        return []

    minr, minc, maxr, maxc = prop.bbox
    minr = max(0, minr - roi_pad)
    minc = max(0, minc - roi_pad)
    maxr = min(H, maxr + roi_pad)
    maxc = min(W, maxc + roi_pad)

    roi = f_det[minr:maxr, minc:maxc]
    mask = (label_img[minr:maxr, minc:maxc] == cid)
    if roi.size == 0 or not mask.any():
        return []

    roi_norm = normalise_roi(roi, mask)
    det_input = roi_norm.copy()
    det_input[~mask] = 0

    candidates = []
    seen = set()

    # LoG
    blobs = blob_log(
        det_input,
        min_sigma=0.8, max_sigma=3.0, num_sigma=15,
        threshold=log_threshold,
        overlap=0.10,
    )
    if blobs is not None and len(blobs) > 0:
        for (y_b, x_b, sig) in blobs:
            iy = int(round(y_b))
            ix = int(round(x_b))
            if not (0 <= iy < roi.shape[0] and 0 <= ix < roi.shape[1]):
                continue
            if not mask[iy, ix]:
                continue
            gy, gx = minr + iy, minc + ix
            intensity = float(f_det[gy, gx]) if (0 <= gy < H and 0 <= gx < W) else 0.0
            # size check
            radius = float(sig * np.sqrt(2.0))
            max_r = d_eq * max_radius_cell_frac
            if radius > max_r:
                continue
            key = (gy, gx)
            if key not in seen:
                seen.add(key)
                candidates.append((gy, gx, float(sig), cid, intensity))

    # local maxima
    peaks = peak_local_max(
        det_input, min_distance=2, threshold_rel=peak_threshold_rel,
        exclude_border=False
    )
    for c in peaks:
        py, px = int(c[0]), int(c[1])
        if not (0 <= py < roi.shape[0] and 0 <= px < roi.shape[1]):
            continue
        if not mask[py, px]:
            continue
        gy, gx = minr + py, minc + px
        intensity = float(f_det[gy, gx]) if (0 <= gy < H and 0 <= gx < W) else 0.0
        key = (gy, gx)
        if key not in seen:
            seen.add(key)
            candidates.append((gy, gx, 1.5, cid, intensity))

    candidates = merge_close_candidates(candidates, min_dist_px=min_dist_px)
    return candidates


# ===================================================================
#  RULE-BASED VALIDATION (fallback when no ML model)
# ===================================================================

def rule_based_validate(feats, prom_min=0.12, ratio_min=1.50,
                        ecc_max=0.75, solidity_min=0.70,
                        intensity_k=1.5):
    """Simple threshold checks — used when no ML model is provided."""
    if feats['prominence'] < prom_min:
        return False
    if feats['ratio_over_bg'] < ratio_min:
        return False
    if feats['eccentricity'] > ecc_max:
        return False
    if feats['solidity'] > 0 and feats['solidity'] < solidity_min:
        return False
    if feats['intensity_zscore_mad'] < intensity_k:
        return False
    return True


# ===================================================================
#  MAIN DETECTION
# ===================================================================

def detect_foci(img, labels, model_data=None,
                sigma_small=1.0, sigma_large=8.0,
                log_threshold=0.005, peak_threshold_rel=0.15,
                min_dist_px=1.5, max_radius_cell_frac=0.08,
                ml_confidence=0.50,
                # fallback rule-based params
                prom_min=0.12, ratio_min=1.50,
                ecc_max=0.75, solidity_min=0.70,
                intensity_k=1.5):
    """Detect foci using ML model (if provided) or rule-based fallback."""

    use_ml = model_data is not None
    if use_ml:
        clf = model_data['classifier']
        feature_names = model_data['feature_names']
        sig_s = model_data.get('sigma_small', sigma_small)
        sig_l = model_data.get('sigma_large', sigma_large)
    else:
        sig_s, sig_l = sigma_small, sigma_large

    f_det = preprocess(img, sig_s, sig_l)
    labels_arr = np.asarray(labels)
    if labels_arr.ndim > 2:
        labels_arr = labels_arr.max(axis=0)

    H = min(f_det.shape[0], labels_arr.shape[0])
    W = min(f_det.shape[1], labels_arr.shape[1])
    f_det = f_det[:H, :W]
    labels_arr = labels_arr[:H, :W]
    label_img = labels_arr.astype(np.int32, copy=False)

    props = list(regionprops(label_img))
    if not props:
        return pd.DataFrame(), pd.DataFrame()

    # per-cell stats
    cell_median_map = {}
    cell_mad_map = {}
    for prop in props:
        coords = prop.coords
        if coords.size == 0:
            cell_median_map[prop.label] = 0.0
            cell_mad_map[prop.label] = 0.0
            continue
        vals = f_det[coords[:, 0], coords[:, 1]]
        med = float(np.median(vals))
        cell_median_map[prop.label] = med
        cell_mad_map[prop.label] = float(np.median(np.abs(vals - med)))

    det_rows = []

    for prop in props:
        # generate candidates (generous thresholds)
        thresh = log_threshold if use_ml else 0.010
        peak_thr = peak_threshold_rel if use_ml else 0.20

        candidates = generate_candidates_for_cell(
            f_det, label_img, prop,
            log_threshold=thresh,
            peak_threshold_rel=peak_thr,
            min_dist_px=min_dist_px,
            max_radius_cell_frac=max_radius_cell_frac,
        )

        for (cy, cx, sigma, cid, intensity) in candidates:
            feats = extract_features(f_det, label_img, cy, cx, cid,
                                     cell_median_map, cell_mad_map)
            if feats is None:
                continue

            if use_ml:
                # ML classification
                X = np.array([[feats.get(fn, 0.0) for fn in feature_names]],
                             dtype=np.float32)
                proba = clf.predict_proba(X)[0]
                # proba[1] = probability of being a real focus
                if proba[1] < ml_confidence:
                    continue
                confidence = float(proba[1])
            else:
                # rule-based fallback
                if not rule_based_validate(feats, prom_min, ratio_min,
                                           ecc_max, solidity_min, intensity_k):
                    continue
                confidence = None

            radius = float(sigma * np.sqrt(2.0))
            row = {
                "cell_id": cid,
                "y": float(cy),
                "x": float(cx),
                "sigma_px": float(sigma),
                "radius_px": radius,
                "area_px": feats.get('blob_area', 0.0),
                "eccentricity": feats.get('eccentricity', 0.0),
                "axis_ratio": feats.get('axis_ratio', 0.0),
                "solidity": feats.get('solidity', 0.0),
                "intensity": feats.get('intensity', 0.0),
                "prominence": feats.get('prominence', 0.0),
            }
            if confidence is not None:
                row["ml_confidence"] = confidence
            det_rows.append(row)

    if not det_rows:
        return pd.DataFrame(), pd.DataFrame()

    detections = pd.DataFrame(det_rows)

    # final dedup on full-image coordinates
    if len(detections) > 1:
        keep = []
        det_sorted = detections.sort_values('intensity', ascending=False)
        coords_kept = []
        for idx, row in det_sorted.iterrows():
            y, x = row['y'], row['x']
            is_dup = False
            for ky, kx in coords_kept:
                if (y - ky) ** 2 + (x - kx) ** 2 < min_dist_px ** 2:
                    is_dup = True
                    break
            if not is_dup:
                keep.append(idx)
                coords_kept.append((y, x))
        detections = detections.loc[keep].reset_index(drop=True)

    per_cell = (
        detections.groupby("cell_id")
        .size()
        .reset_index(name="foci_count")
    )
    return detections, per_cell


# ===================================================================
#  OVERLAY
# ===================================================================

def _cell_boundary_mask(label_img):
    from scipy.ndimage import maximum_filter, minimum_filter
    dilated = maximum_filter(label_img, size=3)
    eroded = minimum_filter(label_img, size=3)
    return (dilated != eroded) & (label_img > 0)


def write_overlay(base_img, detections, per_cell_df, label_img, out_path,
                  radius_px=4):
    base = to_gray(np.asarray(base_img))
    p_lo, p_hi = np.percentile(base, [1, 99.5])
    if p_hi > p_lo:
        norm = (base - p_lo) / (p_hi - p_lo)
    else:
        norm = np.zeros_like(base, dtype=np.float32)
    gray = (np.clip(norm, 0, 1) * 255).astype(np.uint8)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # cell boundaries
    if label_img is not None:
        lbl = np.asarray(label_img)
        if lbl.ndim > 2:
            lbl = lbl.max(axis=0)
        lbl = lbl.astype(np.int32)[:overlay.shape[0], :overlay.shape[1]]
        boundary = _cell_boundary_mask(lbl)
        overlay[boundary] = (
            overlay[boundary].astype(np.float32) * 0.4
            + np.array([200, 200, 0], dtype=np.float32) * 0.6
        ).astype(np.uint8)

    # foci markers
    if detections is not None and not detections.empty:
        for row in detections.itertuples():
            cx = int(round(row.x))
            cy = int(round(row.y))
            if not (np.isfinite(cx) and np.isfinite(cy)):
                continue
            r = max(2, int(radius_px))
            cv2.circle(overlay, (cx, cy), r, (0, 255, 255), 1, cv2.LINE_AA)
            arm = max(1, r // 2)
            cv2.line(overlay, (cx - arm, cy), (cx + arm, cy),
                     (0, 0, 255), 1, cv2.LINE_AA)
            cv2.line(overlay, (cx, cy - arm), (cx, cy + arm),
                     (0, 0, 255), 1, cv2.LINE_AA)

    # per-cell count labels — RECOMPUTED from detections to guarantee match
    if detections is not None and not detections.empty and label_img is not None:
        # recompute counts directly from detections shown on overlay
        actual_counts = detections.groupby("cell_id").size().to_dict()

        lbl = np.asarray(label_img)
        if lbl.ndim > 2:
            lbl = lbl.max(axis=0)
        lbl = lbl.astype(np.int32)[:overlay.shape[0], :overlay.shape[1]]
        props_map = {p.label: p.centroid for p in regionprops(lbl)}

        for cid, count in actual_counts.items():
            centroid = props_map.get(int(cid))
            if centroid is None:
                continue
            ty, tx = int(centroid[0]), int(centroid[1])
            text = str(int(count))
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.45
            thickness = 1
            (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
            cv2.rectangle(overlay,
                          (tx - 1, ty - th - 2),
                          (tx + tw + 1, ty + 2),
                          (0, 0, 0), -1)
            cv2.putText(overlay, text, (tx, ty),
                        font, font_scale, (0, 255, 0), thickness,
                        cv2.LINE_AA)

    out_path = Path(out_path)
    png_path = out_path.with_suffix(".png")
    cv2.imwrite(str(png_path), overlay)
    tiff.imwrite(str(out_path), overlay, photometric="rgb")
    print(f"       Overlay: {png_path.name}")


# ===================================================================
#  FILE MATCHING
# ===================================================================

def match_labels(foci_path, labels_dir):
    stem = foci_path.stem
    all_files = (list(labels_dir.glob("*.tif"))
                 + list(labels_dir.glob("*.tiff"))
                 + list(labels_dir.glob("*.png")))

    def try_match(prefix):
        for ext in ('.tif', '.tiff', '.png'):
            for kw in ('_cp_masks', '_masks'):
                c = labels_dir / f"{prefix}{kw}{ext}"
                if c.exists():
                    return c
        pl = prefix.lower()
        for f in all_files:
            if f.name.lower().startswith(pl) and 'mask' in f.name.lower():
                return f
        return None

    r = try_match(stem)
    if r:
        return r

    stripped = stem
    for s in ('_Zsum', '_PREP', '_ZMAX', '_RGB', '_VIEW',
              '_BRIGHT', '_CONTRAST', '_MAX', '_zsum', '_prep'):
        stripped = stripped.replace(s, '')
    stripped = stripped.rstrip('_')
    if stripped != stem:
        r = try_match(stripped)
        if r:
            return r

    mask_files = [f for f in all_files if 'mask' in f.name.lower()]
    if len(mask_files) == 1:
        return mask_files[0]
    return None


# ===================================================================
#  CLI
# ===================================================================

def main():
    p = argparse.ArgumentParser(
        description="Foci detection with ML classifier (or rule-based fallback)")

    # input
    p.add_argument("--foci_dir", default=None)
    p.add_argument("--foci_image", default=None)
    p.add_argument("--labels_dir", required=True)
    p.add_argument("--labels_image", default=None)
    p.add_argument("--out", required=True)

    # ML model (optional — falls back to rules if not provided)
    p.add_argument("--model", default=None,
                   help="Path to trained model .pkl from train_foci_model.py")
    p.add_argument("--ml_confidence", type=float, default=0.50,
                   help="Min classifier confidence to accept a focus (0-1). "
                        "Higher = fewer false positives, lower = more detections.")

    # preprocessing
    p.add_argument("--sigma_small", type=float, default=1.0)
    p.add_argument("--sigma_large", type=float, default=8.0)

    # candidate generation
    p.add_argument("--min_dist_px", type=float, default=1.5)
    p.add_argument("--max_radius_cell_frac", type=float, default=0.08)

    # rule-based fallback thresholds (only used without --model)
    p.add_argument("--prom_min", type=float, default=0.12)
    p.add_argument("--ratio_min", type=float, default=1.50)
    p.add_argument("--ecc_max", type=float, default=0.75)
    p.add_argument("--solidity_min", type=float, default=0.70)
    p.add_argument("--intensity_k", type=float, default=1.5)

    # overlay
    p.add_argument("--overlay_radius_px", type=int, default=4)

    # live/dead
    p.add_argument("--per_cell_csv", type=str, default=None)

    args = p.parse_args()

    # load ML model if provided
    model_data = None
    if args.model:
        model_path = Path(args.model)
        if model_path.exists():
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            stats = model_data.get('training_stats', {})
            print(f"[INFO] Loaded ML model from {model_path}")
            print(f"       Trained on {stats.get('n_positive', '?')} positive, "
                  f"{stats.get('n_negative', '?')} negative samples")
            print(f"       Confidence threshold: {args.ml_confidence}")
        else:
            print(f"[WARN] Model file not found: {model_path}, using rule-based")

    if model_data is None:
        print("[INFO] Using rule-based detection (no ML model)")

    # live/dead
    live_label_map = {}
    if args.per_cell_csv:
        per_cell_path = Path(args.per_cell_csv)
        if per_cell_path.exists():
            df_cells = pd.read_csv(per_cell_path)
            needed = {"image", "label", "is_dead"}
            if needed.issubset(df_cells.columns):
                for img_name, sub in df_cells.groupby("image"):
                    live_rows = sub[~sub["is_dead"].astype(bool)]
                    live_ids = set(live_rows["label"].astype(int).tolist())
                    live_label_map[img_name] = live_ids

    # resolve input
    if args.foci_image:
        all_foci = [Path(args.foci_image)]
        if not all_foci[0].exists():
            print(f"[ERROR] Not found: {args.foci_image}")
            return
    elif args.foci_dir:
        foci_dir = Path(args.foci_dir)
        all_foci = sorted([
            f for f in foci_dir.iterdir()
            if f.suffix.lower() in ('.tif', '.tiff')
            and 'mask' not in f.name.lower()
            and 'overlay' not in f.name.lower()
        ])
    else:
        print("[ERROR] Provide --foci_dir or --foci_image")
        return

    labels_dir = Path(args.labels_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_det = []
    all_pc = []

    for f in all_foci:
        if args.labels_image:
            lbl = Path(args.labels_image)
        else:
            lbl = match_labels(f, labels_dir)
        if lbl is None or not lbl.exists():
            print(f"[WARN] No mask for {f.name}")
            continue

        print(f"\n[INFO] {f.name}")
        print(f"       Mask: {lbl.name}")

        img_gray = to_gray(imread(f))
        labels_data = imread(lbl).astype(np.int32)
        if labels_data.ndim == 3:
            labels_data = labels_data.max(axis=0)

        det, pc = detect_foci(
            img_gray, labels_data,
            model_data=model_data,
            sigma_small=args.sigma_small,
            sigma_large=args.sigma_large,
            min_dist_px=args.min_dist_px,
            max_radius_cell_frac=args.max_radius_cell_frac,
            ml_confidence=args.ml_confidence,
            prom_min=args.prom_min,
            ratio_min=args.ratio_min,
            ecc_max=args.ecc_max,
            solidity_min=args.solidity_min,
            intensity_k=args.intensity_k,
        )

        base = f.stem

        # live-cell filter
        if args.per_cell_csv and not det.empty:
            live_ids = None
            for kv in [f.name, f.stem + "_PREP.tif", f.stem + ".tif"]:
                live_ids = live_label_map.get(kv)
                if live_ids is not None:
                    break
            if live_ids is not None:
                det = det[det["cell_id"].isin(live_ids)].copy()
                pc = (det.groupby("cell_id").size()
                      .reset_index(name="foci_count") if not det.empty
                      else pd.DataFrame(columns=["cell_id", "foci_count"]))

        det.to_csv(out_dir / f"{base}_foci_detections.csv", index=False)
        pc.to_csv(out_dir / f"{base}_foci_per_cell.csv", index=False)

        n_foci = len(det)
        n_cells = len(pc)
        print(f"       Found {n_foci} foci in {n_cells} cells")

        write_overlay(img_gray, det, pc, labels_data,
                      out_dir / f"{base}_foci_overlay.tif",
                      radius_px=args.overlay_radius_px)

        if len(det) > 0:
            det["sample"] = base
            all_det.append(det)
        if len(pc) > 0:
            pc["sample"] = base
            all_pc.append(pc)

    if all_det:
        pd.concat(all_det, ignore_index=True).to_csv(
            out_dir / "all_foci_detections.csv", index=False)
    if all_pc:
        pd.concat(all_pc, ignore_index=True).to_csv(
            out_dir / "all_foci_per_cell.csv", index=False)

    print("\n[DONE]")


if __name__ == "__main__":
    main()
