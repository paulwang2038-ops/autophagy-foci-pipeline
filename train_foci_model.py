#!/usr/bin/env python3
"""
train_foci_model.py — Train foci classifier from multiple ground truth CSVs.

Accepts multiple image/CSV/mask triplets to train on diverse data.

Usage:
  python3 train_foci_model.py \
    --gt_csv file1.csv file2.csv file3.csv \
    --original img1.tif img2.tif img3.tif \
    --mask mask1.tif mask2.tif mask3.tif \
    --out model.pkl
"""

import argparse
import pickle
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

import cv2
import tifffile as tiff
from scipy import ndimage as ndi
from skimage.io import imread
from skimage.util import img_as_float
from skimage.feature import blob_log, peak_local_max
from skimage.filters import gaussian
from skimage.measure import label as cc_label, regionprops
from skimage.segmentation import find_boundaries
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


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
#  FEATURE EXTRACTION
# ===================================================================

def extract_features(f_det, label_img, y, x, cell_id,
                     cell_median_map, cell_mad_map,
                     cell_area_map=None, edge_dist_map=None):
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
    pad = rad + 6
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

    # radial symmetry
    qm = []
    for dy, dx in [(-1,-1),(-1,1),(1,-1),(1,1)]:
        qmask = cell_mask.copy()
        if dy < 0: qmask[cy_p:, :] = False
        else: qmask[:cy_p, :] = False
        if dx < 0: qmask[:, cx_p:] = False
        else: qmask[:, :cx_p] = False
        qmask = qmask & (rr >= 0.5) & (rr < 3.5)
        if qmask.any(): qm.append(float(patch[qmask].mean()))
    feats['radial_symmetry'] = float(np.std(qm)) if len(qm) >= 3 else 999.0

    # gaussian fit
    try:
        max_r = min(6, min(cy_p, cx_p, patch.shape[0]-cy_p-1, patch.shape[1]-cx_p-1))
        if max_r >= 3:
            radii = np.arange(0, max_r+1, 0.5)
            profile = []
            for r_lo, r_hi in zip(radii[:-1], radii[1:]):
                ring = cell_mask & (rr >= r_lo) & (rr < r_hi)
                profile.append(float(patch[ring].mean()) if ring.any() else np.nan)
            profile = np.array(profile); valid = ~np.isnan(profile)
            if valid.sum() >= 4:
                p_valid = profile[valid]; r_valid = ((radii[:-1]+radii[1:])/2.0)[valid]
                diffs = np.diff(p_valid)
                feats['profile_monotonicity'] = float((diffs < 0).sum()) / max(1, len(diffs))
                p_shifted = p_valid - p_valid.min() + 1e-6; log_p = np.log(p_shifted); r2v = r_valid**2
                if len(r2v) >= 3:
                    coeffs = np.polyfit(r2v, log_p, 1); fitted = np.polyval(coeffs, r2v)
                    ss_res = np.sum((log_p - fitted)**2); ss_tot = np.sum((log_p - log_p.mean())**2)
                    feats['gaussian_fit_r2'] = 1.0 - ss_res / (ss_tot + 1e-6)
                else: feats['gaussian_fit_r2'] = 0.0
            else: feats['profile_monotonicity'] = 0.0; feats['gaussian_fit_r2'] = 0.0
        else: feats['profile_monotonicity'] = 0.0; feats['gaussian_fit_r2'] = 0.0
    except: feats['profile_monotonicity'] = 0.0; feats['gaussian_fit_r2'] = 0.0

    # local texture
    ring_t = cell_mask & (rr >= 2) & (rr < 6)
    if ring_t.any() and ring_t.sum() >= 5:
        rv = patch[ring_t]; feats['local_std'] = float(rv.std())
        hist, _ = np.histogram(rv, bins=20); hist = hist[hist > 0].astype(np.float32); hist /= hist.sum()
        feats['local_entropy'] = float(-np.sum(hist * np.log2(hist + 1e-10)))
    else: feats['local_std'] = 0.0; feats['local_entropy'] = 0.0

    # relative size
    cell_area = cell_area_map.get(cell_id, 1.0) if cell_area_map else 1.0
    feats['blob_area_ratio'] = feats.get('blob_area', 0.0) / (cell_area + 1e-6)

    # multi-scale
    try:
        from scipy.ndimage import laplace as _laplace
        ip = patch[max(0, cy_p-4):cy_p+5, max(0, cx_p-4):cx_p+5]
        if ip.size >= 9:
            responses = []
            for sig in [0.8, 1.5, 2.5]:
                lap_img = gaussian(ip, sigma=sig, preserve_range=True)
                lr = -_laplace(lap_img)
                ci = min(4, cy_p, ip.shape[0]-1); cj = min(4, cx_p, ip.shape[1]-1)
                responses.append(float(lr[ci, cj]) * sig**2)
            feats['multiscale_peak_ratio'] = max(responses) / (sum(responses)/3.0 + 1e-8)
            feats['multiscale_best_scale'] = [0.8, 1.5, 2.5][np.argmax(responses)]
        else: feats['multiscale_peak_ratio'] = 0.0; feats['multiscale_best_scale'] = 0.0
    except: feats['multiscale_peak_ratio'] = 0.0; feats['multiscale_best_scale'] = 0.0

    # edge distance
    if edge_dist_map is not None:
        feats['dist_to_edge'] = float(edge_dist_map[y, x])
    else:
        feats['dist_to_edge'] = 0.0

    return feats


# ===================================================================
#  CANDIDATE GENERATION
# ===================================================================

def generate_candidates(f_det, label_img, props):
    H, W = f_det.shape
    all_candidates = []

    for prop in props:
        cid = int(prop.label)
        area = float(prop.area)
        if area <= 0:
            continue

        roi_pad = 6
        minr, minc, maxr, maxc = prop.bbox
        minr = max(0, minr - roi_pad)
        minc = max(0, minc - roi_pad)
        maxr = min(H, maxr + roi_pad)
        maxc = min(W, maxc + roi_pad)

        roi = f_det[minr:maxr, minc:maxc]
        mask = (label_img[minr:maxr, minc:maxc] == cid)
        if roi.size == 0 or not mask.any():
            continue

        roi_norm = normalise_roi(roi, mask)
        det_input = roi_norm.copy()
        det_input[~mask] = 0

        seen = set()

        blobs = blob_log(
            det_input,
            min_sigma=0.8, max_sigma=3.0, num_sigma=15,
            threshold=0.005, overlap=0.10,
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
                key = (gy, gx)
                if key not in seen:
                    seen.add(key)
                    all_candidates.append((gy, gx, float(sig), cid))

        peaks = peak_local_max(
            det_input, min_distance=2, threshold_rel=0.15,
            exclude_border=False
        )
        for c in peaks:
            py, px = int(c[0]), int(c[1])
            if not (0 <= py < roi.shape[0] and 0 <= px < roi.shape[1]):
                continue
            if not mask[py, px]:
                continue
            gy, gx = minr + py, minc + px
            key = (gy, gx)
            if key not in seen:
                seen.add(key)
                all_candidates.append((gy, gx, 1.5, cid))

    return all_candidates


# ===================================================================
#  MATCHING
# ===================================================================

def match_candidates_to_gt(candidates, gt_positions, match_radius=5.0):
    if not gt_positions:
        return [(i, False) for i in range(len(candidates))], []

    gt = np.array(gt_positions, dtype=np.float32)
    labels = [False] * len(candidates)
    gt_matched = [False] * len(gt)

    dists = []
    for ci, (cy, cx, *_) in enumerate(candidates):
        for gi, (gy, gx) in enumerate(gt):
            d = np.sqrt((cy - gy) ** 2 + (cx - gx) ** 2)
            if d <= match_radius:
                dists.append((d, ci, gi))

    dists.sort(key=lambda x: x[0])
    for d, ci, gi in dists:
        if not labels[ci] and not gt_matched[gi]:
            labels[ci] = True
            gt_matched[gi] = True

    n_matched = sum(gt_matched)
    print(f"    GT: {len(gt)}, matched: {n_matched}, missed: {len(gt) - n_matched}")

    return [(i, labels[i]) for i in range(len(candidates))], gt_matched


# ===================================================================
#  QC OVERLAY
# ===================================================================

def write_qc_overlay(base_img, label_img, gt_positions, gt_matched,
                     candidates, matches, out_path):
    base = to_gray(np.asarray(base_img))
    p_lo, p_hi = np.percentile(base, [1, 99.5])
    if p_hi > p_lo:
        norm = (base - p_lo) / (p_hi - p_lo)
    else:
        norm = np.zeros_like(base, dtype=np.float32)
    gray = (np.clip(norm, 0, 1) * 255).astype(np.uint8)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    lbl = label_img[:overlay.shape[0], :overlay.shape[1]]
    bounds = find_boundaries(lbl, mode="inner")
    overlay[bounds] = (
        overlay[bounds].astype(np.float32) * 0.5
        + np.array([200, 200, 0], dtype=np.float32) * 0.5
    ).astype(np.uint8)

    for gi, (gy, gx) in enumerate(gt_positions):
        if gt_matched[gi]:
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)
        cv2.circle(overlay, (int(gx), int(gy)), 6, color, 2, cv2.LINE_AA)

    for idx, is_positive in matches:
        if not is_positive:
            cy, cx = int(round(candidates[idx][0])), int(round(candidates[idx][1]))
            cv2.drawMarker(overlay, (cx, cy), (0, 255, 255),
                           cv2.MARKER_TILTED_CROSS, 4, 1, cv2.LINE_AA)

    out_path = Path(out_path)
    cv2.imwrite(str(out_path.with_suffix(".png")), overlay)
    print(f"    QC overlay: {out_path.with_suffix('.png')}")


# ===================================================================
#  PROCESS ONE IMAGE
# ===================================================================

def process_one_image(gt_csv_path, orig_path, mask_path,
                      sigma_small, sigma_large, match_radius,
                      qc_dir):
    """Process one image/CSV/mask triplet. Returns (features, labels)."""

    gt_df = pd.read_csv(gt_csv_path)
    if 'x' not in gt_df.columns or 'y' not in gt_df.columns:
        print(f"    [ERROR] CSV must have 'x' and 'y' columns")
        return [], []

    gt_positions = [(int(round(r['y'])), int(round(r['x']))) for _, r in gt_df.iterrows()]
    print(f"    GT foci: {len(gt_positions)}")

    orig_img = imread(str(orig_path))
    orig_gray = to_gray(orig_img)

    label_data = imread(str(mask_path)).astype(np.int32)
    if label_data.ndim == 3:
        label_data = label_data.max(axis=0)

    f_det = preprocess(orig_gray, sigma_small, sigma_large)
    H = min(f_det.shape[0], label_data.shape[0])
    W = min(f_det.shape[1], label_data.shape[1])
    f_det = f_det[:H, :W]
    label_data = label_data[:H, :W]
    label_img = label_data.astype(np.int32, copy=False)

    props = list(regionprops(label_img))
    cell_median_map = {}
    cell_mad_map = {}
    cell_area_map = {}
    for prop in props:
        cell_area_map[prop.label] = float(prop.area)
        coords = prop.coords
        if coords.size == 0:
            cell_median_map[prop.label] = 0.0
            cell_mad_map[prop.label] = 0.0
            continue
        vals = f_det[coords[:, 0], coords[:, 1]]
        med = float(np.median(vals))
        cell_median_map[prop.label] = med
        cell_mad_map[prop.label] = float(np.median(np.abs(vals - med)))

    # precompute edge distance map
    from scipy.ndimage import distance_transform_edt
    edge_dist_map = distance_transform_edt(label_img > 0)

    candidates = generate_candidates(f_det, label_img, props)
    print(f"    Candidates: {len(candidates)}")

    if not candidates:
        return [], []

    matches, gt_matched = match_candidates_to_gt(
        candidates, gt_positions, match_radius=match_radius)

    # QC overlay
    if qc_dir:
        write_qc_overlay(orig_gray, label_img, gt_positions, gt_matched,
                         candidates, matches,
                         qc_dir / f"{orig_path.stem}_training_qc.png")

    # extract features
    features = []
    labels = []
    for idx, is_positive in matches:
        cy, cx, sigma, cell_id = candidates[idx]
        feats = extract_features(f_det, label_img, cy, cx, cell_id,
                                 cell_median_map, cell_mad_map,
                                 cell_area_map, edge_dist_map)
        if feats is not None:
            features.append(feats)
            labels.append(1 if is_positive else 0)

    return features, labels


# ===================================================================
#  MAIN
# ===================================================================

def main():
    p = argparse.ArgumentParser(
        description="Train foci classifier from multiple ground truth CSVs")

    p.add_argument("--gt_csv", nargs="+", required=True,
                   help="One or more foci_points.csv files")
    p.add_argument("--original", nargs="+", required=True,
                   help="Matching original images (same order as --gt_csv)")
    p.add_argument("--mask", nargs="+", required=True,
                   help="Matching Cellpose masks (same order as --gt_csv)")
    p.add_argument("--out", required=True,
                   help="Output model file (.pkl)")

    p.add_argument("--match_radius", type=float, default=5.0)
    p.add_argument("--sigma_small", type=float, default=1.0)
    p.add_argument("--sigma_large", type=float, default=8.0)
    p.add_argument("--n_trees", type=int, default=200)

    args = p.parse_args()

    # validate equal counts
    n = len(args.gt_csv)
    if len(args.original) != n or len(args.mask) != n:
        print(f"[ERROR] Must provide same number of --gt_csv, --original, and --mask files")
        print(f"  Got: {len(args.gt_csv)} CSVs, {len(args.original)} images, {len(args.mask)} masks")
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    qc_dir = out_path.parent / "qc_overlays"
    qc_dir.mkdir(parents=True, exist_ok=True)

    all_features = []
    all_labels = []

    for i in range(n):
        gt_csv = Path(args.gt_csv[i])
        orig = Path(args.original[i])
        mask = Path(args.mask[i])

        print(f"\n[{i+1}/{n}] {orig.name}")
        print(f"    CSV:  {gt_csv.name}")
        print(f"    Mask: {mask.name}")

        if not gt_csv.exists():
            print(f"    [SKIP] CSV not found: {gt_csv}")
            continue
        if not orig.exists():
            print(f"    [SKIP] Image not found: {orig}")
            continue
        if not mask.exists():
            print(f"    [SKIP] Mask not found: {mask}")
            continue

        feats, labs = process_one_image(
            gt_csv, orig, mask,
            args.sigma_small, args.sigma_large,
            args.match_radius, qc_dir
        )
        all_features.extend(feats)
        all_labels.extend(labs)

    if not all_features:
        print("\n[ERROR] No training data collected!")
        return

    df = pd.DataFrame(all_features)
    y = np.array(all_labels)
    n_pos = int(y.sum())
    n_neg = int((1 - y).sum())

    print(f"\n{'='*50}")
    print(f"Total training data: {len(df)} samples from {n} images")
    print(f"  Positive (real foci):    {n_pos}")
    print(f"  Negative (false alarms): {n_neg}")

    if n_pos < 3:
        print("[ERROR] Too few positives.")
        return

    class_weight = {0: 1.0, 1: max(1.0, n_neg / max(n_pos, 1))}
    print(f"  Class weights: {class_weight}")

    feature_names = list(df.columns)
    X = df.values.astype(np.float32)

    clf = RandomForestClassifier(
        n_estimators=args.n_trees,
        max_depth=12,
        min_samples_leaf=3,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X, y)

    pred = clf.predict(X)
    print(f"\n--- Training Performance ---")
    print(classification_report(y, pred, target_names=['negative', 'positive']))
    print("Confusion matrix:")
    print(confusion_matrix(y, pred))

    importances = clf.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    print(f"\nFeature importances:")
    for i in sorted_idx[:10]:
        print(f"  {feature_names[i]:25s}  {importances[i]:.4f}")

    model_data = {
        'classifier': clf,
        'feature_names': feature_names,
        'sigma_small': args.sigma_small,
        'sigma_large': args.sigma_large,
        'training_stats': {
            'n_positive': n_pos,
            'n_negative': n_neg,
            'n_images': n,
        },
    }
    with open(out_path, 'wb') as f:
        pickle.dump(model_data, f)

    print(f"\n[DONE] Model saved to: {out_path}")


if __name__ == "__main__":
    main()
