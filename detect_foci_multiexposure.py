#!/usr/bin/env python3
"""
detect_foci_multiexposure.py — Run foci detection on multiple brightness
versions of the same image, take the MAX foci count per cell.

Dim cells get their foci counted from the normal ZMAX.
Bright cells get their foci counted from the p90/p98 versions where
their foci have more contrast.

Usage:
  python3 detect_foci_multiexposure.py \
    --images img_ZMAX.tif img_p70.tif img_p90.tif img_p98.tif \
    --mask mask.tif \
    --model model.pkl \
    --out results/
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import cv2
import tifffile as tiff
from skimage.io import imread
from skimage.util import img_as_float
from skimage.feature import blob_log, peak_local_max
from skimage.filters import gaussian
from skimage.measure import label as cc_label, regionprops
from skimage.segmentation import find_boundaries
from scipy.ndimage import distance_transform_edt, laplace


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
    f = np.asarray(img, dtype=np.float32)
    if f.ndim > 2:
        if f.shape[-1] in (3, 4): f = f[..., :3].max(axis=-1)
        else: f = f.max(axis=0)
    f = img_as_float(f).astype(np.float32)
    return bandpass_filter(f, sigma_small, sigma_large)

def to_gray(img_arr):
    img_arr = np.asarray(img_arr)
    if img_arr.ndim == 3 and img_arr.shape[-1] in (3, 4):
        return img_arr[..., :3].max(axis=-1).astype(np.float32)
    elif img_arr.ndim > 2:
        return img_arr.max(axis=0).astype(np.float32)
    return img_arr.astype(np.float32)

def normalise_roi(roi_img, roi_mask):
    vals = roi_img[roi_mask]
    if vals.size == 0: return roi_img.copy()
    lo, hi = np.percentile(vals, [2, 99.5])
    span = hi - lo
    if span < 1e-8: return np.zeros_like(roi_img, dtype=np.float32)
    return np.clip((roi_img - lo) / span, 0, 1).astype(np.float32)

def local_background(patch, mask, cy, cx, inner_r, outer_r, pct=25.0):
    yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
    rr = np.sqrt((yy - cy)**2 + (xx - cx)**2)
    ann = (rr > inner_r) & (rr <= outer_r) & mask
    if ann.sum() < 5:
        ann = (rr > inner_r * 0.5) & (rr <= outer_r * 1.5) & mask
    if ann.sum() < 3: return None
    return float(np.percentile(patch[ann], pct))


# ===================================================================
#  FEATURE EXTRACTION
# ===================================================================

def extract_features(f_det, label_img, y, x, cell_id,
                     cell_median_map, cell_mad_map, cell_area_map=None,
                     edge_dist_map=None):
    H, W = f_det.shape
    y, x = int(y), int(x)
    if not (0 <= y < H and 0 <= x < W): return None
    center_int = float(f_det[y, x])
    feats = {}
    feats['intensity'] = center_int
    med = cell_median_map.get(cell_id, 0.0)
    mad = cell_mad_map.get(cell_id, 0.0)
    feats['intensity_vs_median'] = center_int - med
    feats['intensity_zscore_mad'] = (center_int - med) / (mad + 1e-6)

    rad = 3; pad = rad + 6
    y1 = max(0, y-pad); y2 = min(H, y+pad+1)
    x1 = max(0, x-pad); x2 = min(W, x+pad+1)
    patch = f_det[y1:y2, x1:x2]
    cell_mask = (label_img[y1:y2, x1:x2] == cell_id) if cell_id > 0 else np.ones_like(patch, dtype=bool)
    cy_p, cx_p = y - y1, x - x1

    bg = local_background(patch, cell_mask, cy_p, cx_p, inner_r=rad*1.5, outer_r=rad*4.0)
    if bg is None: bg = float(np.median(patch[cell_mask])) if cell_mask.any() else 0.0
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
            maj = float(r0.major_axis_length); min_ax = float(r0.minor_axis_length)
            feats['axis_ratio'] = maj / (min_ax + 1e-6)
            feats['major_axis'] = maj; feats['minor_axis'] = min_ax
        else:
            feats.update({k: 0.0 for k in ['blob_area','eccentricity','solidity','axis_ratio','major_axis','minor_axis']})
    else:
        feats.update({k: 0.0 for k in ['blob_area','eccentricity','solidity','axis_ratio','major_axis','minor_axis']})

    yy, xx = np.ogrid[:patch.shape[0], :patch.shape[1]]
    rr = np.sqrt((yy - cy_p)**2 + (xx - cx_p)**2)
    ring1 = cell_mask & (rr >= 1) & (rr < 2.5)
    ring2 = cell_mask & (rr >= 2.5) & (rr < 5)
    if ring1.any():
        feats['ring1_mean'] = float(patch[ring1].mean())
        feats['center_minus_ring1'] = center_int - feats['ring1_mean']
    else:
        feats['ring1_mean'] = 0.0; feats['center_minus_ring1'] = center_int
    feats['ring2_mean'] = float(patch[ring2].mean()) if ring2.any() else 0.0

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

    ring_t = cell_mask & (rr >= 2) & (rr < 6)
    if ring_t.any() and ring_t.sum() >= 5:
        rv = patch[ring_t]; feats['local_std'] = float(rv.std())
        hist, _ = np.histogram(rv, bins=20); hist = hist[hist > 0].astype(np.float32); hist /= hist.sum()
        feats['local_entropy'] = float(-np.sum(hist * np.log2(hist + 1e-10)))
    else: feats['local_std'] = 0.0; feats['local_entropy'] = 0.0

    cell_area = cell_area_map.get(cell_id, 1.0) if cell_area_map else 1.0
    feats['blob_area_ratio'] = feats.get('blob_area', 0.0) / (cell_area + 1e-6)

    try:
        ip = patch[max(0, cy_p-4):cy_p+5, max(0, cx_p-4):cx_p+5]
        if ip.size >= 9:
            responses = []
            for sig in [0.8, 1.5, 2.5]:
                lap_img = gaussian(ip, sigma=sig, preserve_range=True)
                lr = -laplace(lap_img)
                ci = min(4, cy_p, ip.shape[0]-1); cj = min(4, cx_p, ip.shape[1]-1)
                responses.append(float(lr[ci, cj]) * sig**2)
            feats['multiscale_peak_ratio'] = max(responses) / (sum(responses)/3.0 + 1e-8)
            feats['multiscale_best_scale'] = [0.8, 1.5, 2.5][np.argmax(responses)]
        else: feats['multiscale_peak_ratio'] = 0.0; feats['multiscale_best_scale'] = 0.0
    except: feats['multiscale_peak_ratio'] = 0.0; feats['multiscale_best_scale'] = 0.0

    if edge_dist_map is not None:
        feats['dist_to_edge'] = float(edge_dist_map[y, x])
    else:
        feats['dist_to_edge'] = 0.0

    return feats


# ===================================================================
#  CANDIDATE GENERATION (full-image, fast)
# ===================================================================

def generate_candidates(f_det, label_img, log_threshold=0.02, min_dist_px=1.5):
    H, W = f_det.shape
    cell_mask = label_img > 0
    if not cell_mask.any(): return []

    vals = f_det[cell_mask]
    lo, hi = np.percentile(vals, [2, 99.5])
    span = hi - lo
    if span < 1e-8: return []
    f_norm = np.clip((f_det - lo) / span, 0, 1).astype(np.float32)
    f_norm[~cell_mask] = 0

    blobs = blob_log(f_norm, min_sigma=0.8, max_sigma=3.0, num_sigma=8,
                     threshold=log_threshold, overlap=0.10)

    candidates = []
    seen = set()
    if blobs is not None and len(blobs) > 0:
        for (y_b, x_b, sig) in blobs:
            iy, ix = int(round(y_b)), int(round(x_b))
            if not (0 <= iy < H and 0 <= ix < W): continue
            cid = int(label_img[iy, ix])
            if cid <= 0: continue
            if (iy, ix) not in seen:
                seen.add((iy, ix))
                candidates.append((iy, ix, float(sig), cid, float(f_det[iy, ix])))

    peaks = peak_local_max(f_norm, min_distance=2, threshold_rel=0.30, exclude_border=False)
    for c in peaks:
        py, px = int(c[0]), int(c[1])
        if not (0 <= py < H and 0 <= px < W): continue
        cid = int(label_img[py, px])
        if cid <= 0: continue
        if (py, px) not in seen:
            seen.add((py, px))
            candidates.append((py, px, 1.5, cid, float(f_det[py, px])))

    if candidates:
        candidates.sort(key=lambda c: -c[4])
        kept = []
        for c in candidates:
            dup = False
            for k in kept:
                if (c[0]-k[0])**2 + (c[1]-k[1])**2 < min_dist_px**2: dup = True; break
            if not dup: kept.append(c)
        candidates = kept

    return candidates


# ===================================================================
#  DETECT ON ONE IMAGE
# ===================================================================

def detect_one_image(img_path, label_img, model_data, args, edge_dist_map, cell_area_map):
    """Run detection on one image. Returns DataFrame of detections."""
    use_ml = model_data is not None
    if use_ml:
        clf = model_data['classifier']
        feature_names = model_data['feature_names']
        sig_s = model_data.get('sigma_small', args.sigma_small)
        sig_l = model_data.get('sigma_large', args.sigma_large)
    else:
        sig_s, sig_l = args.sigma_small, args.sigma_large

    img = imread(str(img_path))
    img_gray = to_gray(img)
    f_det = preprocess(img_gray, sig_s, sig_l)

    H = min(f_det.shape[0], label_img.shape[0])
    W = min(f_det.shape[1], label_img.shape[1])
    f_det = f_det[:H, :W]
    lbl = label_img[:H, :W]

    props = list(regionprops(lbl))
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

    candidates = generate_candidates(f_det, lbl)

    # batch feature extraction
    all_feats = []
    valid_candidates = []
    for (cy, cx, sigma, cid, intensity) in candidates:
        feats = extract_features(f_det, lbl, cy, cx, cid,
                                 cell_median_map, cell_mad_map,
                                 cell_area_map, edge_dist_map)
        if feats is not None:
            all_feats.append(feats)
            valid_candidates.append((cy, cx, sigma, cid, intensity))

    det_rows = []
    if valid_candidates:
        if use_ml:
            X = np.array([[f.get(fn, 0.0) for fn in feature_names] for f in all_feats], dtype=np.float32)
            probas = clf.predict_proba(X)[:, 1]
            for i, prob in enumerate(probas):
                if prob < args.ml_confidence: continue
                cy, cx, sigma, cid, intensity = valid_candidates[i]
                det_rows.append({
                    'cell_id': cid, 'y': float(cy), 'x': float(cx),
                    'confidence': float(prob),
                    'intensity': all_feats[i].get('intensity', 0.0),
                    'prominence': all_feats[i].get('prominence', 0.0),
                })
        else:
            for i, feats in enumerate(all_feats):
                if feats['prominence'] < args.prom_min: continue
                if feats['ratio_over_bg'] < args.ratio_min: continue
                if feats['eccentricity'] > args.ecc_max: continue
                if feats.get('solidity', 1.0) > 0 and feats.get('solidity', 1.0) < args.solidity_min: continue
                if feats['intensity_zscore_mad'] < args.intensity_k: continue
                cy, cx, sigma, cid, intensity = valid_candidates[i]
                det_rows.append({
                    'cell_id': cid, 'y': float(cy), 'x': float(cx),
                    'confidence': feats['prominence'],
                    'intensity': feats.get('intensity', 0.0),
                    'prominence': feats.get('prominence', 0.0),
                })

    # dedup
    if det_rows:
        df = pd.DataFrame(det_rows).sort_values('confidence', ascending=False)
        kept = []
        coords_kept = []
        for idx, row in df.iterrows():
            y, x = row['y'], row['x']
            dup = False
            for ky, kx in coords_kept:
                if (y-ky)**2 + (x-kx)**2 < 1.5**2: dup = True; break
            if not dup:
                kept.append(idx)
                coords_kept.append((y, x))
        return df.loc[kept].reset_index(drop=True)

    return pd.DataFrame()


# ===================================================================
#  OVERLAY
# ===================================================================

def write_overlay(base_img_path, detections, per_cell_df, label_img, out_path, radius_px=4):
    img = imread(str(base_img_path))
    base = to_gray(img)
    p_lo, p_hi = np.percentile(base, [1, 99.5])
    if p_hi > p_lo: norm = (base - p_lo) / (p_hi - p_lo)
    else: norm = np.zeros_like(base, dtype=np.float32)
    gray = (np.clip(norm, 0, 1) * 255).astype(np.uint8)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    lbl = label_img[:overlay.shape[0], :overlay.shape[1]]
    bounds = find_boundaries(lbl, mode="inner")
    overlay[bounds] = (overlay[bounds].astype(np.float32) * 0.5 +
                       np.array([200, 200, 0], dtype=np.float32) * 0.5).astype(np.uint8)

    if detections is not None and not detections.empty:
        for row in detections.itertuples():
            cx, cy = int(round(row.x)), int(round(row.y))
            r = max(2, int(radius_px))
            # color by source: which exposure found it
            source = getattr(row, 'source', '')
            if 'p98' in source: color = (0, 0, 255)      # red = found in p98 (bright cell)
            elif 'p90' in source: color = (0, 165, 255)   # orange = found in p90
            elif 'p70' in source: color = (0, 255, 255)   # yellow = found in p70
            else: color = (0, 255, 0)                       # green = found in normal
            cv2.circle(overlay, (cx, cy), r, color, 1, cv2.LINE_AA)
            arm = max(1, r // 2)
            cv2.line(overlay, (cx-arm, cy), (cx+arm, cy), (0, 0, 255), 1, cv2.LINE_AA)
            cv2.line(overlay, (cx, cy-arm), (cx, cy+arm), (0, 0, 255), 1, cv2.LINE_AA)

    if detections is not None and not detections.empty and label_img is not None:
        counts = detections.groupby("cell_id").size().to_dict()
        props_map = {p.label: p.centroid for p in regionprops(lbl)}
        for cid, count in counts.items():
            centroid = props_map.get(int(cid))
            if centroid is None: continue
            ty, tx = int(centroid[0]), int(centroid[1])
            text = str(int(count))
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(text, font, 0.45, 1)
            cv2.rectangle(overlay, (tx-1, ty-th-2), (tx+tw+1, ty+2), (0,0,0), -1)
            cv2.putText(overlay, text, (tx, ty), font, 0.45, (0,255,0), 1, cv2.LINE_AA)

    cv2.imwrite(str(Path(out_path).with_suffix(".png")), overlay)
    print(f"  Overlay: {Path(out_path).with_suffix('.png').name}")


# ===================================================================
#  MAIN
# ===================================================================

def main():
    p = argparse.ArgumentParser(
        description="Multi-exposure foci detection: max count per cell across exposures")
    p.add_argument("--images", nargs="+", required=True,
                   help="Multiple versions of the same image (ZMAX, p70, p90, p98)")
    p.add_argument("--mask", required=True, help="Cellpose mask (shared for all)")
    p.add_argument("--model", default=None, help="Trained ML model .pkl")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--ml_confidence", type=float, default=0.50)
    p.add_argument("--sigma_small", type=float, default=1.0)
    p.add_argument("--sigma_large", type=float, default=8.0)
    p.add_argument("--prom_min", type=float, default=0.12)
    p.add_argument("--ratio_min", type=float, default=1.50)
    p.add_argument("--ecc_max", type=float, default=0.75)
    p.add_argument("--solidity_min", type=float, default=0.70)
    p.add_argument("--intensity_k", type=float, default=1.5)
    p.add_argument("--overlay_radius_px", type=int, default=4)
    args = p.parse_args()

    # load model
    model_data = None
    if args.model:
        mp = Path(args.model)
        if mp.exists():
            with open(mp, 'rb') as f: model_data = pickle.load(f)
            print(f"[INFO] Loaded ML model")

    # load mask (shared)
    label_data = imread(str(args.mask)).astype(np.int32)
    if label_data.ndim == 3: label_data = label_data.max(axis=0)
    label_img = label_data.astype(np.int32)

    # precompute shared data
    props = list(regionprops(label_img))
    cell_area_map = {prop.label: float(prop.area) for prop in props}
    edge_dist_map = distance_transform_edt(label_img > 0)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- DETECT ON EACH IMAGE VERSION ----
    all_cell_counts = {}  # cell_id -> {source: count}
    all_cell_dets = {}    # cell_id -> {source: detections_df}
    import time

    for img_path_str in args.images:
        img_path = Path(img_path_str)
        if not img_path.exists():
            print(f"[SKIP] Not found: {img_path}")
            continue

        source = img_path.stem
        print(f"\n[INFO] Detecting: {img_path.name}")
        t0 = time.time()

        dets = detect_one_image(img_path, label_img, model_data, args,
                                edge_dist_map, cell_area_map)

        elapsed = time.time() - t0
        n_foci = len(dets)
        print(f"  Found {n_foci} foci ({elapsed:.1f}s)")

        if not dets.empty:
            dets['source'] = source
            counts = dets.groupby('cell_id').size().to_dict()
            for cid, cnt in counts.items():
                if cid not in all_cell_counts:
                    all_cell_counts[cid] = {}
                    all_cell_dets[cid] = {}
                all_cell_counts[cid][source] = cnt
                all_cell_dets[cid][source] = dets[dets['cell_id'] == cid]

    # ---- MERGE: take MAX foci count per cell ----
    print(f"\n{'='*50}")
    print("Merging: taking MAX foci count per cell across all exposures")

    merged_rows = []
    merged_dets = []

    all_cell_ids = set(all_cell_counts.keys())
    # also include cells with 0 foci
    for prop in props:
        all_cell_ids.add(prop.label)

    for cid in sorted(all_cell_ids):
        if cid not in all_cell_counts:
            merged_rows.append({'cell_id': int(cid), 'foci_count': 0,
                                'best_source': 'none', 'counts_per_source': '{}'})
            continue

        counts = all_cell_counts[cid]
        best_source = max(counts, key=counts.get)
        best_count = counts[best_source]

        merged_rows.append({
            'cell_id': int(cid),
            'foci_count': best_count,
            'best_source': best_source,
            'counts_per_source': str(counts),
        })

        # keep the detections from the best source for this cell
        if cid in all_cell_dets and best_source in all_cell_dets[cid]:
            merged_dets.append(all_cell_dets[cid][best_source])

    per_cell = pd.DataFrame(merged_rows)

    if merged_dets:
        all_detections = pd.concat(merged_dets, ignore_index=True)
    else:
        all_detections = pd.DataFrame()

    total_foci = per_cell['foci_count'].sum()
    cells_with_foci = (per_cell['foci_count'] > 0).sum()
    print(f"  Total cells: {len(per_cell)}")
    print(f"  Cells with foci: {cells_with_foci}")
    print(f"  Total foci (max across exposures): {total_foci}")

    # show per-source stats
    if not per_cell.empty:
        source_wins = per_cell[per_cell['foci_count'] > 0]['best_source'].value_counts()
        print(f"\n  Which exposure found the most foci per cell:")
        for src, cnt in source_wins.items():
            print(f"    {src}: best for {cnt} cells")

    # save
    base = Path(args.images[0]).stem.split('_ZMAX')[0].split('_ZSUM')[0].split('_p')[0]
    per_cell.to_csv(out_dir / f"{base}_foci_per_cell_multiexp.csv", index=False)
    all_detections.to_csv(out_dir / f"{base}_foci_detections_multiexp.csv", index=False)

    # overlay on first (normal) image, color-coded by source
    write_overlay(args.images[0], all_detections, per_cell, label_img,
                  out_dir / f"{base}_foci_overlay_multiexp.png",
                  radius_px=args.overlay_radius_px)

    print(f"\n[DONE]")


if __name__ == "__main__":
    main()
