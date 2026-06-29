#!/usr/bin/env python3
"""
calibrate_confidence.py — Find the best ML confidence for a new image.

Give it an annotated image + clean image + mask + model, and it tests
confidence from 0.50 to 0.95, showing match % at each level.
Tells you the best confidence to use.

Usage:
  python3 calibrate_confidence.py \
    --annotated annotated.tiff \
    --clean clean.tif \
    --mask mask.tif \
    --model model.pkl
"""

import argparse
import pickle
from pathlib import Path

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
from skimage.segmentation import watershed


def main():
    p = argparse.ArgumentParser(
        description="Find best ML confidence for a new image")
    p.add_argument("--annotated", required=True, help="Annotated image (with black dots)")
    p.add_argument("--clean", required=True, help="Clean version (no dots)")
    p.add_argument("--mask", required=True, help="Cellpose mask")
    p.add_argument("--model", required=True, help="ML model .pkl")
    p.add_argument("--detect_script", default=None,
                   help="Path to detect_foci_multiexposure.py")
    p.add_argument("--diff_threshold", type=float, default=15,
                   help="Threshold for detecting annotation dots")
    args = p.parse_args()

    ann_path = Path(args.annotated)
    clean_path = Path(args.clean)
    mask_path = Path(args.mask)

    # Step 1: find annotation dots using diff method
    print("[1/3] Detecting annotation dots...")
    ann = tiff.imread(str(ann_path))
    clean = tiff.imread(str(clean_path))
    mask = imread(str(mask_path)).astype(np.int32)
    if mask.ndim == 3:
        mask = mask.max(axis=0)

    if ann.ndim == 3:
        ann_g = ann[..., 1].astype(np.float32)
    else:
        ann_g = ann.astype(np.float32)
    if clean.ndim == 3:
        clean_g = clean[..., 1].astype(np.float32)
    else:
        clean_g = clean.astype(np.float32)

    H = min(ann_g.shape[0], clean_g.shape[0], mask.shape[0])
    W = min(ann_g.shape[1], clean_g.shape[1], mask.shape[1])
    ann_g = ann_g[:H, :W]
    clean_g = clean_g[:H, :W]
    mask = mask[:H, :W]

    diff = clean_g - ann_g
    dot_mask = (diff > args.diff_threshold) & (mask > 0)
    dot_mask = cv2.morphologyEx(
        dot_mask.astype(np.uint8) * 255,
        cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
    ) > 0

    if not dot_mask.any():
        print("No annotation dots found! Check images.")
        return

    dist = ndi.distance_transform_edt(dot_mask)
    coords = peak_local_max(dist, min_distance=3, labels=dot_mask)
    markers = np.zeros_like(dist, dtype=np.int32)
    for i, (y, x) in enumerate(coords, start=1):
        markers[y, x] = i
    if markers.max() > 0:
        comp = watershed(-dist, markers, mask=dot_mask)
    else:
        comp = ndi.label(dot_mask)[0]

    gt_count = 0
    for k in range(1, comp.max() + 1):
        yy, xx = np.where(comp == k)
        if 2 <= len(xx) <= 300:
            gt_count += 1

    print(f"  Found {gt_count} annotation dots")

    # Step 2: detect at multiple confidence levels
    print("\n[2/3] Testing confidence levels...")

    import subprocess
    if args.detect_script:
        script = Path(args.detect_script)
    else:
        script = Path.home() / 'Desktop/scripts for cell analysis/detect_foci_multiexposure.py'

    results = []
    best_match = 0
    best_conf = 0

    for conf in [0.50, 0.55, 0.60, 0.65, 0.67, 0.69, 0.70, 0.71, 0.73, 0.75, 0.77, 0.80, 0.85, 0.90, 0.95]:
        out_dir = Path(f'/tmp/calibrate_{conf}')
        out_dir.mkdir(parents=True, exist_ok=True)

        subprocess.run([
            'python3', str(script),
            '--images', str(clean_path),
            '--mask', str(mask_path),
            '--model', args.model,
            '--ml_confidence', str(conf),
            '--out', str(out_dir),
        ], capture_output=True)

        det_files = list(out_dir.glob('*per_cell*'))
        if det_files:
            det = pd.read_csv(det_files[0])
            ml_count = int(det['foci_count'].sum())
        else:
            ml_count = 0

        diff_count = ml_count - gt_count
        match = min(gt_count, ml_count) / max(gt_count, ml_count) * 100 if max(gt_count, ml_count) > 0 else 0

        direction = "OVER" if diff_count > 0 else "UNDER" if diff_count < 0 else "EXACT"
        results.append((conf, ml_count, diff_count, match, direction))

        if match > best_match:
            best_match = match
            best_conf = conf

        print(f"  conf={conf:.2f}: ML={ml_count}, Diff={diff_count:+d}, Match={match:.1f}% {direction}")

    # Step 3: summary
    print(f"\n[3/3] Results summary")
    print(f"  Your annotations: {gt_count} foci")
    print(f"  Best confidence:  {best_conf:.2f} ({best_match:.1f}% match)")
    print(f"\n  Use: --ml_confidence {best_conf}")

    # cleanup
    import shutil
    for conf, *_ in results:
        shutil.rmtree(f'/tmp/calibrate_{conf}', ignore_errors=True)


if __name__ == "__main__":
    main()
