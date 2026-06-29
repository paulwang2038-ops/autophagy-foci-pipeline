#!/usr/bin/env python3
"""
batch_detect_foci.py — Run foci detection on all images in a folder,
automatically selecting the right model and confidence per image.

Configure model/confidence rules in the RULES section below.
"""

import argparse
import subprocess
from pathlib import Path


# ===================================================================
#  RULES: map image name patterns to model + confidence
#  First matching rule wins.
# ===================================================================

def get_model_config(image_name, model_dir, conf_bright, conf_normal, conf_dark):
    """Return (model_path, confidence) based on image brightness type."""
    name = image_name.lower()
    model_dir = Path(model_dir)

    # Dark images (p90, p995)
    if 'p90' in name or 'p995' in name or 'p99' in name:
        return str(model_dir / 'foci_model_dark.pkl'), conf_dark

    # Bright/midtone images
    if 'bright' in name or 'midtone' in name:
        return str(model_dir / 'foci_model_bright.pkl'), conf_bright

    # Normal/p70/p80
    return str(model_dir / 'foci_model_normal.pkl'), conf_normal


def main():
    p = argparse.ArgumentParser(
        description="Batch foci detection with auto model/confidence selection")
    p.add_argument("--image_dir", required=True,
                   help="Folder with ZMAX GREENRGB images")
    p.add_argument("--mask_dir", required=True,
                   help="Folder with cellpose masks")
    p.add_argument("--model_dir", default=None,
                   help="Folder with .pkl models (default: ~/Desktop/ML)")
    p.add_argument("--out", required=True,
                   help="Output directory")
    p.add_argument("--detect_script", default=None,
                   help="Path to detect_foci_multiexposure.py")
    p.add_argument("--mask_suffix", default="_z17_GREENRGB_cp_masks.tif",
                   help="Suffix pattern to find masks")
    p.add_argument("--conf_bright", type=float, default=0.70,
                   help="ML confidence for bright images")
    p.add_argument("--conf_normal", type=float, default=0.70,
                   help="ML confidence for normal/p70/p80 images")
    p.add_argument("--conf_dark", type=float, default=0.69,
                   help="ML confidence for dark (p90/p995) images")

    args = p.parse_args()

    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)
    model_dir = Path(args.model_dir).expanduser() if args.model_dir else Path.home() / 'Desktop/ML'
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.detect_script:
        script = Path(args.detect_script)
    else:
        script = Path.home() / 'Desktop/scripts for cell analysis/detect_foci_multiexposure.py'

    # find all detection images (ZMAX GREENRGB, not masks)
    images = sorted([
        f for f in image_dir.glob('*.tif')
        if 'GREENRGB' in f.name
        and 'cp_masks' not in f.name
        and 'z17' not in f.name
    ])

    if not images:
        print("[ERROR] No GREENRGB images found")
        return

    print(f"Found {len(images)} images")
    print(f"Models in: {model_dir}")
    print(f"Confidence: bright={args.conf_bright}, normal={args.conf_normal}, dark={args.conf_dark}")
    print()

    # group images by base stem (everything before _ZMAX)
    groups = {}
    for img in images:
        # extract base: e.g. 3814_24h0315 from 3814_24h0315_ZMAX_z6to31_bright_GREENRGB.tif
        parts = img.stem.split('_ZMAX_')
        if len(parts) >= 2:
            base = parts[0]
        else:
            base = img.stem
        if base not in groups:
            groups[base] = {}

        # categorize by brightness
        name_lower = img.name.lower()
        if 'p90' in name_lower or 'p995' in name_lower or 'p99' in name_lower:
            cat = 'dark'
        elif 'bright' in name_lower or 'midtone' in name_lower:
            cat = 'bright'
        else:
            cat = 'normal'

        if cat not in groups[base]:
            groups[base][cat] = []
        groups[base][cat].append(img)

    # process each base stem
    for base in sorted(groups.keys()):
        print(f"\n{'='*60}")
        print(f"  {base}")
        print(f"{'='*60}")

        # find mask
        mask = None
        for suffix in [
            f"{base}_z17_GREENRGB_cp_masks.tif",
            f"{base}_rawstack_cp_masks.tif",
        ]:
            candidate = mask_dir / suffix
            if candidate.exists():
                mask = candidate
                break

        if mask is None:
            # try partial match
            for f in mask_dir.glob(f"{base}*cp_masks*"):
                mask = f
                break

        if mask is None:
            print(f"  [SKIP] No mask found for {base}")
            continue

        print(f"  Mask: {mask.name}")

        # run each brightness category with its model
        for cat in ['bright', 'normal', 'dark']:
            if cat not in groups[base]:
                continue

            imgs = groups[base][cat]
            model_path, confidence = get_model_config(
                imgs[0].name, model_dir,
                args.conf_bright, args.conf_normal, args.conf_dark)

            if not Path(model_path).exists():
                print(f"  [SKIP] Model not found: {model_path}")
                continue

            img_paths = [str(f) for f in imgs]
            cat_out = out_dir / f"{base}_{cat}"

            print(f"\n  [{cat.upper()}] {len(imgs)} images, model={Path(model_path).name}, confidence={confidence}")
            for im in imgs:
                print(f"    {im.name}")

            cmd = [
                'python3', str(script),
                '--images'] + img_paths + [
                '--mask', str(mask),
                '--model', model_path,
                '--ml_confidence', str(confidence),
                '--out', str(cat_out),
            ]
            subprocess.run(cmd)

    # ---- MERGE: take max foci per cell across all categories ----
    print(f"\n{'='*60}")
    print("MERGING: max foci per cell across all brightness levels")
    print(f"{'='*60}")

    import pandas as pd
    import numpy as np
    import cv2
    from skimage.measure import regionprops
    from skimage.segmentation import find_boundaries
    from skimage.io import imread

    for base in sorted(groups.keys()):
        dfs = []
        det_dfs = []

        for cat in ['bright', 'normal', 'dark']:
            cat_dir = out_dir / f"{base}_{cat}"
            if not cat_dir.exists():
                continue
            for pc_file in cat_dir.glob('*per_cell*'):
                pc = pd.read_csv(pc_file)
                pc['model'] = cat
                dfs.append(pc)
            for det_file in cat_dir.glob('*detections*'):
                det = pd.read_csv(det_file)
                det['model'] = cat
                det_dfs.append(det)

        if not dfs:
            continue

        all_pc = pd.concat(dfs, ignore_index=True)
        all_det = pd.concat(det_dfs, ignore_index=True) if det_dfs else pd.DataFrame()

        # max foci per cell
        best = all_pc.loc[all_pc.groupby('cell_id')['foci_count'].idxmax()]

        # get detections from winning model per cell
        final_dets = []
        for _, row in best.iterrows():
            cid = row['cell_id']
            model = row['model']
            if not all_det.empty:
                cell_dets = all_det[(all_det['cell_id'] == cid) & (all_det['model'] == model)]
                final_dets.append(cell_dets)
        final_det = pd.concat(final_dets, ignore_index=True) if final_dets else pd.DataFrame()

        # save merged
        merged_dir = out_dir / f"{base}_merged"
        merged_dir.mkdir(exist_ok=True)
        best.to_csv(merged_dir / f'{base}_foci_per_cell_merged.csv', index=False)
        final_det.to_csv(merged_dir / f'{base}_foci_detections_merged.csv', index=False)

        total = int(best['foci_count'].sum())
        cells_with = int((best['foci_count'] > 0).sum())
        print(f"\n  {base}: {total} foci in {cells_with} cells")
        if not best[best.foci_count > 0].empty:
            wins = best[best.foci_count > 0]['model'].value_counts()
            for m, c in wins.items():
                print(f"    {m}: best for {c} cells")

        # QC overlay on normal image (or first available)
        overlay_img = None
        for cat in ['normal', 'bright', 'dark']:
            if cat in groups[base]:
                overlay_img = groups[base][cat][0]
                break
        if overlay_img is None:
            continue

        # find mask
        mask = None
        for suffix in [f"{base}_z17_GREENRGB_cp_masks.tif", f"{base}_rawstack_cp_masks.tif"]:
            candidate = mask_dir / suffix
            if candidate.exists():
                mask = candidate
                break
        if mask is None:
            for f in mask_dir.glob(f"{base}*cp_masks*"):
                mask = f
                break
        if mask is None:
            continue

        img = imread(str(overlay_img))
        gray = img[..., :3].max(axis=-1).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
        lo, hi = np.percentile(gray, [1, 99.5])
        norm = np.clip((gray - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(gray)
        g8 = (norm * 255).astype(np.uint8)
        overlay = cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)

        mask_data = imread(str(mask)).astype(np.int32)
        if mask_data.ndim == 3:
            mask_data = mask_data.max(axis=0)
        mask_data = mask_data[:overlay.shape[0], :overlay.shape[1]]
        bounds = find_boundaries(mask_data, mode='inner')
        overlay[bounds] = (overlay[bounds].astype(np.float32) * 0.5 +
                           np.array([200, 200, 0], dtype=np.float32) * 0.5).astype(np.uint8)

        colors = {'bright': (0, 0, 255), 'normal': (0, 255, 0), 'dark': (255, 255, 0)}
        if not final_det.empty:
            for row in final_det.itertuples():
                cx, cy = int(round(row.x)), int(round(row.y))
                color = colors.get(row.model, (0, 255, 255))
                cv2.circle(overlay, (cx, cy), 4, color, 1, cv2.LINE_AA)
                arm = 2
                cv2.line(overlay, (cx - arm, cy), (cx + arm, cy), (0, 0, 255), 1, cv2.LINE_AA)
                cv2.line(overlay, (cx, cy - arm), (cx, cy + arm), (0, 0, 255), 1, cv2.LINE_AA)

        props_map = {p.label: p.centroid for p in regionprops(mask_data)}
        for _, row in best[best.foci_count > 0].iterrows():
            cid = int(row['cell_id'])
            centroid = props_map.get(cid)
            if centroid is None:
                continue
            ty, tx = int(centroid[0]), int(centroid[1])
            text = str(int(row['foci_count']))
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(text, font, 0.45, 1)
            cv2.rectangle(overlay, (tx - 1, ty - th - 2), (tx + tw + 1, ty + 2), (0, 0, 0), -1)
            cv2.putText(overlay, text, (tx, ty), font, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        cv2.imwrite(str(merged_dir / f'{base}_foci_overlay_merged.png'), overlay)
        print(f"  Overlay: {merged_dir / f'{base}_foci_overlay_merged.png'}")

    print("\n[DONE]")


if __name__ == "__main__":
    main()
