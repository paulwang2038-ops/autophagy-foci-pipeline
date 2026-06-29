#!/usr/bin/env python3
"""
make_contrast.py — Create a bright/contrast-enhanced version of a TIFF.

Usage:
  python3 make_contrast.py --input image.tif --output image_BRIGHT_CONTRAST.tif
"""

import argparse
import numpy as np
import cv2
import tifffile as tiff
from skimage.io import imread


def to_gray(img):
    """Convert to grayscale. Works with any fluorescence color."""
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[-1] in (3, 4):
        return img[..., :3].max(axis=-1).astype(np.float32)
    elif img.ndim > 2:
        return img.max(axis=0).astype(np.float32)
    return img.astype(np.float32)


def make_contrast(img, pmin=1.0, pmax=99.5, clahe_clip=2.0, gamma=0.6):
    """Percentile stretch + CLAHE + gamma correction."""
    gray = to_gray(img)

    lo = np.percentile(gray, pmin)
    hi = np.percentile(gray, pmax)
    if hi <= lo + 1e-6:
        normed = np.zeros_like(gray)
    else:
        normed = np.clip((gray - lo) / (hi - lo), 0, 1)

    # gamma correction (< 1 brightens)
    normed = np.power(normed, gamma)

    g8 = (normed * 255).astype(np.uint8)

    # CLAHE for local contrast
    if clahe_clip > 0:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        g8 = clahe.apply(g8)

    # convert to RGB for saving
    rgb = cv2.cvtColor(g8, cv2.COLOR_GRAY2RGB)
    return rgb


def main():
    p = argparse.ArgumentParser(description="Create contrast-enhanced TIFF")
    p.add_argument("--input", required=True, help="Input TIFF image")
    p.add_argument("--output", default=None, help="Output path (default: adds _BRIGHT_CONTRAST)")
    p.add_argument("--pmin", type=float, default=1.0, help="Low percentile for stretch")
    p.add_argument("--pmax", type=float, default=99.5, help="High percentile for stretch")
    p.add_argument("--clahe_clip", type=float, default=2.0, help="CLAHE clip limit (0=disable)")
    p.add_argument("--gamma", type=float, default=0.6, help="Gamma (<1 brightens)")

    args = p.parse_args()

    from pathlib import Path
    inp = Path(args.input)
    if not inp.exists():
        print(f"[ERROR] File not found: {inp}")
        return

    if args.output:
        out = Path(args.output)
    else:
        out = inp.parent / f"{inp.stem}_BRIGHT_CONTRAST.tif"

    print(f"[INFO] Reading: {inp.name}")
    img = imread(str(inp))
    print(f"  Shape: {img.shape}, dtype: {img.dtype}")

    rgb = make_contrast(img, args.pmin, args.pmax, args.clahe_clip, args.gamma)
    tiff.imwrite(str(out), rgb, photometric="rgb")
    print(f"[DONE] Saved: {out}")


if __name__ == "__main__":
    main()
