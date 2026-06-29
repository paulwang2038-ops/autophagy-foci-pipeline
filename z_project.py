#!/usr/bin/env python3
"""
z_project.py — Max Z-projection from selected slices of a TIFF stack.

Usage:
  python3 z_project.py --input stack.tif --z_start 6 --z_end 31
  python3 z_project.py --input_dir ~/folder/ --z_start 6 --z_end 31
"""

import argparse
from pathlib import Path
import numpy as np
import tifffile as tiff


def z_project(input_path, z_start, z_end, output_path=None):
    print(f"[INFO] Reading: {input_path.name}")
    img = tiff.imread(str(input_path))
    print(f"  Raw shape: {img.shape}, dtype: {img.dtype}")

    # Detect layout and rearrange to (Z, Y, X, C) or (Z, Y, X)
    if img.ndim == 3:
        # could be (Z, Y, X) grayscale or (Y, X, C) single slice
        if img.shape[-1] in (3, 4) and img.shape[0] > 4:
            # (Y, X, C) — single slice, nothing to project
            print(f"  Single RGB slice, nothing to project")
            return
        # (Z, Y, X) grayscale stack
        n_slices = img.shape[0]
        print(f"  Grayscale stack: {n_slices} Z slices")

    elif img.ndim == 4:
        if img.shape[-1] in (3, 4):
            # (Z, Y, X, C) — already correct
            n_slices = img.shape[0]
            print(f"  RGB stack (Z,Y,X,C): {n_slices} Z slices, {img.shape[-1]} channels")
        elif img.shape[1] in (3, 4) and img.shape[1] < img.shape[2]:
            # (Z, C, Y, X) — need to rearrange to (Z, Y, X, C)
            n_slices = img.shape[0]
            n_ch = img.shape[1]
            print(f"  RGB stack (Z,C,Y,X): {n_slices} Z slices, {n_ch} channels — rearranging")
            img = np.moveaxis(img, 1, -1)  # (Z, C, Y, X) -> (Z, Y, X, C)
            print(f"  Rearranged to: {img.shape}")
        else:
            n_slices = img.shape[0]
            print(f"  4D stack, assuming first axis is Z: {n_slices} slices")

    elif img.ndim == 5:
        # (Z, C, 1, Y, X) or similar — squeeze and retry
        img = img.squeeze()
        print(f"  Squeezed to: {img.shape}")
        if img.ndim == 4 and img.shape[1] in (3, 4):
            n_slices = img.shape[0]
            img = np.moveaxis(img, 1, -1)
        else:
            n_slices = img.shape[0]
    else:
        n_slices = img.shape[0]
        print(f"  {img.ndim}D, using first axis as Z")

    # convert to 0-indexed
    z0 = max(0, z_start - 1)
    z1 = min(n_slices, z_end)

    if z0 >= z1:
        print(f"  [ERROR] Invalid range: z{z_start}–z{z_end} (stack has {n_slices} slices)")
        return

    print(f"  Projecting slices {z_start}–{z_end} (indices {z0}–{z1-1})")

    sub = img[z0:z1]
    projected = sub.max(axis=0)
    print(f"  Output shape: {projected.shape}")

    if output_path is None:
        stem = input_path.stem
        suffix = f"_ZMAX_z{z_start}to{z_end}"
        output_path = input_path.parent / f"{stem}{suffix}.tif"

    # save with correct photometric
    if projected.ndim == 3 and projected.shape[-1] in (3, 4):
        tiff.imwrite(str(output_path), projected, photometric="rgb")
        print(f"  Saved RGB: {output_path.name}")
    else:
        tiff.imwrite(str(output_path), projected)
        print(f"  Saved: {output_path.name}")

    return output_path


def main():
    p = argparse.ArgumentParser(description="Max Z-projection from TIFF stack")
    p.add_argument("--input", default=None, help="Single TIFF stack")
    p.add_argument("--input_dir", default=None, help="Folder of TIFF stacks")
    p.add_argument("--z_start", type=int, required=True, help="First slice (1-based)")
    p.add_argument("--z_end", type=int, required=True, help="Last slice (1-based, inclusive)")
    p.add_argument("--output", default=None, help="Output path (single file mode)")

    args = p.parse_args()

    if args.input:
        inp = Path(args.input)
        if not inp.exists():
            print(f"[ERROR] Not found: {inp}")
            return
        out = Path(args.output) if args.output else None
        z_project(inp, args.z_start, args.z_end, out)

    elif args.input_dir:
        d = Path(args.input_dir)
        tiffs = sorted([f for f in d.iterdir()
                        if f.suffix.lower() in ('.tif', '.tiff')
                        and 'ZMAX' not in f.name])
        if not tiffs:
            print(f"[ERROR] No TIFFs found in {d}")
            return
        for f in tiffs:
            z_project(f, args.z_start, args.z_end)
    else:
        print("[ERROR] Provide --input or --input_dir")


if __name__ == "__main__":
    main()
