#!/usr/bin/env python3
"""
Convert a grayscale image into a normalized contamination .npz file.

The output array is normalized to [0, 1] using min/max scaling and saved
under the specified data key (default: "contamination").
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def load_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    arr = np.array(img, dtype=np.float32)
    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val > min_val:
        arr = (arr - min_val) / (max_val - min_val)
    else:
        arr = np.zeros_like(arr)
    return arr.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a PNG/JPG map to a normalized contamination .npz file."
    )
    parser.add_argument("image_path", help="Path to input image (png/jpg).")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output .npz path (default: same name as input).",
    )
    parser.add_argument(
        "--data-key",
        default="contamination",
        help="Key name for the contamination array in the .npz file.",
    )
    parser.add_argument(
        "--no-time-dim",
        action="store_true",
        help="Save as (H, W) instead of (1, H, W).",
    )

    args = parser.parse_args()

    image_path = Path(args.image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_path = Path(args.output) if args.output else image_path.with_suffix(".npz")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = load_image(image_path)
    if not args.no_time_dim:
        data = data[None, ...]

    np.savez_compressed(output_path, **{args.data_key: data})
    print(
        f"Saved {output_path} with key '{args.data_key}' and shape {data.shape}"
    )


if __name__ == "__main__":
    main()
