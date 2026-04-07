#!/usr/bin/env python
"""Extract images from parquet files and save as MP4 videos for GR00T.

The kinova-basket2 dataset stores images inside parquet files, but GR00T
expects separate MP4 files. This script converts the format.

Usage:
    python scripts/parquet_to_videos.py --dataset-path demo_data/kinova-basket2
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def extract_frames_from_parquet(parquet_path: Path, image_column: str):
    """Extract image frames from a parquet file."""
    df = pd.read_parquet(parquet_path)
    if image_column not in df.columns:
        raise ValueError(f"Column {image_column} not found. Available: {list(df.columns)}")

    frames = []
    for i in range(len(df)):
        img = df[image_column].iloc[i]
        # Handle various formats: numpy array, PIL Image, dict with bytes
        if isinstance(img, dict) and "bytes" in img:
            arr = np.frombuffer(img["bytes"], dtype=np.uint8)
            arr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif hasattr(img, "convert"):
            arr = np.array(img.convert("RGB"))
        elif hasattr(img, "__array__"):
            arr = np.array(img)
        else:
            arr = np.asarray(img)

        if arr is None or arr.size == 0:
            continue
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = (arr * 255).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)
        if len(arr.shape) == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        elif arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        frames.append(arr)
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=str, required=True)
    parser.add_argument("--image-column", type=str, default="kinova_wrist_image")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    data_dir = dataset_path / "data" / "chunk-000"
    video_dir = dataset_path / "videos" / "chunk-000" / args.image_column
    video_dir.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(data_dir.glob("episode_*.parquet"))
    if not parquet_files:
        print(f"No parquet files found in {data_dir}")
        return

    # Load fps from info.json if available
    info_path = dataset_path / "meta" / "info.json"
    if info_path.exists():
        import json
        with open(info_path) as f:
            info = json.load(f)
        args.fps = info.get("fps", args.fps)

    print(f"Converting {len(parquet_files)} episodes to MP4...")
    print(f"Output: {video_dir}")
    print(f"FPS: {args.fps}")

    for parquet_path in tqdm(parquet_files):
        episode_num = int(parquet_path.stem.split("_")[-1])
        output_path = video_dir / f"episode_{episode_num:06d}.mp4"

        if output_path.exists():
            continue

        try:
            frames = extract_frames_from_parquet(parquet_path, args.image_column)
            if not frames:
                print(f"  No frames in {parquet_path.name}")
                continue

            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, args.fps, (w, h))

            for frame in frames:
                writer.write(frame)
            writer.release()

        except Exception as e:
            print(f"  Error processing {parquet_path.name}: {e}")

    print("Done! Videos saved to", video_dir)


if __name__ == "__main__":
    main()
