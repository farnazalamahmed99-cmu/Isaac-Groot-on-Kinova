#!/usr/bin/env python
"""Prepare kinova-pick-place dataset for GR00T fine-tuning.

Copies modality.json and creates tasks.jsonl. Run this after downloading the dataset.

Usage:
    python scripts/prepare_kinova_dataset.py --dataset-path demo_data/kinova-pick-place
"""

import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", type=str, required=True)
    parser.add_argument(
        "--variant",
        type=str,
        default="auto",
        choices=["auto", "pick-place", "basket2"],
        help="Dataset variant: pick-place (11 dims), basket2 (8 dims), or auto-detect",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    meta_dir = dataset_path / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # Choose modality.json based on variant
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    kinova_dir = repo_root / "examples" / "Kinova"

    if args.variant == "auto":
        info_path = dataset_path / "meta" / "info.json"
        if info_path.exists():
            import json
            with open(info_path) as f:
                info = json.load(f)
            state_shape = info.get("features", {}).get("state", {}).get("shape", [0])[0]
            if state_shape == 8:
                args.variant = "basket2"
            else:
                args.variant = "pick-place"
        else:
            args.variant = "pick-place"

    if args.variant == "basket2":
        src_modality = kinova_dir / "kinova_basket2_modality.json"
    else:
        src_modality = kinova_dir / "kinova_modality.json"

    dst_modality = meta_dir / "modality.json"

    if src_modality.exists():
        shutil.copy(src_modality, dst_modality)
        print(f"Copied modality.json to {dst_modality}")
    else:
        print(f"Warning: {src_modality} not found. Create modality.json manually.")

    # Create tasks.jsonl (required for language annotations)
    tasks_file = meta_dir / "tasks.jsonl"
    if not tasks_file.exists():
        with open(tasks_file, "w") as f:
            f.write('{"task_index": 0, "task": "pick up the object and place it in the target location"}\n')
        print(f"Created {tasks_file}")
    else:
        print(f"tasks.jsonl already exists: {tasks_file}")

    # Create episodes.jsonl if missing (required by GR00T loader)
    episodes_file = meta_dir / "episodes.jsonl"
    if not episodes_file.exists():
        try:
            import pandas as pd
            data_dir = dataset_path / "data" / "chunk-000"
            if data_dir.exists():
                parquet_files = sorted(data_dir.glob("episode_*.parquet"))
                with open(episodes_file, "w") as f:
                    for i, pf in enumerate(parquet_files):
                        df = pd.read_parquet(pf)
                        length = len(df)
                        f.write(f'{{"episode_index": {i}, "tasks": [0], "length": {length}}}\n')
                print(f"Created {episodes_file} with {len(parquet_files)} episodes")
            else:
                print("Warning: data/chunk-000 not found. Create episodes.jsonl manually.")
        except Exception as e:
            print(f"Warning: Could not create episodes.jsonl: {e}")

    print("\nDone! Next: run stats generation and fine-tuning.")
    print("  python -m gr00t.data.stats <dataset_path> NEW_EMBODIMENT")
    print("  (Requires kinova_config.py to be loaded first)")


if __name__ == "__main__":
    main()
