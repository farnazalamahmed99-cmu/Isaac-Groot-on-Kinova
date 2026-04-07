#!/usr/bin/env python
"""Run open-loop evaluation for Kinova fine-tuned model.

Loads the Kinova modality config first, then runs evaluation.

Usage:
    python examples/Kinova/run_eval.py \
        --dataset-path demo_data/kinova-pick-place \
        --model-path kinova-checkpoints/checkpoint-10000 \
        --traj-ids 0 1 2
"""

import sys
from pathlib import Path

# Add repo root to path
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root))

# Load modality config (registers NEW_EMBODIMENT)
import importlib.util
config_path = Path(__file__).parent / "kinova_config.py"
spec = importlib.util.spec_from_file_location("kinova_config", config_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# Run evaluation
from gr00t.eval.open_loop_eval import main, ArgsConfig
import tyro

if __name__ == "__main__":
    from gr00t.data.embodiment_tags import EmbodimentTag

    args = tyro.cli(ArgsConfig)
    # Ensure NEW_EMBODIMENT for Kinova
    args.embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    if args.modality_keys is None:
        args.modality_keys = ["single_arm", "gripper"]
    main(args)
