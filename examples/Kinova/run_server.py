#!/usr/bin/env python
"""Run GR00T policy server for Kinova fine-tuned model.

Loads the Kinova modality config first, then starts the server.

Usage:
    python examples/Kinova/run_server.py \
        --model-path kinova-checkpoints/checkpoint-10000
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

# Run server
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.eval.run_gr00t_server import main, ServerConfig
import tyro

if __name__ == "__main__":
    config = tyro.cli(ServerConfig)
    config.embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    main(config)
