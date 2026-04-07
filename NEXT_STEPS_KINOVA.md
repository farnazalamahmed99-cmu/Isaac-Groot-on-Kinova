# Next Steps: Fine-Tune GR00T for Kinova Arm

This guide walks you through fine-tuning GR00T on the **kinova-pick-place** dataset from HuggingFace.

---

## Step 1: Download the Dataset

```bash
cd /home/shiv/Isaac-GR00T

huggingface-cli download --repo-type dataset rdoshi21/kinova-pick-place \
    --local-dir ./demo_data/kinova-pick-place
```

**What this does:** Downloads ~2.85 GB of Kinova pick-and-place demonstrations (50 episodes, 8,396 frames).

---

## Step 2: Prepare the Dataset for GR00T

The kinova-pick-place dataset uses LeRobot v2 format but with different column/video key names. We need to add `modality.json` and ensure compatibility.

**2a. Run the prepare script** (copies modality.json, creates tasks.jsonl and episodes.jsonl):

```bash
python scripts/prepare_kinova_dataset.py --dataset-path demo_data/kinova-pick-place
```

This script:
- Copies `examples/Kinova/kinova_modality.json` → `demo_data/kinova-pick-place/meta/modality.json`
- Creates `meta/tasks.jsonl` with a generic pick-and-place task
- Creates `meta/episodes.jsonl` from parquet files (episode lengths)

**Note:** The kinova-pick-place dataset uses `state` and `actions` column names (not `observation.state`/`action`). The modality.json maps these via `original_key`.

---

## Step 3: Create the Modality Config

Create `examples/Kinova/kinova_config.py` - this tells GR00T how to interpret your Kinova's state and action space.

**Key settings for kinova-pick-place:**
- 11-DOF state/action (adjust if your dataset differs)
- Video keys: `wrist_image` → `wrist`, `top_image` → `front`
- Modality keys: `single_arm` (joints 0-9), `gripper` (joint 10)

---

## Step 4: Run Fine-Tuning

```bash
cd /home/shiv/Isaac-GR00T

export NUM_GPUS=1
CUDA_VISIBLE_DEVICES=0 python gr00t/experiment/launch_finetune.py \
    --base-model-path nvidia/GR00T-N1.6-3B \
    --dataset-path ./demo_data/kinova-pick-place \
    --embodiment-tag NEW_EMBODIMENT \
    --modality-config-path examples/Kinova/kinova_config.py \
    --num-gpus $NUM_GPUS \
    --output-dir ./kinova-checkpoints \
    --save-total-limit 3 \
    --save-steps 2000 \
    --max-steps 10000 \
    --global-batch-size 16 \
    --dataloader-num-workers 4
```

**If you run out of GPU memory (OOM):** Add `--no-tune-diffusion-model` or reduce `--global-batch-size` to 8.

**What this does:** Trains the model on your Kinova data. Checkpoints save to `./kinova-checkpoints/`.

---

## Step 5: Open-Loop Evaluation

Run the eval script (it loads the Kinova config automatically):

```bash
python examples/Kinova/run_eval.py \
  --dataset-path ./demo_data/kinova-pick-place \
  --model-path ./kinova-checkpoints/checkpoint-10000 \
  --traj-ids 0 1 2 \
  --action-horizon 16 \
  --steps 400
```

**What this does:** Runs the trained policy on episodes 0, 1, 2 and plots predicted vs. ground truth actions.

---

## Step 6: Deploy on Your Kinova Arm

**6a. Start the policy server** with your fine-tuned model:

```bash
python examples/Kinova/run_server.py \
  --model-path ./kinova-checkpoints/checkpoint-10000
```

The server listens on `tcp://0.0.0.0:5555` by default.

**6b. Create a client** that:
1. Connects to your Kinova (reads joint positions, camera images)
2. Sends observations to the server at `localhost:5555`
3. Receives actions and sends them to the robot

See `getting_started/examples/` for SO-100 client reference - you'll adapt it for Kinova's API.

---

## Summary Checklist

| Step | Command/Action | Status |
|------|----------------|--------|
| 1 | Download kinova-pick-place | ⬜ |
| 2 | Add modality.json, tasks.jsonl | ⬜ |
| 3 | Create kinova_config.py | ⬜ |
| 4 | Run launch_finetune.py | ⬜ |
| 5 | Run open_loop_eval.py | ⬜ |
| 6 | Deploy server + Kinova client | ⬜ |

---

## Troubleshooting

- **"No module named X"**: Ensure you're in the gr00t conda env: `conda activate gr00t`
- **Column name mismatch**: The kinova dataset may use `state`/`actions`. Run the prepare script or manually rename in parquet.
- **OOM during training**: Use `--global-batch-size 8` or `--no-tune-diffusion-model`
- **Video key not found**: Ensure modality.json maps `wrist_image`→`wrist`, `top_image`→`front` correctly
