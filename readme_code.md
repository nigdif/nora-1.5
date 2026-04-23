# NORA-1.5 Code Overview

This document summarizes the current repository structure, the recent training-script changes, and the end-to-end pipeline across preprocessing, finetuning, inference, and post-training.

## 1. Repository Layout

Top-level files and directories:

- `train.sh`
  Main launcher for finetuning with `accelerate`.
- `requirements.txt`
  Python dependencies for this repo.
- `README.md`
  Upstream project introduction and high-level usage notes.
- `inference/`
  Inference-time VLA model implementation.
- `training/lerobot/`
  LeRobot finetuning pipeline.
- `training/post_training/`
  Synthetic-data generation, labeling, VJEPA-based rollout scoring, and DPO post-training.
- `utils/`
  Dataset normalization/statistics helpers and dataset metadata helpers.
- `configs/`
  `accelerate` config files for single-GPU and 8-GPU runs.

Scanned code files:

- `inference/modelling_expert.py`
- `training/lerobot/train_lerobot.py`
- `training/post_training/modelling_expert_with_dpo.py`
- `training/post_training/train_dpo_nora.py`
- `training/post_training/generate_data.py`
- `training/post_training/label_generated_data.py`
- `training/post_training/vjepa2_train.py`
- `training/post_training/rlds_datasets/**/*.py`
- `utils/compute_norm_stats.py`
- `utils/normalize.py`
- `utils/generate_lerobot_meta_jsonl.py`

## 2. Core Model Structure

The main model class is `VLAWithExpert`, implemented in:

- `inference/modelling_expert.py`

Its structure is:

- `self.vlm`
  A `Qwen2_5_VLForConditionalGeneration` backbone.
- `self.action_expert`
  A smaller text-style expert model that attends to VLM KV states and predicts continuous actions.
- `self.action_in_proj`
  Projects action vectors into expert hidden space.
- `self.action_out_proj`
  Projects expert hidden states back into action space.
- `self.action_time_mlp_in` and `self.action_time_mlp_out`
  Time-conditioning MLPs for the action branch.

The important architectural consequence is:

- NORA is not only a base VLM.
- Finetuning can touch the VLM, the visual encoder, the action expert, and the action projection heads.
- If nothing is frozen, nearly the entire 4B-parameter model becomes trainable.

## 3. Current Finetuning Pipeline

Primary finetuning entry:

- `train.sh`
- `training/lerobot/train_lerobot.py`

### 3.1 Launch Path

`train.sh` does the following:

- Activates the `nora1_5` conda environment.
- Chooses an `accelerate` config:
  - `configs/accelerate_single_gpu_fp16.yaml`
  - `configs/accelerate_8gpu_fp16.yaml`
- Sets cache and dataset/output environment variables.
- Exposes training hyperparameters through env vars.
- Launches `training/lerobot/train_lerobot.py`.

### 3.2 Dataset Path

The LeRobot finetuning pipeline assumes:

- dataset root from `NORA_DATA_ROOT_DIR`
- normalization stats file `norm_stats.json` stored in the dataset directory

Main data loading is in:

- `load_and_prepare_dataset()` in `training/lerobot/train_lerobot.py`

This function:

- reads `LeRobotDatasetMetadata`
- maps custom dataset keys via `REMAP_KEY`
- renames `actions -> action` when needed
- slices actions/states into the 7-DoF control dimensions expected by NORA
- casts LeRobot v3 parquet image columns back to `datasets.Image`

### 3.3 Preprocessing Flow

The finetuning preprocessing path is:

1. Load a raw LeRobot example.
2. Apply `DeltaActions` transform if training data is in absolute action space.
3. Normalize the first 6 action dimensions using `norm_stats.json`.
4. Keep the last gripper dimension unnormalized.
5. Resize image to `224x224`.
6. Convert the continuous action chunk into FAST discrete tokens.
7. Convert FAST tokens into NORA VLM action tokens like `<robot_action_...>`.
8. Build a chat-style multimodal prompt for Qwen2.5-VL.
9. Build labels and `expert_attention` masks.

Main related functions:

- `DeltaActions`
- `normalize_action()`
- `resize_image()`
- `process_example()`
- `collate_fn()`

## 4. Recent Finetuning Changes

The main changes were made in:

- `training/lerobot/train_lerobot.py`
- `train.sh`
- `requirements.txt`

### 4.1 Training Strategy Change

The previous state effectively trained all parameters.

The current training strategy is:

- freeze the full model first
- apply LoRA only to the VLM language backbone
- keep the visual encoder frozen
- fully train `action_expert`
- fully train `action_in_proj`
- fully train `action_out_proj`
- fully train `action_time_mlp_*`

This is implemented in:

- `configure_trainable_parameters()` in `training/lerobot/train_lerobot.py`

### 4.2 LoRA Scope

LoRA is attached only to the VLM language backbone layers, not the visual encoder and not the action expert full weights.

Current LoRA target scope:

- `vlm.model.layers.*.self_attn.q_proj`
- `vlm.model.layers.*.self_attn.k_proj`
- `vlm.model.layers.*.self_attn.v_proj`
- `vlm.model.layers.*.self_attn.o_proj`
- `vlm.model.layers.*.mlp.gate_proj`
- `vlm.model.layers.*.mlp.up_proj`
- `vlm.model.layers.*.mlp.down_proj`

Current defaults:

- `r = 32`
- `alpha = 64`
- `dropout = 0.05`

These are configurable through:

- `NORA_LORA_RANK`
- `NORA_LORA_ALPHA`
- `NORA_LORA_DROPOUT`

### 4.3 Gradient Checkpointing

The finetuning script now enables gradient checkpointing on the VLM branch and disables cache usage where needed.

This reduces activation memory during training.

### 4.4 Optimizer Change

The optimizer was changed from full-parameter `AdamW` to:

- `bitsandbytes.optim.AdamW8bit`

Important behavior now:

- optimizer only sees parameters with `requires_grad=True`
- gradient clipping also only applies to trainable parameters

This is critical because the original OOM pattern happened during `optimizer.step()`, which strongly suggests optimizer state pressure rather than pure activation memory pressure.

### 4.5 Trainable Parameter Reporting

The training script now prints:

- total parameter count
- trainable parameter count
- grouped counts for:
  - `vlm_visual`
  - `vlm_lora`
  - `action_expert`
  - `action_heads`
  - `other`

This makes it easy to verify that the full model is no longer accidentally trainable.

### 4.6 Restored Training Hyperparameters

Some training parameters had previously been reduced aggressively.

The current defaults are now restored to more reasonable values and exposed via env vars in `train.sh`:

- `NORA_PER_DEVICE_BATCH_SIZE=4`
- `NORA_GRADIENT_ACCUMULATION_STEPS=4`
- `NORA_LEARNING_RATE=2e-5`
- `NORA_NUM_WORKERS=8`

Additional configurable values in the Python config:

- `NORA_NUM_WARMUP_STEPS`
- `NORA_MAX_TRAIN_STEPS`
- `NORA_CHECKPOINT_SAVE_FREQUENCY`
- `NORA_LOGGING_FREQUENCY`
- `NORA_GRADIENT_CLIPPING`

### 4.7 Dependency Updates

Added to `requirements.txt`:

- `peft`
- `bitsandbytes`

These are required for the new LoRA and 8-bit optimizer setup.

## 5. Finetuning Control Flow

The current finetuning execution path is:

1. `bash train.sh single` or `bash train.sh 8gpu`
2. `train.sh` exports training env vars and cache paths
3. `accelerate launch ... training/lerobot/train_lerobot.py`
4. `TrainingConfig` reads env vars
5. `load_model_and_processor()` loads:
   - processor
   - `declare-lab/nora-1.5`
   - `declare-lab/nora-long`
   - FAST tokenizer
6. `configure_trainable_parameters()` applies freezing + LoRA + action-branch unfreezing
7. dataset and normalization stats are loaded
8. `DataLoader` builds multimodal batches with action tokens and attention masks
9. forward pass computes:
   - `vlm_loss`
   - `expert_loss`
   - `combined_loss`
10. `AdamW8bit` updates only the trainable subset
11. checkpoints are saved through `accelerate.save_state()`

## 6. Inference Pipeline

Main inference implementation:

- `inference/modelling_expert.py`

High-level inference flow:

1. Load `VLAWithExpert.from_pretrained(...)`
2. Build multimodal prompt from image and instruction
3. Run the VLM branch to produce token/action-conditioned hidden states
4. Feed expert branch with action/time embeddings and VLM KV cache
5. Decode either:
   - discrete FAST action tokens
   - continuous expert action outputs

The repo README emphasizes that both discrete FAST-token actions and continuous action-expert outputs are supported, depending on the downstream environment.

## 7. Normalization and Dataset Utilities

### 7.1 `utils/compute_norm_stats.py`

Purpose:

- compute dataset normalization stats for a LeRobot dataset
- optionally apply delta-action transform before computing stats
- write `norm_stats.json` either locally or upload it to a dataset repo

Important current behavior:

- slices actions/states down to the 7 NORA action dimensions
- renames `actions -> action` when needed
- drops image columns before stats computation to avoid tensorization issues in some LeRobot v3 datasets

This script is part of the required setup before finetuning on a new dataset.

### 7.2 `utils/normalize.py`

Purpose:

- maintains running statistics
- serializes and saves normalization outputs

### 7.3 `utils/generate_lerobot_meta_jsonl.py`

Purpose:

- helper for generating metadata files for LeRobot-style datasets

## 8. Post-Training Pipeline

Main folder:

- `training/post_training/`

This area is separate from the standard LeRobot finetuning flow and is intended for preference-based post-training.

### 8.1 Stage Overview

The post-training README describes this sequence:

1. Generate synthetic trajectories
2. Label them with rollout/world-model signals
3. Run DPO training

### 8.2 Key Scripts

- `training/post_training/generate_data.py`
  Generates synthetic trajectory/action candidates.
- `training/post_training/label_generated_data.py`
  Scores or labels generated trajectories.
- `training/post_training/vjepa2_train.py`
  Trains the VJEPA2-AC world model used for rollout prediction/scoring.
- `training/post_training/train_dpo_nora.py`
  Runs DPO-style training on labeled preference data.
- `training/post_training/modelling_expert_with_dpo.py`
  DPO-specific expert model implementation.

### 8.3 DPO Training Flow

`train_dpo_nora.py`:

- loads a labeled dataset from disk
- constructs chosen/rejected action pairs
- builds VLM prompt batches
- duplicates action batches into chosen/rejected pairs
- loads `declare-lab/nora-1.5-libero`
- creates a frozen reference expert branch:
  - `ref_action_expert`
  - `ref_action_out_proj`
- optimizes the main model against the preference objective

Important note:

- the DPO script freezes the reference expert, not the main VLM by default
- it still uses full `AdamW(model.parameters(), ...)`
- it has not yet been refactored to follow the new LoRA + frozen-ViT finetuning strategy

## 9. RLDS / OXE Support

The directory:

- `training/post_training/rlds_datasets/`

contains RLDS/OXE dataset utilities used by the post-training and synthetic-data pipeline.

This includes:

- dataset wrappers
- observation transforms
- trajectory transforms
- OXE configs and mixtures
- utility helpers for data relabeling and augmentation

This is mainly relevant when reproducing synthetic-data generation or world-model-based preference learning, not for the standard LeRobot finetune path.

## 10. Current Practical Recommendations

For the current repo state, the recommended path for custom-robot finetuning is:

1. Prepare a LeRobot dataset with the expected columns.
2. Compute `norm_stats.json` with `utils/compute_norm_stats.py`.
3. Adjust `REMAP_KEY` and action/state indices in `training/lerobot/train_lerobot.py` if your dataset schema differs.
4. Launch training via `train.sh`.
5. Confirm the printed trainable parameter summary before committing to a long run.

Recommended first run:

- keep ViT frozen
- keep current LoRA defaults
- keep action branch fully trainable
- only revisit partial ViT unfreezing if the losses clearly stall

## 11. Files Most Likely to Need Further Editing

If you continue adapting this repo for your own robot setup, the most likely files to touch are:

- `training/lerobot/train_lerobot.py`
  Main finetuning logic, dataset mapping, LoRA settings, optimizer behavior.
- `train.sh`
  Runtime hyperparameters and launcher defaults.
- `utils/compute_norm_stats.py`
  Dataset-specific normalization preprocessing.
- `inference/modelling_expert.py`
  If you need to change inference behavior, action decoding, or model-loading behavior.
- `training/post_training/train_dpo_nora.py`
  If you want the DPO pipeline to follow the same memory-efficient finetuning strategy.

## 12. Summary

The repo now has a clearer and safer finetuning path:

- base architecture remains `Qwen2.5-VL + action expert`
- standard finetuning now avoids full-model training
- visual encoder is frozen
- LLM language backbone is adapted with LoRA
- action branch remains fully trainable
- optimizer memory use is reduced with 8-bit AdamW
- launcher defaults are exposed through `train.sh`

This should make NORA-1.5 much more practical to finetune on custom LeRobot datasets without immediately hitting optimizer-state OOM.
