import os
import json
import logging
import io
from pathlib import Path

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from typing import List, Dict, Any, Callable, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image as PILImage
from torchvision.transforms import ToTensor

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from transformers import AutoProcessor, PreTrainedTokenizerBase, Qwen2_5_VLForConditionalGeneration
from transformers import SchedulerType, get_scheduler
from qwen_vl_utils import process_vision_info
import numpy as np
from tqdm import tqdm
import wandb
from inference.modelling_expert import VLAWithExpert
logger = get_logger(__name__)
import os
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.configs.types import  NormalizationMode, PolicyFeature
from lerobot.policies.normalize import (
    Normalize,
   
)
from typing import Sequence,runtime_checkable,Protocol
import dataclasses

set_seed(42)


def get_env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value


def get_env_optional_str(name: str) -> Optional[str]:
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    return value


def get_env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def get_env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return float(value)


def is_local_hf_source(path_or_id: str) -> bool:
    return os.path.isdir(path_or_id)


_DEFAULT_LOCAL_DATASET = (
    "/mnt/nas/linyumin/datasets/lerobot/desk_basket_place/basket_place_merged_v3"
)


def resolve_lerobot_root(data_root_dir: str) -> tuple[str, Optional[Path]]:
    """Hub repo id vs local folder: local must pass root= so offline training does not call HF API."""
    expanded = os.path.expanduser(data_root_dir)
    p = Path(expanded).resolve()
    if p.is_dir() and (p / "meta" / "info.json").is_file():
        return p.name, p
    return expanded, None


def safe_hf_transform_to_torch(items_dict: dict):
    """LeRobot-compatible transform that skips dict values (e.g. image {'bytes','path'})."""
    to_tensor = ToTensor()
    for key in items_dict:
        first_item = items_dict[key][0]
        if isinstance(first_item, PILImage.Image):
            items_dict[key] = [to_tensor(img) for img in items_dict[key]]
        elif first_item is None:
            pass
        elif isinstance(first_item, dict):
            # Keep nested dict objects as-is; resize_image() handles image dicts.
            pass
        else:
            items_dict[key] = [x if isinstance(x, str) else torch.tensor(x) for x in items_dict[key]]
    return items_dict


def stats_with_canonical_action(stats: dict) -> dict:
    """LeRobot aggregate stats may key the action vector as 'actions'; Normalize expects 'action'."""
    out = dict(stats)
    if "action" in out:
        return out
    if "actions" in out:
        out["action"] = out["actions"]
        return out
    raise KeyError(
        "Dataset stats have no 'action' or 'actions' key. Check meta/stats and REMAP_KEY['action']."
    )


## MODIFY THESE BASE ON YOUR LEROBOT DATASET
# Default matches desk_basket_place / basket_place_merged_v3 (see train.sh NORA_DATA_ROOT_DIR).
# LeRobot v3 parquets often use column "actions"; training code expects canonical "action".
REMAP_KEY = {
    "state": "state",
    "image": "top_head",
    "task": "task",
    "action": "actions",
}


'''
Copied from openpi repository. Transforms abosolute to delta


'''
class DataTransformFn(Protocol):
    def __call__(self, data ):
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """


ACTION_DIM_INDICES = [0, 1, 2, 3, 4, 5, 6]
STATE_DIM_INDICES = [0, 1, 2, 3, 4, 5, 6]


def select_dims(values, indices: Sequence[int]) -> np.ndarray:
    if torch.is_tensor(values):
        index = torch.as_tensor(indices, device=values.device, dtype=torch.long)
        return torch.index_select(values, dim=-1, index=index)
    array = np.asarray(values)
    return np.take(array, indices, axis=-1)


@dataclasses.dataclass(frozen=True)
class DeltaActions(DataTransformFn):
    """Repacks absolute actions into delta action space."""

    # Boolean mask for the action dimensions to be repacked into delta action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[bool] | None

    def __call__(self, data):
        if self.mask is None:
            return data
        src_action = REMAP_KEY.get("action", "action")
        data = dict(data)
        if "action" in data:
            action_values = data["action"]
        elif src_action in data:
            action_values = data[src_action]
            data["action"] = action_values
        else:
            return data
        state = select_dims(data[REMAP_KEY["state"]], STATE_DIM_INDICES)
        actions = select_dims(action_values, ACTION_DIM_INDICES)
        mask = np.asarray(self.mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["action"] = actions
        return data
    
transform = DeltaActions(mask=[True,True,True,True,True,True,False])





# --- 1. Configuration ---
class TrainingConfig:
    def __init__(
        self,
        per_device_batch_size: int = get_env_int("NORA_PER_DEVICE_BATCH_SIZE", 8),
        learning_rate: float = get_env_float("NORA_LEARNING_RATE", 2e-5),
        gradient_accumulation_steps: int = get_env_int("NORA_GRADIENT_ACCUMULATION_STEPS", 2),
        num_warmup_steps: int = get_env_int("NORA_NUM_WARMUP_STEPS", 1000),
        max_train_steps: int = get_env_int("NORA_MAX_TRAIN_STEPS", 10000),
        output_dir: str = get_env_str(
            "NORA_OUTPUT_DIR",
            "./checkpoints",
        ),
        resume_from_checkpoint: str = get_env_str("NORA_RESUME_FROM_CHECKPOINT", ""),
        load_model_weights: Optional[str] = get_env_optional_str("NORA_LOAD_MODEL_WEIGHTS"),
        data_root_dir: str = get_env_str("NORA_DATA_ROOT_DIR", _DEFAULT_LOCAL_DATASET),
        wandb_project_name: str = get_env_str(
            "NORA_WANDB_PROJECT",
            "Nora-1.5 Lerobot",
        ),
        checkpoint_save_frequency: int = get_env_int("NORA_CHECKPOINT_SAVE_FREQUENCY", 2000),
        logging_frequency: int = get_env_int("NORA_LOGGING_FREQUENCY", 50),
        delta_transform: bool = True,
        gradient_clipping: Optional[float] = get_env_float("NORA_GRADIENT_CLIPPING", 1.0),
        num_workers: int = get_env_int("NORA_NUM_WORKERS", 8),
    ):
        self.per_device_batch_size = per_device_batch_size
        self.learning_rate = learning_rate
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_warmup_steps = num_warmup_steps
        self.max_train_steps = max_train_steps
        self.output_dir = output_dir
        self.resume_from_checkpoint = resume_from_checkpoint ## This is used to continue a training by loadinng the optimizer states, model weights etc ... 
        self.load_model_weights = load_model_weights ## This is the path to a pretrained model weights if you want to finetune the model.
        self.data_root_dir = data_root_dir
        self.delta_transform = delta_transform ## This is extremely important. If set as true, it will transform your actions to delta action. NORA-1.5 is pretrained predicting delta action . 
        self.wandb_project_name = wandb_project_name
        self.checkpoint_save_frequency = checkpoint_save_frequency
        self.logging_frequency = logging_frequency
        self.gradient_clipping = gradient_clipping
        self.num_workers = num_workers

# --- 2. Data Loading and Preprocessing ---
def load_and_prepare_dataset(config: TrainingConfig, processor: AutoProcessor):
    """Loads and prepares the Lerobot dataset (local path or Hub repo id)."""
    repo_id, root = resolve_lerobot_root(config.data_root_dir)
    metadata = LeRobotDatasetMetadata(repo_id, root=root)
    delta_timestamps = {
        "action": [t / metadata.fps for t in range(5)],  # action horizon of 5
    }
    ds = LeRobotDataset(repo_id, root=root, delta_timestamps=delta_timestamps)
    # Keep only fields used by this trainer. This avoids LeRobot's generic
    # hf_transform_to_torch trying to tensorize nested dict columns.
    src_action_key = REMAP_KEY.get("action", "action")
    keep_cols = {
        REMAP_KEY["state"],
        REMAP_KEY["image"],
        src_action_key,
        "action",
        # Required internally by LeRobotDataset.__getitem__
        "episode_index",
        "timestamp",
        "task_index",
    }
    drop_cols = [c for c in ds.hf_dataset.column_names if c not in keep_cols]
    if drop_cols:
        logger.info(f"Dropping unused dataset columns: {drop_cols}")
        ds.hf_dataset = ds.hf_dataset.remove_columns(drop_cols)

    # Canonicalize action column name expected by the training code.
    cols_after_drop = set(ds.hf_dataset.column_names)
    if "action" not in cols_after_drop:
        if src_action_key in cols_after_drop:
            logger.info(f"Renaming dataset column '{src_action_key}' -> 'action'")
            ds.hf_dataset = ds.hf_dataset.rename_column(src_action_key, "action")
        else:
            raise KeyError(
                f"Dataset missing action column: expected 'action' or '{src_action_key}'. "
                f"Available columns: {sorted(cols_after_drop)}"
            )
    # Use a safe transform: keep dict values unchanged but tensorize numeric fields
    # (episode_index/timestamp/task_index) that LeRobot __getitem__ expects.
    ds.hf_dataset.set_transform(safe_hf_transform_to_torch)

    return ds, metadata

def map_fast_token_to_vlm_action(tokens: List[str]) -> str:
    """Maps fast action tokens to the VLM action format.
    Action token 0 is mapped to the string <robot_action_0>  ... and so on 
    """
    return ''.join([f"<robot_action_{token}>" for token in tokens])

def normalize_action(example,normalizer):
    # Normalize all action dims except the last gripper dimension.
    normalized = normalizer(example)["action"]
    normalized_action = torch.cat((normalized[..., :-1], example["action"][..., -1:]), dim=-1)
    example['action'] = normalized_action
    return example

   
from PIL import Image


## IMPORTANT. THIS IS THE IMAGE RESIZING FUNCTION FOR PRETRAINING.
def resize_image(image1):
    # LeRobot v3 image cell in parquet can be {"bytes": ..., "path": ...}.
    if isinstance(image1, dict):
        if image1.get("bytes") is not None:
            return Image.open(io.BytesIO(image1["bytes"])).convert("RGB").resize((224, 224))
        if image1.get("path"):
            return Image.open(image1["path"]).convert("RGB").resize((224, 224))
        raise ValueError("Unsupported image dict: expected 'bytes' or 'path'")

    if isinstance(image1, Image.Image):
        return image1.convert("RGB").resize((224, 224))

    if torch.is_tensor(image1):
        arr = image1.detach().cpu().numpy()
    else:
        arr = np.asarray(image1)

    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        if np.max(arr) <= 1.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB").resize((224, 224))

def process_example(example: Dict[str, Any], fast_tokenizer: AutoProcessor) -> Dict[str, Any]:
    """Processes a single example from the dataset."""
    #print("raw action",example['action'])
    
    normalized_action = example['action']

    
    image1 = resize_image(example[REMAP_KEY['image']])
    
    
    
    task =  example[REMAP_KEY['task']]
    
    
    fast_tokens = fast_tokenizer(normalized_action)
    
    vlm_action = map_fast_token_to_vlm_action(fast_tokens[0])
    ## If you want to finetune to take in multiple image, you will have to modify the message templlate below.

    ## Eg  "content": [
   #             {
    #                "type": "image", "image": image1,
     #               "resized_height": 224,
     #               "resized_width": 224,
     #           },
     #             {
    #                "type": "image", "image": image2,
     #               "resized_height": 224,
     #               "resized_width": 224,
     #           }],
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image", "image": image1,
                    "resized_height": 224,
                    "resized_width": 224,
                },
                {"type": "text", "text": task},

            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": vlm_action},
            ],
        },
    ]
    return messages

def collate_fn(examples,processor,fast_tokenizer,normalizer):
        examples = [normalize_action(transform(example), normalizer) for example in examples]
        messages = [process_example(example,fast_tokenizer) for example in examples]

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        image_inputs, video_inputs = process_vision_info(messages)
        batch_input = processor(
            text=text,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        action_token_min = 151665
        action_token_max = 153712
        labels = batch_input['input_ids'].clone()
        # For each sequence in the batch, find the first occurrence of an action token.
        expert_attention_mask = batch_input['attention_mask'].clone()
        
        for i in range(labels.size(0)):
            seq = labels[i]
            # Create a mask for tokens within the action token range.
            mask_seq = (seq >= action_token_min) & (seq <= action_token_max)
            
            nonzero_indices = torch.nonzero(mask_seq, as_tuple=False)

            if nonzero_indices.numel() > 0:
                first_action_index = nonzero_indices[0].item()
                # Mask out all tokens before the first action token.
                seq[:first_action_index] = -100
               

                ## A hacky way to construct action expert attention mask. We can treat fast tokens as padded tokens (0) when constructing attention mask for action expert via the make_attn_2d function. 
                # This way the action expert cant attend to fast action tokens
                expert_attention_mask[i, first_action_index:] = 0

            else:
                # If no action token is found, mask the entire sequence.
                seq[:] = -100
        
        labels[labels == processor.tokenizer.pad_token_id] = -100 ## mask out pad tokens as well
        batch_input['labels'] = labels
        batch_input['expert_attention'] = expert_attention_mask
        batch_input['actions'] = torch.tensor(np.array([example['action'] for example in examples]))
        #batch_input['states'] = torch.tensor(np.array([example['observation_state'] for example in examples])) probably dont need
        
        return batch_input

# --- 3. Model Initialization ---
def load_model_and_processor(accelerator: Accelerator):
    """Loads the model and processor (paths from NORA_* env, see train.sh)."""
    model_id = get_env_str("NORA_MODEL_PATH", "declare-lab/nora-1.5")
    vlm_id = get_env_str("NORA_VLM_PATH", "declare-lab/nora-long")
    processor_id = get_env_str("NORA_PROCESSOR_PATH", "declare-lab/nora")
    fast_id = get_env_str("NORA_FAST_TOKENIZER_PATH", "physical-intelligence/fast")
    force_local = os.environ.get("NORA_FORCE_LOCAL", "").lower() in ("1", "true", "yes")
    local_only = force_local or is_local_hf_source(model_id)

    processor = AutoProcessor.from_pretrained(
        processor_id,
        local_files_only=local_only or is_local_hf_source(processor_id),
    )
    processor.tokenizer.padding_side = "left"

    model = VLAWithExpert.from_pretrained(
        model_id,
        local_files_only=local_only,
        vlm_model_id=vlm_id,
        processor_id=processor_id,
        fast_tokenizer_id=fast_id,
    )
    fast_tokenizer = AutoProcessor.from_pretrained(
        fast_id,
        trust_remote_code=True,
        local_files_only=local_only or is_local_hf_source(fast_id),
    )
    accelerator.print("Pretrained weights loaded.")

    return model, processor, fast_tokenizer

# --- 4. Training Loop ---
def train(config: TrainingConfig):
    """Main training loop."""
    
    from accelerate import DistributedDataParallelKwargs

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(gradient_accumulation_steps=config.gradient_accumulation_steps,kwargs_handlers=[ddp_kwargs])
    accelerator.dataloader_config.dispatch_batches =  False
    logger.info(accelerator.state, main_process_only=False)

    # Initialize Weights and Biases
    if accelerator.is_main_process:
        wandb.init(project=config.wandb_project_name)

    # Load model and processor
    model, processor, fast_tokenizer  = load_model_and_processor(accelerator)

    # Load and prepare dataset
    with accelerator.main_process_first():
        train_dataset,metadata = load_and_prepare_dataset(config, processor)

        stats = stats_with_canonical_action(metadata.stats)

        features = {
            "action": PolicyFeature(shape=stats["action"]["mean"].shape, type="action"),
        }
        norm_map = {
            'action': NormalizationMode.MIN_MAX,
        }

        ## If you do not want to train with delta action but with absolute end effector pose, please comment out  line 317 to 334
        try:
            if os.path.exists(config.data_root_dir):
                ## try to load from local dir
                with open(os.path.join(config.data_root_dir, 'norm_stats.json'),'r') as f:
                    new_stats = json.load(f)['norm_stats']
            else:
                ## load from hf hub 
                from huggingface_hub import hf_hub_download
                stats_file_path = hf_hub_download(repo_id=config.data_root_dir, filename='norm_stats.json', repo_type='dataset')
                with open(stats_file_path,'r') as f:
                    new_stats = json.load(f)['norm_stats']
                
        except Exception:
            raise ValueError(
                "Normalization stats norm_stats.json not found. Please run compute_norm_stats.py first."
            ) from None

        ns = new_stats.get("action") or new_stats.get("actions")
        if ns is None:
            raise KeyError("norm_stats.json missing 'action' (or 'actions') under norm_stats")
        stats["action"]["min"] = np.array(ns["q01"])
        stats["action"]["max"] = np.array(ns["q99"])
        normalizer = Normalize(features, norm_map, stats)

    # Create DataLoader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.per_device_batch_size,
        collate_fn=lambda examples: collate_fn(examples, processor,fast_tokenizer,normalizer),
        pin_memory=True,
        num_workers=config.num_workers,
        shuffle=True,
    )

    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=1e-8,
        eps=1e-8,
    )

    # Initialize learning rate scheduler
    max_train_steps = config.max_train_steps
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=config.num_warmup_steps,
        num_training_steps=max_train_steps
    )

    # Prepare everything with Accelerator
    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )

    # Resume from checkpoint if provided
    if config.resume_from_checkpoint:
        accelerator.load_state(config.resume_from_checkpoint)
        accelerator.print(f"Resumed from local checkpoint: {config.resume_from_checkpoint}")

    # Training loop
    # Right now we assume single node training. I did not test on multi node training.
    total_batch_size = config.per_device_batch_size * accelerator.num_processes * config.gradient_accumulation_steps
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num steps = {config.max_train_steps}")
    logger.info(f"  Instantaneous batch size per device = {config.per_device_batch_size}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {config.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {max_train_steps}")

    completed_steps = 0
    progress_bar = tqdm(range(max_train_steps), disable=not accelerator.is_local_main_process)
    total_loss = 0.0
    logged_first_batch = False
   
    while completed_steps < max_train_steps:
        for batch in train_dataloader:
            if not logged_first_batch:
                batch_shapes = {
                    key: tuple(value.shape)
                    for key, value in batch.items()
                    if torch.is_tensor(value)
                }
                logger.info(f"First batch tensor shapes: {batch_shapes}")
                logged_first_batch = True
            with accelerator.accumulate(model):
                optimizer.zero_grad()

                actions = batch.pop('actions')
                
                
                   
                output = model(batch,actions,alpha=10.0) ## alpha is the scale between cross entropy loss and flow matching loss
               
    
                loss = output['combined_loss']
                accelerator.backward(loss)

                

                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    completed_steps += 1
                    if config.gradient_clipping is not None:
                        accelerator.clip_grad_norm_(model.parameters(), config.gradient_clipping)

                    optimizer.step()
                    lr_scheduler.step()

                
                if completed_steps % config.logging_frequency == 0:
                    
                    
                    if accelerator.is_main_process:
                        
                        total_norm = 0.0
                        for p in model.parameters():
                            if p.grad is not None:
                                total_norm += p.grad.data.norm(2).item() ** 2
    
                        total_norm = total_norm**0.5
                        lr = lr_scheduler.get_last_lr()[0]
                       
                        logger.info(f"Step {completed_steps}, Loss: {loss.item()}, Grad Norm: {total_norm},Expert Loss:{output['expert_loss'].item()}, VLM Loss: {output['vlm_loss'].item()}")
                        
                        lr = lr_scheduler.get_last_lr()[0]
                        result = {
                            "train_combined_loss": loss.item(),
                            "expert_loss": output['expert_loss'].item(),
                            "vlm_loss": output['vlm_loss'].item(),
                            "grad_norm": total_norm,
                            "learning_rate": lr,
                        }
                        wandb.log(result, step=completed_steps)
                

            
            if completed_steps% config.checkpoint_save_frequency == 0 and completed_steps > 0:
                accelerator.save_state(os.path.join(config.output_dir, f"steps_{completed_steps}"))
            
            if completed_steps >= max_train_steps:
                break


    # Save final checkpoint

    accelerator.save_state(os.path.join(config.output_dir, f"steps_{completed_steps}"))
    
    wandb.finish()

def main():
    # Initialize training configuration
    config = TrainingConfig()

    
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    # Run the training
    train(config)

if __name__ == "__main__":
    main()