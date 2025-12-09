import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from datetime import datetime
import cell2sentence as cs
from datasets import DatasetDict, load_from_disk
from cell2sentence.utils import tokenize_all, tokenize_loss_on_response
import torch
import pickle
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, Trainer, TrainingArguments, TrainerCallback
import numpy as np
from random import sample
from argparse import ArgumentParser
import argparse
from copy import deepcopy
from pathlib import Path
import random
import wandb

# Environment variables
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["WORLD_SIZE"] = "1" 
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class CheckpointProgressCallback(TrainerCallback):
    """Callback to save the progress of the training to a file."""
    def __init__(self, args, output_dir):
        self.output_dir = Path(output_dir)

    def on_save(self, args, state, control, **kwargs):
        """Called when saving a checkpoint"""
        # Calculate current position in dataset
        samples_processed = state.global_step * args.per_device_train_batch_size * args.gradient_accumulation_steps
        
        # Save progress info alongside checkpoint
        checkpoint_dir = self.output_dir / f"checkpoint-{state.global_step}"
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        progress_data = {
            "sample_idx": samples_processed,
            "global_step": state.global_step
        }
        
        with open(checkpoint_dir / "dataset_progress.pkl", "wb") as f:
            pickle.dump(progress_data, f)


def load_dataset(dataset_path):
    ds = load_from_disk(dataset_path)
    return ds


def finetune(
    args,
    formatted_hf_ds: DatasetDict,
    experiment_name
):
    print("#--- SFT Training Script starting... ---#")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name()}")
    print(f"Device memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Set up wandb
    wandb.login()
    datetimestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_short_name = "Qwen/Qwen3-1.7B".split("/")[-1]
    wandb_run_name = f"{datetimestamp}_{experiment_name}_{model_short_name}"
    if args.wandb_logging:
        if args.wandb_id:
            run = wandb.init(
                project=args.wandb_project_name,
                dir=args.wandb_dir,
                entity=args.wandb_entity,
                name=wandb_run_name,
                resume="must",
                id=args.wandb_id
            )
            print(f"Resuming run: {wandb_run_name} from ID: {args.wandb_id}")
        else:
            run = wandb.init(
                project=args.wandb_project_name,
                dir=args.wandb_dir,
                entity=args.wandb_entity,
                name=wandb_run_name,
            )
            print(f"Starting new run: {wandb_run_name} with ID: {run.id}")
            
    # Set random seed
    if args.seed:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
    
    # Instantiate tokenizer for finetuning
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Set up output directory
    if args.checkpoint:
        print(f"Resuming training from checkpoint: {args.checkpoint}")
    output_dir = Path(args.base_output_dir) / wandb_run_name if not args.checkpoint else Path(args.checkpoint).parent
    print(f"Output directory: {output_dir}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)


    import json
    with open(os.path.join(output_dir, "experiment_args.json"), "w") as f:
        json.dump(args.__dict__, f, indent=4)
        
    # Initialize model
    if args.checkpoint:
        print("Resuming training:")
        print(f"Loading model from checkpoint: {args.checkpoint}...")
        model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=args.checkpoint,
            cache_dir=args.llm_cache_dir,
            torch_dtype=torch.bfloat16,
            local_files_only=True
        )
        print(f"Successfully reloaded model: {model}")
        torch.cuda.empty_cache()
    else:
        print("Initializing model with base LLM")
        model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path="Qwen/Qwen3-1.7B",
            cache_dir=args.llm_cache_dir,
            torch_dtype=torch.bfloat16,
        )
        print(f"Initialized model: {model}")
        

    # Tokenize data using LLM tokenizer
    if args.loss_on_response_only:
        print("Tokenizing loss on response only")
        tokenize_fn = lambda batch: tokenize_loss_on_response(
            batch, 
            tokenizer, 
        )
    else:
        print("Tokenizing loss on all tokens")
        tokenize_fn = lambda batch: tokenize_all(
            batch, 
            tokenizer, 
        )
    
    val_dataset = formatted_hf_ds["validation"].map(
        tokenize_fn,
        batched=True,
        load_from_cache_file=args.load_from_cache_file,
        num_proc=args.num_workers,
        batch_size=1000,
    )
    train_dataset = formatted_hf_ds["train"].map(
        tokenize_fn,
        batched=True,
        load_from_cache_file=args.load_from_cache_file,
        num_proc=args.num_workers,
        batch_size=1000,
    )

    def data_collator(examples):
        # Note: this data collator assumes we are not using flash attention, and pads samples
        #  to the max size in the batch. All sample lengths are capped at the size of the 
        #  LLM's context).
        max_length = max(list(map(lambda x: len(x["input_ids"]), examples)))
        batch_input_ids, batch_attention_mask, batch_labels = [], [], []
        block_size = model.config.max_position_embeddings
        for i in range(len(examples)):
            sample_input_ids = examples[i]["input_ids"]
            label_input_ids = examples[i]["labels"]
            attention_mask = examples[i]["attention_mask"]
            assert len(sample_input_ids) == len(label_input_ids) == len(attention_mask)

            size_diff = max_length - len(sample_input_ids)
            final_input_ids = [tokenizer.pad_token_id] * (size_diff) + sample_input_ids
            final_attention_mask = [0] * (size_diff) + attention_mask
            final_label_input_ids = [-100] * (size_diff) + label_input_ids

            batch_input_ids.append(final_input_ids[: block_size])
            batch_attention_mask.append(final_attention_mask[: block_size])
            batch_labels.append(final_label_input_ids[: block_size])

        return {
            "input_ids": torch.tensor(batch_input_ids),
            "attention_mask": torch.tensor(batch_attention_mask),
            "labels": torch.tensor(batch_labels),
        }
        
    # Training arguments
    train_args = TrainingArguments(
        bf16=True,
        fp16=False,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=4,
        gradient_checkpointing=True,
        learning_rate=1e-5,
        load_best_model_at_end=True,
        logging_steps=50,
        logging_strategy="steps",
        lr_scheduler_type="cosine",
        num_train_epochs=5, 
        eval_steps=50,
        eval_strategy="steps",
        save_steps=100,
        save_strategy="steps",
        save_total_limit=3,
        warmup_ratio=0.05,
        output_dir=output_dir,
        report_to="wandb",
        max_steps=10000,
    )
        
    # Define Trainer
    trainer = Trainer(
        model=model,
        args=train_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        callbacks=[CheckpointProgressCallback(args, output_dir)]
    )
    
    # Before trainer.train()
    print(f"Trainer state before training:")
    print(f"- Global step: {trainer.state.global_step}")
    print(f"- Epoch: {trainer.state.epoch}")
    print(f"- Max steps: {trainer.state.max_steps}")

    if args.checkpoint:
        checkpoint_dir = args.checkpoint
        if os.path.isfile(os.path.join(checkpoint_dir, "pytorch_model.bin")):
            checkpoint_dir = os.path.dirname(checkpoint_dir)
        
        print(f"Resuming training from checkpoint: {checkpoint_dir}")
        print(f"Checkpoint contents:")
        print(f"- Files: {os.listdir(checkpoint_dir)}")
        
        # Check if trainer state file exists
        trainer_state_path = os.path.join(checkpoint_dir, "trainer_state.json")
        if os.path.exists(trainer_state_path):
            import json
            with open(trainer_state_path, 'r') as f:
                saved_state = json.load(f)
            print(f"Saved trainer state:")
            print(f"- Global step: {saved_state.get('global_step')}")
            print(f"- Epoch: {saved_state.get('epoch')}")
            print(f"- Best model checkpoint: {saved_state.get('best_model_checkpoint')}")

    print("Starting training...")
    trainer.train(resume_from_checkpoint=args.checkpoint)
    trainer.save_model()
    trainer.save_state()
    print("Reasoning LLM SFT training complete! Exiting...")
    

def get_experiment_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', type=int, required=True,
                        help="Experiment name: 0 for baseline1, 1 for baseline2, 2 for delta_finetune")
    parser.add_argument('--base_output_dir', type=str, required=True,
                        help="Base output directory")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help="Path to checkpoint to resume training from")
    parser.add_argument('--dataloader_num_workers', type=int, default=3,
                        help="Number of workers for dataloader")
    parser.add_argument('--gradient_checkpointing', action="store_true", 
                        help="Whether to use gradient checkpointing")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=32, 
                        help="Number of gradient accumulation steps")
    parser.add_argument('--learning_rate', type=float, default=1e-5, 
                        help="Learning rate for training")
    parser.add_argument('--llm_cache_dir', type=str, 
                        default="/vast/palmer/scratch/dijk/ez252/.cache", 
                        help="Directory for LLM cache files")
    parser.add_argument('--loss_on_response_only', action="store_true", 
                        help="Whether to use loss on response only")
    parser.add_argument('--lr_scheduler_type', type=str, 
                        default="cosine", 
                        help="Name of learning rate scheduler to use (e.g. cosine)")
    parser.add_argument('--num_train_epochs', type=int, default=5, 
                        help="Number of training epochs")
    parser.add_argument('--per_device_batch_size', type=int, default=1,
                        help="Per device batch size")
    parser.add_argument('--save_steps', type=int, default=200, 
                        help="Frequency of saving model checkpoints")
    parser.add_argument('--seed', type=int, default=1234, help="Random seed")
    parser.add_argument('--logging_steps', type=int, default=100, 
                        help="Frequency of logging training loss")
    parser.add_argument('--wandb_logging', action="store_true", 
                        help="Whether to log to Weights & Biases")
    parser.add_argument("--wandb_project_name", type=str, required=False,
                        default="delta_finetune_c2s",
                        help="Name of the WandB project")
    parser.add_argument("--wandb_dir", type=str, 
                        default="/vast/palmer/scratch/dijk/ez252/wandb", 
                        help="Directory for Weights & Biases cache files")
    parser.add_argument("--wandb_entity", type=str, required=False,
                        default="ellen-zhang-yale-university",
                        help="Entity for Weights & Biases")
    parser.add_argument("--wandb_id", type=str, required=False,
                        default=None, help="WandB ID to resume from")
    parser.add_argument('--warmup_ratio', type=float, default=0.05, 
                        help="Warmup ratio")
    parser.add_argument('--weight_decay', type=float, default=0.0, 
                        help="Weight decay in optimizer")
    parser.add_argument('--load_from_cache_file', action="store_true",
                        help="Whether to load from cache file")
    parser.add_argument('--num_workers', type=int, default=10,
                        help="Number of workers for dataset processing")
    parser.add_argument('--batch_size', type=int, default=1000,
                        help="Batch size for dataset processing")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_experiment_args()
    
    experiment_names = ["delta1", "delta2", "baseline"]
    experiment_name = experiment_names[args.experiment_name]
    
    delta1_dataset_path = "c2s_datasets_cell_type/formatted_10cells_500genes_10delta"
    delta2_dataset_path = "c2s_datasets_cell_type/formatted_10cells_500genes_50delta"
    baseline_dataset_path = "/vast/palmer/home.mccleary/ez252/cell2sentence/ez/c2s_datasets_cell_type/formatted_10cells_500genes"
    dataset_paths = [delta1_dataset_path, delta2_dataset_path, baseline_dataset_path]
    dataset_path = dataset_paths[args.experiment_name]
    dataset = load_dataset(dataset_path)

    finetune(args, dataset, experiment_name)
    print("Done!")
    
    