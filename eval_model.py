from datetime import datetime
import argparse
import os
import json
import pickle
import random
import numpy as np

from datasets import load_from_disk
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

def load_dataset(dataset_path):
    ds = load_from_disk(dataset_path)
    return ds
    
def get_model_responses(
    model,
    tokenizer,
    dataset,
    batch_size: int,
    # max_seq_length=19000,
    max_new_tokens=20,
):
    """Returns the model responses for the given dataset.
    
    Args:
        model: The model to use for inference.
        tokenizer: The tokenizer to use for the model.
        dataset: The dataset to use for inference.
        batch_size: The batch size to use for inference.
    
    Returns:
        The model responses for the given dataset.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print('Getting model responses...')
    print("device: ", device)
    input_prompts = []
    gt_responses = []
    model_responses = []

    # Batch over dataset, call model.generate() and store responses
    batch_prompts = []
    batch_gt_responses = []
    with torch.no_grad():
        for idx in tqdm(range(dataset.num_rows)):
            ds_sample = dataset[idx]
            input_prompt = ds_sample["model_input"]
            gt_response = ds_sample["response"]

            batch_prompts.append(input_prompt)
            batch_gt_responses.append(gt_response)

            if (len(batch_prompts) == batch_size) or (idx == dataset.num_rows - 1):
                tokens = tokenizer(batch_prompts, padding=True, return_tensors='pt').to(device)
                input_ids = tokens['input_ids'].to(device)
                attention_mask = tokens['attention_mask'].to(device)

                # Forward pass over batch of prompts
                # if input_ids.shape[1] > max_seq_length:
                #     print('Input prompt is too long for model. Skipping...')
                #     continue
                # max_new_tokens = max_seq_length - input_ids.shape[1] - 2
                # # TODO: remove later, this is for faster inference in beginning
                # max_new_tokens = min(max_new_tokens, 4000)
                max_new_tokens = max_new_tokens  # max(max_new_tokens, 10)  # At least 10 output tokens
                outputs = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
                pred_list = tokenizer.batch_decode(outputs, skip_special_tokens=True)

                # Remove input prompt from predictions
                preds_wout_input_prompt = []
                for pred, prompt in zip(pred_list, batch_prompts):
                    preds_wout_input_prompt.append(pred.replace(prompt, '').lstrip())

                model_responses += preds_wout_input_prompt
                input_prompts += batch_prompts
                gt_responses += batch_gt_responses

                # Reset batch lists
                batch_prompts = []
                batch_gt_responses = []

    return input_prompts, gt_responses, model_responses

def eval(args, dataset, experiment_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    
    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=args.checkpoint,
        cache_dir=args.llm_cache_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True
    )
    model.to(device)
    model.eval()

    print(f"Successfully reloaded model: {model}")
    torch.cuda.empty_cache()

    test_dataset = dataset["test"] 

    input_prompts, gt_responses, model_responses = get_model_responses(model, tokenizer, test_dataset, args.per_device_batch_size)
    print("First 10 outputs")
    print("Gold: ", gt_responses[:10])
    print("Model: ", model_responses[:10])
    correct = sum(g == m for g, m in zip(gt_responses, model_responses))
    return correct / len(gt_responses)
    


def get_experiment_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', type=int, required=True,
                        help="Experiment name: 0 for baseline1, 1 for baseline2, 2 for delta_finetune")
    parser.add_argument('--base_output_dir', type=str, required=True,
                        help="Base output directory")
    parser.add_argument('--per_device_batch_size', type=int, default=1,
                        help="Per device batch size")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help="Path to checkpoint to resume training from")
    parser.add_argument('--llm_cache_dir', type=str, 
                        default="/vast/palmer/scratch/dijk/ez252/.cache", 
                        help="Directory for LLM cache files")
    parser.add_argument('--seed', type=int, default=1234, help="Random seed")
    parser.add_argument('--load_from_cache_file', action="store_true",
                        help="Whether to load from cache file")
    parser.add_argument('--num_workers', type=int, default=10,
                        help="Number of workers for dataset processing")
    parser.add_argument('--batch_size', type=int, default=1000,
                        help="Batch size for dataset processing")
    args = parser.parse_args()
    return args


if __name__=="__main__":
    args = get_experiment_args()
    
    experiment_names = ["delta1", "delta2", "baseline"]
    experiment_name = experiment_names[args.experiment_name]
    
    delta1_dataset_path = "c2s_datasets_cell_type/formatted_10cells_500genes_10delta"
    delta2_dataset_path = "c2s_datasets_cell_type/formatted_10cells_500genes_50delta"
    baseline_dataset_path = "/vast/palmer/home.mccleary/ez252/cell2sentence/ez/c2s_datasets_cell_type/formatted_10cells_500genes"
    dataset_paths = [delta1_dataset_path, delta2_dataset_path, baseline_dataset_path]
    dataset_path = dataset_paths[args.experiment_name]
    dataset = load_dataset(dataset_path)

    print("Accuracy: ", eval(args, dataset, experiment_name))
    print("Done!")