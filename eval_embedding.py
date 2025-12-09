# eval_embedding.py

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

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def load_dataset(dataset_path):
    ds = load_from_disk(dataset_path)
    return ds


def mean_pool_last_hidden(hidden_states, attention_mask):
    """
    hidden_states: [batch, seq_len, hidden_dim]
    attention_mask: [batch, seq_len]
    Returns: [batch, hidden_dim] mean pooled over non-padded tokens.
    """
    mask = attention_mask.unsqueeze(-1).type_as(hidden_states)  # [b, s, 1]
    masked_hidden = hidden_states * mask
    sum_hidden = masked_hidden.sum(dim=1)  # [b, h]
    lengths = mask.sum(dim=1)  # [b, 1]
    # Avoid division by zero
    lengths = torch.clamp(lengths, min=1.0)
    return sum_hidden / lengths


def get_embeddings_for_split(
    model,
    tokenizer,
    dataset_split,
    batch_size,
    device,
    label2id=None,
    build_label_map=False,
):
    """
    Compute embeddings for one split (train or test).

    Args:
        model: HF CausalLM model.
        tokenizer: HF tokenizer.
        dataset_split: HF dataset split.
        batch_size: int.
        device: 'cuda' or 'cpu'.
        label2id: existing mapping from label string to int (for test split).
        build_label_map: if True, build label2id from this split (train).

    Returns:
        embeddings: np.ndarray [N, hidden_dim]
        labels: np.ndarray [N]
        label2id: dict (updated / built if build_label_map=True)
    """
    model.eval()
    all_embeddings = []
    all_labels = []

    if build_label_map:
        label2id = {}

    with torch.no_grad():
        batch_texts = []
        batch_labels = []

        for idx in tqdm(range(dataset_split.num_rows), desc="Embedding"):
            sample = dataset_split[idx]
            input_text = sample["model_input"]
            label_str = sample["response"]

            batch_texts.append(input_text)
            batch_labels.append(label_str)

            if len(batch_texts) == batch_size or idx == dataset_split.num_rows - 1:
                tokens = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(device)

                outputs = model(
                    input_ids=tokens["input_ids"],
                    attention_mask=tokens["attention_mask"],
                    output_hidden_states=True,
                    use_cache=False,
                )

                # For AutoModelForCausalLM, hidden_states is a tuple; use the last one.
                last_hidden = outputs.hidden_states[-1]  # [b, s, h]
                batch_emb = mean_pool_last_hidden(last_hidden, tokens["attention_mask"])
                batch_emb = batch_emb.detach().cpu().float().numpy()

                # Convert labels to ints
                for lbl_str, emb_vec in zip(batch_labels, batch_emb):
                    if build_label_map:
                        if lbl_str not in label2id:
                            label2id[lbl_str] = len(label2id)

                    if lbl_str not in label2id:
                        # Unknown label (appears only in test) -> skip
                        continue

                    all_embeddings.append(emb_vec)
                    all_labels.append(label2id[lbl_str])

                # Reset batch accumulators
                batch_texts = []
                batch_labels = []

    embeddings_arr = np.stack(all_embeddings, axis=0) if all_embeddings else np.empty((0, model.config.hidden_size))
    labels_arr = np.array(all_labels, dtype=np.int64)

    return embeddings_arr, labels_arr, label2id


def save_embeddings_and_labels(output_dir, split_name, embeddings, labels):
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, f"{split_name}_embeddings.npy"), embeddings)
    np.save(os.path.join(output_dir, f"{split_name}_labels.npy"), labels)


def train_and_eval_linear_classifier(emb_dir, metrics_path):
    """
    Load embeddings from disk, train linear classifier on train,
    evaluate on test, save metrics to disk.
    """
    train_emb = np.load(os.path.join(emb_dir, "train_embeddings.npy"))
    train_labels = np.load(os.path.join(emb_dir, "train_labels.npy"))
    test_emb = np.load(os.path.join(emb_dir, "test_embeddings.npy"))
    test_labels = np.load(os.path.join(emb_dir, "test_labels.npy"))

    # Load label mapping
    with open(os.path.join(emb_dir, "label2id.pkl"), "rb") as f:
        label2id = pickle.load(f)
    id2label = {v: k for k, v in label2id.items()}

    clf = LogisticRegression(
        max_iter=1000,
        multi_class="auto",
        n_jobs=-1,
    )
    clf.fit(train_emb, train_labels)

    preds = clf.predict(test_emb)
    acc = accuracy_score(test_labels, preds)

    report_dict = classification_report(
        test_labels,
        preds,
        output_dict=True,
        target_names=[id2label[i] for i in range(len(id2label))]
    )

    metrics = {
        "accuracy": acc,
        "classification_report": report_dict,
    }

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("Evaluation metrics:")
    print(json.dumps(metrics, indent=2))


def eval_embedding(args, dataset, experiment_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Set random seed
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(args.seed)

    # Instantiate tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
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

    train_dataset = dataset["train"]
    test_dataset = dataset["validation"]  # or "test" when available

    # Output directory for this experiment
    exp_output_dir = os.path.join(args.base_output_dir, experiment_name)
    emb_output_dir = os.path.join(exp_output_dir, "embeddings")
    os.makedirs(emb_output_dir, exist_ok=True)

    # --- 1) Compute and save train embeddings ---
    print("Computing train embeddings...")
    train_emb, train_labels, label2id = get_embeddings_for_split(
        model=model,
        tokenizer=tokenizer,
        dataset_split=train_dataset,
        batch_size=args.per_device_batch_size,
        device=device,
        label2id=None,
        build_label_map=True,
    )
    save_embeddings_and_labels(emb_output_dir, "train", train_emb, train_labels)

    # Save label mapping
    with open(os.path.join(emb_output_dir, "label2id.pkl"), "wb") as f:
        pickle.dump(label2id, f)

    # --- 2) Compute and save test embeddings ---
    print("Computing test embeddings...")
    test_emb, test_labels, _ = get_embeddings_for_split(
        model=model,
        tokenizer=tokenizer,
        dataset_split=test_dataset,
        batch_size=args.per_device_batch_size,
        device=device,
        label2id=label2id,
        build_label_map=False,
    )
    save_embeddings_and_labels(emb_output_dir, "test", test_emb, test_labels)

    # --- 3) After saving to disk, load them and train + evaluate linear classifier ---
    metrics_path = os.path.join(exp_output_dir, "tissue_annotation_metrics.json")
    train_and_eval_linear_classifier(emb_output_dir, metrics_path)

    print(f"Saved embeddings to: {emb_output_dir}")
    print(f"Saved metrics to: {metrics_path}")


def get_experiment_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment_name', type=int, required=True,
                        help="Experiment name: 0 for baseline1, 1 for baseline2, 2 for delta_finetune")
    parser.add_argument('--base_output_dir', type=str, required=True,
                        help="Base output directory")
    parser.add_argument('--per_device_batch_size', type=int, default=1,
                        help="Per device batch size (for embedding extraction)")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help="Path to checkpoint to load model from")
    parser.add_argument('--llm_cache_dir', type=str,
                        default="/vast/palmer/scratch/dijk/ez252/.cache",
                        help="Directory for LLM cache files")
    parser.add_argument('--seed', type=int, default=1234, help="Random seed")
    parser.add_argument('--load_from_cache_file', action="store_true",
                        help="(Unused here, kept for CLI compatibility)")
    parser.add_argument('--num_workers', type=int, default=10,
                        help="(Unused here, kept for CLI compatibility)")
    parser.add_argument('--batch_size', type=int, default=1000,
                        help="(Unused here, kept for CLI compatibility)")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_experiment_args()

    experiment_names = ["delta1", "delta2", "baseline"]
    experiment_name = experiment_names[args.experiment_name]
    
    delta1_dataset_path = "c2s_datasets_cell_type/formatted_10cells_500genes_10delta"
    delta2_dataset_path = "c2s_datasets_cell_type/formatted_10cells_500genes_50delta"
    baseline_dataset_path = "c2s_datasets_cell_type/formatted_10cells_500genes"
    dataset_paths = [delta1_dataset_path, delta2_dataset_path, baseline_dataset_path]
    dataset_path = dataset_paths[args.experiment_name]
    
    dataset = load_dataset(dataset_path)

    eval_embedding(args, dataset, experiment_name)
    print("Done!")
