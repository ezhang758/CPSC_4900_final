"""
Supervised tissue prediction using Gemini embeddings + logistic regression.

Pipeline:
1) Load formatted DatasetDict from disk (must contain 'train' and 'validation' or 'test')
2) Embed model_input with Gemini embeddings
3) Train LogisticRegression on train embeddings to predict tissue labels
4) Evaluate on validation/test

Usage:
  python eval_gemini_supervised_tissue_lr.py \
    --experiment_name delta_finetune \
    --dataset_path ./c2s_datasets/formatted_10cells_500genes_100delta \
    --base_output_dir ./results \
    --batch_size 32 \
    --embed_field model_input \
    --gemini_model models/text-embedding-004

Requires:
  pip install datasets numpy scikit-learn tqdm google-generativeai python-dotenv
Environment:
  export GEMINI_API_KEY="..."
"""

from datetime import datetime
import argparse
import os
import json
import re
import pickle
import random
from collections import Counter

import numpy as np
from datasets import load_from_disk
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

from dotenv import load_dotenv
import google.generativeai as genai


def normalize_label(label_str: str) -> str:
    """
    Your response strings look like '{tissue}.'
    Normalize to stable class names.
    """
    if label_str is None:
        return ""
    s = label_str.strip()
    s = re.sub(r"\.\s*$", "", s)   # remove trailing period
    s = s.lower()                 # collapse case
    return s


def get_gemini_embeddings(texts, model="models/text-embedding-004", batch_size=32):
    """
    Robust Gemini embedder for list of strings.

    Handles SDK return formats:
      - {"embedding": [[...],[...],...]}
      - {"embedding": {...}} (single)
      - {"embedding": [{"values":[...]}, ...]}
    """
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Gemini embedding"):
        batch_texts = texts[i:i + batch_size]

        result = genai.embed_content(
            model=model,
            content=batch_texts,
        )

        emb = result.get("embedding", None)
        if emb is None:
            raise RuntimeError(f"Unexpected Gemini response keys: {result.keys()}")

        # single embedding dict -> wrap
        if isinstance(emb, dict):
            emb = [emb["values"]] if "values" in emb else [emb]

        # list of dicts -> extract "values"
        if isinstance(emb, list) and len(emb) > 0 and isinstance(emb[0], dict):
            batch_embeddings = [e["values"] if "values" in e else e for e in emb]
        else:
            batch_embeddings = emb

        all_embeddings.extend(batch_embeddings)

    return np.asarray(all_embeddings, dtype=np.float32)



def eval_supervised_lr(args):
    # --- Gemini setup ---
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in env or .env file.")
    genai.configure(api_key=api_key)

    # --- seeds ---
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    # --- output dirs ---
    ts = datetime.now().strftime("%Y-%m-%d-%H_%M_%S")
    exp_output_dir = os.path.join(args.base_output_dir, f"{ts}_{args.experiment_name}_gemini_lr")
    os.makedirs(exp_output_dir, exist_ok=True)

    with open(os.path.join(exp_output_dir, "arguments.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # --- load datasetdict ---
    dataset = load_from_disk(args.dataset_path)
    train_ds = dataset["train"]
    test_ds = dataset.get("validation", None) or dataset.get("test")
    if test_ds is None:
        raise ValueError("Dataset has no 'validation' or 'test' split.")

    if args.embed_field not in train_ds.column_names:
        raise ValueError(f"--embed_field '{args.embed_field}' not in columns: {train_ds.column_names}")

    # --- pull texts ---
    train_texts = [train_ds[i][args.embed_field] for i in range(train_ds.num_rows)]
    test_texts  = [test_ds[i][args.embed_field] for i in range(test_ds.num_rows)]

    # --- pull labels ---
    # formatted datasets typically store tissue in 'response'
    train_labels_raw = [train_ds[i]["response"] for i in range(train_ds.num_rows)]
    test_labels_raw  = [test_ds[i]["response"] for i in range(test_ds.num_rows)]

    train_labels = [normalize_label(x) for x in train_labels_raw]
    test_labels  = [normalize_label(x) for x in test_labels_raw]

    label_counts = Counter(train_labels)
    unique_labels = sorted(label_counts.keys())
    label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
    id2label = {i: lbl for lbl, i in label2id.items()}

    print(f"Train size={len(train_texts)}  Test size={len(test_texts)}")
    print(f"Num tissues={len(unique_labels)}")
    print("Top tissues:", label_counts.most_common(10))

    # --- embed texts ---
    print("Embedding train prompts...")
    train_vecs = get_gemini_embeddings(
        train_texts,
        model=args.gemini_model,
        batch_size=args.batch_size
    )
    print("Embedding test prompts...")
    test_vecs = get_gemini_embeddings(
        test_texts,
        model=args.gemini_model,
        batch_size=args.batch_size
    )

    # sanity check: embeddings not collapsed
    dup_rate = np.mean([np.allclose(train_vecs[i], train_vecs[0]) for i in range(min(200, len(train_vecs)))])
    print("dup_rate(train, first 200):", float(dup_rate))

    # --- map labels to ids ---
    y_train = np.array([label2id[x] for x in train_labels], dtype=np.int64)
    y_test  = np.array([label2id[x] for x in test_labels], dtype=np.int64)

    # --- standardize + logistic regression ---
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_vecs)
    X_test  = scaler.transform(test_vecs)

    clf = LogisticRegression(
        max_iter=2000,
        multi_class="auto",
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    acc = accuracy_score(y_test, preds)
    bal_acc = balanced_accuracy_score(y_test, preds)
    f1w = f1_score(y_test, preds, average="weighted")

    report = classification_report(
        y_test, preds,
        target_names=[id2label[i] for i in range(len(unique_labels))],
        output_dict=True,
        zero_division=0
    )

    metrics = {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "f1_weighted": float(f1w),
        "classification_report": report,
        "num_labels": len(unique_labels),
        "label_counts_train": dict(label_counts),
        "embedding_model": args.gemini_model,
        "embed_field": args.embed_field,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }

    with open(os.path.join(exp_output_dir, "gemini_lr_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # save artifacts
    if args.save_artifacts:
        np.save(os.path.join(exp_output_dir, "train_vecs.npy"), train_vecs)
        np.save(os.path.join(exp_output_dir, "test_vecs.npy"), test_vecs)
        with open(os.path.join(exp_output_dir, "label2id.pkl"), "wb") as f:
            pickle.dump(label2id, f)
        with open(os.path.join(exp_output_dir, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)

    print("Accuracy:", acc)
    print("Balanced acc:", bal_acc)
    print("F1 weighted:", f1w)
    print("Saved to:", exp_output_dir)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment_name", type=str, default="baseline1",
                   help="String name for this run.")
    p.add_argument("--dataset_path", type=str, required=True,
                   help="Path to load_from_disk formatted DatasetDict.")
    p.add_argument("--base_output_dir", type=str, required=True,
                   help="Base output directory.")
    p.add_argument("--gemini_model", type=str, default="models/text-embedding-004",
                   help="Gemini embedding model.")
    p.add_argument("--batch_size", type=int, default=32,
                   help="Batch size for embedding API.")
    p.add_argument("--embed_field", type=str, default="model_input",
                   help="Dataset field to embed.")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--save_artifacts", action="store_true",
                   help="Save embeddings + scaler + label map.")
    return p.parse_args()


if __name__ == "__main__":
    args = get_args()
    eval_supervised_lr(args)
