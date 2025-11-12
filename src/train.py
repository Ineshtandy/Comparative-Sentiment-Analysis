import os
import csv
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from tensorflow.keras.preprocessing.text import tokenizer_from_json

from src.models import build_model
from src.dataset import create_dataloaders, PROCESSED_DIR
from src.metrics import binary_accuracy, macro_f1_binary


RESULTS_DIR = "results"
METRICS_CSV = os.path.join(RESULTS_DIR, "metrics.csv")
RANDOM_SEED = 42


# ---------- Reproducibility ----------

def set_seed(seed=RANDOM_SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------- Helpers ----------

def load_tokenizer_vocab_size():
    """
    Load tokenizer.json and infer vocab_size to use in embedding.
    Ensures consistency with preprocessing.
    """
    tok_path = os.path.join(PROCESSED_DIR, "tokenizer.json")
    if not os.path.exists(tok_path):
        raise FileNotFoundError(
            f"tokenizer.json not found at {tok_path}. Run preprocess.py first."
        )

    with open(tok_path, "r", encoding="utf-8") as f:
        tok_json = f.read()

    tokenizer = tokenizer_from_json(tok_json)

    # Prefer tokenizer.num_words if set; else derive from word_index.
    if tokenizer.num_words is not None:
        vocab_size = tokenizer.num_words
    else:
        vocab_size = len(tokenizer.word_index) + 1  # +1 because indices start at 1

    # Safety: ensure at least max index + 1
    # This defends against any stray larger ids.
    # We only inspect train set for speed.
    train_x_path_candidates = [
        f for f in os.listdir(PROCESSED_DIR)
        if f.startswith("imdb_train_len") and f.endswith("_X.npy")
    ]
    if train_x_path_candidates:
        sample_path = os.path.join(PROCESSED_DIR, train_x_path_candidates[0])
        X_sample = np.load(sample_path)
        max_id = int(X_sample.max())
        vocab_size = max(vocab_size, max_id + 1)

    return vocab_size


def get_optimizer(name, params, lr):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    elif name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    elif name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    else:
        raise ValueError(f"Unsupported optimizer: {name}")


def evaluate(model, data_loader, device):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for X, y in data_loader:
            X = X.to(device)
            y = y.to(device)

            probs = model(X)
            all_probs.append(probs.detach().cpu().numpy())
            all_labels.append(y.detach().cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    acc = binary_accuracy(all_labels, all_probs)
    f1 = macro_f1_binary(all_labels, all_probs)
    return acc, f1


def append_metrics_row(row_dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    file_exists = os.path.exists(METRICS_CSV)
    with open(METRICS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row_dict.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


# ---------- Training loop ----------

def train_one_config(args):
    set_seed(RANDOM_SEED)

    device = torch.device("mps" if torch.mps.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    # Data
    train_loader, val_loader, test_loader = create_dataloaders(
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_workers=0,
    )

    # Vocab size from tokenizer
    vocab_size = load_tokenizer_vocab_size()
    print(f"Using vocab_size = {vocab_size}")

    # Model
    model = build_model(
        model_type=args.model_type,
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        activation=args.activation,
        pad_idx=0,
    ).to(device)

    # Loss + optimizer
    criterion = nn.BCELoss()
    optimizer = get_optimizer(args.optimizer, model.parameters(), lr=args.lr)

    # Optionally track epoch times
    epoch_times = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        start_time = time.time()

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            probs = model(X)
            loss = criterion(probs, y)
            loss.backward()

            # Gradient clipping (if enabled)
            if args.clip_grad is not None and args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_grad)

            optimizer.step()
            epoch_loss += loss.item() * X.size(0)

        end_time = time.time()
        avg_loss = epoch_loss / len(train_loader.dataset)
        epoch_time = end_time - start_time
        epoch_times.append(epoch_time)

        # Validation metrics
        val_acc, val_f1 = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"- Loss: {avg_loss:.4f} "
            f"- Val Acc: {val_acc:.4f} "
            f"- Val F1: {val_f1:.4f} "
            f"- Time: {epoch_time:.2f}s"
        )

    # Final test evaluation
    test_acc, test_f1 = evaluate(model, test_loader, device)
    avg_epoch_time = float(np.mean(epoch_times)) if epoch_times else 0.0

    print(f"\nFinal Test Acc: {test_acc:.4f} | Test Macro F1: {test_f1:.4f}")
    print(f"Avg Train Epoch Time: {avg_epoch_time:.2f}s")

    # Log run config + results
    run_info = {
        "model_type": args.model_type,
        "activation": args.activation,
        "optimizer": args.optimizer,
        "seq_len": args.seq_len,
        "embedding_dim": args.embedding_dim,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "clip_grad": args.clip_grad if args.clip_grad is not None else 0.0,
        "lr": args.lr,
        "avg_epoch_time_sec": round(avg_epoch_time, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
    }

    append_metrics_row(run_info)
    print(f"Run logged to {METRICS_CSV}")


# ---------- CLI ----------

def parse_args():
    parser = argparse.ArgumentParser(description="Train RNN/LSTM/BiLSTM on IMDb")

    parser.add_argument("--model_type", type=str, default="lstm",
                        choices=["rnn", "lstm", "bilstm"],
                        help="Model architecture.")
    parser.add_argument("--activation", type=str, default="tanh",
                        choices=["tanh", "relu", "sigmoid", "none", "identity"],
                        help="Activation on final hidden state.")
    parser.add_argument("--optimizer", type=str, default="adam",
                        choices=["adam", "sgd", "rmsprop"],
                        help="Optimizer.")
    parser.add_argument("--seq_len", type=int, default=50,
                        help="Sequence length (25, 50, 100) matching preprocessed files.")
    parser.add_argument("--embedding_dim", type=int, default=100)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--clip_grad", type=float, default=0.0,
                        help="Max grad-norm for clipping; 0 disables.")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU even if CUDA is available.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Normalize clip_grad argument: 0 => None/disabled
    if args.clip_grad is not None and args.clip_grad <= 0:
        args.clip_grad = None
    train_one_config(args)
