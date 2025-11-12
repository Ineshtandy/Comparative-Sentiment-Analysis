import os
import json
import torch
import random
import argparse
from typing import List, Tuple

import numpy as np

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.datasets.imdb_loader import load_imdb_raw


# ---------- Config ----------

PROCESSED_DIR = os.path.join("data", "processed")

VOCAB_SIZE = 10_000          # keeping most frequent 10k words from training
PAD_ID = 0                   # id used for padding
OOV_TOKEN = "<UNK>"          # all unknown/rare words map here
RANDOM_SEED = 888            
VAL_RATIO = 0.1              
TRAIN_SIZE = 25_000          


# ---------- Reproducibility ----------

def set_seed(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        # torch not installed; ignore
        pass


# ---------- Text cleaning & labels ----------

def clean_text(text: str) -> str:
    """
    Cleaning:
    - lowercase (Tokenizer also lowercases, but we keep this explicit)
    - strip HTML tags
    - remove non-alphanumeric characters except spaces
    - collapse multiple spaces
    """
    import re

    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags
    text = re.sub(r"[^a-z0-9\s]", " ", text)    # keep letters, digits, spaces
    text = re.sub(r"\s+", " ", text).strip()    # normalize spaces
    return text


def encode_labels(sentiments: List[str]) -> np.ndarray:
    mapping = {"negative": 0, "positive": 1}
    unknown = set(sentiments) - set(mapping.keys())
    if unknown:
        raise ValueError(f"Unexpected sentiment labels found: {unknown}")
    return np.array([mapping[s] for s in sentiments], dtype=np.int64)


# ---------- Splits ----------

def stratified_train_test_split(
    texts: List[str],
    labels: np.ndarray,
    train_size: int = TRAIN_SIZE,
    seed: int = RANDOM_SEED,
) -> Tuple[List[str], np.ndarray, List[str], np.ndarray]:
    """
    Create a 25k train / 25k test split with balanced classes.
    Assumes the full dataset is 50k, originally balanced.
    """
    set_seed(seed)

    texts = np.array(texts)
    labels = np.array(labels)

    idx_pos = np.where(labels == 1)[0]
    idx_neg = np.where(labels == 0)[0]

    np.random.shuffle(idx_pos)
    np.random.shuffle(idx_neg)

    # half of train from pos, half from neg
    train_pos = train_size // 2
    train_neg = train_size - train_pos

    train_idx = np.concatenate([idx_pos[:train_pos], idx_neg[:train_neg]])
    test_idx = np.array([i for i in range(len(labels)) if i not in train_idx])

    np.random.shuffle(train_idx)
    np.random.shuffle(test_idx)

    X_train = texts[train_idx].tolist()
    y_train = labels[train_idx]
    X_test = texts[test_idx].tolist()
    y_test = labels[test_idx]

    return X_train, y_train, X_test, y_test


def create_val_split(
    X_train: List[str],
    y_train: np.ndarray,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
) -> Tuple[List[str], np.ndarray, List[str], np.ndarray]:
    """
    Split training set into (train_final, val) with stratified shuffle.
    """
    set_seed(seed)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    indices = np.arange(len(y_train))
    np.random.shuffle(indices)

    val_size = int(len(y_train) * val_ratio)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    X_train_final = X_train[train_idx].tolist()
    y_train_final = y_train[train_idx]

    X_val = X_train[val_idx].tolist()
    y_val = y_train[val_idx]

    return X_train_final, y_train_final, X_val, y_val


# ---------- Tokenizer helpers ----------

def build_tokenizer(train_texts: List[str]) -> Tokenizer:
    """
    Fit Keras Tokenizer on training texts only.
    Uses:
      - num_words: limit active vocab to top VOCAB_SIZE words
      - oov_token: maps unseen/rare words to a single index
    """
    tokenizer = Tokenizer(
        num_words=VOCAB_SIZE,
        oov_token=OOV_TOKEN,
        lower=True,
        # we already cleaned, so keep filters minimal
        filters=""
    )
    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def save_tokenizer(tokenizer: Tokenizer, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tok_json = tokenizer.to_json()
    with open(path, "w", encoding="utf-8") as f:
        f.write(tok_json)


def texts_to_padded(
    tokenizer: Tokenizer,
    texts: List[str],
    max_len: int,
) -> np.ndarray:
    """
    Convert raw texts -> sequences of ids -> padded/truncated to max_len.
    """
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(
        sequences,
        maxlen=max_len,
        padding="post",      # pad at the end
        truncating="post",   # cut off extra tokens at the end
        value=PAD_ID,
    )
    return padded.astype("int64")


# ---------- Numpy save helpers ----------

def save_split(
    prefix: str,
    X: np.ndarray,
    y: np.ndarray,
):
    """
    Saves:
      {prefix}_X.npy
      {prefix}_y.npy
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    np.save(os.path.join(PROCESSED_DIR, f"{prefix}_X.npy"), X)
    np.save(os.path.join(PROCESSED_DIR, f"{prefix}_y.npy"), y.astype("int64"))


# ---------- Main pipeline ----------

def preprocess_and_save(seq_lens=(25, 50, 100)):
    set_seed(RANDOM_SEED)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # 1. Load raw data
    print("Loading raw IMDb data...")
    df = load_imdb_raw()
    reviews = df["review"].astype(str).tolist()
    sentiments = df["sentiment"].astype(str).tolist()

    # 2. Labels
    print("Encoding labels...")
    labels = encode_labels(sentiments)

    # 3. Clean text
    print("Cleaning texts...")
    cleaned = [clean_text(t) for t in reviews]

    # 4. Train/Test split (25k / 25k)
    print("Creating stratified train/test split (25k/25k)...")
    X_train, y_train, X_test, y_test = stratified_train_test_split(
        cleaned, labels, train_size=TRAIN_SIZE, seed=RANDOM_SEED
    )

    # 5. Train/Val split from train
    print(f"Creating validation split ({int(VAL_RATIO * 100)}% of train)...")
    X_train, y_train, X_val, y_val = create_val_split(
        X_train, y_train, val_ratio=VAL_RATIO, seed=RANDOM_SEED
    )

    # 6. Build tokenizer on TRAIN ONLY
    print("Fitting Keras Tokenizer on training texts...")
    tokenizer = build_tokenizer(X_train)
    tokenizer_path = os.path.join(PROCESSED_DIR, "tokenizer.json")
    save_tokenizer(tokenizer, tokenizer_path)
    print(f"Saved tokenizer to {tokenizer_path}")

    # For reference: effective vocab size (capped by VOCAB_SIZE)
    word_index = tokenizer.word_index
    active_vocab_size = min(VOCAB_SIZE, len(word_index) + 1)  # +1 for reserved index 0
    print(f"Active vocab size (including OOV + PAD): ~{active_vocab_size}")

    # 7. For each sequence length: pad & save splits
    for max_len in seq_lens:
        print(f"Processing sequences with max_len = {max_len}...")

        X_train_pad = texts_to_padded(tokenizer, X_train, max_len)
        X_val_pad = texts_to_padded(tokenizer, X_val, max_len)
        X_test_pad = texts_to_padded(tokenizer, X_test, max_len)

        # Prefix format: imdb_{split}_len{L}
        save_split(f"imdb_train_len{max_len}", X_train_pad, y_train)
        save_split(f"imdb_val_len{max_len}", X_val_pad, y_val)
        save_split(f"imdb_test_len{max_len}", X_test_pad, y_test)

        print(f"Saved train/val/test arrays for length {max_len}.")

    print("Preprocessing complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seq_lens",
        nargs="+",
        type=int,
        default=[25, 50, 100],
        help="Sequence lengths to generate padded datasets for.",
    )
    args = parser.parse_args()
    preprocess_and_save(tuple(args.seq_lens))