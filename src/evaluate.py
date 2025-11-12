"""
Evaluation script for IMDb sentiment analysis models.
Loads a trained model with specified hyperparameters and evaluates on the test set.
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn

from tensorflow.keras.preprocessing.text import tokenizer_from_json

from src.models import build_model
from src.dataset import create_dataloaders, PROCESSED_DIR
from src.metrics import binary_accuracy, macro_f1_binary


def load_tokenizer_vocab_size():
    """Load tokenizer and infer vocab size."""
    tok_path = os.path.join(PROCESSED_DIR, "tokenizer.json")
    if not os.path.exists(tok_path):
        raise FileNotFoundError(f"tokenizer.json not found at {tok_path}")
    
    with open(tok_path, "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())
    
    if tokenizer.num_words is not None:
        vocab_size = tokenizer.num_words
    else:
        vocab_size = len(tokenizer.word_index) + 1
    
    return vocab_size


def evaluate_model(args):
    """Evaluate model on test set."""
    # Set device
    device = torch.device("mps" if torch.mps.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")
    
    # Load test data
    print(f"Loading test data (seq_len={args.seq_len})...")
    _, _, test_loader = create_dataloaders(
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_workers=0
    )
    
    # Build model
    vocab_size = load_tokenizer_vocab_size()
    print(f"Building {args.model_type.upper()} model (vocab_size={vocab_size})...")
    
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
    
    print(f"Model configuration:")
    print(f"  - Architecture: {args.model_type}")
    print(f"  - Activation: {args.activation}")
    print(f"  - Hidden size: {args.hidden_size}")
    print(f"  - Num layers: {args.num_layers}")
    print(f"  - Dropout: {args.dropout}")
    print(f"  - Sequence length: {args.seq_len}")
    
    # Evaluate on test set
    print(f"\nEvaluating on {len(test_loader.dataset)} test samples...")
    model.eval()
    
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            probs = model(X)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.numpy())
    
    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    
    # Compute metrics
    acc = binary_accuracy(all_labels, all_probs)
    f1 = macro_f1_binary(all_labels, all_probs)
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"Test Accuracy:   {acc:.4f}")
    print(f"Test Macro F1:   {f1:.4f}")
    print("="*60)
    
    return acc, f1


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate IMDb sentiment analysis model on test set"
    )
    
    parser.add_argument("--model_type", type=str, required=True,
                        choices=["rnn", "lstm", "bilstm"],
                        help="Model architecture")
    parser.add_argument("--activation", type=str, default="tanh",
                        choices=["tanh", "relu", "sigmoid", "none", "identity"],
                        help="Activation function on final hidden state")
    parser.add_argument("--optimizer", type=str, default="adam",
                        choices=["adam", "sgd", "rmsprop"],
                        help="Optimizer (not used during eval, for consistency)")
    parser.add_argument("--seq_len", type=int, required=True,
                        choices=[25, 50, 100],
                        help="Sequence length (must match preprocessing)")
    parser.add_argument("--embedding_dim", type=int, default=100,
                        help="Embedding dimension")
    parser.add_argument("--hidden_size", type=int, default=64,
                        help="Hidden layer size")
    parser.add_argument("--num_layers", type=int, default=2,
                        help="Number of RNN layers")
    parser.add_argument("--dropout", type=float, default=0.5,
                        help="Dropout rate")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for evaluation")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU even if GPU is available")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(args)
