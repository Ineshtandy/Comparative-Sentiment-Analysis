import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

PROCESSED_DIR = os.path.join("data", "processed")


class IMDbSequenceDataset(Dataset):
    """
    Wraps preprocessed numpy arrays:
      imdb_{split}_len{L}_X.npy
      imdb_{split}_len{L}_y.npy
    into a PyTorch Dataset.
    """

    def __init__(self, split: str, seq_len: int):
        assert split in ("train", "val", "test"), "split must be train/val/test"
        prefix = f"imdb_{split}_len{seq_len}"
        x_path = os.path.join(PROCESSED_DIR, f"{prefix}_X.npy")
        y_path = os.path.join(PROCESSED_DIR, f"{prefix}_y.npy")

        if not (os.path.exists(x_path) and os.path.exists(y_path)):
            raise FileNotFoundError(
                f"Could not find preprocessed files for split={split}, seq_len={seq_len}. "
                f"Expected: {x_path}, {y_path}. Run preprocess.py first."
            )

        X = np.load(x_path)
        y = np.load(y_path)

        # basic sanity
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"Mismatched X/y sizes in {prefix}: {X.shape[0]} vs {y.shape[0]}")

        self.X = torch.from_numpy(X).long()
        self.y = torch.from_numpy(y).float()  # for BCELoss

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_dataloaders(seq_len: int, batch_size: int = 32, num_workers: int = 0):
    """
    Convenience for train.py:
    Returns train_loader, val_loader, test_loader
    """
    train_ds = IMDbSequenceDataset("train", seq_len)
    val_ds = IMDbSequenceDataset("val", seq_len)
    test_ds = IMDbSequenceDataset("test", seq_len)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader
