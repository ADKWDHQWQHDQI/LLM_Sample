"""
==========================================================================
 CHUNK 1.1 — dataset.py — Dataset & DataLoader for Next-Token Prediction
==========================================================================

WHAT THIS FILE DOES:
    Converts raw text into training examples for next-token prediction.

THE KEY INSIGHT — How Training Pairs Are Created:
    ─────────────────────────────────────────────────────
    Given text: "hello world"
    Encoded:    [h, e, l, l, o, ' ', w, o, r, l, d]
                 0  1  2  3  4   5   6  7  8  9  10   ← positions

    For a context window of size 4 (block_size=4), we create:

    Input (x):     [h, e, l, l]      positions 0-3
    Target (y):    [e, l, l, o]      positions 1-4

    The target is SHIFTED BY ONE position.
    For each position, the model must predict the NEXT token:
        Given 'h'           → predict 'e'
        Given 'h','e'       → predict 'l'
        Given 'h','e','l'   → predict 'l'
        Given 'h','e','l','l' → predict 'o'

    This is the ENTIRE training objective of GPT:
    "Given the previous tokens, predict the next one."
    ─────────────────────────────────────────────────────

WHY WE USE RANDOM CHUNKS:
    The full text might be millions of characters long.
    Each training step, we randomly sample a chunk of size `block_size`
    from somewhere in the text. This gives us:
    1. Variety — model sees different parts of the text each time
    2. Efficiency — we don't need to iterate sequentially

PYTORCH CONCEPTS USED:
    - torch.utils.data.Dataset: Defines how to get one training example
    - torch.utils.data.DataLoader: Batches examples, shuffles, parallelizes
==========================================================================
"""

import torch
from torch.utils.data import Dataset, DataLoader


class TextDataset(Dataset):
    """
    A PyTorch Dataset for next-token prediction.

    Each __getitem__ call returns:
        x: tensor of shape (block_size,)   — input token IDs
        y: tensor of shape (block_size,)   — target token IDs (shifted by 1)
    """

    def __init__(self, data: torch.Tensor, block_size: int):
        """
        Args:
            data:       1D tensor of ALL token IDs (the entire encoded corpus)
            block_size: Context window length (how many tokens the model sees at once)

        Example:
            data = tensor([46, 47, 50, 50, 53, 1, 61, 53, 56, 50, 42])
            block_size = 4

            Possible training example starting at position 2:
                x = data[2:6]  = [50, 50, 53, 1]
                y = data[3:7]  = [50, 53, 1, 61]
        """
        self.data = data
        self.block_size = block_size

    def __len__(self):
        """
        How many training examples can we extract?

        We need block_size tokens for input + 1 more for the last target.
        So the number of valid starting positions = len(data) - block_size.

        Example: data has 1000 tokens, block_size=128
                 → 1000 - 128 = 872 valid starting positions
        """
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        """
        Get one training example.

        Args:
            idx: Starting position in the text

        Returns:
            x: Input tokens  — data[idx : idx + block_size]
            y: Target tokens — data[idx+1 : idx + block_size + 1]

        Visually:
            data: [..., t_idx, t_idx+1, t_idx+2, ..., t_idx+block_size, ...]
            x:         [t_idx, t_idx+1, t_idx+2, ..., t_idx+block_size-1]
            y:               [t_idx+1, t_idx+2, ..., t_idx+block_size]
                              ↑ shifted by 1
        """
        x = self.data[idx     : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


def create_dataloaders(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    train_split: float = 0.9
):
    """
    Split data into train/val and create DataLoaders.

    Args:
        data:        1D tensor of all token IDs
        block_size:  Context window size
        batch_size:  Number of examples per batch
        train_split: Fraction of data for training (rest = validation)

    Returns:
        train_loader: DataLoader for training set
        val_loader:   DataLoader for validation set

    WHY TRAIN/VAL SPLIT?
        We need to check if the model is actually LEARNING patterns,
        not just memorizing. Validation loss on unseen data tells us this.

        Train data: Model learns from this (updates weights)
        Val data:   Model is tested on this (no weight updates)

        If train_loss drops but val_loss doesn't → overfitting
        If both drop together → genuine learning ✓
    """
    # Split point: 90% train, 10% validation
    n = int(train_split * len(data))
    train_data = data[:n]
    val_data = data[n:]

    print(f"[Dataset] Total tokens:      {len(data):,}")
    print(f"[Dataset] Training tokens:   {len(train_data):,}")
    print(f"[Dataset] Validation tokens: {len(val_data):,}")
    print(f"[Dataset] Block size:        {block_size}")
    print(f"[Dataset] Batch size:        {batch_size}")

    # Create Dataset objects
    train_dataset = TextDataset(train_data, block_size)
    val_dataset = TextDataset(val_data, block_size)

    print(f"[Dataset] Training examples: {len(train_dataset):,}")
    print(f"[Dataset] Validation examples: {len(val_dataset):,}")

    # Create DataLoaders
    # shuffle=True for training (random order each epoch → better learning)
    # shuffle=False for validation (consistent evaluation)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,    # Random order for training
        drop_last=True   # Drop incomplete last batch (keeps batch_size consistent)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,   # Deterministic order for validation
        drop_last=True
    )

    print(f"[Dataset] Training batches per epoch: {len(train_loader)}")
    print(f"[Dataset] Validation batches: {len(val_loader)}")

    return train_loader, val_loader
