"""
==========================================================================
 CHUNK 1.1 — test_chunk_1_1.py — Test Everything We Built
==========================================================================

This test file verifies every component from Chunk 1.1:
    1. Data download works
    2. Tokenizer encodes and decodes correctly
    3. Dataset produces correct (input, target) pairs
    4. DataLoader batches are the right shape

Run this file to confirm Chunk 1.1 is working before moving on.

    python test_chunk_1_1.py

==========================================================================
"""

import os
import sys

# Add project root to path (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from prepare_data import download_shakespeare
from model.tokenizer import CharTokenizer
from model.dataset import TextDataset, create_dataloaders
from model.config import MiniGPTConfig


def test_data_download():
    """Test 1: Can we download/load the Shakespeare dataset?"""
    print("=" * 60)
    print("TEST 1: Data Download")
    print("=" * 60)

    text = download_shakespeare()

    assert len(text) > 100_000, f"Text too short: {len(text)}"
    print(f"✓ Downloaded {len(text):,} characters\n")
    return text


def test_tokenizer(text: str):
    """
    Test 2: Does the tokenizer encode and decode correctly?

    KEY PROPERTY:
        decode(encode(text)) == text
        This must ALWAYS be true. If encoding loses information
        that decoding can't recover, the tokenizer is broken.
    """
    print("=" * 60)
    print("TEST 2: Character Tokenizer")
    print("=" * 60)

    tokenizer = CharTokenizer(text)

    # Test encode/decode roundtrip
    sample = "First Citizen:\nBefore we proceed any further, hear me speak."
    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    print(f"  Original: {repr(sample)}")
    print(f"  Encoded:  {encoded[:20]}... ({len(encoded)} tokens)")
    print(f"  Decoded:  {repr(decoded)}")

    assert decoded == sample, "Roundtrip failed!"
    print(f"✓ Roundtrip encode→decode: PASSED")

    # Show the vocabulary
    print(f"\n  Vocabulary ({tokenizer.vocab_size} chars):")
    print(f"  {repr(''.join(tokenizer.chars))}")

    # Show some encoding examples
    print(f"\n  Encoding examples:")
    for ch in ['a', 'z', 'A', 'Z', ' ', '\n', '.']:
        if ch in tokenizer.char_to_idx:
            print(f"    '{ch}' → {tokenizer.char_to_idx[ch]}")

    print()
    return tokenizer


def test_dataset(text: str, tokenizer: CharTokenizer):
    """
    Test 3: Does the Dataset produce correct (input, target) pairs?

    The CRITICAL check: target[i] == input[i+1]
    Because the model predicts the NEXT token at each position.
    """
    print("=" * 60)
    print("TEST 3: TextDataset")
    print("=" * 60)

    config = MiniGPTConfig()
    config.block_size = 8  # Small block size for testing

    # Encode all text into token IDs
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"  Encoded data shape: {data.shape}")
    print(f"  First 20 token IDs: {data[:20].tolist()}")

    # Create dataset
    dataset = TextDataset(data, config.block_size)
    print(f"  Dataset length: {len(dataset)}")

    # Get one example
    x, y = dataset[0]
    print(f"\n  Example (index=0, block_size={config.block_size}):")
    print(f"  Input  (x): {x.tolist()}")
    print(f"  Target (y): {y.tolist()}")
    print(f"  Decoded x:  {repr(tokenizer.decode(x.tolist()))}")
    print(f"  Decoded y:  {repr(tokenizer.decode(y.tolist()))}")

    # CRITICAL CHECK: y is x shifted by 1
    # x = [t0, t1, t2, t3, t4, t5, t6, t7]
    # y = [t1, t2, t3, t4, t5, t6, t7, t8]
    # So x[1:] should equal y[:-1]
    assert torch.equal(x[1:], y[:-1]), "Target is not input shifted by 1!"
    print(f"\n✓ Target is input shifted by 1: PASSED")

    # Show the prediction task visually
    print(f"\n  What the model must learn at each position:")
    for i in range(len(x)):
        context = tokenizer.decode(x[:i+1].tolist())
        target_char = tokenizer.decode([y[i].item()])
        print(f"    Given {repr(context):>20s} → predict {repr(target_char)}")

    print()
    return data


def test_dataloader(data: torch.Tensor):
    """
    Test 4: Does the DataLoader produce correctly shaped batches?

    Expected shapes:
        x: (batch_size, block_size)
        y: (batch_size, block_size)
    """
    print("=" * 60)
    print("TEST 4: DataLoader")
    print("=" * 60)

    config = MiniGPTConfig()
    # Use small values for testing
    config.block_size = 8
    config.batch_size = 4

    train_loader, val_loader = create_dataloaders(
        data,
        block_size=config.block_size,
        batch_size=config.batch_size
    )

    # Get one batch
    x_batch, y_batch = next(iter(train_loader))

    print(f"\n  Batch shapes:")
    print(f"    x_batch: {x_batch.shape}  (batch_size × block_size)")
    print(f"    y_batch: {y_batch.shape}  (batch_size × block_size)")

    expected_shape = (config.batch_size, config.block_size)
    assert x_batch.shape == expected_shape, f"Wrong shape: {x_batch.shape}"
    assert y_batch.shape == expected_shape, f"Wrong shape: {y_batch.shape}"
    print(f"✓ Batch shapes correct: {expected_shape}")

    # Verify dtypes
    assert x_batch.dtype == torch.long, f"Wrong dtype: {x_batch.dtype}"
    assert y_batch.dtype == torch.long, f"Wrong dtype: {y_batch.dtype}"
    print(f"✓ Dtypes correct: torch.long (required for embedding lookup)")

    # Show one batch item
    print(f"\n  Sample from batch (item 0):")
    print(f"    x: {x_batch[0].tolist()}")
    print(f"    y: {y_batch[0].tolist()}")

    print()


def test_config():
    """Test 5: Config works and can be customized."""
    print("=" * 60)
    print("TEST 5: Configuration")
    print("=" * 60)

    config = MiniGPTConfig()
    print(f"  Default config:")
    print(f"    n_layers:   {config.n_layers}")
    print(f"    n_heads:    {config.n_heads}")
    print(f"    n_embd:     {config.n_embd}")
    print(f"    block_size: {config.block_size}")

    # Test override
    custom = MiniGPTConfig(n_layers=6, n_embd=512)
    assert custom.n_layers == 6
    assert custom.n_embd == 512
    print(f"\n  Custom config (n_layers=6, n_embd=512):")
    print(f"    n_layers: {custom.n_layers}")
    print(f"    n_embd:   {custom.n_embd}")
    print(f"✓ Config override works\n")


# ─── Run All Tests ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║         CHUNK 1.1 — VERIFICATION TESTS                  ║")
    print("║  Dataset · Tokenizer · Training Pairs · DataLoader      ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    # Run tests in order (each builds on the previous)
    test_config()
    text = test_data_download()
    tokenizer = test_tokenizer(text)
    data = test_dataset(text, tokenizer)
    test_dataloader(data)

    print("=" * 60)
    print("ALL CHUNK 1.1 TESTS PASSED ✓")
    print("=" * 60)
    print()
    print("What we built:")
    print("  1. Config      — All hyperparameters in one place")
    print("  2. Data prep   — Shakespeare dataset downloaded")
    print("  3. Tokenizer   — Character → integer mapping (and back)")
    print("  4. Dataset     — Creates (input, target) pairs shifted by 1")
    print("  5. DataLoader  — Batches examples for efficient training")
    print()
    print("Next: Chunk 1.2 — Token Embedding + Positional Encoding")
