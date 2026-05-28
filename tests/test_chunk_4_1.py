"""
==========================================================================
 CHUNK 4.1 — Test Suite: Train on Shakespeare
==========================================================================

 Unlike Chunk 3.2 (which tested training MECHANICS in isolation),
 this chunk tests the REAL training pipeline on REAL Shakespeare data:

   Shakespeare.txt → CharTokenizer → DataLoaders → MiniGPT → Train!

 WHAT'S NEW IN THIS CHUNK:
   ┌─────────────────────────────────────────────────────────────┐
   │  Chunk 3.2 tested:               Chunk 4.1 tests:          │
   │  ─────────────────               ──────────────────         │
   │  • compute_loss mechanics         • Full pipeline end-to-end│
   │  • Training loop structure        • Loss drops on REAL data │
   │  • Checkpoint save/load           • Best checkpoint AUTO-   │
   │  • Synthetic/tiny data              saved during training   │
   │                                   • Model learns Shakespeare│
   │                                   • Diminishing returns     │
   │                                   • Reproducibility         │
   │                                   • Full-size 3.2M model    │
   └─────────────────────────────────────────────────────────────┘

 EXPECTED TRAINING BEHAVIOR:

   Loss vs Steps (approximate):

   4.2 ┤ ×
       │  ╲
   3.5 ┤   ╲          ← Rapid early learning
       │    ╲            (common chars, spaces)
   3.0 ┤     ╲
       │      ‾╲
   2.5 ┤        ‾──╲    ← Learning words
       │            ‾──╲
   2.0 ┤               ‾──────╲  ← Learning phrases
       │                       ‾──────────  ← Diminishing returns
   1.5 ┤
       └────┬────┬────┬────┬────┬────┬───
            0  200  500  1K   2K   3K  5K  steps

 TEST DURATIONS (approximate, on CPU):
   Tests 1-2:   < 5 seconds each  (no training)
   Tests 3-6:   10-30 seconds each (200-500 steps, small model)
   Tests 7-8:   10-25 seconds each (100-300 steps, small model)
   Tests 9-10:  20-90 seconds each (100 steps, full model)
   Total:       ~2-5 minutes

==========================================================================
"""

import os
import sys
import time
import math
import tempfile
import shutil
import torch

# ── Fix Windows encoding when stdout is redirected to a file ──────────
# Windows uses cp1252 by default, which can't handle Unicode chars like →, ✓, ✗
# We force UTF-8 so our pretty-printed output works everywhere.
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# Add project root to path (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import MiniGPTConfig
from model.tokenizer import CharTokenizer
from model.dataset import create_dataloaders
from model.minigpt import MiniGPT
from train import (
    compute_loss,
    estimate_loss,
    train,
    save_checkpoint,
    load_checkpoint,
)


# ═══════════════════════════════════════════════════════════════════════
#  Test Utilities
# ═══════════════════════════════════════════════════════════════════════


def load_shakespeare():
    """
    Load Shakespeare text and return (text, tokenizer, data_tensor).

    This is the SAME data pipeline used in the real training script.
    We reuse it across tests to avoid re-reading the file each time.
    """
    data_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "shakespeare.txt",
    )
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    return text, tokenizer, data


def make_small_config(vocab_size=65):
    """
    Create a SMALL config for fast testing.

    WHY a smaller model?
      The full model (3.2M params) is slow on CPU.
      This config (~50K-100K params) trains 10-30× faster,
      letting us test training dynamics without waiting.

    Config: n_layers=2, n_heads=2, n_embd=64, block_size=32
    """
    return MiniGPTConfig(
        n_layers=2,
        n_heads=2,
        n_embd=64,
        block_size=32,
        vocab_size=vocab_size,
        batch_size=16,
        learning_rate=1e-3,    # Higher LR → faster convergence in tests
        eval_interval=50,
        eval_iters=5,
        num_epochs=1,
        dropout=0.0,           # No dropout → deterministic behavior
    )


# Cache Shakespeare data across tests (loaded once, used many times)
_shakespeare_cache = None


def get_shakespeare():
    """Get cached Shakespeare data (avoids re-reading file for each test)."""
    global _shakespeare_cache
    if _shakespeare_cache is None:
        _shakespeare_cache = load_shakespeare()
    return _shakespeare_cache


# ═══════════════════════════════════════════════════════════════════════
#  Test Registry
# ═══════════════════════════════════════════════════════════════════════

TESTS = []
RESULTS = {'passed': 0, 'failed': 0}


def test(name):
    """Decorator to register a test function."""
    def decorator(fn):
        TESTS.append((name, fn))
        return fn
    return decorator


# ═══════════════════════════════════════════════════════════════════════
#  TEST 1: Full Data Pipeline
# ═══════════════════════════════════════════════════════════════════════


@test("Full data pipeline (Shakespeare → DataLoaders)")
def test_data_pipeline():
    """
    Verify the complete data pipeline works end-to-end:

        shakespeare.txt → CharTokenizer → encode → DataLoaders → batches

    This is a SMOKE TEST: if this fails, nothing else will work.
    """
    text, tokenizer, data = get_shakespeare()

    # ── Verify Shakespeare text ───────────────────────────────────────
    assert len(text) > 1_000_000, \
        f"Shakespeare too short: {len(text)} chars (expected >1M)"

    # ── Verify tokenizer ──────────────────────────────────────────────
    assert tokenizer.vocab_size == 65, \
        f"Expected 65 unique chars, got {tokenizer.vocab_size}"

    # ── Verify encoding ───────────────────────────────────────────────
    assert len(data) == len(text), \
        f"Encoded length {len(data)} != text length {len(text)}"

    # ── Verify DataLoaders produce correct batches ────────────────────
    config = make_small_config(vocab_size=65)
    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    x, y = next(iter(train_loader))
    assert x.shape == (config.batch_size, config.block_size), \
        f"Input shape {x.shape}, expected ({config.batch_size}, {config.block_size})"
    assert y.shape == (config.batch_size, config.block_size), \
        f"Target shape {y.shape}, expected ({config.batch_size}, {config.block_size})"

    # All token IDs should be valid (0 to vocab_size-1)
    assert x.min() >= 0 and x.max() < 65, "Input tokens out of range"
    assert y.min() >= 0 and y.max() < 65, "Target tokens out of range"

    print(f"✓  {len(text):,} chars → vocab={tokenizer.vocab_size} → "
          f"{len(data):,} tokens → batch ({x.shape[0]}, {x.shape[1]})")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 2: Initial Loss ≈ -ln(1/65) ≈ 4.17
# ═══════════════════════════════════════════════════════════════════════


@test("Initial loss ≈ -ln(1/65) ≈ 4.17 on Shakespeare")
def test_initial_loss():
    """
    Before any training, the model outputs random predictions.

    WHY loss ≈ 4.17?
      - There are 65 possible characters
      - A random model assigns ~equal probability to each: 1/65
      - Loss = -ln(1/65) = ln(65) ≈ 4.1744

    This verifies the model is initialized "normally" — not broken.
    If initial loss is way off (e.g., 0.5 or 10.0), something is wrong
    with the model architecture or initialization.
    """
    text, tokenizer, data = get_shakespeare()
    config = make_small_config(vocab_size=tokenizer.vocab_size)

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    model = MiniGPT(config)
    model.eval()

    losses = estimate_loss(model, train_loader, val_loader, eval_iters=10)

    expected = -math.log(1 / 65)  # 4.1744

    # Random init gives ~4.0-4.4 (within 0.5 of theoretical)
    assert abs(losses['train'] - expected) < 0.5, \
        f"Initial train loss {losses['train']:.4f} too far from expected {expected:.4f}"
    assert abs(losses['val'] - expected) < 0.5, \
        f"Initial val loss {losses['val']:.4f} too far from expected {expected:.4f}"

    print(f"✓  Initial: train={losses['train']:.4f}, val={losses['val']:.4f} "
          f"(expected ≈ {expected:.4f})")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 3: Training Reduces Loss (200 steps)
# ═══════════════════════════════════════════════════════════════════════


@test("Loss decreases in 200 training steps")
def test_loss_decreases_200_steps():
    """
    Train for 200 steps on Shakespeare and verify loss drops.

    This is the FUNDAMENTAL test: does the model LEARN?

    200 steps is enough to learn:
      - Which characters are common (e, t, a, o, n, s, ...)
      - That spaces exist and separate words
      - Basic character bigram patterns ("th", "he", "in", ...)

    We use a small model (64-dim, 2 layers) for speed.
    """
    text, tokenizer, data = get_shakespeare()
    config = make_small_config(vocab_size=tokenizer.vocab_size)
    config.eval_interval = 50

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    torch.manual_seed(42)
    model = MiniGPT(config)

    start = time.time()
    history = train(model, train_loader, val_loader, config, max_steps=200)
    elapsed = time.time() - start

    initial_loss = history['val_losses'][0]
    final_loss = history['val_losses'][-1]

    # ── Loss MUST decrease ────────────────────────────────────────────
    assert final_loss < initial_loss, \
        f"Loss didn't decrease: {initial_loss:.4f} → {final_loss:.4f}"

    # ── At least 10% improvement ──────────────────────────────────────
    decrease_pct = (1 - final_loss / initial_loss) * 100
    assert decrease_pct > 10, \
        f"Only {decrease_pct:.1f}% decrease — expected > 10%"

    steps_per_sec = 200 / elapsed
    print(f"✓  Loss: {initial_loss:.4f} → {final_loss:.4f} "
          f"({decrease_pct:.1f}% ↓, {elapsed:.1f}s, "
          f"{steps_per_sec:.1f} steps/sec)")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 4: Best Checkpoint Auto-Saved During Training
# ═══════════════════════════════════════════════════════════════════════


@test("Best checkpoint saved automatically during training")
def test_best_checkpoint_saved():
    """
    When checkpoint_dir is provided, train() should AUTO-SAVE the
    best model (lowest validation loss) during training.

    WHY auto-save the BEST model?

      ┌──────────────────────────────────────────────┐
      │  val_loss                                     │
      │    4.2 ╲                                      │
      │         ╲                                     │
      │    3.0   ╲                                    │
      │           ╲_____                              │
      │    2.0          ╲___★ best                    │
      │                     ╲___________              │
      │    1.8                  ↗ overfitting starts   │
      │                       ╱                       │
      │    2.0 ──────────────╱                        │
      │                                               │
      │    0   500   1000  1500  2000  steps          │
      └──────────────────────────────────────────────┘

      Training might overfit later, so we save the checkpoint
      at the ★ point where val_loss is LOWEST.
    """
    text, tokenizer, data = get_shakespeare()
    config = make_small_config(vocab_size=tokenizer.vocab_size)
    config.eval_interval = 50

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    # Create temporary directory for checkpoints
    tmp_dir = tempfile.mkdtemp()
    try:
        torch.manual_seed(42)
        model = MiniGPT(config)

        history = train(
            model, train_loader, val_loader, config,
            max_steps=200,
            checkpoint_dir=tmp_dir,
        )

        # ── Best checkpoint file should exist ─────────────────────────
        best_path = os.path.join(tmp_dir, 'best_model.pt')
        assert os.path.exists(best_path), \
            f"Best checkpoint not found at {best_path}"

        # ── History should contain best info ──────────────────────────
        assert 'best_val_loss' in history, "History missing 'best_val_loss'"
        assert 'best_step' in history, "History missing 'best_step'"
        assert 'best_checkpoint_path' in history, \
            "History missing 'best_checkpoint_path'"

        # ── Best loss should be the minimum val loss ──────────────────
        min_val = min(history['val_losses'])
        assert abs(history['best_val_loss'] - min_val) < 1e-6, \
            f"best_val_loss {history['best_val_loss']:.4f} != " \
            f"min(val_losses) {min_val:.4f}"

        file_size = os.path.getsize(best_path)
        print(f"✓  Best checkpoint saved ({file_size / 1024:.0f} KB, "
              f"step={history['best_step']}, "
              f"loss={history['best_val_loss']:.4f})")
    finally:
        shutil.rmtree(tmp_dir)


# ═══════════════════════════════════════════════════════════════════════
#  TEST 5: Checkpoint Contains All Required Fields
# ═══════════════════════════════════════════════════════════════════════


@test("Checkpoint has model, optimizer, config, step, loss")
def test_checkpoint_contents():
    """
    Verify the best checkpoint contains EVERYTHING needed to:
      1. Resume training (model weights + optimizer state)
      2. Run inference (model weights + config)
      3. Know training progress (step + loss)

    A checkpoint is a Python dict saved with torch.save():

        checkpoint = {
            'model_state_dict':     {...all 3.2M weights...},
            'optimizer_state_dict': {...Adam momentum/variance...},
            'config':               {...hyperparameters...},
            'step':                 1500,
            'loss':                 1.823,
        }
    """
    text, tokenizer, data = get_shakespeare()
    config = make_small_config(vocab_size=tokenizer.vocab_size)
    config.eval_interval = 50

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    tmp_dir = tempfile.mkdtemp()
    try:
        torch.manual_seed(42)
        model = MiniGPT(config)

        train(model, train_loader, val_loader, config,
              max_steps=200, checkpoint_dir=tmp_dir)

        # ── Load the checkpoint ───────────────────────────────────────
        best_path = os.path.join(tmp_dir, 'best_model.pt')
        checkpoint = load_checkpoint(best_path)

        # ── Check all required keys ───────────────────────────────────
        required_keys = [
            'model_state_dict',
            'optimizer_state_dict',
            'config',
            'step',
            'loss',
        ]
        for key in required_keys:
            assert key in checkpoint, f"Checkpoint missing key: '{key}'"

        # ── Model state dict should have parameters ───────────────────
        assert len(checkpoint['model_state_dict']) > 0, \
            "Empty model state dict"

        # ── Optimizer state dict should exist (saved during training) ─
        assert checkpoint['optimizer_state_dict'] is not None, \
            "Optimizer state dict is None (should be saved during training)"

        # ── Config should be a dict with correct vocab ────────────────
        assert isinstance(checkpoint['config'], dict), "Config not a dict"
        assert checkpoint['config']['vocab_size'] == 65, \
            f"Config vocab_size = {checkpoint['config']['vocab_size']}, expected 65"

        # ── Step should be positive ───────────────────────────────────
        assert checkpoint['step'] > 0, \
            f"Step = {checkpoint['step']}, expected > 0"

        # ── Loss should be reasonable (better than random) ────────────
        assert 0 < checkpoint['loss'] < 4.5, \
            f"Loss = {checkpoint['loss']}, expected 0 < loss < 4.5"

        print(f"✓  Checkpoint has all {len(required_keys)} required fields "
              f"({len(checkpoint['model_state_dict'])} weight tensors, "
              f"step={checkpoint['step']}, loss={checkpoint['loss']:.4f})")
    finally:
        shutil.rmtree(tmp_dir)


# ═══════════════════════════════════════════════════════════════════════
#  TEST 6: Load Checkpoint → Model Produces Valid Outputs
# ═══════════════════════════════════════════════════════════════════════


@test("Load checkpoint → model produces valid outputs")
def test_load_and_use_checkpoint():
    """
    The checkpoint cycle:

        Train model → Save best checkpoint → Load into FRESH model → Use it

    This is how we'll use the model in Chunk 4.2 for text generation:
      1. Load checkpoint from disk
      2. Recreate model from saved config
      3. Load weights into model
      4. Generate text!

    We verify the loaded model:
      - Produces correct output shapes
      - Gives finite (non-NaN, non-inf) values
      - Has learned something (loss < random 4.17)
    """
    text, tokenizer, data = get_shakespeare()
    config = make_small_config(vocab_size=tokenizer.vocab_size)
    config.eval_interval = 50

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    tmp_dir = tempfile.mkdtemp()
    try:
        # ── Train a model ─────────────────────────────────────────────
        torch.manual_seed(42)
        model = MiniGPT(config)
        train(model, train_loader, val_loader, config,
              max_steps=100, checkpoint_dir=tmp_dir)

        # ── Load checkpoint into a FRESH model ────────────────────────
        checkpoint = load_checkpoint(os.path.join(tmp_dir, 'best_model.pt'))
        fresh_config = MiniGPTConfig(**checkpoint['config'])
        fresh_model = MiniGPT(fresh_config)
        fresh_model.load_state_dict(checkpoint['model_state_dict'])
        fresh_model.eval()

        # ── Verify output shape ───────────────────────────────────────
        sample_input = torch.randint(0, 65, (1, config.block_size))
        with torch.no_grad():
            output = fresh_model(sample_input)

        expected_shape = (1, config.block_size, 65)
        assert output.shape == expected_shape, \
            f"Output shape {output.shape} != expected {expected_shape}"

        # ── Verify outputs are finite ─────────────────────────────────
        assert torch.isfinite(output).all(), \
            "Loaded model produces non-finite outputs (NaN or Inf)"

        # ── Verify model has learned (loss < random) ──────────────────
        x, y = next(iter(val_loader))
        with torch.no_grad():
            logits = fresh_model(x)
            loss = compute_loss(logits, y)

        assert loss.item() < 4.0, \
            f"Loaded model loss = {loss.item():.4f}, expected < 4.0 " \
            f"(some learning should be preserved)"

        print(f"✓  Loaded model: shape {output.shape}, "
              f"val loss = {loss.item():.4f} (< 4.0 = learning preserved)")
    finally:
        shutil.rmtree(tmp_dir)


# ═══════════════════════════════════════════════════════════════════════
#  TEST 7: Diminishing Returns
# ═══════════════════════════════════════════════════════════════════════


@test("Diminishing returns — early drops > later drops")
def test_diminishing_returns():
    """
    Loss should drop QUICKLY at first, then more SLOWLY.

    WHY?
      ┌───────────────────────────────────────────────────────────┐
      │  Early training (first 100 steps):                        │
      │    Easy wins! Learn that 'e' is the most common letter,   │
      │    spaces separate words, newlines exist, etc.             │
      │    → Big loss drops per step                               │
      │                                                            │
      │  Later training (after 300+ steps):                       │
      │    Must learn harder patterns: word structure,             │
      │    common phrases, character-level grammar.                │
      │    → Smaller loss drops per step (diminishing returns)     │
      └───────────────────────────────────────────────────────────┘

    This is a FUNDAMENTAL property of gradient descent:
      - Large gradients early → big updates → rapid improvement
      - As loss decreases → smaller gradients → slower improvement
    """
    text, tokenizer, data = get_shakespeare()
    config = make_small_config(vocab_size=tokenizer.vocab_size)
    config.eval_interval = 100

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    torch.manual_seed(42)
    model = MiniGPT(config)

    history = train(model, train_loader, val_loader, config, max_steps=500)

    val_losses = history['val_losses']
    steps = history['steps']

    # Need at least 4 checkpoints to compare early vs late
    assert len(val_losses) >= 4, \
        f"Only {len(val_losses)} checkpoints, need >= 4"

    # Compare drop in first half vs second half
    mid = len(val_losses) // 2
    early_drop = val_losses[0] - val_losses[mid]
    late_drop = val_losses[mid] - val_losses[-1]

    # Early improvement should be larger (or at least positive)
    assert early_drop > 0, f"No improvement in first half: {early_drop:.4f}"

    # Early drop should be LARGER than late drop
    # (This is the diminishing returns property)
    assert early_drop > late_drop, \
        f"Early drop ({early_drop:.4f}) should be > late drop ({late_drop:.4f})"

    print(f"✓  Early drop: {early_drop:.4f} (steps 0→{steps[mid]})")
    print(f"    Late drop:  {late_drop:.4f} (steps {steps[mid]}→{steps[-1]})")
    print(f"    Losses: {' → '.join(f'{l:.3f}' for l in val_losses)}")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 8: Trained Model Prefers Shakespeare Over Random
# ═══════════════════════════════════════════════════════════════════════


@test("Trained model: lower loss on Shakespeare than random")
def test_prefers_shakespeare_over_random():
    """
    After training, the model should assign LOWER loss (higher probability)
    to REAL Shakespeare text than to RANDOM character sequences.

    WHY?
      - The model has learned Shakespeare's character patterns
      - Real text has predictable patterns: "th", "the", "and", etc.
      - Random text has NO patterns — every character is equally likely

    If the model has learned ANYTHING, it will:
      - Assign P("h" after "t") >> P("q" after "t")
      - Assign P(" " after ".") >> P("x" after ".")
      - Result: LOWER average loss on real text, HIGHER on random

    This is what it means for a language model to "understand" language:
      it assigns higher probability to likely sequences.
    """
    text, tokenizer, data = get_shakespeare()
    config = make_small_config(vocab_size=tokenizer.vocab_size)
    config.eval_interval = 100

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    torch.manual_seed(42)
    model = MiniGPT(config)
    train(model, train_loader, val_loader, config, max_steps=300)

    model.eval()

    # ── Real Shakespeare batch ────────────────────────────────────────
    real_x, real_y = next(iter(val_loader))

    # ── Random batch (same shape, random token IDs) ───────────────────
    #
    # Random targets are INDEPENDENT of inputs — no pattern to learn.
    # Even a perfect model can't predict random targets better than
    # chance (loss ≈ ln(65) ≈ 4.17).
    #
    random_x = torch.randint(0, 65, real_x.shape)
    random_y = torch.randint(0, 65, real_y.shape)

    with torch.no_grad():
        real_logits = model(real_x)
        real_loss = compute_loss(real_logits, real_y).item()

        random_logits = model(random_x)
        random_loss = compute_loss(random_logits, random_y).item()

    # ── Model should prefer Shakespeare ───────────────────────────────
    assert real_loss < random_loss, \
        f"Model doesn't prefer Shakespeare! " \
        f"real={real_loss:.4f}, random={random_loss:.4f}"

    improvement = (1 - real_loss / random_loss) * 100
    print(f"✓  Shakespeare loss: {real_loss:.4f}, "
          f"Random loss: {random_loss:.4f} "
          f"({improvement:.1f}% better on Shakespeare)")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 9: Reproducibility
# ═══════════════════════════════════════════════════════════════════════


@test("Same seed → same training results (reproducible)")
def test_reproducibility():
    """
    Train twice with the SAME random seed — results should be IDENTICAL.

    WHY is this important?
      - Debugging: reproduce a bug by using the same seed
      - Comparison: change one thing and compare fairly
      - Science: reproducible experiments are trustworthy

    WHAT the seed controls:
      - Model weight initialization (random)
      - Data shuffling order in DataLoader
      - Dropout mask patterns (if dropout > 0)

    Same seed → same initial weights → same data order → same updates
    → IDENTICAL training history.
    """
    text, tokenizer, data = get_shakespeare()

    # Use a config with NO dropout to ensure perfect reproducibility
    config = make_small_config(vocab_size=tokenizer.vocab_size)
    config.eval_interval = 50

    # ── Run 1 ─────────────────────────────────────────────────────────
    torch.manual_seed(123)
    train_loader1, val_loader1 = create_dataloaders(
        data, config.block_size, config.batch_size
    )
    model1 = MiniGPT(config)
    history1 = train(model1, train_loader1, val_loader1, config, max_steps=100)

    # ── Run 2 (SAME seed) ─────────────────────────────────────────────
    torch.manual_seed(123)
    train_loader2, val_loader2 = create_dataloaders(
        data, config.block_size, config.batch_size
    )
    model2 = MiniGPT(config)
    history2 = train(model2, train_loader2, val_loader2, config, max_steps=100)

    # ── Val losses should be identical ────────────────────────────────
    for i, (l1, l2) in enumerate(
        zip(history1['val_losses'], history2['val_losses'])
    ):
        assert abs(l1 - l2) < 1e-4, \
            f"Run 1 val_loss[{i}] = {l1:.6f} != Run 2 = {l2:.6f}"

    # ── Model weights should be identical ─────────────────────────────
    for (k1, v1), (k2, v2) in zip(
        model1.state_dict().items(),
        model2.state_dict().items(),
    ):
        assert torch.allclose(v1, v2, atol=1e-6), \
            f"Weight '{k1}' differs between runs"

    print(f"✓  Two runs with seed=123 are identical "
          f"(final loss: {history1['val_losses'][-1]:.4f})")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 10: Full-Size Model Training
# ═══════════════════════════════════════════════════════════════════════


@test("Full-size model (3.2M params) shows learning in 100 steps")
def test_full_model_training():
    """
    Test the ACTUAL full-size MiniGPT model on Shakespeare!

    This is the model from plan.md:
      • n_layers = 4     (4 transformer blocks)
      • n_heads  = 4     (4 attention heads per block)
      • n_embd   = 256   (256-dim embeddings)
      • block_size = 128 (128-char context window)
      • Parameters: ~3.2M

    Even 100 steps should show measurable learning — proving that
    ALL the components we built (embeddings, attention, FFN, blocks)
    work together correctly at full scale.

    This test also measures training SPEED, which tells us how long
    a full training run (5000 steps) would take.
    """
    text, tokenizer, data = get_shakespeare()

    # Full config from plan.md (with faster eval for testing)
    config = MiniGPTConfig(
        vocab_size=tokenizer.vocab_size,
        eval_interval=50,
        eval_iters=10,
    )

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    torch.manual_seed(42)
    model = MiniGPT(config)
    param_count = model.count_parameters()

    start = time.time()
    history = train(model, train_loader, val_loader, config, max_steps=100)
    elapsed = time.time() - start

    initial_loss = history['val_losses'][0]
    final_loss = history['val_losses'][-1]

    # ── Even 100 steps should show SOME improvement ───────────────────
    assert final_loss < initial_loss, \
        f"Full model didn't learn in 100 steps: " \
        f"{initial_loss:.4f} → {final_loss:.4f}"

    # ── Compute speed metrics ─────────────────────────────────────────
    steps_per_sec = 100 / elapsed
    est_5000 = 5000 / steps_per_sec  # Estimated time for full training

    decrease_pct = (1 - final_loss / initial_loss) * 100
    print(f"✓  Full model ({param_count:,} params): "
          f"{initial_loss:.4f} → {final_loss:.4f} ({decrease_pct:.1f}% ↓)")
    print(f"    Speed: {steps_per_sec:.1f} steps/sec")
    print(f"    Estimated time for 5000 steps: ~{est_5000/60:.0f} min")


# ═══════════════════════════════════════════════════════════════════════
#  Run All Tests
# ═══════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    print("=" * 65)
    print("  CHUNK 4.1 — Train on Shakespeare: Test Suite")
    print("=" * 65)
    print()

    total_start = time.time()

    for i, (name, test_fn) in enumerate(TESTS, 1):
        print(f"TEST {i}: {name}...", end="", flush=True)
        try:
            test_fn()
            RESULTS['passed'] += 1
        except Exception as e:
            RESULTS['failed'] += 1
            print(f"\n✗  FAILED: {e}")
            import traceback
            traceback.print_exc()

    total_elapsed = time.time() - total_start
    total = RESULTS['passed'] + RESULTS['failed']

    print()
    print("=" * 65)
    print(f"  RESULTS: {RESULTS['passed']} passed, {RESULTS['failed']} failed, "
          f"{total} total ({total_elapsed:.1f}s)")
    print("=" * 65)

    if RESULTS['failed'] == 0:
        print()
        print("  All tests passed! Chunk 4.1 — Train on Shakespeare is complete.")
        print("  The model CAN learn real Shakespeare patterns!")
        print()
        print("  To run full training:")
        print("    python train.py              # 5000 steps (default)")
        print("    python train.py 1000         # quick test")
        print("    python train.py 0            # full 10 epochs")
        print()
        print("  Next: Chunk 4.2 — Text Generation (generate.py)")
        print()
    else:
        sys.exit(1)
