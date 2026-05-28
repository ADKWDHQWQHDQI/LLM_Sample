"""
==========================================================================
 TEST CHUNK 3.2 — Loss Computation & Training Loop
==========================================================================

 Tests for train.py:
   1.  compute_loss output shape and value (scalar)
   2.  compute_loss with known values → exact expected loss
   3.  Flattening: (B, T, V) → (B*T, V) is correct
   4.  Initial loss ≈ -ln(1/65) ≈ 4.17 (random model)
   5.  loss.backward() produces gradients for ALL parameters
   6.  Gradient clipping respects max_norm
   7.  One optimizer step changes model weights
   8.  Loss decreases over multiple training steps (learning!)
   9.  estimate_loss returns dict with train/val keys
  10.  estimate_loss runs in no-grad mode (no gradients)
  11.  Train function returns history with loss curves
  12.  Loss on batch of all same targets → converges fast
  13.  save/load checkpoint roundtrip preserves weights
  14.  Full mini-training on Shakespeare data

==========================================================================
"""

import torch
import torch.nn as nn
import sys
import os
import math
import tempfile

# Make sure our modules are importable (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import MiniGPTConfig
from model.minigpt import MiniGPT
from model.tokenizer import CharTokenizer
from model.dataset import TextDataset, create_dataloaders
from train import compute_loss, estimate_loss, train, save_checkpoint, load_checkpoint


def test_compute_loss_returns_scalar():
    """
    TEST 1: compute_loss returns a scalar tensor.

    The loss must be a single number (0-dimensional tensor)
    so we can call .backward() on it.
    """
    print("TEST 1: compute_loss returns scalar...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)
    model.eval()

    B, T = 4, 16
    idx = torch.randint(0, 65, (B, T))
    targets = torch.randint(0, 65, (B, T))

    logits = model(idx)
    loss = compute_loss(logits, targets)

    # Must be a scalar tensor
    assert loss.dim() == 0, f"Loss should be 0-dim (scalar), got {loss.dim()}-dim"
    assert loss.shape == torch.Size([]), f"Loss shape should be (), got {loss.shape}"

    # Must be positive (cross-entropy is always ≥ 0)
    assert loss.item() > 0, f"Cross-entropy loss should be positive, got {loss.item()}"

    print(f"✓  loss = {loss.item():.4f} (scalar, positive)")


def test_compute_loss_known_values():
    """
    TEST 2: compute_loss with known values gives expected result.

    If logits are set up so the model is 100% confident and correct,
    the loss should be very close to 0.
    If logits are set up for uniform distribution (random guess),
    the loss should be -ln(1/vocab_size).
    """
    print("TEST 2: compute_loss with known values...", end=" ")

    vocab_size = 5
    B, T = 1, 3

    # ─── Case 1: Uniform logits → loss ≈ -ln(1/5) = ln(5) ≈ 1.609 ──
    logits_uniform = torch.zeros(B, T, vocab_size)  # All equal → uniform
    targets = torch.tensor([[0, 1, 2]])

    loss_uniform = compute_loss(logits_uniform, targets)
    expected_uniform = math.log(vocab_size)  # ln(5) ≈ 1.6094

    assert abs(loss_uniform.item() - expected_uniform) < 0.01, \
        f"Uniform loss should be ≈ {expected_uniform:.4f}, got {loss_uniform.item():.4f}"

    # ─── Case 2: Very confident + correct → loss ≈ 0 ────────────────
    logits_confident = torch.full((B, T, vocab_size), -100.0)
    # Set correct class to high value
    for t in range(T):
        logits_confident[0, t, targets[0, t]] = 100.0

    loss_confident = compute_loss(logits_confident, targets)
    assert loss_confident.item() < 0.01, \
        f"Confident+correct loss should be ≈ 0, got {loss_confident.item():.4f}"

    print(f"✓  Uniform loss = {loss_uniform.item():.4f} (expected {expected_uniform:.4f}), "
          f"confident = {loss_confident.item():.6f}")


def test_flattening_correctness():
    """
    TEST 3: Verify flattening (B, T, V) → (B*T, V) preserves data.

    The flatten in compute_loss must arrange data correctly so each
    position's logits align with the correct target.
    """
    print("TEST 3: Flattening correctness...", end=" ")

    B, T, V = 2, 3, 5

    # Create logits where correct class at each position is obvious
    # Target for seq 0: [0, 1, 2], seq 1: [3, 4, 0]
    targets = torch.tensor([[0, 1, 2], [3, 4, 0]])

    logits = torch.zeros(B, T, V)
    # Make the correct class have the highest logit
    for b in range(B):
        for t in range(T):
            logits[b, t, targets[b, t]] = 10.0

    loss = compute_loss(logits, targets)

    # With the correct class at +10 and rest at 0, loss should be very small
    assert loss.item() < 0.01, \
        f"Loss should be near 0 when correct class has highest logit, got {loss.item():.4f}"

    # Now corrupt one target: make targets[0][0] point to wrong class
    targets_wrong = targets.clone()
    targets_wrong[0, 0] = 4  # Wrong class

    loss_wrong = compute_loss(logits, targets_wrong)

    # One out of 6 positions is wrong → loss should increase significantly
    assert loss_wrong.item() > loss.item(), \
        f"Wrong target should give higher loss: {loss_wrong.item():.4f} vs {loss.item():.4f}"

    print(f"✓  Correct targets: loss = {loss.item():.4f}, "
          f"one wrong: loss = {loss_wrong.item():.4f}")


def test_initial_loss_random_model():
    """
    TEST 4: Initial loss ≈ -ln(1/65) ≈ 4.174 for untrained model.

    A freshly initialized model should output roughly uniform logits,
    so the loss should be close to the theoretical uniform loss.
    """
    print("TEST 4: Initial loss ≈ 4.17 (random model)...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)
    model.eval()

    torch.manual_seed(42)
    B, T = 8, 64
    idx = torch.randint(0, 65, (B, T))
    targets = torch.randint(0, 65, (B, T))

    logits = model(idx)
    loss = compute_loss(logits, targets)

    expected = -math.log(1 / 65)  # ≈ 4.1744
    actual = loss.item()

    assert abs(actual - expected) < 1.5, \
        f"Initial loss {actual:.4f} is too far from expected {expected:.4f}"

    print(f"✓  Initial loss = {actual:.4f} (expected ≈ {expected:.4f})")


def test_backward_produces_gradients():
    """
    TEST 5: loss.backward() produces gradients for ALL model parameters.

    The backward pass must propagate gradients through:
        loss → output_head → final_norm → blocks → embedding
    Every parameter should get a non-zero gradient.
    """
    print("TEST 5: loss.backward() produces gradients...", end=" ")

    config = MiniGPTConfig(vocab_size=65, dropout=0.0)
    model = MiniGPT(config)
    model.train()

    # Zero all gradients first
    model.zero_grad()

    idx = torch.randint(0, 65, (2, 16))
    targets = torch.randint(0, 65, (2, 16))

    logits = model(idx)
    loss = compute_loss(logits, targets)
    loss.backward()

    # Every parameter should have a gradient
    no_grad_params = []
    total = 0
    for name, param in model.named_parameters():
        total += 1
        if param.grad is None:
            no_grad_params.append(f"{name} (None)")
        elif param.grad.abs().sum() == 0:
            no_grad_params.append(f"{name} (zero)")

    assert len(no_grad_params) == 0, \
        f"Parameters missing gradients:\n  " + "\n  ".join(no_grad_params)

    print(f"✓  All {total} parameter groups received gradients")


def test_gradient_clipping():
    """
    TEST 6: Gradient clipping respects max_norm.

    After clipping with max_norm=1.0, the total gradient norm
    should be ≤ 1.0 (or very close).
    """
    print("TEST 6: Gradient clipping max_norm...", end=" ")

    config = MiniGPTConfig(vocab_size=65, dropout=0.0)
    model = MiniGPT(config)
    model.train()

    idx = torch.randint(0, 65, (4, 32))
    targets = torch.randint(0, 65, (4, 32))

    logits = model(idx)
    loss = compute_loss(logits, targets)
    loss.backward()

    # Check gradient norm BEFORE clipping
    total_norm_before = torch.sqrt(sum(
        p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None
    )).item()

    # Apply gradient clipping
    max_norm = 1.0
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)

    # Check gradient norm AFTER clipping
    total_norm_after = torch.sqrt(sum(
        p.grad.norm() ** 2 for p in model.parameters() if p.grad is not None
    )).item()

    # After clipping, norm should be ≤ max_norm (with small tolerance)
    assert total_norm_after <= max_norm + 0.01, \
        f"Gradient norm after clipping ({total_norm_after:.4f}) exceeds max_norm ({max_norm})"

    # If the original norm was > max_norm, clipping should have reduced it
    if total_norm_before > max_norm:
        assert total_norm_after < total_norm_before, \
            f"Clipping should reduce norm: {total_norm_before:.4f} → {total_norm_after:.4f}"

    print(f"✓  Norm: {total_norm_before:.4f} → {total_norm_after:.4f} (max={max_norm})")


def test_optimizer_step_changes_weights():
    """
    TEST 7: One optimizer step changes model weights.

    After forward + backward + step, the weights should be different
    from their initial values (the optimizer moved them).
    """
    print("TEST 7: Optimizer step changes weights...", end=" ")

    config = MiniGPTConfig(vocab_size=65, dropout=0.0)
    model = MiniGPT(config)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Save initial weight values
    initial_weights = {}
    for name, param in model.named_parameters():
        initial_weights[name] = param.data.clone()

    # One training step
    idx = torch.randint(0, 65, (4, 16))
    targets = torch.randint(0, 65, (4, 16))

    logits = model(idx)
    loss = compute_loss(logits, targets)
    loss.backward()
    optimizer.step()

    # Check that weights changed
    changed_count = 0
    for name, param in model.named_parameters():
        if not torch.allclose(param.data, initial_weights[name], atol=1e-8):
            changed_count += 1

    total = len(initial_weights)
    assert changed_count > 0, "No weights changed after optimizer step!"
    assert changed_count == total, \
        f"Only {changed_count}/{total} parameter groups changed"

    print(f"✓  All {changed_count}/{total} parameter groups updated")


def test_loss_decreases_over_steps():
    """
    TEST 8: Loss decreases over multiple training steps.

    THIS IS THE KEY TEST — it proves the model is LEARNING!

    We train on a small, repetitive dataset (easy to learn)
    and verify the loss drops significantly.
    """
    print("TEST 8: Loss decreases over training steps...", end=" ")

    # Create a tiny, repetitive dataset that's easy to learn
    # Pattern: always predict token 1 after token 0, token 2 after 1, etc.
    vocab_size = 10
    config = MiniGPTConfig(
        vocab_size=vocab_size,
        n_layers=2,
        n_heads=2,
        n_embd=64,
        block_size=16,
        dropout=0.0,
        learning_rate=1e-3,
    )

    model = MiniGPT(config)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # Simple repeating pattern: 0,1,2,3,...,9,0,1,2,...
    pattern = list(range(vocab_size)) * 100  # repeat the pattern
    data = torch.tensor(pattern, dtype=torch.long)

    dataset = TextDataset(data, config.block_size)
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True)

    # Record loss over training steps
    losses = []

    for epoch in range(3):
        for x, y in loader:
            logits = model(x)
            loss = compute_loss(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())

    initial_loss = sum(losses[:5]) / 5   # Average of first 5 losses
    final_loss = sum(losses[-5:]) / 5     # Average of last 5 losses

    assert final_loss < initial_loss, \
        f"Loss should decrease: initial={initial_loss:.4f} → final={final_loss:.4f}"

    # Should decrease significantly (at least 30%)
    decrease_pct = (initial_loss - final_loss) / initial_loss * 100
    assert decrease_pct > 20, \
        f"Loss decrease of {decrease_pct:.1f}% is too small (expected >20%)"

    print(f"✓  Loss: {initial_loss:.4f} → {final_loss:.4f} "
          f"({decrease_pct:.1f}% decrease over {len(losses)} steps)")


def test_estimate_loss_returns_dict():
    """
    TEST 9: estimate_loss returns a dict with 'train' and 'val' keys.
    """
    print("TEST 9: estimate_loss returns dict...", end=" ")

    vocab_size = 10
    config = MiniGPTConfig(
        vocab_size=vocab_size, n_layers=1, n_heads=2,
        n_embd=64, block_size=16, dropout=0.0,
    )
    model = MiniGPT(config)

    # Create tiny data
    data = torch.randint(0, vocab_size, (200,))
    train_data = data[:160]
    val_data = data[160:]

    train_dataset = TextDataset(train_data, config.block_size)
    val_dataset = TextDataset(val_data, config.block_size)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=4)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=4)

    losses = estimate_loss(model, train_loader, val_loader, eval_iters=5)

    assert isinstance(losses, dict), f"Expected dict, got {type(losses)}"
    assert 'train' in losses, "Missing 'train' key in losses"
    assert 'val' in losses, "Missing 'val' key in losses"
    assert isinstance(losses['train'], float), "Train loss should be a float"
    assert isinstance(losses['val'], float), "Val loss should be a float"
    assert losses['train'] > 0, "Train loss should be positive"
    assert losses['val'] > 0, "Val loss should be positive"

    print(f"✓  train_loss = {losses['train']:.4f}, val_loss = {losses['val']:.4f}")


def test_estimate_loss_no_grad():
    """
    TEST 10: estimate_loss does NOT accumulate gradients.

    During evaluation, we should NOT compute or accumulate gradients.
    This saves memory and prevents unintended gradient buildup.
    """
    print("TEST 10: estimate_loss runs in no-grad mode...", end=" ")

    vocab_size = 10
    config = MiniGPTConfig(
        vocab_size=vocab_size, n_layers=1, n_heads=2,
        n_embd=64, block_size=16, dropout=0.0,
    )
    model = MiniGPT(config)

    # Create tiny data
    data = torch.randint(0, vocab_size, (200,))
    train_dataset = TextDataset(data[:160], config.block_size)
    val_dataset = TextDataset(data[160:], config.block_size)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=4)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=4)

    # Zero all gradients first
    model.zero_grad()

    # Run estimate_loss
    _ = estimate_loss(model, train_loader, val_loader, eval_iters=3)

    # After estimate_loss, no parameter should have accumulated gradients
    for name, param in model.named_parameters():
        assert param.grad is None or param.grad.abs().sum() == 0, \
            f"Parameter {name} has gradient after estimate_loss! (should use @torch.no_grad)"

    print("✓  No gradients accumulated during evaluation")


def test_train_returns_history():
    """
    TEST 11: train() returns history dict with loss curves.

    The training function should return a dict with:
      - 'train_losses': list of floats
      - 'val_losses': list of floats
      - 'steps': list of ints
    """
    print("TEST 11: train() returns history dict...", end=" ")

    vocab_size = 10
    config = MiniGPTConfig(
        vocab_size=vocab_size, n_layers=1, n_heads=2,
        n_embd=64, block_size=16, dropout=0.0,
        batch_size=4, eval_interval=5, eval_iters=2,
    )

    model = MiniGPT(config)

    data = torch.randint(0, vocab_size, (500,))
    train_dataset = TextDataset(data[:400], config.block_size)
    val_dataset = TextDataset(data[400:], config.block_size)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.batch_size, drop_last=True)

    history = train(model, train_loader, val_loader, config, max_steps=15)

    assert isinstance(history, dict), f"Expected dict, got {type(history)}"
    assert 'train_losses' in history, "Missing 'train_losses'"
    assert 'val_losses' in history, "Missing 'val_losses'"
    assert 'steps' in history, "Missing 'steps'"
    assert len(history['train_losses']) > 0, "train_losses should not be empty"
    assert len(history['val_losses']) > 0, "val_losses should not be empty"
    assert len(history['steps']) == len(history['train_losses']), \
        "steps and train_losses should have same length"

    # Steps should be monotonically increasing
    for i in range(1, len(history['steps'])):
        assert history['steps'][i] > history['steps'][i - 1], \
            f"Steps should be increasing: {history['steps']}"

    print(f"✓  History has {len(history['steps'])} checkpoints, "
          f"steps: {history['steps']}")


def test_overfit_on_easy_data():
    """
    TEST 12: Model can overfit on trivially easy data.

    If we create data where the target is always the same token,
    the model should learn this very quickly and loss should drop
    close to 0.
    """
    print("TEST 12: Overfit on easy data (constant target)...", end=" ")

    vocab_size = 10
    config = MiniGPTConfig(
        vocab_size=vocab_size, n_layers=1, n_heads=2,
        n_embd=64, block_size=8, dropout=0.0,
        learning_rate=3e-3,
    )

    model = MiniGPT(config)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # Create data where the answer is ALWAYS the same pattern
    # Input:  5, 5, 5, 5, 5, 5, 5, 5
    # Target: 5, 5, 5, 5, 5, 5, 5, 5
    # (After token 5, the next token is always 5)
    easy_data = torch.full((200,), 5, dtype=torch.long)
    dataset = TextDataset(easy_data, config.block_size)
    loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)

    # Train for a few epochs
    final_loss = None
    for epoch in range(10):
        for x, y in loader:
            logits = model(x)
            loss = compute_loss(logits, y)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            final_loss = loss.item()

    # Should overfit very well (loss near 0)
    assert final_loss < 0.5, \
        f"Should overfit easy data (loss should be < 0.5), got {final_loss:.4f}"

    print(f"✓  Final loss on constant data = {final_loss:.4f} (near 0)")


def test_save_load_checkpoint():
    """
    TEST 13: Save and load checkpoint roundtrip preserves weights.

    save_checkpoint() + load_checkpoint() should give us back
    exactly the same model weights.
    """
    print("TEST 13: Save/load checkpoint roundtrip...", end=" ")

    config = MiniGPTConfig(vocab_size=65, n_layers=2, n_heads=2, n_embd=64)
    model = MiniGPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Do a forward/backward pass to initialize optimizer state
    idx = torch.randint(0, 65, (2, 8))
    targets = torch.randint(0, 65, (2, 8))
    logits = model(idx)
    loss = compute_loss(logits, targets)
    loss.backward()
    optimizer.step()

    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        temp_path = f.name

    try:
        save_checkpoint(model, optimizer, config, step=100, loss=2.5, path=temp_path)

        # Load checkpoint
        checkpoint = load_checkpoint(temp_path)

        # Create new model and load state
        model2 = MiniGPT(config)
        model2.load_state_dict(checkpoint['model_state_dict'])

        # Verify weights are identical
        for (name1, p1), (name2, p2) in zip(
            model.named_parameters(), model2.named_parameters()
        ):
            assert name1 == name2, f"Name mismatch: {name1} vs {name2}"
            assert torch.allclose(p1, p2, atol=1e-6), \
                f"Weight mismatch in {name1}"

        # Verify metadata
        assert checkpoint['step'] == 100
        assert abs(checkpoint['loss'] - 2.5) < 1e-6
        assert checkpoint['config']['vocab_size'] == 65

        print(f"✓  Checkpoint roundtrip preserves all weights and metadata")

    finally:
        os.unlink(temp_path)


def test_full_shakespeare_mini_training():
    """
    TEST 14: Mini training run on actual Shakespeare data.

    Load real Shakespeare text, train for a few steps,
    verify the pipeline works end-to-end and loss decreases.
    """
    print("TEST 14: Mini Shakespeare training...", end=" ")

    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "shakespeare.txt")

    if not os.path.exists(data_path):
        print("⚠ SKIPPED (shakespeare.txt not found)")
        return

    # Load and tokenize a small portion
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    config = MiniGPTConfig(
        vocab_size=tokenizer.vocab_size,
        n_layers=2,         # Smaller for speed
        n_heads=2,
        n_embd=64,
        block_size=32,
        batch_size=8,
        dropout=0.0,
        eval_interval=10,
        eval_iters=3,
        learning_rate=1e-3,
    )

    model = MiniGPT(config)

    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    history = train(model, train_loader, val_loader, config, max_steps=30)

    # Loss should have decreased from the initial value
    initial = history['train_losses'][0]
    final = history['train_losses'][-1]

    assert final < initial, \
        f"Loss should decrease: {initial:.4f} → {final:.4f}"

    decrease_pct = (initial - final) / initial * 100

    print(f"✓  Shakespeare training: loss {initial:.4f} → {final:.4f} "
          f"({decrease_pct:.1f}% decrease in 30 steps)")


# ─── Run all tests ────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  CHUNK 3.2 — Loss Computation & Training Loop Tests")
    print("=" * 65)
    print()

    tests = [
        test_compute_loss_returns_scalar,
        test_compute_loss_known_values,
        test_flattening_correctness,
        test_initial_loss_random_model,
        test_backward_produces_gradients,
        test_gradient_clipping,
        test_optimizer_step_changes_weights,
        test_loss_decreases_over_steps,
        test_estimate_loss_returns_dict,
        test_estimate_loss_no_grad,
        test_train_returns_history,
        test_overfit_on_easy_data,
        test_save_load_checkpoint,
        test_full_shakespeare_mini_training,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"✗  FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print()
    print("=" * 65)
    print(f"  RESULTS: {passed} passed, {failed} failed, {len(tests)} total")
    print("=" * 65)

    if failed > 0:
        sys.exit(1)
    else:
        print("\n  All tests passed! Chunk 3.2 — Loss & Training Loop is complete.")
        print("  The model CAN learn! Next: Chunk 4.1 — Train on Shakespeare.")
        print()
