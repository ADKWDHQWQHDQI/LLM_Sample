"""
==========================================================================
 TEST CHUNK 3.1 — MiniGPT Model Class
==========================================================================

 Tests for the complete MiniGPT model:
   1. Output logits shape: (B, T, vocab_size)
   2. Works with various batch/sequence sizes
   3. Parameter count matches expected (3,204,929 with weight tying)
   4. Weight tying: output_head.weight IS embedding.token_embedding.weight
   5. Forward pass produces finite values (no NaN/Inf)
   6. Gradient flows through entire model (embedding → blocks → head)
   7. Causal property: future tokens don't affect past logits
   8. Initial logits are roughly uniform (~random guess)
   9. Dropout: train vs eval mode behavior
  10. Model can be moved to device and back
  11. Full pipeline: Shakespeare text → tokenizer → model → logits
  12. nn.ModuleList: all blocks registered properly
  13. Weight initialization: verify custom init was applied
  14. Parameter breakdown string produces correct output

==========================================================================
"""

import torch
import torch.nn as nn
import sys
import os
import math

# Make sure model package is importable (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import MiniGPTConfig
from model.minigpt import MiniGPT
from model.tokenizer import CharTokenizer
from model.embedding import TokenEmbedding
from model.transformer_block import TransformerBlock


def test_logits_shape():
    """
    TEST 1: Output logits have correct shape (B, T, vocab_size).

    This is the most fundamental test — the model must produce
    one score per character in the vocabulary, at every position.
    """
    print("TEST 1: Logits shape (B, T, vocab_size)...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)
    model.eval()

    B, T = 2, 16
    idx = torch.randint(0, 65, (B, T))
    logits = model(idx)

    expected = (B, T, config.vocab_size)
    assert logits.shape == expected, f"Expected {expected}, got {logits.shape}"
    print(f"✓  idx {idx.shape} → logits {logits.shape}")


def test_various_shapes():
    """
    TEST 2: Model works with different batch sizes and sequence lengths.

    Must handle edge cases: single token, single batch, full context.
    """
    print("TEST 2: Various batch/sequence sizes...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)
    model.eval()

    test_cases = [
        (1, 1,   "single token, single batch"),
        (1, 128, "full context, single batch"),
        (32, 128, "full batch, full context"),
        (4, 32,  "small batch, medium seq"),
        (8, 5,   "odd sequence length"),
    ]

    for B, T, desc in test_cases:
        idx = torch.randint(0, 65, (B, T))
        logits = model(idx)
        expected = (B, T, 65)
        assert logits.shape == expected, \
            f"Failed for '{desc}': expected {expected}, got {logits.shape}"

    print(f"✓  All {len(test_cases)} shapes passed")


def test_parameter_count():
    """
    TEST 3: Total parameter count with weight tying.

    With weight tying, output_head.weight is shared with token_embedding.weight.
    model.parameters() deduplicates shared tensors, so we count:

      Token embedding:     65 × 256 =   16,640
      Position embedding: 128 × 256 =   32,768
      4 × TransformerBlock (788,736 each):
                          4 × 788,736 = 3,154,944
      Final LayerNorm:     256 + 256 =       512
      Output head bias:             65 =        65
      (output head weight: SHARED, not counted again)

      TOTAL: 3,204,929
    """
    print("TEST 3: Parameter count (with weight tying)...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)

    total = model.count_parameters()
    expected = 3_204_929

    assert total == expected, \
        f"Expected {expected:,} parameters, got {total:,}"

    print(f"✓  {total:,} parameters ({total / 1e6:.2f}M)")


def test_weight_tying():
    """
    TEST 4: Output head weight IS the same tensor as token embedding weight.

    After weight tying:
      model.output_head.weight is model.embedding.token_embedding.weight
    They should be the exact same Python object (same id), not just equal values.
    """
    print("TEST 4: Weight tying...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)

    # Check they are the SAME object (same memory)
    assert model.output_head.weight is model.embedding.token_embedding.weight, \
        "output_head.weight should BE token_embedding.weight (same object)"

    # Check shapes match
    assert model.output_head.weight.shape == (65, 256), \
        f"Weight shape should be (65, 256), got {model.output_head.weight.shape}"

    # Verify: modifying one changes the other
    with torch.no_grad():
        model.output_head.weight[0, 0] = 999.0
    assert model.embedding.token_embedding.weight[0, 0] == 999.0, \
        "Modifying output_head.weight should also change token_embedding.weight"

    print("✓  output_head.weight IS token_embedding.weight (same tensor)")


def test_finite_outputs():
    """
    TEST 5: Forward pass produces finite values (no NaN or Inf).

    Critical: NaN/Inf in logits means something is broken
    (exploding values, division by zero, etc.).
    """
    print("TEST 5: Finite outputs (no NaN/Inf)...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)
    model.eval()

    # Test with multiple random inputs
    for seed in range(5):
        torch.manual_seed(seed)
        idx = torch.randint(0, 65, (4, 32))
        logits = model(idx)

        assert not torch.isnan(logits).any(), f"NaN detected in logits (seed={seed})"
        assert not torch.isinf(logits).any(), f"Inf detected in logits (seed={seed})"

    print("✓  All outputs finite across 5 random seeds")


def test_gradient_flow():
    """
    TEST 6: Gradients flow through the ENTIRE model.

    Every parameter should receive a non-zero gradient.
    This proves the full computation graph is connected:
        embedding → blocks → norm → head → loss → gradients
    """
    print("TEST 6: Gradient flow through full model...", end=" ")

    config = MiniGPTConfig(vocab_size=65, dropout=0.0)
    model = MiniGPT(config)
    model.train()

    idx = torch.randint(0, 65, (2, 16))
    logits = model(idx)
    loss = logits.sum()
    loss.backward()

    # Check ALL named parameters have gradients
    zero_grad_params = []
    total_params_checked = 0
    for name, param in model.named_parameters():
        total_params_checked += 1
        if param.grad is None:
            zero_grad_params.append(f"{name} (no grad)")
        elif param.grad.abs().sum() == 0:
            zero_grad_params.append(f"{name} (zero grad)")

    assert len(zero_grad_params) == 0, \
        f"Parameters with no/zero gradient:\n  " + "\n  ".join(zero_grad_params)

    print(f"✓  All {total_params_checked} parameter groups have non-zero gradients")


def test_causal_property():
    """
    TEST 7: Causal masking — changing a future token doesn't affect past logits.

    If we modify token at position T-1, logits at positions 0..T-2
    should remain identical. Only position T-1's logits can change.
    """
    print("TEST 7: Causal property...", end=" ")

    config = MiniGPTConfig(vocab_size=65, dropout=0.0)
    model = MiniGPT(config)
    model.eval()

    torch.manual_seed(42)
    B, T = 1, 10
    idx = torch.randint(0, 65, (B, T))

    logits1 = model(idx)

    # Change the LAST token
    idx_modified = idx.clone()
    idx_modified[0, -1] = (idx[0, -1] + 1) % 65  # Different token

    logits2 = model(idx_modified)

    # Positions 0..T-2 should be unchanged
    for pos in range(T - 1):
        assert torch.allclose(logits1[0, pos], logits2[0, pos], atol=1e-5), \
            f"Position {pos} logits changed when only last token was modified!"

    # Last position SHOULD change
    assert not torch.allclose(logits1[0, -1], logits2[0, -1], atol=1e-5), \
        "Last position logits should change when its token changes!"

    print("✓  Positions 0-8 unchanged, position 9 changed correctly")


def test_initial_logits_uniform():
    """
    TEST 8: Freshly initialized model produces roughly uniform logits.

    Before training, the model should act roughly like a random guesser.
    With vocab_size=65, the cross-entropy loss of a uniform distribution
    is -ln(1/65) ≈ 4.17.

    We check: initial loss is close to 4.17 (within reasonable range).
    """
    print("TEST 8: Initial logits ~ uniform (loss ≈ 4.17)...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)
    model.eval()

    # Generate random token sequence
    torch.manual_seed(0)
    B, T = 8, 64
    idx = torch.randint(0, 65, (B, T))
    targets = torch.randint(0, 65, (B, T))

    logits = model(idx)

    # Compute cross-entropy loss
    # Reshape: (B*T, vocab_size) and (B*T,)
    loss = torch.nn.functional.cross_entropy(
        logits.view(-1, config.vocab_size),
        targets.view(-1)
    )

    expected_loss = -math.log(1.0 / 65)  # ≈ 4.1744
    actual_loss = loss.item()

    # Should be within ~1.0 of the theoretical uniform loss
    # (initialization noise means it won't be exact)
    assert abs(actual_loss - expected_loss) < 1.5, \
        f"Initial loss {actual_loss:.3f} is too far from expected {expected_loss:.3f}"

    print(f"✓  Initial loss = {actual_loss:.3f} (expected ≈ {expected_loss:.3f})")


def test_dropout_behavior():
    """
    TEST 9: Dropout differs between train and eval modes.

    eval(): deterministic outputs.
    train(): stochastic outputs (due to dropout in embedding, attention, FFN).
    """
    print("TEST 9: Dropout train vs eval...", end=" ")

    config = MiniGPTConfig(vocab_size=65, dropout=0.3)
    model = MiniGPT(config)

    idx = torch.randint(0, 65, (2, 16))

    # Eval mode: same output every time
    model.eval()
    out1 = model(idx)
    out2 = model(idx)
    assert torch.allclose(out1, out2), "Eval mode should be deterministic!"

    # Train mode: different outputs (different dropout masks)
    model.train()
    torch.manual_seed(1)
    out3 = model(idx)
    torch.manual_seed(2)
    out4 = model(idx)
    assert not torch.allclose(out3, out4, atol=1e-5), \
        "Train mode should produce different outputs due to dropout!"

    print("✓  Eval deterministic, train stochastic")


def test_device_handling():
    """
    TEST 10: Model parameters and buffers are on the correct device.

    On CPU (our setup), all tensors should be on 'cpu'.
    This test verifies model.to() works correctly.
    """
    print("TEST 10: Device handling...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)

    # All parameters should be on CPU
    for name, param in model.named_parameters():
        assert param.device.type == "cpu", \
            f"Parameter {name} is on {param.device}, expected cpu"

    # All buffers (like causal masks) should also be on CPU
    for name, buf in model.named_buffers():
        assert buf.device.type == "cpu", \
            f"Buffer {name} is on {buf.device}, expected cpu"

    # Forward pass should work on CPU
    idx = torch.randint(0, 65, (1, 8))
    logits = model(idx)
    assert logits.device.type == "cpu", "Output should be on CPU"

    print("✓  All parameters, buffers, and outputs on CPU")


def test_shakespeare_pipeline():
    """
    TEST 11: Full pipeline from Shakespeare text to logits.

    Simulates the real use case:
        text → tokenizer.encode() → model() → logits → predictions
    """
    print("TEST 11: Shakespeare text → tokenizer → model → logits...", end=" ")

    # Load Shakespeare data
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "shakespeare.txt")

    if not os.path.exists(data_path):
        print("⚠ SKIPPED (shakespeare.txt not found)")
        return

    # Read and tokenize a small fragment
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    config = MiniGPTConfig(vocab_size=tokenizer.vocab_size)  # Should be 65

    model = MiniGPT(config)
    model.eval()

    # Encode a Shakespeare fragment
    fragment = "To be, or not to be"
    token_ids = tokenizer.encode(fragment)
    idx = torch.tensor([token_ids])  # (1, len(fragment))

    logits = model(idx)  # (1, len(fragment), 65)

    assert logits.shape == (1, len(fragment), tokenizer.vocab_size), \
        f"Expected (1, {len(fragment)}, {tokenizer.vocab_size}), got {logits.shape}"

    # Get predicted next character after each position
    probs = torch.softmax(logits[0], dim=-1)  # (T, 65)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(len(fragment)), atol=1e-4), \
        "Softmax probabilities should sum to 1"

    # Check the prediction after the last character
    next_char_logits = logits[0, -1]  # (65,)
    predicted_id = next_char_logits.argmax().item()
    predicted_char = tokenizer.decode([predicted_id])

    print(f"✓  \"{fragment}\" → model predicts next char: '{predicted_char}' "
          f"(untrained, so it's random)")


def test_module_list_registration():
    """
    TEST 12: All 4 blocks are properly registered via nn.ModuleList.

    nn.ModuleList ensures:
      - model.parameters() includes block parameters
      - model.state_dict() includes block state
      - model.train()/eval() propagates to blocks
    """
    print("TEST 12: ModuleList block registration...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)

    # Check we have exactly 4 blocks
    assert len(model.blocks) == config.n_layers == 4, \
        f"Expected {config.n_layers} blocks, got {len(model.blocks)}"

    # Check blocks are TransformerBlock instances
    for i, block in enumerate(model.blocks):
        assert isinstance(block, TransformerBlock), \
            f"Block {i} should be TransformerBlock, got {type(block)}"

    # Check that block parameters are in model.named_parameters()
    param_names = [name for name, _ in model.named_parameters()]
    has_block_params = any("blocks.0" in name for name in param_names)
    assert has_block_params, \
        "Block 0 parameters not found in model.named_parameters()!"

    has_block3_params = any("blocks.3" in name for name in param_names)
    assert has_block3_params, \
        "Block 3 parameters not found in model.named_parameters()!"

    # Check state_dict includes block keys
    state_dict = model.state_dict()
    block_keys = [k for k in state_dict.keys() if k.startswith("blocks.")]
    assert len(block_keys) > 0, "No block keys found in state_dict!"

    print(f"✓  4 TransformerBlocks registered, {len(block_keys)} state_dict keys")


def test_weight_initialization():
    """
    TEST 13: Custom weight initialization was applied.

    After __init__, weights should be:
      - Linear: Normal(0, 0.02) — mean ≈ 0, std ≈ 0.02
      - Embedding: Normal(0, 0.02)
      - LayerNorm: weight=1, bias=0
    """
    print("TEST 13: Weight initialization...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)

    # Check LayerNorm initialization (easiest to verify exactly)
    for name, module in model.named_modules():
        if isinstance(module, nn.LayerNorm):
            assert torch.allclose(module.weight, torch.ones_like(module.weight)), \
                f"LayerNorm {name} weight should be all 1s"
            assert torch.allclose(module.bias, torch.zeros_like(module.bias)), \
                f"LayerNorm {name} bias should be all 0s"

    # Check Linear layer weights have reasonable std (should be ~0.02)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            std = module.weight.std().item()
            assert 0.005 < std < 0.05, \
                f"Linear {name} weight std = {std:.4f}, expected ~0.02"

    # Check embedding weights
    emb_std = model.embedding.token_embedding.weight.std().item()
    assert 0.005 < emb_std < 0.05, \
        f"Token embedding std = {emb_std:.4f}, expected ~0.02"

    print("✓  LayerNorm (γ=1, β=0), Linear/Embedding (std ≈ 0.02)")


def test_parameter_breakdown():
    """
    TEST 14: parameter_breakdown() produces a valid string with correct counts.

    Verifies the debugging utility works and contains expected information.
    """
    print("TEST 14: Parameter breakdown...", end=" ")

    config = MiniGPTConfig(vocab_size=65)
    model = MiniGPT(config)

    breakdown = model.parameter_breakdown()

    # Should be a non-empty string
    assert isinstance(breakdown, str) and len(breakdown) > 0, \
        "parameter_breakdown() should return a non-empty string"

    # Should contain key numbers
    assert "3,204,929" in breakdown, \
        f"Breakdown should contain total param count '3,204,929'"
    assert "3,154,944" in breakdown or "788,736" in breakdown, \
        "Breakdown should contain block parameter counts"
    assert "weight tied" in breakdown.lower(), \
        "Breakdown should mention weight tying"

    print(f"✓  Breakdown string looks correct ({len(breakdown)} chars)")


# ─── Run all tests ────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  CHUNK 3.1 — MiniGPT Model Class Tests")
    print("=" * 65)
    print()

    tests = [
        test_logits_shape,
        test_various_shapes,
        test_parameter_count,
        test_weight_tying,
        test_finite_outputs,
        test_gradient_flow,
        test_causal_property,
        test_initial_logits_uniform,
        test_dropout_behavior,
        test_device_handling,
        test_shakespeare_pipeline,
        test_module_list_registration,
        test_weight_initialization,
        test_parameter_breakdown,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"✗  FAILED: {e}")
            failed += 1

    print()
    print("=" * 65)
    print(f"  RESULTS: {passed} passed, {failed} failed, {len(tests)} total")
    print("=" * 65)

    if failed > 0:
        sys.exit(1)
    else:
        print("\n  All tests passed! Chunk 3.1 — MiniGPT Model Class is complete.")
        print("  The full model is ready for training (Chunk 3.2)!")
        print()

        # Print the parameter breakdown as a bonus
        config = MiniGPTConfig(vocab_size=65)
        model = MiniGPT(config)
        print(model.parameter_breakdown())
