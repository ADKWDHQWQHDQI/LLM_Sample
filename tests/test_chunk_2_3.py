"""
TEST CHUNK 2.3 — Feed-Forward Network + LayerNorm
===================================================

Tests for the FeedForward (position-wise MLP) module AND
verification that nn.LayerNorm behaves as expected for our use case.

What we verify:

  FeedForward tests (1-9):
    1. Output shape is (B, T, n_embd) — same as input
    2. Different (B, T) combinations all work
    3. Parameter count: expand + contract + biases = 525,568
    4. GELU activation is applied (output differs from linear-only)
    5. Dropout behavior (train vs eval mode)
    6. Gradient flow through both linear layers
    7. Position-independence: same token at different positions → same output
    8. Integration with MultiHeadAttention (attention → FFN pipeline)
    9. Various n_embd sizes (64, 128, 256, 512)

  LayerNorm tests (10-14):
   10. Output shape preserved
   11. Normalized output has mean ≈ 0 and std ≈ 1 per token
   12. LayerNorm is applied per token independently
   13. Learnable γ (weight) and β (bias) parameters
   14. LayerNorm + FeedForward pipeline works end-to-end
"""

import torch
import torch.nn as nn
import math
import sys
import os

# ── Setup path (tests/ is one level below project root) ──────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import MiniGPTConfig
from model.feedforward import FeedForward


# ═══════════════════════════════════════════════════════════════════════
#  FEED-FORWARD TESTS
# ═══════════════════════════════════════════════════════════════════════


def test_output_shape():
    """
    TEST 1: Output shape must be (B, T, n_embd) — same as input.

    This is critical because the FFN sits in a residual connection:
        x = x + FFN(LayerNorm(x))
    Both operands of + must have matching shapes.
    """
    print("Test 1:  FFN output shape ... ", end="")
    config = MiniGPTConfig(n_embd=256, n_heads=4)
    ffn = FeedForward(config)
    ffn.eval()

    x = torch.randn(2, 16, config.n_embd)
    out = ffn(x)
    assert out.shape == (2, 16, config.n_embd), (
        f"Expected (2, 16, {config.n_embd}), got {out.shape}"
    )
    print("PASSED ✓")


def test_various_batch_seq_shapes():
    """
    TEST 2: Works with different (B, T) combinations.
    """
    print("Test 2:  Various (B, T) shapes ... ", end="")
    config = MiniGPTConfig(n_embd=128, n_heads=4)
    ffn = FeedForward(config)
    ffn.eval()

    test_cases = [(1, 1), (2, 8), (4, 128), (1, 64), (8, 32)]
    for B, T in test_cases:
        x = torch.randn(B, T, config.n_embd)
        out = ffn(x)
        assert out.shape == (B, T, config.n_embd), (
            f"(B={B}, T={T}): Expected ({B}, {T}, {config.n_embd}), got {out.shape}"
        )
    print(f"PASSED ✓  ({len(test_cases)} shapes)")


def test_parameter_count():
    """
    TEST 3: Parameter count matches expectations.

    With n_embd=256, inner_dim=1024:
      W₁: 256 × 1024 = 262,144   (expand weights)
      b₁: 1024       =   1,024   (expand bias)
      W₂: 1024 × 256 = 262,144   (contract weights)
      b₂: 256        =     256   (contract bias)
      ─────────────────────────────
      Total:           525,568
    """
    print("Test 3:  Parameter count ... ", end="")
    config = MiniGPTConfig(n_embd=256)
    ffn = FeedForward(config)

    total = sum(p.numel() for p in ffn.parameters())
    inner_dim = 4 * config.n_embd
    expected = (
        config.n_embd * inner_dim + inner_dim +      # W₁ + b₁
        inner_dim * config.n_embd + config.n_embd     # W₂ + b₂
    )
    assert total == expected, f"Expected {expected} params, got {total}"
    print(f"PASSED ✓  ({total:,} params)")


def test_gelu_is_applied():
    """
    TEST 4: GELU activation is present (not just two linear layers).

    If there were no activation, Linear(256→1024) followed by Linear(1024→256)
    would be equivalent to a single Linear(256→256). We verify the output
    is NOT a simple linear transformation of the input.
    """
    print("Test 4:  GELU activation present ... ", end="")
    config = MiniGPTConfig(n_embd=64, n_heads=4, dropout=0.0)
    ffn = FeedForward(config)
    ffn.eval()

    # Test linearity: if f is linear, then f(a·x) = a·f(x)
    x = torch.randn(1, 4, config.n_embd)
    out_x = ffn(x)
    out_2x = ffn(2 * x)

    # If GELU is applied, 2·f(x) ≠ f(2x)
    is_linear = torch.allclose(2 * out_x, out_2x, atol=1e-4)
    assert not is_linear, (
        "f(2x) ≈ 2·f(x) — the network appears linear (GELU missing?)"
    )
    print("PASSED ✓")


def test_dropout_behavior():
    """
    TEST 5: Dropout active in train mode, inactive in eval.
    """
    print("Test 5:  Dropout (train vs eval) ... ", end="")
    config = MiniGPTConfig(n_embd=128, n_heads=4, dropout=0.3)
    ffn = FeedForward(config)

    x = torch.randn(2, 8, config.n_embd)

    # Eval mode: deterministic
    ffn.eval()
    out1 = ffn(x)
    out2 = ffn(x)
    assert torch.allclose(out1, out2, atol=1e-6), "Eval mode should be deterministic"

    # Train mode: outputs vary due to dropout
    ffn.train()
    outputs = [ffn(x) for _ in range(5)]
    all_same = all(torch.allclose(outputs[0], o, atol=1e-6) for o in outputs[1:])
    assert not all_same, "Train mode with dropout=0.3 should show variation"
    print("PASSED ✓")


def test_gradient_flow():
    """
    TEST 6: Gradients flow through both linear layers.
    """
    print("Test 6:  Gradient flow ... ", end="")
    config = MiniGPTConfig(n_embd=64, n_heads=4)
    ffn = FeedForward(config)
    ffn.train()

    x = torch.randn(2, 8, config.n_embd, requires_grad=True)
    out = ffn(x)
    loss = out.sum()
    loss.backward()

    # Check input gradient
    assert x.grad is not None, "No gradient on input!"
    assert x.grad.abs().sum() > 0, "Input gradient is all zeros!"

    # Check all parameter gradients
    for name, param in ffn.named_parameters():
        assert param.grad is not None, f"No gradient for {name}!"
        assert param.grad.abs().sum() > 0, f"Gradient for {name} is all zeros!"

    print("PASSED ✓")


def test_position_independence():
    """
    TEST 7: The FFN processes each position independently.

    If we put the SAME vector at two different positions, the FFN
    should produce the SAME output at both positions (because it
    applies the same weights everywhere — it's "position-wise").
    """
    print("Test 7:  Position independence ... ", end="")
    config = MiniGPTConfig(n_embd=64, n_heads=4, dropout=0.0)
    ffn = FeedForward(config)
    ffn.eval()

    # Create input where positions 2 and 5 have the SAME vector
    x = torch.randn(1, 8, config.n_embd)
    shared_vec = torch.randn(1, 1, config.n_embd)
    x[0, 2] = shared_vec[0, 0]
    x[0, 5] = shared_vec[0, 0]

    out = ffn(x)

    # Outputs at positions 2 and 5 should be identical
    assert torch.allclose(out[0, 2], out[0, 5], atol=1e-6), (
        "Same input at different positions produced different outputs — "
        "FFN is not position-independent!"
    )
    print("PASSED ✓")


def test_integration_with_attention():
    """
    TEST 8: Attention → FFN pipeline works end-to-end.

    In the transformer block, data flows:
        embedded → attention → FFN
    We verify the pipeline produces valid tensors.
    """
    print("Test 8:  Integration with attention ... ", end="")
    from model.attention import MultiHeadAttention

    config = MiniGPTConfig(n_embd=128, n_heads=4)
    mha = MultiHeadAttention(config)
    ffn = FeedForward(config)
    mha.eval()
    ffn.eval()

    x = torch.randn(2, 16, config.n_embd)
    attn_out = mha(x)           # (2, 16, 128)
    ffn_out = ffn(attn_out)     # (2, 16, 128)

    assert ffn_out.shape == x.shape, (
        f"Pipeline shape mismatch: input {x.shape} vs output {ffn_out.shape}"
    )
    # Output should differ from input (both layers transformed it)
    assert not torch.allclose(x, ffn_out, atol=1e-3), (
        "Attention + FFN output is identical to input — something is wrong"
    )
    print("PASSED ✓")


def test_various_embedding_sizes():
    """
    TEST 9: Works with different n_embd values.

    The 4× expansion should adapt: 64→256, 128→512, 256→1024, 512→2048.
    """
    print("Test 9:  Various n_embd sizes ... ", end="")
    sizes = [64, 128, 256, 512]

    for n_embd in sizes:
        config = MiniGPTConfig(n_embd=n_embd, n_heads=4)
        ffn = FeedForward(config)
        ffn.eval()

        x = torch.randn(1, 8, n_embd)
        out = ffn(x)
        assert out.shape == (1, 8, n_embd), (
            f"n_embd={n_embd}: Expected (1, 8, {n_embd}), got {out.shape}"
        )

    print(f"PASSED ✓  (sizes: {sizes})")


# ═══════════════════════════════════════════════════════════════════════
#  LAYERNORM TESTS
# ═══════════════════════════════════════════════════════════════════════
#
# We use PyTorch's nn.LayerNorm directly. These tests verify we
# understand how it works and that it'll integrate correctly in
# the TransformerBlock (Chunk 2.4).
# ═══════════════════════════════════════════════════════════════════════


def test_layernorm_output_shape():
    """
    TEST 10: LayerNorm preserves shape.

    nn.LayerNorm(n_embd) normalizes the LAST dimension only.
    Shape in = shape out.
    """
    print("Test 10: LayerNorm output shape ... ", end="")
    n_embd = 256
    ln = nn.LayerNorm(n_embd)

    test_cases = [(1, 1, n_embd), (2, 16, n_embd), (4, 128, n_embd)]
    for shape in test_cases:
        x = torch.randn(shape)
        out = ln(x)
        assert out.shape == x.shape, (
            f"Expected shape {x.shape}, got {out.shape}"
        )
    print("PASSED ✓")


def test_layernorm_normalization():
    """
    TEST 11: After LayerNorm, each token's embedding has mean≈0, std≈1.

    This is the CORE property: stabilize activations so they don't
    explode or vanish as they flow through many layers.
    """
    print("Test 11: LayerNorm normalizes to mean≈0, std≈1 ... ", end="")
    n_embd = 256
    ln = nn.LayerNorm(n_embd)

    # Use default γ=1, β=0 (no learnable shift)
    x = torch.randn(2, 8, n_embd) * 10 + 5  # Mean≈5, std≈10 (un-normalized)
    out = ln(x)

    # Check each token in each batch
    for b in range(2):
        for t in range(8):
            token_vec = out[b, t]
            mean = token_vec.mean().item()
            std = token_vec.std(correction=0).item()  # population std (what LN uses)
            assert abs(mean) < 0.01, (
                f"Token [{b},{t}]: mean={mean:.4f}, expected ≈0"
            )
            assert abs(std - 1.0) < 0.05, (
                f"Token [{b},{t}]: std={std:.4f}, expected ≈1"
            )
    print("PASSED ✓")


def test_layernorm_per_token_independence():
    """
    TEST 12: LayerNorm normalizes each token INDEPENDENTLY.

    Changing token 0 should NOT affect the normalized values of token 1.
    (Unlike BatchNorm, which normalizes across the batch.)
    """
    print("Test 12: LayerNorm per-token independence ... ", end="")
    n_embd = 128
    ln = nn.LayerNorm(n_embd)

    x = torch.randn(1, 4, n_embd)
    out_original = ln(x).clone()

    # Modify token at position 0
    x[0, 0] = torch.randn(n_embd) * 100  # Drastically different values

    out_modified = ln(x)

    # Token 0 output should change
    assert not torch.allclose(out_original[0, 0], out_modified[0, 0], atol=1e-3), (
        "Token 0 should change after modifying its input"
    )

    # Tokens 1, 2, 3 should be UNCHANGED
    for t in [1, 2, 3]:
        assert torch.allclose(out_original[0, t], out_modified[0, t], atol=1e-6), (
            f"Token {t} changed even though only token 0 was modified — "
            "LayerNorm is not per-token independent!"
        )
    print("PASSED ✓")


def test_layernorm_learnable_params():
    """
    TEST 13: LayerNorm has learnable γ (weight) and β (bias).

    Default: γ=1, β=0 (just normalize).
    After training, γ and β adapt to scale/shift the normalized output.
    This lets the network "undo" normalization if needed.
    """
    print("Test 13: LayerNorm learnable γ and β ... ", end="")
    n_embd = 64
    ln = nn.LayerNorm(n_embd)

    # Check initial values
    assert torch.allclose(ln.weight, torch.ones(n_embd)), (
        "Initial γ (weight) should be all 1's"
    )
    assert torch.allclose(ln.bias, torch.zeros(n_embd)), (
        "Initial β (bias) should be all 0's"
    )

    # Verify they're learnable (have gradients)
    x = torch.randn(1, 4, n_embd)
    out = ln(x)
    out.sum().backward()

    assert ln.weight.grad is not None, "γ should have gradients"
    assert ln.bias.grad is not None, "β should have gradients"

    # Total params: γ (n_embd) + β (n_embd) = 2 × n_embd
    total = sum(p.numel() for p in ln.parameters())
    assert total == 2 * n_embd, f"Expected {2 * n_embd} params, got {total}"
    print(f"PASSED ✓  ({total} params: γ={n_embd}, β={n_embd})")


def test_layernorm_plus_feedforward_pipeline():
    """
    TEST 14: LayerNorm → FeedForward pipeline (as used in transformer block).

    This is exactly the pattern used in Chunk 2.4:
        x = x + FFN(LayerNorm(x))   ← pre-norm + residual

    We verify:
      - Shape is preserved through the pipeline
      - The residual connection works
      - Output differs from input (transformation happened)
    """
    print("Test 14: LayerNorm → FFN pipeline ... ", end="")
    config = MiniGPTConfig(n_embd=128, n_heads=4, dropout=0.0)
    ln = nn.LayerNorm(config.n_embd)
    ffn = FeedForward(config)
    ln.eval()
    ffn.eval()

    x = torch.randn(2, 8, config.n_embd)

    # Pre-norm + residual pattern
    normalized = ln(x)
    ffn_out = ffn(normalized)
    residual_out = x + ffn_out  # x + FFN(LayerNorm(x))

    # Shape check
    assert residual_out.shape == x.shape, (
        f"Residual output shape {residual_out.shape} != input shape {x.shape}"
    )

    # The output should be different from the input (FFN added information)
    assert not torch.allclose(x, residual_out, atol=1e-3), (
        "x + FFN(LN(x)) should differ from x"
    )

    # But not wildly different (residual keeps it stable)
    diff = (residual_out - x).abs().mean().item()
    assert diff < 100, f"Residual diff too large: {diff:.2f} (training instability?)"

    print("PASSED ✓")


# ═══════════════════════════════════════════════════════════════════════
#  Run all tests
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  CHUNK 2.3 — Feed-Forward + LayerNorm Tests")
    print("=" * 60)
    print()

    # FeedForward tests
    test_output_shape()
    test_various_batch_seq_shapes()
    test_parameter_count()
    test_gelu_is_applied()
    test_dropout_behavior()
    test_gradient_flow()
    test_position_independence()
    test_integration_with_attention()
    test_various_embedding_sizes()

    print()
    print("-" * 60)
    print("  LayerNorm verification")
    print("-" * 60)
    print()

    # LayerNorm tests
    test_layernorm_output_shape()
    test_layernorm_normalization()
    test_layernorm_per_token_independence()
    test_layernorm_learnable_params()
    test_layernorm_plus_feedforward_pipeline()

    print()
    print("=" * 60)
    print("  ALL 14 TESTS PASSED ✓")
    print("=" * 60)
