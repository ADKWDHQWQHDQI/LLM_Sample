"""
==========================================================================
 CHUNK 2.1 — VERIFICATION TESTS
 Single-Head Masked Self-Attention
==========================================================================

What these tests verify:
    1. Module instantiation and repr
    2. Output shape: (B, T, n_embd) → (B, T, head_dim)
    3. Causal mask blocks future tokens (THE critical test)
    4. Attention weights sum to 1 per row (valid probability dist)
    5. Attention weights are zero for future positions
    6. Scaling effect: scores / √d_k stabilizes magnitudes
    7. Different head_dim works (for multi-head compatibility)
    8. Dropout behavior (train vs eval)
    9. Integration with embedding layer (end-to-end Chunks 1.2→2.1)
   10. Gradient flow through Q, K, V projections
==========================================================================
"""

import torch
import sys
import os
import math

# Add project root to path (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import MiniGPTConfig
from model.attention import SingleHeadAttention
from model.embedding import TokenEmbedding


def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def test_1_basic_instantiation():
    """Test that module can be created and prints nicely."""
    print_header("TEST 1: Basic Instantiation")

    config = MiniGPTConfig(vocab_size=65)
    attn = SingleHeadAttention(config)
    print(f"  {attn}")
    print(f"  ✓ Single-head attention created successfully")


def test_2_output_shape():
    """
    Verify the shape transformation:
        (B, T, n_embd) → (B, T, head_dim)

    For single-head: head_dim = n_embd, so output shape = input shape.
    For smaller head_dim: output is narrower.
    """
    print_header("TEST 2: Output Shape Verification")

    config = MiniGPTConfig(vocab_size=65)
    attn = SingleHeadAttention(config)  # head_dim = n_embd = 256
    attn.eval()  # deterministic

    # Test with different sequence lengths
    B = 4
    for T in [1, 8, 32, 64, 128]:
        x = torch.randn(B, T, config.n_embd)
        out = attn(x)
        expected = (B, T, config.n_embd)
        assert out.shape == expected, f"Shape mismatch: {out.shape} != {expected}"
        print(f"  ✓ seq_len={T:>3d} → input {tuple(x.shape)} → output {tuple(out.shape)}")

    # Test with smaller head_dim (multi-head preview)
    attn_small = SingleHeadAttention(config, head_dim=64)
    attn_small.eval()
    x = torch.randn(2, 16, config.n_embd)
    out = attn_small(x)
    assert out.shape == (2, 16, 64), f"Small head shape wrong: {out.shape}"
    print(f"  ✓ head_dim=64: input (2,16,256) → output {tuple(out.shape)}")


def test_3_causal_mask_blocks_future():
    """
    THE MOST IMPORTANT TEST: verify the causal mask works.

    Strategy: Feed a sequence where each position has a UNIQUE, distinctive
    vector. Then check: does changing a FUTURE token affect the output at
    an EARLIER position? It should NOT.

    If the mask works:
        output_at_pos_2 is the SAME whether pos_3 is [1,1,1,...] or [999,999,999,...]
    Because pos_2 cannot see pos_3.
    """
    print_header("TEST 3: Causal Mask Blocks Future Tokens")

    config = MiniGPTConfig(vocab_size=65)
    attn = SingleHeadAttention(config)
    attn.eval()  # no dropout randomness

    T = 6

    # Create two inputs that differ ONLY at position 5 (the last token)
    x1 = torch.randn(1, T, config.n_embd)
    x2 = x1.clone()
    x2[0, 5, :] = torch.randn(config.n_embd) * 100  # drastically change pos 5

    out1 = attn(x1)
    out2 = attn(x2)

    # Positions 0-4 should be IDENTICAL (they can't see pos 5)
    for pos in range(T - 1):
        diff = (out1[0, pos] - out2[0, pos]).abs().max().item()
        assert diff < 1e-5, f"Position {pos} changed! max diff = {diff}"
        print(f"  ✓ Position {pos}: max diff = {diff:.2e} (unchanged, as expected)")

    # Position 5 CAN see position 5, so it SHOULD differ
    diff_last = (out1[0, T-1] - out2[0, T-1]).abs().max().item()
    assert diff_last > 0.01, f"Position {T-1} should differ but diff = {diff_last}"
    print(f"  ✓ Position {T-1}: max diff = {diff_last:.4f} (changed, as expected)")
    print(f"  → The mask correctly prevents tokens from seeing the future!")


def test_4_attention_weights_sum_to_one():
    """
    After softmax, each row of the attention weight matrix should sum to 1.0.
    This means each token distributes its "attention budget" fully.
    """
    print_header("TEST 4: Attention Weights Sum to 1.0")

    config = MiniGPTConfig(vocab_size=65)
    attn = SingleHeadAttention(config)
    attn.eval()

    x = torch.randn(2, 8, config.n_embd)
    weights = attn.get_attention_weights(x)  # (2, 8, 8)

    print(f"  Attention weight shape: {tuple(weights.shape)}")

    # Check each row sums to ~1.0
    row_sums = weights.sum(dim=-1)  # (2, 8)
    max_deviation = (row_sums - 1.0).abs().max().item()
    assert max_deviation < 1e-5, f"Row sums deviate from 1.0 by {max_deviation}"
    print(f"  Max deviation from 1.0: {max_deviation:.2e}")
    print(f"  ✓ All rows sum to 1.0 (valid probability distributions)")


def test_5_attention_weights_zero_for_future():
    """
    The attention weights for future positions should be EXACTLY 0.
    token_i should have weight 0 for all positions j > i.
    """
    print_header("TEST 5: Zero Attention to Future Positions")

    config = MiniGPTConfig(vocab_size=65)
    attn = SingleHeadAttention(config)
    attn.eval()

    T = 8
    x = torch.randn(1, T, config.n_embd)
    weights = attn.get_attention_weights(x)  # (1, T, T)

    print(f"  Attention weights (first batch, T={T}):")

    # Print the weight matrix for visual inspection
    w = weights[0]  # (T, T)
    for i in range(T):
        row_str = " ".join(f"{w[i,j]:.3f}" for j in range(T))
        marker = ""
        # Check upper triangle is zero
        for j in range(i + 1, T):
            assert w[i, j].item() < 1e-6, f"weight[{i}][{j}] = {w[i,j]:.6f} should be 0"
        marker = "  ← sees pos 0" + (f"-{i}" if i > 0 else " only")
        print(f"  row {i}: [{row_str}]{marker}")

    print(f"  ✓ All future positions have weight 0 (mask works!)")
    print(f"  → Token 0 puts 100% attention on itself (it has no past)")
    print(f"  → Token {T-1} distributes attention across all {T} positions")


def test_6_scaling_effect():
    """
    Verify that 1/√d_k scaling keeps attention scores in a reasonable range.
    Without scaling, scores would be ~head_dim times larger.
    """
    print_header("TEST 6: Scaling Effect (1/√d_k)")

    config = MiniGPTConfig(vocab_size=65)
    attn = SingleHeadAttention(config)
    attn.eval()

    x = torch.randn(1, 16, config.n_embd)

    # Compute Q and K manually
    q = attn.query(x)
    k = attn.key(x)

    # Unscaled scores
    unscaled = q @ k.transpose(-2, -1)
    # Scaled scores
    scaled = unscaled / math.sqrt(attn.head_dim)

    unscaled_std = unscaled.std().item()
    scaled_std = scaled.std().item()

    print(f"  head_dim = {attn.head_dim}")
    print(f"  √head_dim = {math.sqrt(attn.head_dim):.2f}")
    print(f"  Unscaled scores std: {unscaled_std:.4f}")
    print(f"  Scaled scores std:   {scaled_std:.4f}")
    print(f"  Ratio: {unscaled_std / scaled_std:.2f}x (expected ≈ {math.sqrt(attn.head_dim):.2f}x)")
    assert scaled_std < unscaled_std, "Scaling should reduce magnitude"
    print(f"  ✓ Scaling reduces score variance by ≈√d_k")
    print(f"  → This prevents softmax from becoming too peaked")


def test_7_different_head_dim():
    """
    Verify the module works with different head_dim values.
    This is critical for multi-head attention (Chunk 2.2) where
    each head operates on n_embd // n_heads = 256 // 4 = 64 dims.
    """
    print_header("TEST 7: Different head_dim Values")

    config = MiniGPTConfig(vocab_size=65)

    for hd in [32, 64, 128, 256]:
        attn = SingleHeadAttention(config, head_dim=hd)
        attn.eval()
        x = torch.randn(2, 16, config.n_embd)
        out = attn(x)
        assert out.shape == (2, 16, hd), f"head_dim={hd}: shape {out.shape} != (2,16,{hd})"
        params = sum(p.numel() for p in attn.parameters())
        # 3 projections × (n_embd × head_dim) = 3 × 256 × head_dim
        expected_params = 3 * config.n_embd * hd
        assert params == expected_params, f"Param count wrong: {params} != {expected_params}"
        print(f"  ✓ head_dim={hd:>3}: output (2,16,{hd}), params = 3×256×{hd} = {params:,}")

    print(f"  → head_dim=64 is what we'll use in multi-head (4 heads × 64 = 256)")


def test_8_dropout_behavior():
    """
    Verify dropout is active during training and inactive during eval.
    """
    print_header("TEST 8: Dropout Behavior")

    config = MiniGPTConfig(vocab_size=65, dropout=0.3)  # high dropout for clear effect
    attn = SingleHeadAttention(config)

    x = torch.randn(2, 16, config.n_embd)

    # Training mode: two passes should differ (dropout randomness)
    attn.train()
    out1 = attn(x)
    out2 = attn(x)
    train_same = torch.allclose(out1, out2, atol=1e-6)
    print(f"  Training mode: two passes identical? {train_same}")
    assert not train_same, "Dropout should make training outputs differ"
    print(f"  ✓ Dropout active during training (outputs vary)")

    # Eval mode: two passes should be identical (no dropout)
    attn.eval()
    out3 = attn(x)
    out4 = attn(x)
    eval_same = torch.allclose(out3, out4, atol=1e-6)
    print(f"  Eval mode: two passes identical? {eval_same}")
    assert eval_same, "Eval mode should be deterministic"
    print(f"  ✓ Dropout inactive during eval (deterministic)")


def test_9_integration_with_embedding():
    """
    End-to-end test: embedding output → attention → check shape.
    This verifies Chunks 1.2 and 2.1 work together.
    """
    print_header("TEST 9: Integration with Embedding (Chunks 1.2 → 2.1)")

    # Load real Shakespeare data
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "shakespeare.txt")
    assert os.path.exists(data_path), "Shakespeare data not found — run prepare_data.py first"
    text = open(data_path, 'r', encoding='utf-8').read()

    from model.tokenizer import CharTokenizer
    tokenizer = CharTokenizer(text)

    config = MiniGPTConfig(vocab_size=tokenizer.vocab_size)
    emb = TokenEmbedding(config)
    attn = SingleHeadAttention(config)

    # Put both in eval mode
    emb.eval()
    attn.eval()

    # Encode a real Shakespeare passage
    passage = text[:config.block_size]
    token_ids = tokenizer.encode(passage)
    x = torch.tensor([token_ids], dtype=torch.long)  # (1, 128)
    print(f"  Input text: '{passage[:50]}...'")
    print(f"  Token IDs shape: {tuple(x.shape)}")

    # Pass through embedding
    embedded = emb(x)   # (1, 128, 256)
    print(f"  After embedding: {tuple(embedded.shape)}")

    # Pass through attention
    attended = attn(embedded)  # (1, 128, 256)
    print(f"  After attention: {tuple(attended.shape)}")

    assert attended.shape == (1, config.block_size, config.n_embd)
    print(f"  ✓ Pipeline works: tokens → embed → attend → {tuple(attended.shape)}")
    print(f"  → Each token now carries information from its past context!")


def test_10_gradient_flow():
    """
    Verify gradients flow back through Q, K, V projections.
    If we compute a loss and backpropagate, all three projection
    matrices should receive non-zero gradients.
    """
    print_header("TEST 10: Gradient Flow Through Q, K, V")

    config = MiniGPTConfig(vocab_size=65)
    attn = SingleHeadAttention(config)
    attn.train()

    x = torch.randn(2, 16, config.n_embd, requires_grad=True)
    out = attn(x)

    # Fake loss: just sum all outputs
    loss = out.sum()
    loss.backward()

    # Check Q, K, V all got gradients
    for name, proj in [("Query", attn.query), ("Key", attn.key), ("Value", attn.value)]:
        grad = proj.weight.grad
        assert grad is not None, f"{name} got no gradient!"
        grad_norm = grad.norm().item()
        assert grad_norm > 0, f"{name} gradient is zero!"
        print(f"  ✓ {name:5} weight gradient norm: {grad_norm:.4f}")

    # Check that input also received gradients
    assert x.grad is not None, "Input got no gradient!"
    print(f"  ✓ Input gradient norm: {x.grad.norm().item():.4f}")
    print(f"  → All three projections (Q, K, V) will learn during training!")


# ────────────────────────────────────────────────────────────
#  MAIN — Run all tests
# ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║         CHUNK 2.1 — VERIFICATION TESTS                  ║")
    print("║  Single-Head Masked Self-Attention                       ║")
    print("╚══════════════════════════════════════════════════════════╝")

    tests = [
        test_1_basic_instantiation,
        test_2_output_shape,
        test_3_causal_mask_blocks_future,
        test_4_attention_weights_sum_to_one,
        test_5_attention_weights_zero_for_future,
        test_6_scaling_effect,
        test_7_different_head_dim,
        test_8_dropout_behavior,
        test_9_integration_with_embedding,
        test_10_gradient_flow,
    ]

    for test_fn in tests:
        test_fn()

    print()
    print("=" * 60)
    print("  ALL CHUNK 2.1 TESTS PASSED ✓")
    print("=" * 60)
    print()
    print("  What we built:")
    print("    1. Q, K, V projections — three learned views of each token")
    print("    2. Scaled dot-product  — Q·K^T/√d_k → relevance scores")
    print("    3. Causal mask         — future tokens blocked with -∞")
    print("    4. Softmax             — scores → probability weights")
    print("    5. Weighted sum        — weights × V → context-aware output")
    print("    6. Attention dropout   — regularization on attn weights")
    print()
    print("  Next: Chunk 2.2 — Multi-Head Attention")
    print("    (Run 4 of these heads in parallel, each on 64 dims)")
    print()
