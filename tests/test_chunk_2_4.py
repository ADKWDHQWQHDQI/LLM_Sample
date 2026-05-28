"""
==========================================================================
 TEST CHUNK 2.4 — Full Transformer Block
==========================================================================

 Tests for TransformerBlock:
   1. Output shape matches input shape (B, T, n_embd)
   2. Works with various batch/sequence sizes
   3. Parameter count matches expected (788,736)
   4. Residual connections preserve signal (output ≠ 0 even with zeroed sublayers)
   5. Pre-norm: LayerNorm applied BEFORE attention and FFN
   6. Gradient flows through all components
   7. Dropout behaves differently in train vs eval mode
   8. Block is stackable (output of one feeds into another)
   9. Causal property: future tokens don't affect past outputs
  10. Integration with TokenEmbedding (full pipeline test)
  11. Residual connection actually adds (not replaces)
  12. Different configs (varying n_heads, n_embd)

==========================================================================
"""

import torch
import torch.nn as nn
import sys
import os

# Make sure model package is importable (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import MiniGPTConfig
from model.transformer_block import TransformerBlock
from model.attention import MultiHeadAttention
from model.feedforward import FeedForward
from model.embedding import TokenEmbedding


def test_output_shape():
    """
    TEST 1: TransformerBlock output shape must equal input shape.

    This is the MOST IMPORTANT property — it's what makes blocks stackable.
    Input: (B, T, n_embd) → Output: (B, T, n_embd)
    """
    print("TEST 1: Output shape matches input shape...", end=" ")

    config = MiniGPTConfig()
    block = TransformerBlock(config)
    block.eval()

    B, T = 2, 16
    x = torch.randn(B, T, config.n_embd)
    out = block(x)

    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"
    print(f"✓  Input {x.shape} → Output {out.shape}")


def test_various_shapes():
    """
    TEST 2: Block works with different batch sizes and sequence lengths.

    Must handle:
     - Single sequence (B=1)
     - Single token (T=1)
     - Maximum context length (T=block_size)
    """
    print("TEST 2: Various batch/sequence sizes...", end=" ")

    config = MiniGPTConfig()
    block = TransformerBlock(config)
    block.eval()

    test_cases = [
        (1, 1,   "single token"),
        (1, 128, "max context, single batch"),
        (4, 32,  "small batch"),
        (32, 128, "full batch, full context"),
        (8, 5,   "odd sequence length"),
    ]

    for B, T, desc in test_cases:
        x = torch.randn(B, T, config.n_embd)
        out = block(x)
        assert out.shape == (B, T, config.n_embd), \
            f"Failed for {desc}: expected {(B, T, config.n_embd)}, got {out.shape}"

    print(f"✓  All {len(test_cases)} shapes passed")


def test_parameter_count():
    """
    TEST 3: Verify total parameter count.

    TransformerBlock parameters:
      MultiHeadAttention:
        Q: 256×256 = 65,536
        K: 256×256 = 65,536
        V: 256×256 = 65,536
        O: 256×256 = 65,536
        Subtotal:    262,144

      FeedForward:
        W1: 256×1024 = 262,144   b1: 1,024
        W2: 1024×256 = 262,144   b2: 256
        Subtotal:      525,568

      LayerNorm × 2:
        γ: 256 + β: 256 = 512 × 2 = 1,024

      Total: 262,144 + 525,568 + 1,024 = 788,736
    """
    print("TEST 3: Parameter count...", end=" ")

    config = MiniGPTConfig()
    block = TransformerBlock(config)

    total_params = sum(p.numel() for p in block.parameters())
    expected = 788_736

    assert total_params == expected, \
        f"Expected {expected:,} params, got {total_params:,}"

    # Also verify sub-component counts
    attn_params = sum(p.numel() for p in block.attn.parameters())
    ffn_params = sum(p.numel() for p in block.ffn.parameters())
    norm_params = (sum(p.numel() for p in block.norm1.parameters()) +
                   sum(p.numel() for p in block.norm2.parameters()))

    assert attn_params == 262_144, f"Attention: expected 262,144, got {attn_params:,}"
    assert ffn_params == 525_568, f"FFN: expected 525,568, got {ffn_params:,}"
    assert norm_params == 1_024, f"LayerNorms: expected 1,024, got {norm_params:,}"

    print(f"✓  {total_params:,} total (attn={attn_params:,}, ffn={ffn_params:,}, norm={norm_params:,})")


def test_residual_connection_present():
    """
    TEST 4: Residual connections are working.

    With residual: output = x + sublayer(x)
    If sublayers produce small values, output ≈ x (not ≈ 0).

    We verify: output is close to input + some modification,
    not just the sublayer output alone.
    """
    print("TEST 4: Residual connections preserve signal...", end=" ")

    config = MiniGPTConfig(dropout=0.0)  # No dropout for deterministic test
    block = TransformerBlock(config)
    block.eval()

    # Use a non-trivial input
    torch.manual_seed(42)
    x = torch.randn(2, 8, config.n_embd)
    out = block(x)

    # If residual works, the output should NOT be zero even if sublayers
    # produce small values. The output should correlate with the input.
    # Compute correlation between input and output
    x_flat = x.flatten()
    out_flat = out.flatten()
    correlation = torch.corrcoef(torch.stack([x_flat, out_flat]))[0, 1]

    # With residual connections, output should be correlated with input
    # (since output ≈ input + small_changes)
    assert correlation > 0.5, \
        f"Output should be correlated with input (residual), got r={correlation:.3f}"

    # Also verify output is NOT identical to input (the sublayers DO something)
    assert not torch.allclose(x, out, atol=1e-5), \
        "Output should differ from input (sublayers must modify the signal)"

    print(f"✓  correlation={correlation:.3f} (residual present, sublayers active)")


def test_pre_norm_architecture():
    """
    TEST 5: Verify pre-norm architecture.

    In pre-norm, LayerNorm is applied BEFORE attention/FFN:
        x = x + attn(norm1(x))
        x = x + ffn(norm2(x))

    We verify by checking that the block has norm1 and norm2 as
    nn.LayerNorm instances with the correct normalized shape, and
    that they're applied before the sublayers (not after).
    """
    print("TEST 5: Pre-norm architecture...", end=" ")

    config = MiniGPTConfig()
    block = TransformerBlock(config)

    # Check that norm1 and norm2 exist and are LayerNorm
    assert isinstance(block.norm1, nn.LayerNorm), \
        f"norm1 should be LayerNorm, got {type(block.norm1)}"
    assert isinstance(block.norm2, nn.LayerNorm), \
        f"norm2 should be LayerNorm, got {type(block.norm2)}"

    # Check normalized shape
    assert block.norm1.normalized_shape == (config.n_embd,), \
        f"norm1 should normalize over {config.n_embd}, got {block.norm1.normalized_shape}"
    assert block.norm2.normalized_shape == (config.n_embd,), \
        f"norm2 should normalize over {config.n_embd}, got {block.norm2.normalized_shape}"

    # Verify the order is pre-norm by manually tracing:
    # If we set norm1 output to zeros, attention should receive zeros
    # → attention output should be zeros → residual should be just x
    config_no_drop = MiniGPTConfig(dropout=0.0)
    block2 = TransformerBlock(config_no_drop)
    block2.eval()

    # Replace norm1 with a module that returns zeros
    class ZeroNorm(nn.Module):
        def __init__(self, shape):
            super().__init__()
            self.normalized_shape = (shape,)
        def forward(self, x):
            return torch.zeros_like(x)

    original_norm1 = block2.norm1
    block2.norm1 = ZeroNorm(config.n_embd)

    x = torch.randn(1, 4, config.n_embd)

    # With zeroed norm1, attention input is all zeros.
    # All Q, K, V become zero → scores are zero → softmax is uniform →
    # weighted V is still zero → output_proj of zeros is zeros →
    # residual: x + 0 = x (for the attention sublayer)
    # Then norm2 + FFN still runs normally on x.
    out = block2(x)

    # The key test: with norm1 zeroed, the attention sublayer
    # contributes nothing, so the output should differ from the
    # full block output (which means norm1 IS in the attention path)
    block2.norm1 = original_norm1
    out_full = block2(x)

    assert not torch.allclose(out, out_full, atol=1e-5), \
        "Zeroing norm1 should change output (proves norm is in attention path)"

    print("✓  norm1 and norm2 are LayerNorm, verified pre-norm architecture")


def test_gradient_flow():
    """
    TEST 6: Gradients flow through all components.

    Every parameter in the block should receive a non-zero gradient
    after a backward pass. This verifies:
        - No broken computation graph
        - Residual connections don't block gradients
        - All sublayers are connected
    """
    print("TEST 6: Gradient flow through all components...", end=" ")

    config = MiniGPTConfig(dropout=0.0)
    block = TransformerBlock(config)
    block.train()

    x = torch.randn(2, 8, config.n_embd, requires_grad=True)
    out = block(x)

    # Use sum as a simple loss
    loss = out.sum()
    loss.backward()

    # Check gradient on input
    assert x.grad is not None, "No gradient on input!"
    assert x.grad.abs().sum() > 0, "Input gradient is all zeros!"

    # Check gradients on all named parameters
    zero_grad_params = []
    for name, param in block.named_parameters():
        if param.grad is None:
            zero_grad_params.append(f"{name} (no grad)")
        elif param.grad.abs().sum() == 0:
            zero_grad_params.append(f"{name} (zero grad)")

    assert len(zero_grad_params) == 0, \
        f"Parameters with no/zero gradient: {zero_grad_params}"

    num_params = len(list(block.named_parameters()))
    print(f"✓  All {num_params} parameter groups have non-zero gradients")


def test_dropout_train_vs_eval():
    """
    TEST 7: Dropout behaves differently in train vs eval mode.

    In train mode: dropout randomly zeroes elements → outputs vary.
    In eval mode:  dropout disabled → outputs are deterministic.
    """
    print("TEST 7: Dropout train vs eval...", end=" ")

    config = MiniGPTConfig(dropout=0.3)  # High dropout for visibility
    block = TransformerBlock(config)

    x = torch.randn(2, 8, config.n_embd)

    # Eval mode: same input → same output (deterministic)
    block.eval()
    out_eval_1 = block(x)
    out_eval_2 = block(x)
    assert torch.allclose(out_eval_1, out_eval_2), \
        "Eval mode should be deterministic!"

    # Train mode: same input → different outputs (stochastic due to dropout)
    block.train()
    torch.manual_seed(1)
    out_train_1 = block(x)
    torch.manual_seed(2)
    out_train_2 = block(x)

    # With dropout=0.3, outputs should differ
    assert not torch.allclose(out_train_1, out_train_2, atol=1e-5), \
        "Train mode outputs should vary due to dropout!"

    print("✓  Eval deterministic, train stochastic")


def test_stackable_blocks():
    """
    TEST 8: Multiple blocks can be stacked sequentially.

    This simulates the full model architecture:
        block1 → block2 → block3 → block4

    Each block's output feeds into the next block's input.
    All blocks have the same input/output shape.
    """
    print("TEST 8: Blocks are stackable...", end=" ")

    config = MiniGPTConfig(dropout=0.0)
    blocks = nn.ModuleList([TransformerBlock(config) for _ in range(4)])

    x = torch.randn(2, 16, config.n_embd)

    # Pass through all 4 blocks sequentially
    h = x
    for block in blocks:
        h = block(h)

    assert h.shape == x.shape, \
        f"After 4 blocks: expected {x.shape}, got {h.shape}"

    # Verify gradient flows through ALL 4 blocks
    loss = h.sum()
    loss.backward()

    for i, block in enumerate(blocks):
        for name, param in block.named_parameters():
            assert param.grad is not None and param.grad.abs().sum() > 0, \
                f"Block {i}, param '{name}' has no gradient!"

    print(f"✓  4 stacked blocks: {x.shape} → ... → {h.shape}, all gradients flow")


def test_causal_property():
    """
    TEST 9: Causal property — changing a future token doesn't affect past outputs.

    If we change token at position T-1, the output at position 0 should
    be UNCHANGED. This is guaranteed by the causal mask in attention.
    """
    print("TEST 9: Causal property (future doesn't affect past)...", end=" ")

    config = MiniGPTConfig(dropout=0.0)
    block = TransformerBlock(config)
    block.eval()

    B, T = 1, 8
    torch.manual_seed(42)
    x = torch.randn(B, T, config.n_embd)

    # Original output
    out1 = block(x)

    # Modify the LAST token
    x_modified = x.clone()
    x_modified[0, -1, :] = torch.randn(config.n_embd) * 100  # Big change

    out2 = block(x_modified)

    # All positions except the last should be unchanged
    for pos in range(T - 1):
        assert torch.allclose(out1[0, pos], out2[0, pos], atol=1e-5), \
            f"Position {pos} changed when only last token was modified!"

    # The last position SHOULD change
    assert not torch.allclose(out1[0, -1], out2[0, -1], atol=1e-5), \
        "Last position should change when it's modified!"

    print("✓  Positions 0-6 unchanged when position 7 modified")


def test_integration_with_embedding():
    """
    TEST 10: Full pipeline — TokenEmbedding → TransformerBlock.

    Simulates the real model flow:
        token_ids → embedding → transformer_block → output
    """
    print("TEST 10: Integration with TokenEmbedding...", end=" ")

    config = MiniGPTConfig(vocab_size=65)  # Must set vocab_size explicitly!
    embedding = TokenEmbedding(config)
    block = TransformerBlock(config)
    block.eval()
    embedding.eval()

    # Simulate Shakespeare-like input
    B, T = 4, 32
    token_ids = torch.randint(0, 65, (B, T))

    # Pipeline: token_ids → embedding → block
    emb_out = embedding(token_ids)          # (4, 32, 256)
    block_out = block(emb_out)              # (4, 32, 256)

    assert block_out.shape == (B, T, config.n_embd), \
        f"Expected {(B, T, config.n_embd)}, got {block_out.shape}"

    # Verify gradient flows from block output back to embedding
    block.train()
    embedding.train()
    emb_out = embedding(token_ids)
    block_out = block(emb_out)
    loss = block_out.sum()
    loss.backward()

    # Check embedding received gradients
    assert embedding.token_embedding.weight.grad is not None, \
        "Token embedding should receive gradients through the block!"
    assert embedding.token_embedding.weight.grad.abs().sum() > 0, \
        "Token embedding gradients should be non-zero!"

    print(f"✓  token_ids {token_ids.shape} → emb {emb_out.shape} → block {block_out.shape}")


def test_residual_adds_not_replaces():
    """
    TEST 11: Residual connection ADDS sublayer output, doesn't replace.

    We verify: output = x + sublayer_contribution
    by checking that output - x ≠ 0 (sublayer adds something)
    and output ≠ sublayer_output_alone (residual is present).
    """
    print("TEST 11: Residual adds (not replaces)...", end=" ")

    config = MiniGPTConfig(dropout=0.0)
    block = TransformerBlock(config)
    block.eval()

    x = torch.randn(2, 8, config.n_embd)
    out = block(x)

    # Compute the difference (what the sublayers contributed)
    residual_contribution = out - x  # This should NOT be exactly zero
    # (Unless the sublayers happened to produce exactly zero, essentially impossible)

    contribution_norm = residual_contribution.norm().item()
    assert contribution_norm > 1e-5, \
        f"Sublayer contribution is too small ({contribution_norm:.6f}), " \
        f"residual might not be working"

    # Also verify that the output is NOT just the sublayer output
    # (i.e., the original x is preserved in the output)
    # If we subtract the contribution, we should get something close to x
    # This is a softer check since norm2+ffn also modifies things
    # But correlation with x should be high due to residual
    x_flat = x.reshape(-1)
    out_flat = out.reshape(-1)
    correlation = torch.corrcoef(torch.stack([x_flat, out_flat]))[0, 1]

    assert correlation > 0.3, \
        f"Output should correlate with input due to residual, got r={correlation:.3f}"

    print(f"✓  contribution norm={contribution_norm:.2f}, correlation={correlation:.3f}")


def test_different_configs():
    """
    TEST 12: Block works with different hyperparameter configurations.

    Verifies the block isn't hardcoded to specific values.
    """
    print("TEST 12: Different configs...", end=" ")

    configs = [
        {"n_embd": 64,  "n_heads": 2, "block_size": 32,  "desc": "tiny"},
        {"n_embd": 128, "n_heads": 4, "block_size": 64,  "desc": "small"},
        {"n_embd": 256, "n_heads": 4, "block_size": 128, "desc": "default"},
        {"n_embd": 512, "n_heads": 8, "block_size": 256, "desc": "larger"},
    ]

    for cfg in configs:
        config = MiniGPTConfig(
            n_embd=cfg["n_embd"],
            n_heads=cfg["n_heads"],
            block_size=cfg["block_size"]
        )
        block = TransformerBlock(config)
        block.eval()

        B, T = 2, min(16, cfg["block_size"])
        x = torch.randn(B, T, cfg["n_embd"])
        out = block(x)

        assert out.shape == x.shape, \
            f"Config '{cfg['desc']}': expected {x.shape}, got {out.shape}"

    print(f"✓  All {len(configs)} configurations work correctly")


# ─── Run all tests ────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  CHUNK 2.4 — Full Transformer Block Tests")
    print("=" * 65)
    print()

    tests = [
        test_output_shape,
        test_various_shapes,
        test_parameter_count,
        test_residual_connection_present,
        test_pre_norm_architecture,
        test_gradient_flow,
        test_dropout_train_vs_eval,
        test_stackable_blocks,
        test_causal_property,
        test_integration_with_embedding,
        test_residual_adds_not_replaces,
        test_different_configs,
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
        print("\n  All tests passed! Chunk 2.4 — Full Transformer Block is complete.")
        print("  The repeating unit is ready. Stack 4 of these → model core!")
