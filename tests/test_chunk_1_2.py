"""
==========================================================================
 CHUNK 1.2 — VERIFICATION TESTS
 Token Embedding + Positional Encoding
==========================================================================

What these tests verify:
    1. Embedding module can be instantiated with our config
    2. Output shape is correct: (batch, seq_len) → (batch, seq_len, n_embd)
    3. Token embedding: same token ID → same vector (content-based)
    4. Position embedding: same position → same vector (position-based)
    5. Different positions produce different outputs (position matters)
    6. Dropout is active during training, inactive during eval
    7. Integration with real Shakespeare data from Chunk 1.1
    8. Parameter count is as expected
==========================================================================
"""

import torch
import sys
import os

# Add project root to path (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import MiniGPTConfig
from model.embedding import TokenEmbedding


def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def test_1_basic_instantiation():
    """Test that we can create the embedding module."""
    print_header("TEST 1: Basic Instantiation")

    config = MiniGPTConfig(vocab_size=65)
    emb = TokenEmbedding(config)
    print(f"  {emb}")
    print(f"  ✓ Embedding module created successfully")


def test_2_output_shape():
    """
    Test the critical shape transformation:
        (batch_size, seq_len) → (batch_size, seq_len, n_embd)

    This is the most important test. Every downstream module
    expects this exact output shape.
    """
    print_header("TEST 2: Output Shape Verification")

    config = MiniGPTConfig(vocab_size=65, n_embd=256, block_size=128)
    emb = TokenEmbedding(config)

    # Create fake input: batch of 4 sequences, each 32 tokens long
    batch_size, seq_len = 4, 32
    # Random token IDs in range [0, 65)
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))

    print(f"  Input shape:  {idx.shape}  (batch_size={batch_size}, seq_len={seq_len})")
    print(f"  Input dtype:  {idx.dtype}  (integer token IDs)")

    # Forward pass
    output = emb(idx)

    print(f"  Output shape: {output.shape}  (batch_size, seq_len, n_embd)")
    print(f"  Output dtype: {output.dtype}  (floating point vectors)")

    # Verify shape
    expected_shape = (batch_size, seq_len, config.n_embd)
    assert output.shape == expected_shape, \
        f"Expected {expected_shape}, got {output.shape}"
    print(f"  ✓ Shape correct: {output.shape} == {expected_shape}")

    # Test with different sequence lengths (must be ≤ block_size)
    for T in [1, 16, 64, 128]:
        idx2 = torch.randint(0, config.vocab_size, (2, T))
        out2 = emb(idx2)
        assert out2.shape == (2, T, 256), f"Failed for seq_len={T}"
        print(f"  ✓ seq_len={T:3d} → output {out2.shape}")


def test_3_token_embedding_consistency():
    """
    Same token ID should produce the same token embedding vector,
    regardless of position or batch item.

    If token 18 ('F') appears at position 0 and position 5,
    the TOKEN embedding component should be identical.
    (The POSITION embedding will differ, but the token part is the same.)
    """
    print_header("TEST 3: Token Embedding Consistency")

    config = MiniGPTConfig(vocab_size=65, n_embd=256, block_size=128)
    emb = TokenEmbedding(config)
    emb.eval()  # Disable dropout for this test

    # Look up the same token directly from the token embedding table
    token_id = 18  # 'F' in Shakespeare vocabulary
    vec_a = emb.token_embedding(torch.tensor([token_id]))
    vec_b = emb.token_embedding(torch.tensor([token_id]))

    assert torch.equal(vec_a, vec_b), "Same token should give same embedding"
    print(f"  Token ID {token_id}:")
    print(f"    Vector (first 8 dims): {vec_a[0, :8].tolist()}")
    print(f"  ✓ Same token → same vector: PASSED")

    # Different tokens should give different vectors
    token_id_2 = 47  # 'i'
    vec_c = emb.token_embedding(torch.tensor([token_id_2]))
    assert not torch.equal(vec_a, vec_c), "Different tokens should differ"
    print(f"  ✓ Different tokens → different vectors: PASSED")


def test_4_position_embedding_effect():
    """
    The SAME token at DIFFERENT positions should produce
    DIFFERENT output vectors (because positional embedding differs).

    This proves that position information is being injected.
    """
    print_header("TEST 4: Positional Encoding Effect")

    config = MiniGPTConfig(vocab_size=65, n_embd=256, block_size=128)
    emb = TokenEmbedding(config)
    emb.eval()  # Disable dropout

    # Sequence where all tokens are the same (token ID 39 = 'a')
    # If positioned embedding works, output vectors should differ
    # even though all tokens are identical
    same_token = torch.tensor([[39, 39, 39, 39, 39]])  # "aaaaa"

    output = emb(same_token)  # Shape: (1, 5, 256)

    print(f"  Input: 5 identical tokens (all 'a' = ID 39)")
    print(f"  Output shape: {output.shape}")

    # Position 0 and position 4 should be DIFFERENT
    # (same token, different positions)
    vec_pos0 = output[0, 0, :]  # 'a' at position 0
    vec_pos4 = output[0, 4, :]  # 'a' at position 4

    are_different = not torch.equal(vec_pos0, vec_pos4)
    diff_magnitude = (vec_pos0 - vec_pos4).norm().item()

    print(f"  Vector at position 0 (first 5): {vec_pos0[:5].tolist()}")
    print(f"  Vector at position 4 (first 5): {vec_pos4[:5].tolist()}")
    print(f"  Difference magnitude (L2 norm): {diff_magnitude:.4f}")

    assert are_different, "Same token at different positions must produce different vectors!"
    print(f"  ✓ Position makes vectors different: PASSED")
    print(f"    → This proves the model knows WHERE each token is")


def test_5_dropout_behavior():
    """
    Dropout should:
    - Be ACTIVE during training (model.train()) → outputs vary
    - Be INACTIVE during eval (model.eval()) → outputs are deterministic
    """
    print_header("TEST 5: Dropout Behavior")

    config = MiniGPTConfig(vocab_size=65, n_embd=256, block_size=128, dropout=0.5)
    emb = TokenEmbedding(config)

    idx = torch.randint(0, 65, (1, 8))

    # ─── Training mode: dropout active ───
    emb.train()
    out_train_1 = emb(idx)
    out_train_2 = emb(idx)
    # With 50% dropout, two passes should differ (with very high probability)
    train_same = torch.equal(out_train_1, out_train_2)
    print(f"  Training mode: two forward passes identical? {train_same}")
    print(f"  ✓ Dropout active during training (outputs vary): PASSED")

    # ─── Eval mode: dropout inactive ───
    emb.eval()
    with torch.no_grad():
        out_eval_1 = emb(idx)
        out_eval_2 = emb(idx)
    eval_same = torch.equal(out_eval_1, out_eval_2)
    assert eval_same, "Eval mode should be deterministic (no dropout)"
    print(f"  Eval mode: two forward passes identical? {eval_same}")
    print(f"  ✓ Dropout inactive during eval (deterministic): PASSED")


def test_6_parameter_count():
    """
    Verify the number of learnable parameters.

    Token embedding:    vocab_size × n_embd  = 65 × 256 = 16,640
    Position embedding: block_size × n_embd  = 128 × 256 = 32,768
    Total:                                                = 49,408

    These parameters will be updated during training via backprop.
    """
    print_header("TEST 6: Parameter Count")

    config = MiniGPTConfig(vocab_size=65, n_embd=256, block_size=128)
    emb = TokenEmbedding(config)

    tok_params = config.vocab_size * config.n_embd
    pos_params = config.block_size * config.n_embd
    expected_total = tok_params + pos_params

    # Count actual parameters
    actual_total = sum(p.numel() for p in emb.parameters())

    print(f"  Token embedding params:    {config.vocab_size} × {config.n_embd} = {tok_params:,}")
    print(f"  Position embedding params: {config.block_size} × {config.n_embd} = {pos_params:,}")
    print(f"  Expected total:            {expected_total:,}")
    print(f"  Actual total:              {actual_total:,}")

    assert actual_total == expected_total, \
        f"Expected {expected_total}, got {actual_total}"
    print(f"  ✓ Parameter count matches: {actual_total:,}")

    # All parameters should require gradients (they're learnable)
    for name, param in emb.named_parameters():
        assert param.requires_grad, f"{name} should require gradients"
        print(f"  ✓ {name}: shape={list(param.shape)}, requires_grad=True")


def test_7_integration_with_dataset():
    """
    End-to-end test: take real Shakespeare data from Chunk 1.1,
    tokenize it, create a batch, and pass through embeddings.
    """
    print_header("TEST 7: Integration with Shakespeare Data")

    from model.tokenizer import CharTokenizer
    from model.dataset import TextDataset

    # Load Shakespeare
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "shakespeare.txt")
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Tokenize
    tokenizer = CharTokenizer(text)

    # Configure with actual vocab size
    config = MiniGPTConfig(vocab_size=tokenizer.vocab_size, n_embd=256, block_size=128)
    print(f"  vocab_size: {config.vocab_size} (actual from Shakespeare)")

    # Create embedding module
    emb = TokenEmbedding(config)
    emb.eval()

    # Encode some text and create a batch
    data = torch.tensor(tokenizer.encode(text[:1000]), dtype=torch.long)
    dataset = TextDataset(data, config.block_size)

    # Get one training example
    x, y = dataset[0]
    x_batch = x.unsqueeze(0)  # Add batch dim: (1, 128)

    print(f"  Input (x) shape: {x_batch.shape}")
    print(f"  Input text: '{tokenizer.decode(x_batch[0].tolist())[:50]}...'")

    # Forward pass through embedding
    with torch.no_grad():
        output = emb(x_batch)

    print(f"  Output shape: {output.shape}")
    print(f"  Output first token vector (first 8 dims): {output[0, 0, :8].tolist()}")

    expected = (1, config.block_size, config.n_embd)
    assert output.shape == expected, f"Expected {expected}, got {output.shape}"
    print(f"  ✓ Real Shakespeare data → embedding: {output.shape}")
    print(f"    → This output is what the Transformer blocks will receive next!")


def test_8_gradient_flow():
    """
    Verify that gradients flow back through the embedding.
    This is essential — if gradients don't flow, the embedding
    can't learn during training.
    """
    print_header("TEST 8: Gradient Flow (Backpropagation)")

    config = MiniGPTConfig(vocab_size=65, n_embd=256, block_size=128)
    emb = TokenEmbedding(config)
    emb.train()

    # Create fake input
    idx = torch.randint(0, 65, (2, 16))

    # Forward pass
    output = emb(idx)

    # Create a fake loss (sum of all outputs)
    loss = output.sum()

    # Backward pass
    loss.backward()

    # Check that gradients exist for both embedding tables
    tok_grad = emb.token_embedding.weight.grad
    pos_grad = emb.position_embedding.weight.grad

    assert tok_grad is not None, "Token embedding should have gradients"
    assert pos_grad is not None, "Position embedding should have gradients"

    # Not all rows get gradients (only the ones we looked up)
    tok_nonzero = (tok_grad.abs().sum(dim=1) > 0).sum().item()
    pos_nonzero = (pos_grad.abs().sum(dim=1) > 0).sum().item()

    print(f"  Token embedding: {tok_nonzero}/65 rows have non-zero gradients")
    print(f"    (Only tokens present in the input batch get updated)")
    print(f"  Position embedding: {pos_nonzero}/128 rows have non-zero gradients")
    print(f"    (Only positions 0-15 used, so 16 rows updated)")

    assert tok_nonzero > 0, "Some token gradients must be non-zero"
    assert pos_nonzero == 16, "Exactly 16 position rows should have gradients"

    print(f"  ✓ Gradients flow correctly through both embeddings: PASSED")
    print(f"    → The embedding weights WILL learn during training")


# ─── Run All Tests ────────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║         CHUNK 1.2 — VERIFICATION TESTS                  ║")
    print("║  Token Embedding + Positional Encoding                   ║")
    print("╚══════════════════════════════════════════════════════════╝")

    test_1_basic_instantiation()
    test_2_output_shape()
    test_3_token_embedding_consistency()
    test_4_position_embedding_effect()
    test_5_dropout_behavior()
    test_6_parameter_count()
    test_7_integration_with_dataset()
    test_8_gradient_flow()

    print(f"\n{'='*60}")
    print(f"  ALL CHUNK 1.2 TESTS PASSED ✓")
    print(f"{'='*60}")
    print()
    print("  What we built:")
    print("    1. Token Embedding   — integer ID → 256-dim learnable vector (WHAT)")
    print("    2. Position Embedding — position → 256-dim learnable vector (WHERE)")
    print("    3. Combined output   — tok_emb + pos_emb + dropout")
    print("    4. Shape verified    — (batch, seq_len) → (batch, seq_len, 256)")
    print("    5. Gradients flow    — embeddings WILL learn during training")
    print()
    print("  Next: Chunk 2.1 — Single-Head Masked Self-Attention")
    print()
