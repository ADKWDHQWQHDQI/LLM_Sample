"""
==========================================================================
 CHUNK 1.2 — embedding.py — Token Embedding + Positional Encoding
==========================================================================

THE PROBLEM:
    After Chunk 1.1, our data pipeline produces integer token IDs:
        "First Ci" → [18, 47, 56, 57, 58, 1, 15, 47]

    But a neural network can't compute with raw integers.
    Integer 18 is not "bigger" or "closer to" integer 47 in any meaningful way.
    We need to convert each integer into a RICH VECTOR that the model can learn from.

THE SOLUTION — Two Embeddings Added Together:

    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │  Token IDs:   [18,  47,  56,  57,  58,   1,  15,  47]          │
    │                 ↓    ↓    ↓    ↓    ↓    ↓    ↓    ↓           │
    │                                                                 │
    │  Token Embed: Each ID → look up a 256-dim vector               │
    │  (WHAT the token is)                                            │
    │               [v18, v47, v56, v57, v58, v1,  v15, v47]         │
    │                 +    +    +    +    +    +    +    +             │
    │  Pos Embed:   Each POSITION → look up a 256-dim vector         │
    │  (WHERE the token is)                                           │
    │               [p0,  p1,  p2,  p3,  p4,  p5,  p6,  p7]         │
    │                 =    =    =    =    =    =    =    =             │
    │  Combined:    [v18+p0, v47+p1, v56+p2, ...]                    │
    │               Shape: (batch_size, seq_len, 256)                 │
    │                                                                 │
    │  + Dropout (randomly zero out 10% of values for regularization) │
    │                                                                 │
    │  → Ready to enter Transformer blocks!                           │
    └─────────────────────────────────────────────────────────────────┘

WHY TWO SEPARATE EMBEDDINGS?

    Token Embedding answers: "WHAT is this token?"
        - 'a' always maps to the same vector, regardless of position
        - The model learns that 'a' and 'e' are both vowels (similar vectors)
        - Completely content-based

    Positional Embedding answers: "WHERE is this token?"
        - Position 0 always maps to the same vector, regardless of which token
        - The model learns that position 0 = "start of sequence"
        - Completely position-based

    By ADDING them: each token's vector now encodes BOTH what it is AND where it is.

WHY nn.Embedding (a Lookup Table)?

    nn.Embedding is NOT a neural network layer in the traditional sense.
    It's a TABLE of learnable vectors.

    Think of it as a dictionary:
        embedding = nn.Embedding(num_entries=65, vector_size=256)

        Internal table (65 rows × 256 columns):
        ┌─────┬────────────────────────────────┐
        │ ID  │ Vector (256 floats)            │
        ├─────┼────────────────────────────────┤
        │  0  │ [0.12, -0.34, 0.56, ...]       │  ← vector for '\n'
        │  1  │ [0.78, 0.91, -0.23, ...]       │  ← vector for ' '
        │  2  │ [-0.45, 0.67, 0.11, ...]       │  ← vector for '!'
        │ ... │ ...                             │
        │ 64  │ [0.33, -0.88, 0.44, ...]       │  ← vector for 'z'
        └─────┴────────────────────────────────┘

        embedding(torch.tensor([1, 64])) →
            [[0.78, 0.91, -0.23, ...],    ← row 1 (space)
             [0.33, -0.88, 0.44, ...]]    ← row 64 ('z')

    These vectors start RANDOM and are learned during training via backpropagation.
    After training, similar tokens will have similar vectors.

WHY POSITIONAL ENCODING IS CRITICAL:

    Without it, the model sees:
        "cat sat" = tokens [41, 39, 58, 1, 57, 39, 58]
        Embedding → [v41, v39, v58, v1, v57, v39, v58]

    The model has NO IDEA that v41 is at position 0 and v57 is at position 4.
    Attention would treat "cat sat" and "sat cat" identically!
    
    With positional encoding:
        "cat sat" → [v41+p0, v39+p1, v58+p2, v1+p3, v57+p4, v39+p5, v58+p6]
        "sat cat" → [v57+p0, v39+p1, v58+p2, v1+p3, v41+p4, v39+p5, v58+p6]

    Now they're DIFFERENT vectors. The model knows token order.

NOTE ON DESIGN CHOICES:
    - Original Transformer (2017): used fixed sinusoidal positional encoding
    - GPT-2 / GPT-3: use LEARNED positional embeddings (what we do here)
    - Both work. Learned embeddings are simpler to implement and work well for
      fixed context lengths.

==========================================================================
"""

import torch
import torch.nn as nn

from model.config import MiniGPTConfig


class TokenEmbedding(nn.Module):
    """
    Combined Token + Positional Embedding layer.

    This is the FIRST layer of the model. It converts raw token IDs
    into rich vectors that encode both content and position.

    Input:  (batch_size, seq_len) tensor of integer token IDs
    Output: (batch_size, seq_len, n_embd) tensor of embedding vectors
    """

    def __init__(self, config: MiniGPTConfig):
        """
        Initialize the two embedding tables and dropout.

        Args:
            config: MiniGPTConfig with vocab_size, block_size, n_embd, dropout
        """
        super().__init__()

        # ─── Token Embedding Table ────────────────────────────────────
        # Shape: (vocab_size, n_embd) = (65, 256)
        # Each of the 65 characters gets its own 256-dimensional vector.
        # When we pass token ID 18, it returns row 18 from this table.
        self.token_embedding = nn.Embedding(
            num_embeddings=config.vocab_size,   # 65 unique characters
            embedding_dim=config.n_embd         # 256-dimensional vectors
        )

        # ─── Positional Embedding Table ───────────────────────────────
        # Shape: (block_size, n_embd) = (128, 256)
        # Each of the 128 possible positions gets its own 256-dim vector.
        # Position 0 → row 0, position 1 → row 1, etc.
        # This means our model can handle sequences up to block_size tokens.
        self.position_embedding = nn.Embedding(
            num_embeddings=config.block_size,   # 128 positions max
            embedding_dim=config.n_embd         # 256-dimensional vectors
        )

        # ─── Dropout ──────────────────────────────────────────────────
        # Randomly zeroes out 10% of the embedding values during training.
        # This prevents the model from relying too heavily on any single
        # embedding dimension, improving generalization.
        # During evaluation (model.eval()), dropout is automatically disabled.
        self.dropout = nn.Dropout(config.dropout)

        # Store config for reference
        self.n_embd = config.n_embd
        self.block_size = config.block_size

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: convert token IDs to embedding vectors.

        Args:
            idx: Integer tensor of shape (batch_size, seq_len)
                 Each value is a token ID in [0, vocab_size).
                 seq_len must be ≤ block_size.

        Returns:
            Tensor of shape (batch_size, seq_len, n_embd)

        Step-by-step example:
            idx = [[18, 47, 56, 57],     ← batch item 0: "Firs"
                   [14, 43, 44, 53]]     ← batch item 1: "Befo"
            Shape: (2, 4)  →  batch_size=2, seq_len=4

            Step 1: Token embedding lookup
                tok_emb = self.token_embedding(idx)
                Shape: (2, 4, 256)
                Each of the 8 token IDs → 256-dim vector

            Step 2: Create position indices [0, 1, 2, 3]
                positions = torch.arange(4)

            Step 3: Position embedding lookup
                pos_emb = self.position_embedding(positions)
                Shape: (4, 256) → broadcast to (2, 4, 256)
                Position 0 → 256-dim vector, position 1 → 256-dim vector, etc.

            Step 4: Add them together
                x = tok_emb + pos_emb
                Shape: (2, 4, 256)
                Each vector now encodes WHAT the token is + WHERE it is

            Step 5: Apply dropout
                x = self.dropout(x)
                ~10% of values randomly set to 0 (during training only)
        """
        B, T = idx.shape  # B = batch_size, T = sequence_length

        # ─── Step 1: Token Embedding ──────────────────────────────────
        # Look up each token ID in the token embedding table
        # (B, T) → (B, T, n_embd)
        tok_emb = self.token_embedding(idx)

        # ─── Step 2: Create Position Indices ──────────────────────────
        # Generate [0, 1, 2, ..., T-1] on the same device as idx
        # These are the position IDs we'll look up in the position table
        positions = torch.arange(T, device=idx.device)  # Shape: (T,)

        # ─── Step 3: Position Embedding ───────────────────────────────
        # Look up each position in the position embedding table
        # (T,) → (T, n_embd) — will broadcast across the batch dimension
        pos_emb = self.position_embedding(positions)

        # ─── Step 4: Combine ──────────────────────────────────────────
        # Element-wise addition: token content + position information
        # (B, T, n_embd) + (T, n_embd) → (B, T, n_embd)
        # Broadcasting: pos_emb is the same for every item in the batch
        # (because position 0 means the same thing regardless of which sequence)
        x = tok_emb + pos_emb

        # ─── Step 5: Dropout ──────────────────────────────────────────
        # Regularization: randomly zero ~10% of values during training
        x = self.dropout(x)

        return x

    def __repr__(self):
        tok_params = self.token_embedding.num_embeddings * self.token_embedding.embedding_dim
        pos_params = self.position_embedding.num_embeddings * self.position_embedding.embedding_dim
        return (
            f"TokenEmbedding(\n"
            f"  token_embedding: ({self.token_embedding.num_embeddings}, {self.n_embd}) "
            f"= {tok_params:,} params\n"
            f"  position_embedding: ({self.position_embedding.num_embeddings}, {self.n_embd}) "
            f"= {pos_params:,} params\n"
            f"  dropout: {self.dropout.p}\n"
            f"  total embedding params: {tok_params + pos_params:,}\n"
            f")"
        )
