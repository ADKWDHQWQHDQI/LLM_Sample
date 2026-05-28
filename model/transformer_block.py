"""
==========================================================================
 CHUNK 2.4 — transformer_block.py — Full Transformer Block
==========================================================================

THIS IS THE REPEATING UNIT OF THE TRANSFORMER:

    The entire GPT model is:
        Embedding → [TransformerBlock × N] → LayerNorm → Output Head

    Each TransformerBlock contains:
        1. LayerNorm + Multi-Head Attention + Residual Connection
        2. LayerNorm + Feed-Forward Network  + Residual Connection

    We stack N=4 of these blocks. Each block refines the token
    representations — first through attention (inter-token communication)
    and then through FFN (per-token processing).

THE ARCHITECTURE (one block):

    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │   Input: x (B, T, 256)                                         │
    │     │                                                           │
    │     ├─────────────────────────────────┐                         │
    │     │                                 │  (residual path)        │
    │     ↓                                 │                         │
    │   LayerNorm(256)                      │                         │
    │     ↓                                 │                         │
    │   MultiHeadAttention                  │                         │
    │   (4 heads × 64-dim each)             │                         │
    │     ↓                                 │                         │
    │     + ←───────────────────────────────┘  x = x + attn(norm(x)) │
    │     │                                                           │
    │     ├─────────────────────────────────┐                         │
    │     │                                 │  (residual path)        │
    │     ↓                                 │                         │
    │   LayerNorm(256)                      │                         │
    │     ↓                                 │                         │
    │   FeedForward                         │                         │
    │   (256 → 1024 → 256)                  │                         │
    │     ↓                                 │                         │
    │     + ←───────────────────────────────┘  x = x + ffn(norm(x))  │
    │     │                                                           │
    │   Output: x (B, T, 256)   ← SAME SHAPE as input!              │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘

    The output has the SAME SHAPE as the input (B, T, 256).
    This is critical — it allows us to STACK blocks on top of each other.
    Block 1's output feeds directly into Block 2, etc.

WHY RESIDUAL CONNECTIONS?

    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │  Without residual:     y = F(x)                                │
    │  With residual:        y = x + F(x)                            │
    │                                                                 │
    │  The key insight: even if F learns nothing useful (F(x) ≈ 0),  │
    │  the signal still passes through via the identity path (x).    │
    │                                                                 │
    │  Think of it like a highway bypass:                             │
    │                                                                 │
    │    Without residual:                                            │
    │      Input → [Complex Processing] → Output                     │
    │      If processing fails, signal is lost!                       │
    │                                                                 │
    │    With residual:                                               │
    │      Input ──→─ [Complex Processing] ──→ + → Output            │
    │        │                                 ↑                      │
    │        └─────── (skip connection) ───────┘                      │
    │      Even if processing fails, input passes through!            │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘

    Why this matters for DEEP networks:

      During backpropagation, gradients must flow backward through
      every layer. With 4+ blocks, each containing multiple operations,
      the gradient path is very long.

      PROBLEM (without residual):
        ∂loss/∂x = ∂loss/∂y · ∂y/∂x = ∂loss/∂y · ∂F(x)/∂x
        If ∂F/∂x is small (< 1), multiplying many small numbers → ~0
        → VANISHING GRADIENTS → early layers stop learning!

      SOLUTION (with residual):
        y = x + F(x)
        ∂y/∂x = 1 + ∂F(x)/∂x
        ↑ The "1" guarantees gradients are at LEAST 1!
        No matter how deep the network, gradients can always flow
        through the identity shortcut path.

    This was introduced in ResNet (He et al., 2015) and is now used
    in virtually every deep network, including all transformers.

WHY PRE-NORM (NOT POST-NORM)?

    There are two ways to place LayerNorm:

        PRE-NORM (GPT-2 style — what we use):
            x = x + Attention(LayerNorm(x))
            x = x + FFN(LayerNorm(x))

        POST-NORM (original Transformer 2017):
            x = LayerNorm(x + Attention(x))
            x = LayerNorm(x + FFN(x))

    Why pre-norm is better for training:

        In pre-norm, the residual path is completely clean:
            x → x + F(Norm(x))

        The gradient through the residual path is exactly 1.
        No layer normalization sits in the gradient highway.

        In post-norm, the gradient must also flow through LayerNorm,
        which can cause instability in very deep networks.

        GPT-2, GPT-3, and most modern transformers use pre-norm.

    Note: Post-norm can sometimes achieve slightly better final quality
    but requires careful learning rate warmup. Pre-norm is simpler and
    more robust — better for learning!

PARAMETER COUNT (one TransformerBlock):

    MultiHeadAttention:
      Q:  256 × 256 = 65,536
      K:  256 × 256 = 65,536
      V:  256 × 256 = 65,536
      O:  256 × 256 = 65,536
      Subtotal:        262,144

    FeedForward:
      W1: 256 × 1024 = 262,144  +  b1: 1,024
      W2: 1024 × 256 = 262,144  +  b2: 256
      Subtotal:        525,568

    LayerNorm × 2:
      γ: 256 + β: 256 = 512 each × 2 = 1,024

    Block total:  262,144 + 525,568 + 1,024 = 788,736 parameters

    Full model: 4 blocks × 788,736 = 3,154,944 params (just for blocks)

==========================================================================
"""

import torch
import torch.nn as nn

from model.config import MiniGPTConfig
from model.attention import MultiHeadAttention
from model.feedforward import FeedForward


# ═══════════════════════════════════════════════════════════════════════
#  Transformer Block — The Repeating Unit
# ═══════════════════════════════════════════════════════════════════════


class TransformerBlock(nn.Module):
    """
    One complete transformer decoder block (pre-norm architecture).

    This is the fundamental building block of GPT. We stack N of these
    (N=4 in our case) to build the full model.

    Each block performs two operations with residual connections:
        1. Multi-Head Self-Attention  (communication between tokens)
        2. Feed-Forward Network       (processing per token)

    Both use pre-norm: LayerNorm is applied BEFORE the sublayer.

    Input:  (batch_size, seq_len, n_embd) = (B, T, 256)
    Output: (batch_size, seq_len, n_embd) = (B, T, 256)  ← same shape!

    Architecture per forward pass:
        x = x + MultiHeadAttention(LayerNorm(x))   # attend
        x = x + FeedForward(LayerNorm(x))           # process
    """

    def __init__(self, config: MiniGPTConfig):
        """
        Initialize one transformer block.

        Creates:
            - norm1: LayerNorm before attention
            - attn:  MultiHeadAttention (4 heads, 64-dim each)
            - norm2: LayerNorm before feed-forward
            - ffn:   FeedForward (256 → 1024 → 256)

        Args:
            config: MiniGPTConfig with n_embd, n_heads, block_size, dropout
        """
        super().__init__()

        # ─── LayerNorm 1: Before Attention ────────────────────────────
        #
        # nn.LayerNorm(n_embd) normalizes the last dimension (256):
        #   For each token vector of length 256:
        #     μ = mean of all 256 values
        #     σ = std of all 256 values
        #     x̂ = (x - μ) / (σ + ε)
        #     output = γ · x̂ + β
        #
        #   Where γ (scale) and β (shift) are learnable parameters,
        #   initialized to γ=1, β=0 (so initially it's just normalization).
        #
        # WHY normalize here?
        #   After embedding or after a previous block, the values in the
        #   256-dim vector might have very different scales. LayerNorm
        #   brings them to a consistent scale (mean≈0, std≈1) which
        #   makes the following attention computation more stable.
        #
        self.norm1 = nn.LayerNorm(config.n_embd)

        # ─── Multi-Head Self-Attention ────────────────────────────────
        #
        # From Chunk 2.2: 4 parallel attention heads, each with 64 dims.
        # This is the "communication" step — tokens gather information
        # from other (previous) tokens.
        #
        # Input: (B, T, 256) → Output: (B, T, 256)
        # Internally processes 4 heads in parallel via reshape trick.
        #
        self.attn = MultiHeadAttention(config)

        # ─── LayerNorm 2: Before Feed-Forward ─────────────────────────
        #
        # A separate LayerNorm instance (separate γ and β parameters)
        # for the FFN sublayer. Same operation, different learned scale/shift.
        #
        self.norm2 = nn.LayerNorm(config.n_embd)

        # ─── Feed-Forward Network ─────────────────────────────────────
        #
        # From Chunk 2.3: 2-layer MLP (256 → 1024 → 256) with GELU.
        # This is the "processing" step — each token independently
        # transforms its representation based on what attention gathered.
        #
        # Input: (B, T, 256) → Output: (B, T, 256)
        #
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through one transformer block.

        Applies pre-norm attention with residual, then pre-norm FFN with residual.

        Args:
            x: Tensor of shape (B, T, n_embd)
               B = batch size, T = sequence length, n_embd = 256

        Returns:
            Tensor of shape (B, T, n_embd) — same shape as input!

        Step-by-step with B=2, T=8, n_embd=256:

            INPUT: x has shape (2, 8, 256)

            ═══ SUBLAYER 1: Attention ═══

            Step 1a — LayerNorm:
                norm1(x) → (2, 8, 256)
                Each token's 256-dim vector is normalized to mean≈0, std≈1.
                This stabilizes the input to attention.

            Step 1b — Multi-Head Attention:
                attn(norm1(x)) → (2, 8, 256)
                Tokens communicate: each token gathers info from previous tokens.
                4 heads attend in parallel, results are concatenated + projected.

            Step 1c — Residual Add:
                x = x + attn(norm1(x))
                The original x is added back. Even if attention produced garbage,
                the original signal survives. This is the "skip connection."

                ┌─── x────────────────────┐
                │                         │
                ↓                         │
              norm1 → attn ──→ (+) ← ────┘
                               │
                               ↓
                              result

            ═══ SUBLAYER 2: Feed-Forward ═══

            Step 2a — LayerNorm:
                norm2(x) → (2, 8, 256)
                Normalize again before FFN. Remember, x now includes
                attention information from Step 1c.

            Step 2b — Feed-Forward:
                ffn(norm2(x)) → (2, 8, 256)
                Each token independently: expand to 1024, GELU, compress to 256.
                This "thinks about" the information gathered by attention.

            Step 2c — Residual Add:
                x = x + ffn(norm2(x))
                Again, the skip connection preserves the signal.

            OUTPUT: x has shape (2, 8, 256) — same as input!
        """
        # ─── Sublayer 1: Pre-Norm Attention + Residual ────────────────
        #
        # The order is intentional and important:
        #   1. Normalize x first (don't modify x yet!)
        #   2. Pass normalized x through attention
        #   3. ADD the result to the ORIGINAL x (the residual)
        #
        # We do NOT use: x = self.attn(self.norm1(x))  ← WRONG, loses residual!
        # We use:        x = x + self.attn(self.norm1(x))  ← CORRECT
        #
        x = x + self.attn(self.norm1(x))

        # ─── Sublayer 2: Pre-Norm FFN + Residual ─────────────────────
        #
        # Same pattern: normalize, process, add back.
        #
        # After this, each token's 256-dim vector has been:
        #   1. Enriched with information from other tokens (attention)
        #   2. Individually processed/refined (FFN)
        #   3. Preserved original information (two residual connections)
        #
        x = x + self.ffn(self.norm2(x))

        return x

    def __repr__(self):
        """Pretty print for debugging — shows the full block structure."""
        attn_params = sum(p.numel() for p in self.attn.parameters())
        ffn_params = sum(p.numel() for p in self.ffn.parameters())
        norm_params = sum(p.numel() for p in self.norm1.parameters()) + \
                      sum(p.numel() for p in self.norm2.parameters())
        total = attn_params + ffn_params + norm_params
        return (
            f"TransformerBlock(\n"
            f"  norm1:  LayerNorm({self.norm1.normalized_shape[0]})"
            f"  — {sum(p.numel() for p in self.norm1.parameters()):,} params\n"
            f"  attn:   MultiHeadAttention"
            f"  — {attn_params:,} params\n"
            f"  norm2:  LayerNorm({self.norm2.normalized_shape[0]})"
            f"  — {sum(p.numel() for p in self.norm2.parameters()):,} params\n"
            f"  ffn:    FeedForward(256→1024→256)"
            f"  — {ffn_params:,} params\n"
            f"  ──────────────────────────────\n"
            f"  total:  {total:,} parameters\n"
            f")"
        )
