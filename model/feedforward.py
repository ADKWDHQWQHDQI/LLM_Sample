"""
==========================================================================
 CHUNK 2.3 — feedforward.py — Feed-Forward Network (MLP) + LayerNorm
==========================================================================

THIS FILE CONTAINS TWO COMPONENTS:
    1. FeedForward   — the 2-layer MLP that processes each token independently
    2. RMSLayerNorm  — (we'll use PyTorch's nn.LayerNorm, but explain it here)

WHERE THESE FIT IN THE TRANSFORMER BLOCK:
    ┌──────────────────────────────────────────────┐
    │  x ──→ LayerNorm ──→ MultiHeadAttention ──→ + residual   ← attention
    │  x ──→ LayerNorm ──→ FeedForward        ──→ + residual   ← THIS FILE
    └──────────────────────────────────────────────┘

    Attention figures out WHICH tokens to combine (gather information).
    FeedForward PROCESSES the gathered information (think about it).

    Analogy:
      - Attention = reading a page and underlining the important parts
      - FeedForward = thinking about what you underlined and forming insights

WHY EXPAND TO 4× (256 → 1024 → 256)?

    The intermediate expansion gives the network a "wider workspace" to
    learn complex nonlinear functions. Think of it like:

      256 dims is the "communication size" between layers (compact).
      1024 dims is the "thinking size" inside this layer (spacious).

    This 4× expansion is standard across GPT-2, GPT-3, LLaMA, etc.
    Some models use 8/3× for SwiGLU (LLaMA), but 4× is the classic choice.

    Mathematically:
      y = W₂ · GELU(W₁ · x + b₁) + b₂

      Where:
        W₁: (256, 1024) — expand to 4× wider
        W₂: (1024, 256) — compress back to original size
        GELU: nonlinear activation

WHY GELU AND NOT RELU?

    ReLU:  f(x) = max(0, x)
           Hard cutoff at 0. Gradient is exactly 0 for x < 0 (dead neurons).
           Discontinuous derivative at x = 0.

    GELU:  f(x) = x · Φ(x)   where Φ is the Gaussian CDF
           ≈ x · sigmoid(1.702 · x)
           Smooth approximation of ReLU.
           Small negative values get a small negative output (not hard zero).
           Used in GPT-2, GPT-3, BERT, and most modern transformers.

    Visual comparison:
           GELU                          ReLU
           │    ╱                        │    ╱
           │   ╱                         │   ╱
           │  ╱                          │  ╱
           │ ╱                           │ ╱
        ───┼╱────────                 ───┼╱────────
         ╱ │                            │
        ╱  │                            │
           │                            ────────────

    Notice GELU has a smooth curve near 0, while ReLU has a sharp corner.

WHAT IS LAYERNORM?

    LayerNorm normalizes each token's embedding vector independently:

      Given a vector x of length n_embd (256):
        μ = mean(x)           ← average of all 256 values
        σ = std(x)            ← standard deviation
        x̂ = (x - μ) / (σ + ε) ← normalize to mean=0, std=1
        y = γ · x̂ + β        ← learnable scale (γ) and shift (β)

      ε = 1e-5 is a small constant to prevent division by zero.
      γ and β are learnable parameters (initialized to 1 and 0).

    WHY LayerNorm (not BatchNorm)?
      - BatchNorm normalizes across the BATCH dimension
        (all sentences in a batch for one feature)
      - LayerNorm normalizes across the FEATURE dimension
        (all 256 dimensions for one token in one sentence)

      LayerNorm is better for sequences because:
        1. Works with variable-length sequences
        2. Same behavior in train and eval mode (no running stats)
        3. Each token is normalized independently

    WHERE does LayerNorm go?
      GPT-2 uses "Pre-Norm" — LayerNorm BEFORE attention/FFN:
        x = x + Attention(LayerNorm(x))    ← norm first, then attention
        x = x + FFN(LayerNorm(x))          ← norm first, then FFN

      Original Transformer used "Post-Norm":
        x = LayerNorm(x + Attention(x))    ← attention first, then norm

      Pre-Norm is more stable for training deep networks.

    We'll USE nn.LayerNorm from PyTorch (no need to reimplement).
    It's applied in the TransformerBlock (Chunk 2.4), not in this file.
    But we explain it here so you understand it before we wire things up.

PARAMETER COUNT:
    FeedForward with n_embd=256 and expansion=4×:
      W₁: 256 × 1024 = 262,144   (expand)
      b₁: 1024        = 1,024     (bias)
      W₂: 1024 × 256  = 262,144   (contract)
      b₂: 256          = 256       (bias)
      ─────────────────────────────
      Total: 525,568 parameters

    This is MORE than multi-head attention (262,144)!
    In large models, the FFN is typically ~2/3 of all parameters.

==========================================================================
"""

import torch
import torch.nn as nn

from model.config import MiniGPTConfig


# ═══════════════════════════════════════════════════════════════════════
#  FeedForward Network (Position-wise MLP)
# ═══════════════════════════════════════════════════════════════════════


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    Applied to each token INDEPENDENTLY (no interaction between tokens).
    This is like running the same tiny neural network on every position.

    Architecture:
        ┌─────────────────────────────────────────────┐
        │  Input: (B, T, 256)                          │
        │     ↓                                        │
        │  Linear(256 → 1024)     ← expand to 4×       │
        │     ↓                                        │
        │  GELU activation        ← nonlinearity       │
        │     ↓                                        │
        │  Linear(1024 → 256)     ← compress back      │
        │     ↓                                        │
        │  Dropout                ← regularization     │
        │     ↓                                        │
        │  Output: (B, T, 256)    ← same shape!        │
        └─────────────────────────────────────────────┘

    WHY "position-wise"?
        The same weights W₁ and W₂ are applied at every position.
        Token at position 0 uses the same MLP as token at position 127.
        But each token is processed independently — no cross-talk here
        (that's what attention is for).

        It's like having 128 identical experts, each looking at one token.
    """

    def __init__(self, config: MiniGPTConfig):
        """
        Initialize the 2-layer MLP.

        Args:
            config: MiniGPTConfig with n_embd and dropout
        """
        super().__init__()

        self.n_embd = config.n_embd

        # ─── The expansion factor ────────────────────────────────────
        # Standard in GPT-2/3: inner dimension = 4 × embedding dimension
        # This gives the network more capacity inside the FFN.
        inner_dim = 4 * config.n_embd   # 4 × 256 = 1024

        # ─── The MLP as a Sequential block ────────────────────────────
        #
        # nn.Sequential chains operations: output of one → input of next.
        # This is equivalent to:
        #   h = self.fc1(x)        ← Linear(256 → 1024)
        #   h = self.gelu(h)       ← GELU activation
        #   h = self.fc2(h)        ← Linear(1024 → 256)
        #   h = self.dropout(h)    ← Dropout
        #
        # But Sequential is cleaner and harder to mess up.
        #
        self.net = nn.Sequential(
            # ─── Layer 1: Expand (256 → 1024) ─────────────────────────
            # Each token's 256-dim vector is projected to 1024-dim.
            # bias=True (default) adds a learnable bias vector.
            #
            # Think of this as: "Spread the information across a wider
            # workspace so the network has more room to think."
            #
            nn.Linear(config.n_embd, inner_dim),   # (B, T, 256) → (B, T, 1024)

            # ─── GELU Activation ───────────────────────────────────────
            # Without activation, stacking two linear layers is pointless:
            #   W₂ · W₁ · x = W₃ · x  (just one bigger linear layer)
            #
            # The nonlinearity lets the network learn complex mappings
            # that a single linear layer cannot represent.
            #
            # GELU ≈ x · sigmoid(1.702 · x)
            # Smooth, allows small negative values through.
            #
            nn.GELU(),

            # ─── Layer 2: Contract (1024 → 256) ───────────────────────
            # Compress the 1024-dim "thought" back to 256-dim.
            # This is the output dimension that matches the residual
            # connection (critical for x + ffn(x) to work).
            #
            nn.Linear(inner_dim, config.n_embd),   # (B, T, 1024) → (B, T, 256)

            # ─── Dropout ───────────────────────────────────────────────
            # Applied to the OUTPUT of the FFN, before the residual add.
            # During training, randomly zeros ~10% of values.
            # During eval, does nothing (deterministic output).
            #
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: apply the MLP to each token independently.

        Args:
            x: Tensor of shape (B, T, n_embd)

        Returns:
            Tensor of shape (B, T, n_embd) — same shape as input!

        Walkthrough (B=2, T=8, n_embd=256):

            Input:   (2, 8, 256)    ← 2 batches, 8 tokens, 256 dims each
               ↓
            Linear:  (2, 8, 1024)   ← expanded: each token is now 1024-dim
               ↓
            GELU:    (2, 8, 1024)   ← nonlinearity applied element-wise
               ↓
            Linear:  (2, 8, 256)    ← compressed back to 256-dim
               ↓
            Dropout: (2, 8, 256)    ← some values zeroed (training only)
               ↓
            Output:  (2, 8, 256)    ← ready for residual add: x + ffn(x)

        KEY INSIGHT: Notice how the batch and sequence dimensions (B, T)
        are unchanged throughout. Only the last dimension (feature/embedding)
        changes: 256 → 1024 → 256. This means every token is processed
        by the exact same MLP independently.
        """
        return self.net(x)

    def __repr__(self):
        """Pretty print for debugging."""
        inner_dim = 4 * self.n_embd
        total_params = sum(p.numel() for p in self.parameters())
        return (
            f"FeedForward(\n"
            f"  expand:   Linear({self.n_embd}, {inner_dim}) + bias\n"
            f"  activate: GELU\n"
            f"  contract: Linear({inner_dim}, {self.n_embd}) + bias\n"
            f"  dropout:  applied after contract\n"
            f"  total params: {total_params:,}\n"
            f")"
        )
