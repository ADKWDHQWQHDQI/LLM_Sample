"""
==========================================================================
 CHUNKS 2.1 & 2.2 — attention.py
   2.1: Single-Head Masked Self-Attention
   2.2: Multi-Head Attention (efficient reshape trick)
==========================================================================

THE PROBLEM:
    After Chunk 1.2, each token is a 256-dim vector that knows WHAT it is
    and WHERE it is. But tokens don't know about EACH OTHER yet.

    "The cat sat on the mat"
     ↓    ↓   ↓   ↓  ↓   ↓
    [v0,  v1, v2, v3, v4, v5]   ← each is independent, no interaction

    We need a mechanism where each token can "look at" previous tokens
    and gather relevant information from them. That's ATTENTION.

THE SOLUTION — Scaled Dot-Product Self-Attention:

    For EVERY token, we ask three questions:
        Query (Q): "What am I looking for?"
        Key   (K): "What do I contain?"
        Value (V): "What information do I provide?"

    Then we compute:
        1. Score = Q · K^T  →  "How relevant is token_j to token_i?"
        2. Scale by 1/√d_k  →  Prevent scores from exploding
        3. Mask future tokens →  Causal: can't peek ahead
        4. Softmax           →  Convert scores to probabilities
        5. Output = weights × V → Weighted sum of value vectors

    ┌────────────────────────────────────────────────────────────────┐
    │                                                                │
    │  Input x: (B, T, n_embd)    where B=batch, T=seq_len          │
    │                                                                │
    │     ┌──────────┐   ┌──────────┐   ┌──────────┐                │
    │     │ Linear_Q │   │ Linear_K │   │ Linear_V │                │
    │     │ (256→d_k)│   │ (256→d_k)│   │ (256→d_k)│                │
    │     └────┬─────┘   └────┬─────┘   └────┬─────┘                │
    │          ↓              ↓              ↓                       │
    │       Q:(B,T,d_k)    K:(B,T,d_k)    V:(B,T,d_k)              │
    │          │              │                                      │
    │          └──── scores = Q @ K^T ────┘                          │
    │                    (B, T, T)                                   │
    │                       ↓                                        │
    │              scores / √d_k        ← scale                     │
    │                       ↓                                        │
    │           mask future positions   ← causal mask                │
    │           (upper triangle = -∞)                                │
    │                       ↓                                        │
    │                   softmax          ← probabilities             │
    │                    (B, T, T)                                   │
    │                       ↓                                        │
    │              attn_weights @ V      ← weighted sum              │
    │                       ↓                                        │
    │               output: (B, T, d_k)                              │
    │                                                                │
    └────────────────────────────────────────────────────────────────┘

WHAT IS THE CAUSAL MASK?

    In a decoder (like GPT), token at position i can ONLY attend to
    positions 0, 1, 2, ..., i. It CANNOT see future tokens i+1, i+2, ...

    Why? During training, we predict the next token at every position.
    If position 3 could see position 4, it would be "cheating" — it
    could just copy the answer instead of learning to predict it.

    The mask is a lower-triangular matrix:

        T=5 example:
        ┌                     ┐
        │  1   0   0   0   0  │  ← pos 0 sees only pos 0
        │  1   1   0   0   0  │  ← pos 1 sees pos 0,1
        │  1   1   1   0   0  │  ← pos 2 sees pos 0,1,2
        │  1   1   1   1   0  │  ← pos 3 sees pos 0,1,2,3
        │  1   1   1   1   1  │  ← pos 4 sees all (0-4)
        └                     ┘

    Where there's a 0, we set the attention score to -∞ BEFORE softmax.
    softmax(-∞) = 0, so those positions contribute nothing.

WHY SCALE BY 1/√d_k?

    The dot product Q · K^T grows in magnitude with the dimension d_k.
    If d_k = 64, the dot product of two random vectors has variance ≈ 64.
    Large values → softmax becomes extremely peaked (one value ≈ 1, rest ≈ 0).
    This kills gradients (vanishing gradient problem).

    Dividing by √64 = 8 brings the variance back to ≈ 1.
    Now softmax produces smooth distributions → healthy gradients.

    This is from "Attention Is All You Need" (Vaswani et al., 2017), Section 3.2.1.

WHY Q, K, V INSTEAD OF JUST COMPARING VECTORS DIRECTLY?

    Without separate Q, K, V projections:
        score(i,j) = x_i · x_j  (just dot product of raw embeddings)

    Problem: each token has ONE fixed representation used for everything.

    With Q, K, V projections, each token gets THREE different "views":
        - Q = "Here's what I'm searching for"  (like a database query)
        - K = "Here's what I'm tagged with"     (like a database key)
        - V = "Here's my actual content"        (like a database value)

    The model LEARNS these projections. It might learn:
        - Q projects focus on "what type of word comes next?"
        - K projects focus on "I am a noun/verb/adjective"
        - V projects focus on "here's my semantic meaning"

    This separation gives the attention mechanism much more expressive power.

NOTE ON d_k (head_dim):
    In single-head attention, d_k = n_embd (the full embedding dimension).
    In multi-head attention (Chunk 2.2), we'll split: d_k = n_embd / n_heads.
    For now, we implement with a configurable head_dim parameter so it works
    for both cases.

==========================================================================
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import MiniGPTConfig


class SingleHeadAttention(nn.Module):
    """
    Single-Head Masked (Causal) Self-Attention.

    This module implements one attention head. In Chunk 2.2, we'll run
    multiple heads in parallel. For now, we build and understand ONE head.

    Input:  (batch_size, seq_len, n_embd)    ← from embedding layer
    Output: (batch_size, seq_len, head_dim)  ← attended representation

    Parameters:
        - W_Q: (n_embd, head_dim)  — Query projection
        - W_K: (n_embd, head_dim)  — Key projection
        - W_V: (n_embd, head_dim)  — Value projection
    """

    def __init__(self, config: MiniGPTConfig, head_dim: int = None):
        """
        Initialize Q, K, V projections and the causal mask.

        Args:
            config:   MiniGPTConfig with n_embd, block_size, dropout
            head_dim: Dimension of this attention head's output.
                      - For single-head: head_dim = n_embd (256)
                      - For multi-head:  head_dim = n_embd // n_heads (64)
                      If None, defaults to n_embd (full single-head).
        """
        super().__init__()

        # If head_dim not specified, use the full embedding dimension
        # (this is the single-head case)
        self.head_dim = head_dim if head_dim is not None else config.n_embd

        # ─── Q, K, V Linear Projections ──────────────────────────────
        #
        # Each is a matrix multiply: (B, T, n_embd) @ (n_embd, head_dim) → (B, T, head_dim)
        #
        # nn.Linear(in, out, bias=False):
        #   - Creates a weight matrix of shape (out, in)
        #   - Forward: output = input @ weight.T
        #   - bias=False: GPT-2 style, no bias in attention projections
        #
        self.query = nn.Linear(config.n_embd, self.head_dim, bias=False)
        self.key   = nn.Linear(config.n_embd, self.head_dim, bias=False)
        self.value = nn.Linear(config.n_embd, self.head_dim, bias=False)

        # ─── Attention Dropout ────────────────────────────────────────
        # Applied to the attention weights AFTER softmax.
        # Randomly drops out some attention connections during training,
        # preventing the model from becoming over-reliant on specific
        # token-to-token relationships.
        self.attn_dropout = nn.Dropout(config.dropout)

        # ─── Causal Mask (Lower-Triangular) ──────────────────────────
        #
        # We pre-compute the mask as a buffer (not a learnable parameter).
        # `register_buffer` means:
        #   - Saved with model state_dict
        #   - Moves to GPU/CPU with model.to(device)
        #   - NOT updated by optimizer (not a parameter)
        #
        # torch.tril = lower-triangular: keeps values on and below diagonal
        #
        # For block_size=128:
        #   mask[i][j] = 1 if j <= i, else 0
        #   Shape: (1, 1, block_size, block_size) — extra dims for broadcasting
        #
        #   Example (T=4):
        #   [[1, 0, 0, 0],
        #    [1, 1, 0, 0],
        #    [1, 1, 1, 0],
        #    [1, 1, 1, 1]]
        #
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(config.block_size, config.block_size))
                 .view(1, 1, config.block_size, config.block_size)
        )
        # ↑ Shape: (1, 1, block_size, block_size)
        # The two leading 1s allow broadcasting over (batch, heads) dims.
        # Even though we have one head now, this shape is forward-compatible
        # with multi-head attention in Chunk 2.2.

        # Store for reference
        self.n_embd = config.n_embd
        self.block_size = config.block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: compute masked self-attention.

        Args:
            x: Tensor of shape (B, T, n_embd)
               B = batch_size, T = seq_len (≤ block_size)
               This comes from the embedding layer output.

        Returns:
            Tensor of shape (B, T, head_dim)

        Step-by-step example with B=2, T=4, n_embd=256, head_dim=64:

            1. PROJECTION:
               Q = x @ W_Q → (2, 4, 64)   "What am I looking for?"
               K = x @ W_K → (2, 4, 64)   "What do I contain?"
               V = x @ W_V → (2, 4, 64)   "What value do I offer?"

            2. ATTENTION SCORES:
               scores = Q @ K^T → (2, 4, 4)
               Each (4,4) matrix = how much each token attends to each other.

               scores[b][i][j] = "How relevant is token j to token i?"

               Example (one batch item, T=4):
               ┌                              ┐
               │ s(0,0)  s(0,1)  s(0,2)  s(0,3) │
               │ s(1,0)  s(1,1)  s(1,2)  s(1,3) │
               │ s(2,0)  s(2,1)  s(2,2)  s(2,3) │
               │ s(3,0)  s(3,1)  s(3,2)  s(3,3) │
               └                              ┘

            3. SCALE:
               scores = scores / √64 = scores / 8.0

            4. MASK (causal):
               ┌                              ┐
               │ s(0,0)    -∞      -∞      -∞  │
               │ s(1,0)  s(1,1)    -∞      -∞  │
               │ s(2,0)  s(2,1)  s(2,2)    -∞  │
               │ s(3,0)  s(3,1)  s(3,2)  s(3,3)│
               └                              ┘

               Token 0 can only see itself.
               Token 3 can see all tokens 0-3.

            5. SOFTMAX (per row):
               weights = softmax(scores, dim=-1) → (2, 4, 4)
               Each row sums to 1.0 (probability distribution).
               Masked positions (-∞) become 0 after softmax.

               Example row for token 2:
               [0.3, 0.5, 0.2, 0.0]  ← attends 30% to tok0, 50% to tok1, 20% to self
                            
            6. WEIGHTED SUM:
               output = weights @ V → (2, 4, 64)
               Each token's output = weighted combination of V vectors.

               output[2] = 0.3*V[0] + 0.5*V[1] + 0.2*V[2] + 0.0*V[3]
               Token 2's representation now "knows about" tokens 0, 1, and 2.
        """
        B, T, C = x.shape  # B=batch, T=seq_len, C=n_embd (channels)

        # ─── Step 1: Compute Q, K, V ─────────────────────────────────
        # Each projection: (B, T, n_embd) → (B, T, head_dim)
        q = self.query(x)   # (B, T, head_dim) — what each token is looking for
        k = self.key(x)     # (B, T, head_dim) — what each token contains
        v = self.value(x)   # (B, T, head_dim) — what each token provides

        # ─── Step 2: Compute Attention Scores ─────────────────────────
        # Q @ K^T:  (B, T, head_dim) @ (B, head_dim, T) → (B, T, T)
        #
        # k.transpose(-2, -1) swaps the last two dimensions:
        #   (B, T, head_dim) → (B, head_dim, T)
        #
        # Result: scores[b][i][j] = dot_product(q[b][i], k[b][j])
        #         = "how much should token i attend to token j?"
        #
        scores = q @ k.transpose(-2, -1)  # (B, T, T)

        # ─── Step 3: Scale by 1/√d_k ─────────────────────────────────
        # Without scaling, dot products grow with dimension:
        #   variance(q·k) ≈ head_dim (if inputs ≈ unit variance)
        #   For head_dim=64: scores could be ±8 or larger
        #   → softmax would peak sharply → vanishing gradients
        #
        # After scaling by 1/√64 = 1/8:
        #   variance ≈ 1 → softmax gives smooth distributions
        #
        scores = scores / math.sqrt(self.head_dim)  # (B, T, T)

        # ─── Step 4: Apply Causal Mask ────────────────────────────────
        # self.mask is shape (1, 1, block_size, block_size).
        # We slice it to (1, 1, T, T) for the current sequence length.
        #
        # Where mask == 0 (upper triangle = future positions):
        #   Replace score with -infinity (-1e9 as a practical substitute)
        #   softmax(-∞) → 0, so these positions contribute nothing
        #
        # masked_fill_(condition, value):
        #   Fills tensor with `value` wherever `condition` is True
        #   We fill where mask == 0, i.e., future positions
        #
        causal_mask = self.mask[0, 0, :T, :T]  # (T, T), sliced for this seq length
        scores = scores.masked_fill(causal_mask == 0, float('-inf'))  # (B, T, T)

        # ─── Step 5: Softmax → Attention Weights ─────────────────────
        # softmax along last dimension (each row independently):
        #   weights[b][i] = softmax(scores[b][i])
        #   → sums to 1.0 for each row
        #   → -inf values become exactly 0
        #
        # Result: weights[b][i][j] = probability that token i attends to token j
        #
        attn_weights = F.softmax(scores, dim=-1)  # (B, T, T)

        # ─── Step 5b: Attention Dropout ───────────────────────────────
        # Randomly zero out some attention weights during training.
        # This means some token-to-token connections are randomly "cut",
        # forcing the model to not over-rely on any single attention pattern.
        attn_weights = self.attn_dropout(attn_weights)  # (B, T, T)

        # ─── Step 6: Weighted Sum of Values ───────────────────────────
        # weights @ V:  (B, T, T) @ (B, T, head_dim) → (B, T, head_dim)
        #
        # For each token i:
        #   output[i] = sum_j( weights[i][j] * V[j] )
        #
        # This is the magic: each token's output is now an information-rich
        # combination of all the tokens it's allowed to see (past + self).
        #
        output = attn_weights @ v  # (B, T, head_dim)

        return output

    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        Utility: return the attention weight matrix for visualization.

        This is the same as forward() but returns the (B, T, T) weight
        matrix instead of the (B, T, head_dim) output. Useful for
        understanding what the model is "looking at".

        Args:
            x: Tensor of shape (B, T, n_embd)

        Returns:
            Attention weights of shape (B, T, T) where weights[b][i][j]
            is how much token i attends to token j.
        """
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        causal_mask = self.mask[0, 0, :T, :T]
        scores = scores.masked_fill(causal_mask == 0, float('-inf'))
        attn_weights = F.softmax(scores, dim=-1)
        return attn_weights

    def __repr__(self):
        """Pretty print for debugging."""
        return (
            f"SingleHeadAttention(\n"
            f"  query: ({self.n_embd}, {self.head_dim})\n"
            f"  key:   ({self.n_embd}, {self.head_dim})\n"
            f"  value: ({self.n_embd}, {self.head_dim})\n"
            f"  mask:  ({self.block_size}, {self.block_size}) lower-triangular\n"
            f"  total params: {sum(p.numel() for p in self.parameters()):,}\n"
            f")"
        )


# ═══════════════════════════════════════════════════════════════════════
#  CHUNK 2.2 — Multi-Head Attention
# ═══════════════════════════════════════════════════════════════════════
#
#  WHY MULTIPLE HEADS?
#
#    A single attention head computes ONE set of attention weights.
#    It learns ONE relationship pattern — e.g., "attend to the previous word".
#
#    But language has MANY simultaneous relationships:
#      - Syntactic: subject↔verb, adjective↔noun
#      - Positional: attend to nearby tokens
#      - Semantic: attend to tokens with related meaning
#
#    Multiple heads let the model learn MULTIPLE patterns in parallel.
#    Each head has its own Q, K, V projections and learns its own pattern.
#
#  THE EFFICIENT RESHAPE TRICK:
#
#    NAIVE approach (slow):
#      heads = [SingleHeadAttention(head_dim=64) for _ in range(4)]
#      outputs = [head(x) for head in heads]    ← 4 sequential forward passes
#      output = torch.cat(outputs, dim=-1)       ← concatenate
#
#    EFFICIENT approach (what GPT-2 does, what we do here):
#      - Use ONE big linear layer for all heads combined
#      - Reshape the output to separate heads
#      - All heads computed in ONE matrix multiply (parallelized by GPU/CPU)
#
#    How the reshape works (B=2, T=8, n_heads=4, head_dim=64):
#
#      Step 1: Project to full dimension
#        Q = x @ W_Q  →  (2, 8, 256)     ← one big projection
#
#      Step 2: Reshape to separate heads
#        Q = Q.view(2, 8, 4, 64)          ← split last dim into (n_heads, head_dim)
#        Q = Q.transpose(1, 2)            ← move heads before sequence
#        Q = (2, 4, 8, 64)               ← (batch, heads, seq_len, head_dim)
#
#      Now each of the 4 "slices" along dim=1 is an independent head!
#      The attention computation works identically on this 4D tensor.
#
#      Step 3: After attention, reverse the reshape
#        out = (2, 4, 8, 64)             ← attention output per head
#        out = out.transpose(1, 2)        ← (2, 8, 4, 64)
#        out = out.reshape(2, 8, 256)     ← concatenate heads back
#
#      Step 4: Output projection
#        out = out @ W_O  →  (2, 8, 256)  ← mix information across heads
#
#  WHY AN OUTPUT PROJECTION?
#
#    After concatenating all heads, each position has a 256-dim vector that's
#    just a stack of 4 independent 64-dim results. The output projection
#    (W_O: 256→256) lets the model MIX information across heads.
#
#    Head 1 might find "the subject is at position 2"
#    Head 2 might find "the verb is at position 5"
#    The output projection can COMBINE these: "subject + verb = meaning"
#
#  PARAMETER COMPARISON:
#
#    Single-head (Chunk 2.1):
#      Q: 256×256 + K: 256×256 + V: 256×256 = 196,608 params
#      (but only ONE attention pattern)
#
#    Multi-head (4 heads):
#      Q: 256×256 + K: 256×256 + V: 256×256 + O: 256×256 = 262,144 params
#      (FOUR attention patterns + output mixing)
#
#    The extra cost is just one more 256×256 projection (output).
#    But we get 4× the expressive power!
#
# ═══════════════════════════════════════════════════════════════════════


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Masked (Causal) Self-Attention.

    Runs n_heads attention heads in parallel using the efficient reshape
    trick (one big matrix multiply, then reshape to separate heads).

    Input:  (batch_size, seq_len, n_embd)  ← from embedding or previous block
    Output: (batch_size, seq_len, n_embd)  ← same shape as input (important!)

    Architecture:
        ┌──────────────────────────────────────────────────────────┐
        │  Input: (B, T, 256)                                      │
        │     ↓                                                    │
        │  Q, K, V projections: 3 × Linear(256 → 256)             │
        │     ↓                                                    │
        │  Reshape: (B, T, 256) → (B, 4, T, 64)  [split heads]    │
        │     ↓                                                    │
        │  Scaled dot-product attention (per head, in parallel)    │
        │     ↓                                                    │
        │  Reshape: (B, 4, T, 64) → (B, T, 256)  [concat heads]   │
        │     ↓                                                    │
        │  Output projection: Linear(256 → 256)                    │
        │     ↓                                                    │
        │  Residual dropout                                        │
        │     ↓                                                    │
        │  Output: (B, T, 256)                                     │
        └──────────────────────────────────────────────────────────┘
    """

    def __init__(self, config: MiniGPTConfig):
        """
        Initialize multi-head attention with efficient projections.

        Args:
            config: MiniGPTConfig with n_embd, n_heads, block_size, dropout
        """
        super().__init__()

        # ─── Validate Config ─────────────────────────────────────────
        assert config.n_embd % config.n_heads == 0, (
            f"n_embd ({config.n_embd}) must be divisible by n_heads ({config.n_heads})"
        )

        self.n_heads = config.n_heads           # 4
        self.n_embd = config.n_embd             # 256
        self.head_dim = config.n_embd // config.n_heads  # 64
        self.block_size = config.block_size     # 128

        # ─── Q, K, V Projections (all heads combined) ────────────────
        #
        # Instead of 4 separate Linear(256, 64), we use one Linear(256, 256).
        # The output IS the concatenation of all 4 heads' Q/K/V vectors.
        # We'll reshape afterwards to separate them.
        #
        # This is mathematically equivalent but computationally more efficient:
        #   One (256×256) multiply  vs  Four (256×64) multiplies
        #   → The single big multiply is better optimized by hardware.
        #
        self.query = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.key   = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.value = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # ─── Output Projection ────────────────────────────────────────
        # After concatenating all heads, this projection mixes information
        # across heads. Without it, heads would be completely independent.
        #
        # Think of it as: "Now that each head found something, combine
        # their findings into a single coherent representation."
        #
        self.output_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # ─── Dropout ─────────────────────────────────────────────────
        # Two dropouts:
        # 1. attn_dropout: applied to attention weights (between softmax and V multiply)
        # 2. resid_dropout: applied to the output projection (before residual add)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # ─── Causal Mask ─────────────────────────────────────────────
        # Same lower-triangular mask as single-head, but now with shape
        # (1, 1, block_size, block_size) to broadcast over (batch, heads).
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(config.block_size, config.block_size))
                 .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: multi-head masked self-attention.

        Args:
            x: Tensor of shape (B, T, n_embd)

        Returns:
            Tensor of shape (B, T, n_embd) — same shape as input!
            (This is critical for residual connections in the transformer block.)

        Detailed walkthrough (B=2, T=8, n_embd=256, n_heads=4, head_dim=64):

            STEP 1: Project to Q, K, V
                Q = x @ W_Q → (2, 8, 256)
                K = x @ W_K → (2, 8, 256)
                V = x @ W_V → (2, 8, 256)

            STEP 2: Reshape to separate heads
                Q: (2, 8, 256) → view(2, 8, 4, 64) → transpose(1,2) → (2, 4, 8, 64)
                                  ↑ split 256 into 4×64    ↑ move heads before seq

                Now Q[b, h, t, :] = the query vector for batch b, head h, token t
                Each head gets its own 64-dim slice of the 256-dim projection.

            STEP 3: Attention scores (per head, in parallel)
                scores = Q @ K^T → (2, 4, 8, 8)
                         ↑ each head has its own (8, 8) attention matrix

            STEP 4: Scale + mask + softmax
                scores / √64 → mask → softmax → (2, 4, 8, 8)

            STEP 5: Weighted sum
                out = weights @ V → (2, 4, 8, 64)
                Each head produces a 64-dim output per token.

            STEP 6: Concatenate heads
                out: (2, 4, 8, 64) → transpose(1,2) → (2, 8, 4, 64)
                                   → contiguous().view(2, 8, 256)
                The 4 heads' 64-dim outputs are stacked back to 256-dim.

            STEP 7: Output projection
                out = out @ W_O → (2, 8, 256)
                Mixes information across heads.
        """
        B, T, C = x.shape  # B=batch, T=seq_len, C=n_embd

        # ─── Step 1: Project to Q, K, V (all heads at once) ──────────
        q = self.query(x)   # (B, T, n_embd)  →  (B, T, 256)
        k = self.key(x)     # (B, T, n_embd)  →  (B, T, 256)
        v = self.value(x)   # (B, T, n_embd)  →  (B, T, 256)

        # ─── Step 2: Reshape to (B, n_heads, T, head_dim) ────────────
        #
        # .view(B, T, n_heads, head_dim):
        #   Splits the 256-dim vector into 4 chunks of 64.
        #   (B, T, 256) → (B, T, 4, 64)
        #
        # .transpose(1, 2):
        #   Moves heads before the sequence dimension.
        #   (B, T, 4, 64) → (B, 4, T, 64)
        #
        # Now each "slice" q[:, h, :, :] is a (B, T, 64) tensor —
        # exactly like a single-head's Q with head_dim=64!
        #
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)

        # ─── Step 3: Attention scores ─────────────────────────────────
        # Q @ K^T per head:
        #   (B, nh, T, hd) @ (B, nh, hd, T) → (B, nh, T, T)
        #   Each head gets its own T×T attention matrix.
        #
        scores = q @ k.transpose(-2, -1)  # (B, nh, T, T)

        # ─── Step 4: Scale by 1/√head_dim ────────────────────────────
        # scale by √64 = 8, NOT √256 = 16
        # Because each head operates on 64-dim vectors, not 256-dim.
        scores = scores / math.sqrt(self.head_dim)  # (B, nh, T, T)

        # ─── Step 5: Apply causal mask ────────────────────────────────
        # mask shape: (1, 1, block_size, block_size) broadcasts over (B, nh)
        # This is the same mask for ALL heads — causal constraint is universal.
        causal_mask = self.mask[:, :, :T, :T]  # (1, 1, T, T)
        scores = scores.masked_fill(causal_mask == 0, float('-inf'))

        # ─── Step 6: Softmax → attention weights ─────────────────────
        attn_weights = F.softmax(scores, dim=-1)  # (B, nh, T, T)

        # ─── Step 7: Attention dropout ────────────────────────────────
        attn_weights = self.attn_dropout(attn_weights)

        # ─── Step 8: Weighted sum of values ───────────────────────────
        #   (B, nh, T, T) @ (B, nh, T, hd) → (B, nh, T, hd)
        out = attn_weights @ v  # (B, nh, T, hd) = (B, 4, T, 64)

        # ─── Step 9: Concatenate heads ────────────────────────────────
        # Reverse the reshape from Step 2:
        #   (B, nh, T, hd) → transpose(1,2) → (B, T, nh, hd)
        #   → contiguous (memory layout fix after transpose)
        #   → view(B, T, n_embd) = (B, T, 256)
        #
        # .contiguous() is needed because transpose() doesn't move data
        # in memory — it just changes the stride. view() requires contiguous
        # memory, so we must call contiguous() first.
        #
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_embd)  # (B, T, 256)

        # ─── Step 10: Output projection + dropout ─────────────────────
        # Mix information across heads, then apply dropout.
        out = self.resid_dropout(self.output_proj(out))  # (B, T, 256)

        return out

    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        Utility: return attention weights for ALL heads.

        Returns:
            Tensor of shape (B, n_heads, T, T)
            weights[b][h][i][j] = how much token i attends to token j in head h.
        """
        B, T, C = x.shape
        q = self.query(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        causal_mask = self.mask[:, :, :T, :T]
        scores = scores.masked_fill(causal_mask == 0, float('-inf'))
        return F.softmax(scores, dim=-1)  # (B, nh, T, T)

    def __repr__(self):
        """Pretty print for debugging."""
        total_params = sum(p.numel() for p in self.parameters())
        return (
            f"MultiHeadAttention(\n"
            f"  n_heads: {self.n_heads}\n"
            f"  head_dim: {self.head_dim}\n"
            f"  n_embd: {self.n_embd}\n"
            f"  query:       Linear({self.n_embd}, {self.n_embd})\n"
            f"  key:         Linear({self.n_embd}, {self.n_embd})\n"
            f"  value:       Linear({self.n_embd}, {self.n_embd})\n"
            f"  output_proj: Linear({self.n_embd}, {self.n_embd})\n"
            f"  mask: ({self.block_size}, {self.block_size}) lower-triangular\n"
            f"  total params: {total_params:,}\n"
            f")"
        )
