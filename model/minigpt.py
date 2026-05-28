"""
==========================================================================
 CHUNK 3.1 — minigpt.py — The Complete MiniGPT Model
==========================================================================

THIS IS IT — The full decoder-only transformer model!

    Everything we've built in Chunks 1.1–2.4 comes together here.
    The MiniGPT class wires all components into one nn.Module:

        Token IDs → Embeddings → N × TransformerBlock → LayerNorm → Logits

THE FULL ARCHITECTURE:

    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │   Token IDs: (B, T)    e.g. (32, 128) — 32 sequences of 128   │
    │       ↓                                                         │
    │   ┌─────────────────────────────────────────────────────┐       │
    │   │  TokenEmbedding (Chunk 1.2)                         │       │
    │   │    token_emb(ids) + pos_emb(positions) + dropout    │       │
    │   │    (B, T) → (B, T, 256)                             │       │
    │   └───────────────────────┬─────────────────────────────┘       │
    │                           ↓                                     │
    │   ┌─────────────────────────────────────────────────────┐       │
    │   │  TransformerBlock #1 (Chunk 2.4)                    │       │
    │   │    norm → attention → residual → norm → FFN → resid │       │
    │   │    (B, T, 256) → (B, T, 256)                        │       │
    │   └───────────────────────┬─────────────────────────────┘       │
    │                           ↓                                     │
    │   ┌─────────────────────────────────────────────────────┐       │
    │   │  TransformerBlock #2                                │       │
    │   │    (B, T, 256) → (B, T, 256)                        │       │
    │   └───────────────────────┬─────────────────────────────┘       │
    │                           ↓                                     │
    │   ┌─────────────────────────────────────────────────────┐       │
    │   │  TransformerBlock #3                                │       │
    │   │    (B, T, 256) → (B, T, 256)                        │       │
    │   └───────────────────────┬─────────────────────────────┘       │
    │                           ↓                                     │
    │   ┌─────────────────────────────────────────────────────┐       │
    │   │  TransformerBlock #4                                │       │
    │   │    (B, T, 256) → (B, T, 256)                        │       │
    │   └───────────────────────┬─────────────────────────────┘       │
    │                           ↓                                     │
    │   ┌─────────────────────────────────────────────────────┐       │
    │   │  Final LayerNorm                                    │       │
    │   │    Stabilize outputs before projection              │       │
    │   │    (B, T, 256) → (B, T, 256)                        │       │
    │   └───────────────────────┬─────────────────────────────┘       │
    │                           ↓                                     │
    │   ┌─────────────────────────────────────────────────────┐       │
    │   │  Output Head: nn.Linear(256, 65)                    │       │
    │   │    Project from embedding space to vocabulary space  │       │
    │   │    (B, T, 256) → (B, T, 65) = logits               │       │
    │   └───────────────────────┬─────────────────────────────┘       │
    │                           ↓                                     │
    │   Logits: (B, T, 65)                                           │
    │     At each of the T positions, we get 65 scores                │
    │     (one per character in our vocabulary)                        │
    │                                                                 │
    │     logits[b][t][c] = "how likely is character c to be the      │
    │                        next character after position t?"         │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘

WHAT ARE LOGITS?

    Logits are the RAW (unnormalized) scores the model outputs.
    They're called "logits" because they're the inputs to the softmax
    function (which converts them to probabilities).

    For vocab_size=65 (our Shakespeare characters):
        logits[0][0] = [-2.1, 0.5, 1.3, ...] (65 values)
                        ↓
        softmax → [0.01, 0.02, 0.04, ...] (65 probabilities, sum=1.0)

    The character with the highest logit has the highest probability
    of being the next character.

    During TRAINING: we compare logits against the actual next character
    using CrossEntropyLoss (Chunk 3.2).

    During INFERENCE: we apply softmax + sampling to generate text
    (Chunk 4.2).

WHY A FINAL LAYERNORM?

    After the last transformer block, the hidden representations might
    have drifted to different scales. The final LayerNorm ensures the
    output head receives well-normalized inputs.

    This is the GPT-2 "pre-norm" design:
      - Each block has LayerNorm BEFORE its sublayers
      - One final LayerNorm after ALL blocks BEFORE the output head

    Without this final LayerNorm, the output head would need to handle
    inputs of unpredictable scale, making training less stable.

WEIGHT TYING (an optimization we explain but keep simple):

    In GPT-2, the output head shares weights with the token embedding:
        output_head.weight = token_embedding.weight

    Why? Both matrices connect the same two spaces:
        Token embedding:  vocab_size → n_embd  (integers → vectors)
        Output head:      n_embd → vocab_size  (vectors → scores)

    They're doing "opposite" operations, so sharing weights makes sense
    and saves parameters. GPT-2 does this to save ~16K params.

    We implement weight tying here because it's standard practice and
    a great teaching point. The shared weight matrix serves dual duty:
        - As embedding: row i is the vector representing character i
        - As output:    dot product with row i = "how similar to char i?"

PARAMETER COUNT (with weight tying):

    TokenEmbedding:
      token_embedding:     65 × 256 = 16,640
      position_embedding: 128 × 256 = 32,768
      Subtotal:                        49,408

    4 × TransformerBlock:
      Each: 788,736 (attn=262,144 + ffn=525,568 + norm=1,024)
      Subtotal: 4 × 788,736 =       3,154,944

    Final LayerNorm:
      γ: 256 + β: 256 =                   512

    Output Head (weight-tied with token_embedding):
      Weight: SHARED (0 new params)
      Bias: 65
      Subtotal:                             65

    ────────────────────────────────────────────
    GRAND TOTAL:  3,204,929 parameters

    That's ~3.2 million parameters.
    For comparison:
      - GPT-2 Small:  124M parameters (39× larger)
      - GPT-3:        175B parameters (54,600× larger)
      - Our MiniGPT:  3.2M parameters (tiny but can learn!)

==========================================================================
"""

import torch
import torch.nn as nn

from model.config import MiniGPTConfig
from model.embedding import TokenEmbedding
from model.transformer_block import TransformerBlock


# ═══════════════════════════════════════════════════════════════════════
#  MiniGPT — The Complete Model
# ═══════════════════════════════════════════════════════════════════════


class MiniGPT(nn.Module):
    """
    MiniGPT: A decoder-only transformer for character-level language modeling.

    This is the complete model that takes token IDs and produces logits
    (scores for each possible next character).

    Components (in order of forward pass):
        1. TokenEmbedding  — token IDs → 256-dim vectors + position info
        2. TransformerBlock × 4 — attention + FFN with residual connections
        3. Final LayerNorm — stabilize before output projection
        4. Output Head     — 256-dim → 65 logits (one per character)

    Input:  (batch_size, seq_len) tensor of integer token IDs
    Output: (batch_size, seq_len, vocab_size) tensor of logits

    Usage:
        config = MiniGPTConfig(vocab_size=65)
        model = MiniGPT(config)
        token_ids = torch.randint(0, 65, (32, 128))
        logits = model(token_ids)  # (32, 128, 65)
    """

    def __init__(self, config: MiniGPTConfig):
        """
        Initialize the complete MiniGPT model.

        Args:
            config: MiniGPTConfig with all hyperparameters.
                    IMPORTANT: vocab_size must be set (not the default 0)!

        Creates:
            - embedding:  TokenEmbedding (token + position + dropout)
            - blocks:     nn.ModuleList of N TransformerBlocks
            - final_norm: LayerNorm after all blocks
            - output_head: Linear projection to vocabulary logits
        """
        super().__init__()

        # ─── Store config ─────────────────────────────────────────────
        self.config = config

        # ─── Validate vocab_size ──────────────────────────────────────
        # vocab_size defaults to 0 in config. It MUST be set before
        # building the model (e.g., from the tokenizer).
        assert config.vocab_size > 0, (
            f"vocab_size must be > 0, got {config.vocab_size}. "
            f"Set it from your tokenizer: config = MiniGPTConfig(vocab_size=65)"
        )

        # ─── Component 1: Token + Positional Embedding ────────────────
        #
        # From Chunk 1.2. Converts integer token IDs into rich vectors:
        #   token IDs (B, T) → embedding vectors (B, T, 256)
        #
        # Internally:
        #   output = token_embedding(ids) + position_embedding(positions)
        #   output = dropout(output)
        #
        self.embedding = TokenEmbedding(config)

        # ─── Component 2: N × Transformer Blocks ─────────────────────
        #
        # nn.ModuleList is like a Python list, but PyTorch-aware:
        #   - Parameters of all blocks are registered with the model
        #   - model.parameters() includes all block parameters
        #   - model.to(device) moves all blocks to the device
        #   - model.train()/eval() propagates to all blocks
        #
        # WHY ModuleList and not a plain Python list?
        #   A plain list [block1, block2, ...] would NOT register the
        #   blocks' parameters with the model. PyTorch wouldn't know
        #   about them, so:
        #     - optimizer wouldn't update their weights
        #     - model.to('cuda') wouldn't move them
        #     - model.state_dict() wouldn't save them
        #
        # We create N=4 blocks, each with identical architecture but
        # SEPARATE, INDEPENDENT parameters. Block 1's attention weights
        # are different from Block 2's — they learn different things.
        #
        #   Block 1 might learn: basic character patterns ("th", "ing")
        #   Block 2 might learn: word boundaries and common words
        #   Block 3 might learn: phrase structure
        #   Block 4 might learn: longer-range dependencies
        #
        # (In practice, it's not this clean — but deeper blocks generally
        #  capture more abstract/long-range patterns.)
        #
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        # ↑ Creates 4 TransformerBlock instances, each with its own
        #   norm1, attn, norm2, ffn — all with separate weights.

        # ─── Component 3: Final LayerNorm ─────────────────────────────
        #
        # After the last transformer block, we apply one more LayerNorm.
        # This ensures the output head receives well-normalized inputs.
        #
        # In the pre-norm architecture:
        #   - Each block normalizes BEFORE its sublayers
        #   - But the OUTPUT of the last block is NOT normalized
        #   - So we add this final norm to keep things stable
        #
        # Without this, the output head might receive inputs with
        # wildly varying scales, making the logits unstable.
        #
        self.final_norm = nn.LayerNorm(config.n_embd)

        # ─── Component 4: Output Head (Language Model Head) ───────────
        #
        # This linear layer projects from embedding space (256-dim)
        # to vocabulary space (65-dim).
        #
        # For each token position, it produces 65 scores (logits):
        #   logit[c] = "how likely is character c to come next?"
        #
        # Mathematically: logits = hidden @ W_out.T + bias
        #   Where W_out has shape (vocab_size, n_embd) = (65, 256)
        #
        # Each ROW of W_out represents a "prototype vector" for one char.
        # The dot product measures similarity between the hidden state
        # and each character's prototype.
        #
        # High dot product with row 'a' → model thinks 'a' is likely next.
        #
        self.output_head = nn.Linear(config.n_embd, config.vocab_size)

        # ─── Weight Tying ─────────────────────────────────────────────
        #
        # GPT-2 SHARES the token embedding weights with the output head.
        # This means output_head.weight IS the same tensor as
        # embedding.token_embedding.weight — not a copy, the SAME object.
        #
        # Why this makes sense:
        #   Token embedding: each row is a 256-dim vector for a character
        #     "What does character c look like in embedding space?"
        #
        #   Output head: each row is a 256-dim vector for a character
        #     "How similar is the hidden state to character c?"
        #
        #   Both answer related questions about the same characters!
        #   Sharing forces them to agree on what each character "means."
        #
        # Practical benefits:
        #   1. Saves vocab_size × n_embd = 65 × 256 = 16,640 parameters
        #   2. Acts as regularization (fewer free parameters)
        #   3. Embedding and output stay consistent
        #
        # Implementation detail:
        #   output_head.weight has shape (vocab_size, n_embd) = (65, 256)
        #   token_embedding.weight has shape (vocab_size, n_embd) = (65, 256)
        #   Same shape! We just point one at the other.
        #
        self.output_head.weight = self.embedding.token_embedding.weight
        #
        # ↑ After this line, output_head.weight and
        #   embedding.token_embedding.weight are the SAME tensor.
        #   Updating one updates the other. The optimizer sees it as
        #   ONE parameter, not two. The bias remains independent.

        # ─── Weight Initialization ────────────────────────────────────
        #
        # Good initialization helps training converge faster.
        # We apply a custom initialization to all modules.
        #
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """
        Initialize weights following GPT-2 conventions.

        Called by self.apply() which traverses all submodules.

        Rules:
          - nn.Linear: Normal(0, 0.02) for weights, zeros for bias
          - nn.Embedding: Normal(0, 0.02) for the lookup table
          - nn.LayerNorm: ones for γ (scale), zeros for β (shift)

        Why Normal(0, 0.02)?
          - Mean=0: no initial bias toward positive or negative
          - Std=0.02: small random values prevent large initial outputs
          - This is the GPT-2 initialization (from the paper)
          - Larger std → unstable training; smaller → slow learning
        """
        if isinstance(module, nn.Linear):
            # ── Linear layers: small random weights ───────────────────
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            # ── Embedding tables: small random vectors ────────────────
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        elif isinstance(module, nn.LayerNorm):
            # ── LayerNorm: start as identity (γ=1, β=0) ──────────────
            # This means LayerNorm initially just normalizes, without
            # any learned scaling or shifting. The model learns γ and β
            # during training to find the optimal scale/shift.
            nn.init.ones_(module.weight)   # γ = 1
            nn.init.zeros_(module.bias)    # β = 0

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass: token IDs → logits.

        Args:
            idx: Integer tensor of shape (B, T)
                 B = batch size, T = sequence length (≤ block_size)
                 Each value is a token ID in [0, vocab_size).

        Returns:
            Tensor of shape (B, T, vocab_size) — the logits.
            logits[b][t][c] = score for character c being the next
                              character after position t in batch item b.

        Complete walkthrough (B=2, T=8, vocab_size=65, n_embd=256):

            STEP 1: Embedding
                idx: (2, 8) — 2 sequences of 8 token IDs each
                ↓
                embedding(idx) → (2, 8, 256)
                Each token ID → 256-dim vector (content + position)

            STEP 2: Transformer Blocks (× 4)
                (2, 8, 256) → Block 1 → (2, 8, 256)
                             → Block 2 → (2, 8, 256)
                             → Block 3 → (2, 8, 256)
                             → Block 4 → (2, 8, 256)

                After each block, tokens have gathered more information
                from their context and processed it through the FFN.

                The shapes never change — that's the beauty of the design.

            STEP 3: Final LayerNorm
                (2, 8, 256) → final_norm → (2, 8, 256)
                Normalize before the output projection.

            STEP 4: Output Head
                (2, 8, 256) → linear → (2, 8, 65)
                Each token position gets 65 logits = one score per char.

                logits[0][0] = scores for: what comes after position 0?
                logits[0][1] = scores for: what comes after position 1?
                ...
                logits[0][7] = scores for: what comes after position 7?

            The model predicts the next character at EVERY position
            simultaneously. During training, we use ALL positions for
            the loss. During generation, we typically only use the LAST
            position's logits.
        """
        # ─── Step 1: Embeddings ───────────────────────────────────────
        # Token IDs → rich vectors with content + position information
        # (B, T) → (B, T, n_embd) = (B, T, 256)
        x = self.embedding(idx)

        # ─── Step 2: Pass through N Transformer Blocks ────────────────
        # Each block: attention (gather info) → FFN (process info)
        # Shape stays (B, T, 256) throughout — blocks are stackable!
        for block in self.blocks:
            x = block(x)
        #
        # After 4 blocks, each token's 256-dim vector has been:
        #   - Enriched by attention from other tokens (4× attention ops)
        #   - Processed by FFN (4× FFN ops)
        #   - Preserved by residual connections (8 skip connections total)
        #
        # The representation now captures complex patterns in the sequence.

        # ─── Step 3: Final LayerNorm ──────────────────────────────────
        # Normalize the output to have consistent scale before projection.
        # (B, T, 256) → (B, T, 256)
        x = self.final_norm(x)

        # ─── Step 4: Project to vocabulary logits ─────────────────────
        # Each 256-dim vector → 65 logits (one per character).
        # (B, T, 256) → (B, T, 65)
        logits = self.output_head(x)

        return logits

    def count_parameters(self) -> int:
        """
        Count total learnable parameters in the model.

        Returns:
            int: Total number of learnable parameters.

        Note: With weight tying, the token embedding weights are counted
        once (they appear in both embedding and output_head, but they're
        the same underlying tensor).
        """
        return sum(p.numel() for p in self.parameters())

    def parameter_breakdown(self) -> str:
        """
        Detailed breakdown of parameters by component.

        Returns a formatted string showing where all parameters live.
        Useful for understanding model size and debugging.
        """
        # Embedding parameters
        tok_params = self.embedding.token_embedding.weight.numel()
        pos_params = self.embedding.position_embedding.weight.numel()
        emb_dropout = 0  # Dropout has no parameters

        # Block parameters
        block_params_per = sum(p.numel() for p in self.blocks[0].parameters())
        total_block_params = sum(
            sum(p.numel() for p in block.parameters())
            for block in self.blocks
        )

        # Final norm
        norm_params = sum(p.numel() for p in self.final_norm.parameters())

        # Output head (weight is shared with token embedding!)
        # Only count the bias as "new" parameters
        head_bias_params = self.output_head.bias.numel() if self.output_head.bias is not None else 0

        # Total (using model.parameters() which automatically deduplicates
        # the shared weight between embedding and output head)
        total = self.count_parameters()

        lines = [
            "=" * 60,
            "  MiniGPT Parameter Breakdown",
            "=" * 60,
            "",
            f"  Token Embedding:      {tok_params:>10,}  ({65} × {self.config.n_embd})",
            f"  Position Embedding:   {pos_params:>10,}  ({self.config.block_size} × {self.config.n_embd})",
            f"  Embedding subtotal:   {tok_params + pos_params:>10,}",
            "",
            f"  Transformer Blocks:   {total_block_params:>10,}  "
            f"({block_params_per:,} × {self.config.n_layers} blocks)",
            f"    Per block:",
            f"      Attention:        {sum(p.numel() for p in self.blocks[0].attn.parameters()):>10,}",
            f"      FeedForward:      {sum(p.numel() for p in self.blocks[0].ffn.parameters()):>10,}",
            f"      LayerNorms (×2):  {sum(p.numel() for p in self.blocks[0].norm1.parameters()) + sum(p.numel() for p in self.blocks[0].norm2.parameters()):>10,}",
            "",
            f"  Final LayerNorm:      {norm_params:>10,}",
            f"  Output Head (bias):   {head_bias_params:>10,}  (weight tied with token embedding)",
            "",
            "-" * 60,
            f"  TOTAL:                {total:>10,}  parameters",
            f"                        ({total / 1e6:.2f}M)",
            "=" * 60,
        ]
        return "\n".join(lines)

    def __repr__(self):
        """Pretty print the model architecture."""
        total = self.count_parameters()
        return (
            f"MiniGPT(\n"
            f"  embedding:   TokenEmbedding(vocab={self.config.vocab_size}, "
            f"pos={self.config.block_size}, dim={self.config.n_embd})\n"
            f"  blocks:      {self.config.n_layers} × TransformerBlock\n"
            f"  final_norm:  LayerNorm({self.config.n_embd})\n"
            f"  output_head: Linear({self.config.n_embd}, {self.config.vocab_size})"
            f"  [weight tied]\n"
            f"  ──────────────────────────────\n"
            f"  total params: {total:,} ({total / 1e6:.2f}M)\n"
            f")"
        )
