"""
==========================================================================
 CHUNK 1.1 — config.py — Hyperparameter Configuration
==========================================================================

WHY THIS FILE EXISTS:
    All hyperparameters live in ONE place. Every other module imports
    from here. This prevents magic numbers scattered across files and
    makes experimentation easy — change one value, it propagates everywhere.

WHAT EACH PARAMETER MEANS:
    See inline comments below.
==========================================================================
"""


class MiniGPTConfig:
    """
    Central configuration for the Mini-GPT model.

    Usage:
        config = MiniGPTConfig()
        print(config.n_layers)  # 4
    """

    # ─── Model Architecture ───────────────────────────────────────────
    n_layers: int = 4           # Number of transformer blocks stacked
    n_heads: int = 4            # Number of attention heads per block
    n_embd: int = 256           # Embedding dimension (also called d_model)
    block_size: int = 128       # Maximum context length (sequence length)
    vocab_size: int = 0         # Will be set dynamically after tokenizer builds vocab
    dropout: float = 0.1        # Dropout rate for regularization

    # ─── Training ─────────────────────────────────────────────────────
    batch_size: int = 32        # Number of sequences per training step
    learning_rate: float = 3e-4 # AdamW learning rate
    num_epochs: int = 10        # Number of full passes through dataset
    eval_interval: int = 100    # Print loss every N steps
    eval_iters: int = 20        # Average loss over N batches for evaluation

    # ─── Device ───────────────────────────────────────────────────────
    device: str = "cpu"         # Will auto-detect GPU if available

    def __init__(self, **kwargs):
        """
        Override any default by passing keyword arguments.
        Example: config = MiniGPTConfig(n_layers=6, n_embd=512)
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown config parameter: {key}")

    def __repr__(self):
        attrs = {k: v for k, v in vars(type(self)).items()
                 if not k.startswith('_') and not callable(v)}
        # Also include instance overrides
        attrs.update(self.__dict__)
        lines = [f"  {k} = {v}" for k, v in sorted(attrs.items())]
        return "MiniGPTConfig(\n" + "\n".join(lines) + "\n)"
