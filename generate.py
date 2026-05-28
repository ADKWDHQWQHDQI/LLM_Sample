"""
==========================================================================
 CHUNK 4.2 — generate.py — Text Generation (Inference)
==========================================================================

THIS IS WHERE OUR MODEL BECOMES A WRITER!

    During training, the model learned to predict the next character.
    Now we USE that ability to GENERATE new text, one character at a
    time, autoregressively.

HOW AUTOREGRESSIVE GENERATION WORKS:

    "Autoregressive" = each new output becomes part of the next input.

    ┌──────────────────────────────────────────────────────────────┐
    │                                                              │
    │  Prompt:  "To be"                                            │
    │                                                              │
    │  Step 1:  Model("To be")    → predicts ","   → "To be,"     │
    │  Step 2:  Model("To be,")   → predicts " "   → "To be, "    │
    │  Step 3:  Model("To be, ")  → predicts "o"   → "To be, o"   │
    │  Step 4:  Model("To be, o") → predicts "r"   → "To be, or"  │
    │  ...                                                         │
    │  Step N:  "To be, or not to be, that is the question"        │
    │                                                              │
    └──────────────────────────────────────────────────────────────┘

    Each step:
      1. Feed the ENTIRE sequence so far into the model
      2. Get logits for ALL positions (but only use the LAST one)
      3. Convert last-position logits → probability distribution
      4. Pick one character from that distribution
      5. Append it to the sequence
      6. Repeat!

WHY ONLY THE LAST POSITION?

    The model outputs logits at EVERY position: (B, T, vocab_size)
    But logits[:, -1, :] is the only one that has "seen" all previous
    tokens. During training we use ALL positions. During generation,
    only the last position matters because we're extending the sequence.

    logits = model(tokens)           # (1, seq_len, 65)
    next_logits = logits[:, -1, :]   # (1, 65) ← predictions for position seq_len

THREE DECODING STRATEGIES:

    ┌────────────────────────────────────────────────────────────────┐
    │                                                                │
    │  1. GREEDY DECODING                                            │
    │     Always pick the highest-probability character.             │
    │     Deterministic — same input always gives same output.       │
    │     Problem: often repetitive ("the the the the...")           │
    │                                                                │
    │  2. TEMPERATURE SCALING                                        │
    │     Divide logits by temperature T before softmax.             │
    │     T < 1.0 → sharper distribution → more confident/repetitive│
    │     T = 1.0 → unchanged (standard softmax)                    │
    │     T > 1.0 → flatter distribution → more random/creative     │
    │                                                                │
    │     logits / T → softmax → sample                              │
    │                                                                │
    │  3. TOP-K SAMPLING                                             │
    │     Only consider the top-k most likely characters.            │
    │     Zero out everything else, re-normalize, then sample.       │
    │     Prevents picking very unlikely characters (gibberish).     │
    │                                                                │
    │     Example (k=5): only choose among top 5 candidates          │
    │       [0.3, 0.25, 0.15, 0.1, 0.08, ...] → keep top 5         │
    │       [0.3, 0.25, 0.15, 0.1, 0.08, 0, 0, ...]                │
    │       re-normalize → [0.34, 0.28, 0.17, 0.11, 0.09]          │
    │       sample from these 5                                      │
    │                                                                │
    └────────────────────────────────────────────────────────────────┘

TEMPERATURE — THE INTUITION:

    Softmax turns logits into probabilities:
      p_i = exp(logit_i) / sum(exp(logit_j))

    With temperature T:
      p_i = exp(logit_i / T) / sum(exp(logit_j / T))

    ┌────────────────────────────────────────────────────────────────┐
    │ T → 0:  Winner takes all. Argmax. Greedy.                     │
    │         logits = [2.0, 1.0, 0.5] / 0.01 = [200, 100, 50]     │
    │         softmax → [1.0, 0.0, 0.0]  (all probability on top)  │
    │                                                                │
    │ T = 1:  Standard softmax. Normal randomness.                   │
    │         logits = [2.0, 1.0, 0.5]                               │
    │         softmax → [0.59, 0.22, 0.13]                           │
    │                                                                │
    │ T → ∞:  Uniform distribution. Pure random.                     │
    │         logits = [2.0, 1.0, 0.5] / 100 = [0.02, 0.01, 0.005] │
    │         softmax → [0.34, 0.33, 0.33]  (almost uniform)        │
    └────────────────────────────────────────────────────────────────┘

    In practice:
      T = 0.5  → very focused, tends to repeat common phrases
      T = 0.8  → good balance for Shakespeare (our default)
      T = 1.0  → standard, moderately creative
      T = 1.5  → very creative, but may produce gibberish

TOP-K — THE INTUITION:

    Without top-k, even a well-trained model might occasionally pick
    a very unlikely character (say probability 0.001). This leads
    to weird output like "To be xzq not".

    With top-k=10, we only sample from the 10 most likely characters.
    This keeps the output coherent while still being creative.

    Typical values:
      k = 1   → greedy (only pick the best)
      k = 5   → conservative (very coherent)
      k = 10  → balanced (coherent + some variety)
      k = 40  → creative (more variety, might get weird)
      k = 65  → no filtering (all characters possible)

==========================================================================
"""

import os
import sys
import torch
import torch.nn.functional as F

# ── Fix Windows encoding when stdout is redirected to a file ──────────
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.config import MiniGPTConfig
from model.tokenizer import CharTokenizer
from model.minigpt import MiniGPT
from train import load_checkpoint


# ═══════════════════════════════════════════════════════════════════════
#  Core Generation Function
# ═══════════════════════════════════════════════════════════════════════


@torch.inference_mode()
def generate(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    prompt: str = "",
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = None,
) -> str:
    """
    Generate text autoregressively from a prompt.

    This is the core inference function that turns our trained model
    into a text generator. It feeds the prompt through the model,
    samples the next character, appends it, and repeats.

    Args:
        model:          Trained MiniGPT model (should be in eval mode).
        tokenizer:      CharTokenizer used during training.
        prompt:         Starting text. If empty, starts from a newline.
        max_new_tokens: How many new characters to generate.
        temperature:    Controls randomness (0.0 = greedy, 1.0 = standard).
                        Lower → more deterministic, higher → more creative.
        top_k:          If set, only sample from top-k most likely chars.
                        None means consider all characters.

    Returns:
        The generated string (prompt + new characters).

    THE GENERATION LOOP — Step by Step:

        ┌──────────────────────────────────────────────────────────┐
        │                                                          │
        │  tokens = encode(prompt)    # e.g. [32, 53, 1, 40, 43]  │
        │                                                          │
        │  for each new character:                                 │
        │    ┌────────────────────────────────────────────────────┐ │
        │    │ 1. Crop tokens to block_size (context window)     │ │
        │    │    If seq too long, keep only the last 128 chars  │ │
        │    │                                                    │ │
        │    │ 2. Forward pass: tokens → model → logits          │ │
        │    │    logits shape: (1, seq_len, 65)                 │ │
        │    │                                                    │ │
        │    │ 3. Take LAST position: logits[:, -1, :] → (1, 65)│ │
        │    │    This is the prediction for the NEXT character  │ │
        │    │                                                    │ │
        │    │ 4. Apply temperature: logits = logits / T         │ │
        │    │    T < 1 → sharper, T > 1 → flatter              │ │
        │    │                                                    │ │
        │    │ 5. Apply top-k filter (if enabled)                │ │
        │    │    Zero out all but the top-k logits              │ │
        │    │                                                    │ │
        │    │ 6. Softmax → probabilities                        │ │
        │    │    65 logits → 65 probabilities (sum = 1.0)       │ │
        │    │                                                    │ │
        │    │ 7. Sample one character from the distribution     │ │
        │    │    Or argmax if temperature ≈ 0 (greedy)          │ │
        │    │                                                    │ │
        │    │ 8. Append to tokens and repeat                    │ │
        │    └────────────────────────────────────────────────────┘ │
        │                                                          │
        │  return decode(tokens)                                   │
        │                                                          │
        └──────────────────────────────────────────────────────────┘
    """
    # ─── Ensure model is in eval mode ─────────────────────────────────
    #
    # model.eval() does two things:
    #   1. Disables dropout (all neurons active, no randomness)
    #   2. BatchNorm uses running stats (not relevant for us, but good practice)
    #
    # Combined with @torch.no_grad(), this means:
    #   - No gradient computation (faster, less memory)
    #   - No dropout randomness (deterministic model behavior)
    #   - The ONLY randomness comes from our sampling strategy
    #
    model.eval()

    # ─── Encode the prompt ────────────────────────────────────────────
    #
    # If the prompt is empty, start with a newline character.
    # This is a common convention — the model knows newlines as the
    # start of new lines/scenes in Shakespeare.
    #
    if prompt:
        token_ids = tokenizer.encode(prompt)
    else:
        # Start with newline — the universal "beginning of text" char
        token_ids = [tokenizer.char_to_idx.get('\n', 0)]

    # Convert to tensor: shape (1, seq_len) — batch size of 1
    # We need the batch dimension because our model expects (B, T)
    tokens = torch.tensor([token_ids], dtype=torch.long, device=next(model.parameters()).device)
    #                      ↑ wrapping in [] adds the batch dimension

    # ─── Get block_size from config ───────────────────────────────────
    block_size = model.config.block_size

    # ─── The Autoregressive Generation Loop ───────────────────────────
    #
    # Each iteration generates ONE new character.
    # The new character is appended to the token sequence.
    # The next iteration uses the longer sequence as input.
    #
    for _ in range(max_new_tokens):

        # ── Step 1: Crop to context window ────────────────────────────
        #
        # Our model can only handle sequences up to block_size (128).
        # If the sequence has grown beyond that, we take the LAST
        # block_size tokens. This is called a "sliding window."
        #
        # Example (block_size=128):
        #   tokens length = 200 → crop to tokens[:, -128:]
        #   The model sees the most recent 128 characters.
        #
        # WHY NOT A LONGER WINDOW?
        #   The position embedding only has 128 learned positions.
        #   Feeding position 200 would be out-of-range (undefined).
        #   So we must always stay within [0, block_size).
        #
        tokens_cropped = tokens[:, -block_size:]
        # Shape: (1, min(seq_len, 128))

        # ── Step 2: Forward pass ──────────────────────────────────────
        #
        # Feed the (possibly cropped) sequence through the model.
        # We get logits at EVERY position, but we only need the LAST.
        #
        logits = model(tokens_cropped)
        # Shape: (1, seq_len, vocab_size) = (1, seq_len, 65)

        # ── Step 3: Extract last position ─────────────────────────────
        #
        # logits[:, -1, :] = predictions for what comes AFTER the last
        # token in the sequence. This is the NEXT character prediction.
        #
        # Why only the last position?
        #   Position 0 predicts what comes after token 0 (we already know)
        #   Position 1 predicts what comes after token 1 (we already know)
        #   ...
        #   Position -1 predicts what comes NEXT (that's what we want!)
        #
        next_logits = logits[:, -1, :]
        # Shape: (1, 65) — one score per character in vocabulary

        # ── Step 4: Apply temperature ─────────────────────────────────
        #
        # Temperature controls the "confidence" of the sampling:
        #
        #   logits = [2.0, 1.0, 0.5, -1.0, ...]
        #
        #   T = 0.5 (low → confident):
        #     logits / 0.5 = [4.0, 2.0, 1.0, -2.0, ...]
        #     softmax → [0.84, 0.10, 0.04, 0.002, ...]
        #     → Almost always picks the top character
        #
        #   T = 1.0 (standard):
        #     logits / 1.0 = [2.0, 1.0, 0.5, -1.0, ...]
        #     softmax → [0.47, 0.17, 0.10, 0.02, ...]
        #     → Moderate spread
        #
        #   T = 2.0 (high → creative):
        #     logits / 2.0 = [1.0, 0.5, 0.25, -0.5, ...]
        #     softmax → [0.31, 0.19, 0.15, 0.07, ...]
        #     → More uniform, more surprising choices
        #
        if temperature <= 0:
            # ── Special case: greedy decoding ─────────────────────────
            # Temperature 0 means "always pick the most likely."
            # We handle this by just taking argmax (no sampling).
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            # Shape: (1, 1)
        else:
            # ── Scale logits by temperature ───────────────────────────
            next_logits = next_logits / temperature

            # ── Step 5: Apply top-k filtering (optional) ──────────────
            #
            # If top_k is set, we zero out all logits except the top-k.
            #
            # Algorithm:
            #   1. Find the k-th largest logit value (the threshold)
            #   2. Set all logits below the threshold to -infinity
            #   3. After softmax, those positions will have probability ≈ 0
            #
            # This prevents the model from generating very unlikely chars
            # that would make the output incoherent.
            #
            # The key insight: we're not changing the relative ranking of
            # the top-k characters, just removing the rest from consideration.
            #
            if top_k is not None:
                # Clamp top_k to valid range
                top_k = min(top_k, next_logits.size(-1))

                if top_k > 0:
                    # Find the threshold: the k-th largest value
                    #
                    # torch.topk returns (values, indices) sorted descending.
                    # We want the SMALLEST of the top-k values = the threshold.
                    #
                    # Example: logits = [3.0, 1.0, 2.5, 0.5, 2.0], k=3
                    #   topk values = [3.0, 2.5, 2.0]  (top 3)
                    #   threshold = topk[-1] = 2.0
                    #   Keep: 3.0, 2.5, 2.0  |  Remove: 1.0, 0.5
                    #
                    top_k_values, _ = torch.topk(next_logits, top_k, dim=-1)
                    # top_k_values: (1, k) sorted descending

                    threshold = top_k_values[:, -1:]
                    # threshold: (1, 1) — the smallest of the top-k values

                    # Set everything below threshold to -infinity
                    # After softmax, -inf → probability 0
                    next_logits = next_logits.masked_fill(
                        next_logits < threshold,
                        float('-inf')
                    )

            # ── Step 6: Softmax → probabilities ───────────────────────
            #
            # Convert (possibly filtered, temperature-scaled) logits to
            # a proper probability distribution.
            #
            # softmax(x_i) = exp(x_i) / sum(exp(x_j))
            #
            # Properties:
            #   - All values in [0, 1]
            #   - Sum = 1.0
            #   - Monotonic: larger logit → larger probability
            #   - -inf logits → 0 probability (from top-k filtering)
            #
            probs = F.softmax(next_logits, dim=-1)
            # Shape: (1, 65) — probability distribution over characters

            # ── Step 7: Sample from distribution ──────────────────────
            #
            # torch.multinomial draws one sample from the distribution.
            # Each character is chosen with probability proportional to
            # its probability value.
            #
            # With temperature < 1: top character has very high probability
            #   → almost always picked (nearly deterministic)
            #
            # With temperature > 1: probabilities more spread out
            #   → more variety in output (more creative)
            #
            next_token = torch.multinomial(probs, num_samples=1)
            # Shape: (1, 1) — one token ID for one batch element

        # ── Step 8: Append and continue ───────────────────────────────
        #
        # Concatenate the new token to the sequence.
        # Next iteration, the model will see this token as context.
        #
        # tokens: (1, seq_len) + (1, 1) → (1, seq_len + 1)
        #
        tokens = torch.cat([tokens, next_token], dim=1)

    # ─── Decode the full sequence back to text ────────────────────────
    #
    # tokens[0] removes the batch dimension: (1, total_len) → (total_len,)
    # .tolist() converts tensor → Python list of ints
    # tokenizer.decode() converts int list → string
    #
    generated_ids = tokens[0].tolist()
    return tokenizer.decode(generated_ids)


# ═══════════════════════════════════════════════════════════════════════
#  Greedy Decode — Convenience Wrapper
# ═══════════════════════════════════════════════════════════════════════


@torch.no_grad()
def greedy_decode(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    prompt: str = "",
    max_new_tokens: int = 200,
) -> str:
    """
    Generate text using greedy decoding (always pick the most likely char).

    This is the simplest generation strategy:
      - No randomness at all
      - Same prompt → same output every time
      - Tends to produce repetitive text ("the the the...")

    Greedy is useful for:
      - Debugging (deterministic, easy to reason about)
      - Checking what the model is "most confident" about
      - Baselines to compare against sampling strategies

    WHY GREEDY IS OFTEN BAD:

        Imagine the model sees "To be or not to "
        Top predictions: "b" (30%), "t" (25%), "d" (15%), ...

        Greedy always picks "b" → "To be or not to b..."
        Then it might always pick "e" → "To be or not to be"

        But the text after that tends to repeat because the model
        gets stuck in confident loops: "To be or not to be or not
        to be or not to be..."

    Args:
        model:          Trained MiniGPT model.
        tokenizer:      CharTokenizer used during training.
        prompt:         Starting text.
        max_new_tokens: Number of characters to generate.

    Returns:
        Generated string (prompt + new characters).
    """
    return generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,  # 0 = greedy (argmax)
        top_k=None,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Sample with Temperature — Convenience Wrapper
# ═══════════════════════════════════════════════════════════════════════


@torch.no_grad()
def sample(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    prompt: str = "",
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 10,
) -> str:
    """
    Generate text using temperature sampling with optional top-k.

    This is the RECOMMENDED generation strategy for best results:
      - temperature=0.8 gives good balance of quality and variety
      - top_k=10 prevents low-probability garbage characters

    Think of it like a dial:
      T = 0.1  → "I know exactly what comes next" (boring but safe)
      T = 0.8  → "I'm fairly confident but open to surprises" (sweet spot)
      T = 1.5  → "Anything goes!" (creative but potentially gibberish)

    Common recipes for Shakespeare:
      sample(T=0.5, top_k=5)   → conservative, very "Shakespearean"
      sample(T=0.8, top_k=10)  → balanced (default)
      sample(T=1.0, top_k=20)  → creative, more variety
      sample(T=1.2, top_k=40)  → wild, experimental

    Args:
        model:          Trained MiniGPT model.
        tokenizer:      CharTokenizer used during training.
        prompt:         Starting text.
        max_new_tokens: Number of characters to generate.
        temperature:    Randomness control (default 0.8).
        top_k:          Only sample from top-k chars (default 10).

    Returns:
        Generated string (prompt + new characters).
    """
    return generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Load a Trained Model from Checkpoint
# ═══════════════════════════════════════════════════════════════════════


def load_model(
    checkpoint_path: str,
    data_path: str = None,
    device: str = 'cpu',
) -> tuple:
    """
    Load a trained MiniGPT model and tokenizer from a checkpoint.

    This handles the full loading pipeline:
      1. Load checkpoint dict from disk
      2. Rebuild tokenizer from original text (to get same vocabulary)
      3. Rebuild model with same config
      4. Load trained weights into model
      5. Set model to eval mode (ready for generation)

    Args:
        checkpoint_path: Path to saved .pt checkpoint file.
        data_path:       Path to shakespeare.txt (for rebuilding tokenizer).
                         If None, looks in data/shakespeare.txt relative to
                         this file.
        device:          Device to load model onto ('cpu' or 'cuda').

    Returns:
        (model, tokenizer) tuple — ready for text generation.

    Usage:
        model, tokenizer = load_model('checkpoints/best_model.pt')
        text = generate(model, tokenizer, "To be")
        print(text)
    """
    # ─── Resolve data path ────────────────────────────────────────────
    if data_path is None:
        data_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "data", "shakespeare.txt"
        )

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Shakespeare text not found at {data_path}. "
            f"Run prepare_data.py first!"
        )

    # ─── Load the Shakespeare text to rebuild tokenizer ───────────────
    #
    # WHY rebuild the tokenizer?
    #   The tokenizer defines the mapping between characters and IDs.
    #   We MUST use the same mapping that was used during training,
    #   otherwise the model would see 'a' as a different ID and
    #   produce garbage output.
    #
    #   Since CharTokenizer builds its vocab from the text, we need
    #   the same text to get the same vocab ordering.
    #
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    tokenizer = CharTokenizer(text)

    # ─── Load checkpoint ──────────────────────────────────────────────
    checkpoint = load_checkpoint(checkpoint_path, device=device)

    # ─── Rebuild model with saved config ──────────────────────────────
    #
    # The checkpoint stores the config as a dict. We unpack it to
    # recreate the exact same model architecture.
    #
    config = MiniGPTConfig(**checkpoint['config'])
    model = MiniGPT(config)

    # ─── Load trained weights ─────────────────────────────────────────
    model.load_state_dict(checkpoint['model_state_dict'])

    # ─── Set to eval mode ─────────────────────────────────────────────
    model.eval()

    return model, tokenizer


# ═══════════════════════════════════════════════════════════════════════
#  Main — Interactive Text Generation
# ═══════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    """
    ═══════════════════════════════════════════════════════════════
     CHUNK 4.2 — Generate Shakespeare-like Text!
    ═══════════════════════════════════════════════════════════════

    Usage:
        python generate.py                               # Use best checkpoint
        python generate.py checkpoints/best_model.pt     # Specific checkpoint
        python generate.py checkpoints/minigpt_final.pt  # Final model

    This will:
        1. Load a trained model from checkpoint
        2. Generate text with various prompts and strategies
        3. Show how temperature and top-k affect output quality
    """
    import argparse

    # ─── Parse command line arguments ─────────────────────────────────
    parser = argparse.ArgumentParser(
        description="Generate Shakespeare-like text with MiniGPT"
    )
    parser.add_argument(
        'checkpoint', nargs='?',
        default=None,
        help="Path to model checkpoint (default: checkpoints/best_model.pt)"
    )
    parser.add_argument(
        '--prompt', '-p', type=str, default="",
        help="Starting text for generation"
    )
    parser.add_argument(
        '--length', '-l', type=int, default=200,
        help="Number of characters to generate (default: 200)"
    )
    parser.add_argument(
        '--temperature', '-t', type=float, default=0.8,
        help="Temperature for sampling (default: 0.8)"
    )
    parser.add_argument(
        '--top-k', '-k', type=int, default=10,
        help="Top-k filtering (default: 10)"
    )
    args = parser.parse_args()

    # ─── Find checkpoint ──────────────────────────────────────────────
    if args.checkpoint is None:
        # Look for checkpoints in default location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(script_dir, "checkpoints", "best_model.pt"),
            os.path.join(script_dir, "checkpoints", "minigpt_final.pt"),
        ]
        checkpoint_path = None
        for c in candidates:
            if os.path.exists(c):
                checkpoint_path = c
                break

        if checkpoint_path is None:
            print("ERROR: No checkpoint found!")
            print("Run training first:")
            print("  python train.py 1000  # quick training (~40 min)")
            print("  python train.py       # default 5000 steps (~3.5 hrs)")
            sys.exit(1)
    else:
        checkpoint_path = args.checkpoint
        if not os.path.exists(checkpoint_path):
            print(f"ERROR: Checkpoint not found: {checkpoint_path}")
            sys.exit(1)

    # ─── Load model and generate demo text ────────────────────────────
    print("=" * 65)
    print("  MiniGPT Text Generator — Demo")
    print("=" * 65)
    print()
    print(f"  Loading checkpoint: {checkpoint_path}")

    model, tokenizer = load_model(checkpoint_path)

    param_count = model.count_parameters()
    print(f"  Model: {param_count:,} parameters")
    print(f"  Vocab: {tokenizer.vocab_size} characters")
    print()

    # ─── Generate from prompt ─────────────────────────────────────────
    prompt = args.prompt if args.prompt else "ROMEO:\n"
    prompt = prompt.replace("\\n", "\n")
    
    print("=" * 65)
    print(f"  Prompt: \"{prompt[:50]}...\"" if len(prompt) > 50 else f"  Prompt: \"{prompt}\"")
    print(f"  Settings: T={args.temperature}, top-k={args.top_k}, length={args.length}")
    print("=" * 65)
    print()

    text = generate(
        model, tokenizer,
        prompt=prompt,
        max_new_tokens=args.length,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    
    print(text)
    print()
    print("=" * 65)
    print("  For interactive mode, use: python chat.py")
    print("=" * 65)
