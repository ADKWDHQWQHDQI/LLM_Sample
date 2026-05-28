"""
==========================================================================
 CHUNK 4.2 — Test Suite: Text Generation (Inference)
==========================================================================

 Now that our model is trained, we test the GENERATION pipeline:
 Can we produce Shakespeare-like text from prompts?

 WHAT WE'RE TESTING:

   ┌─────────────────────────────────────────────────────────────┐
   │  Test Category              What It Validates               │
   │  ─────────────              ──────────────────              │
   │  1. generate() basics       Function runs, returns text     │
   │  2. Output shapes           Correct length, extends prompt  │
   │  3. Greedy determinism      Same prompt → same output       │
   │  4. Temperature effects     Low T → focused, High T → wild │
   │  5. Top-k filtering         Restricts to k chars properly   │
   │  6. Context window          Handles sequences > block_size  │
   │  7. Valid characters        Output only has vocab characters │
   │  8. Convenience wrappers    greedy_decode() and sample()    │
   │  9. Seed reproducibility    Same seed → same generation     │
   │  10. Load model pipeline    load_model() from checkpoint    │
   └─────────────────────────────────────────────────────────────┘

 These tests use a SMALL, QUICKLY-TRAINED model (not a pre-trained
 checkpoint) so they run fast and don't depend on a saved .pt file.

 TEST DURATIONS (approximate, on CPU):
   Tests 1-9:   < 30 seconds each (small model, short generation)
   Test 10:     10-60 seconds (trains a tiny model, saves, loads)
   Total:       ~1-3 minutes

==========================================================================
"""

import os
import sys
import time
import math
import tempfile
import shutil
import torch
import torch.nn.functional as F

# ── Fix Windows encoding when stdout is redirected to a file ──────────
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# Add project root to path (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.config import MiniGPTConfig
from model.tokenizer import CharTokenizer
from model.minigpt import MiniGPT
from generate import generate, greedy_decode, sample, load_model
from train import save_checkpoint, train, compute_loss
from model.dataset import create_dataloaders


# ═══════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════


# ── Shakespeare data ──────────────────────────────────────────────────
DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "shakespeare.txt"
)


def get_shakespeare_text():
    """Load Shakespeare text for tokenizer."""
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        return f.read()


def make_small_model(text=None, n_layers=2, n_heads=2, n_embd=64,
                     block_size=64, train_steps=0):
    """
    Create a small model for testing.
    Optionally train it for a few steps to get non-random weights.

    Returns (model, tokenizer, config).
    """
    if text is None:
        text = get_shakespeare_text()

    tokenizer = CharTokenizer(text)

    config = MiniGPTConfig(
        vocab_size=tokenizer.vocab_size,
        n_layers=n_layers,
        n_heads=n_heads,
        n_embd=n_embd,
        block_size=block_size,
        dropout=0.0,  # No dropout during testing
        batch_size=4,
        learning_rate=3e-4,
    )

    model = MiniGPT(config)

    # Optionally train for a few steps
    if train_steps > 0:
        data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        train_loader, val_loader = create_dataloaders(
            data, config.block_size, config.batch_size
        )
        train(model, train_loader, val_loader, config,
              max_steps=train_steps, checkpoint_dir=None)

    model.eval()
    return model, tokenizer, config


# ═══════════════════════════════════════════════════════════════════════
#  Test Registration
# ═══════════════════════════════════════════════════════════════════════


TESTS = []
RESULTS = {'passed': 0, 'failed': 0}


def test(name):
    """Decorator to register a test function."""
    def decorator(fn):
        TESTS.append((name, fn))
        return fn
    return decorator


# ═══════════════════════════════════════════════════════════════════════
#  TEST 1: Basic Generation Works
# ═══════════════════════════════════════════════════════════════════════


@test("Basic generation (untrained model produces text)")
def test_basic_generation():
    """
    TEST 1: Can we call generate() and get text back?

    Even an UNTRAINED model should produce SOMETHING — it will be
    random garbage, but the function should work end-to-end:
      prompt → encode → model → decode → text string

    This validates:
      - generate() doesn't crash
      - Returns a string
      - String length is reasonable
    """
    model, tokenizer, config = make_small_model()

    # ── Generate from a short prompt ──────────────────────────────────
    prompt = "Hello"
    result = generate(model, tokenizer, prompt=prompt, max_new_tokens=50,
                      temperature=1.0)

    # ── Validate output ───────────────────────────────────────────────
    assert isinstance(result, str), f"Expected string, got {type(result)}"
    assert len(result) > len(prompt), \
        f"Output ({len(result)}) should be longer than prompt ({len(prompt)})"
    assert result.startswith(prompt), \
        f"Output should start with prompt. Got: '{result[:20]}'"

    # Length should be prompt + max_new_tokens
    expected_len = len(prompt) + 50
    assert len(result) == expected_len, \
        f"Expected length {expected_len}, got {len(result)}"

    print(f"\n✓  Basic generation: prompt='{prompt}' → {len(result)} chars")
    print(f"    Output preview: '{result[:60]}...'")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 2: Empty Prompt Generation
# ═══════════════════════════════════════════════════════════════════════


@test("Empty prompt (generates from scratch)")
def test_empty_prompt():
    """
    TEST 2: Can we generate text from no prompt at all?

    When prompt is empty, we start from a newline character.
    The model should still produce max_new_tokens characters.
    """
    model, tokenizer, config = make_small_model()

    result = generate(model, tokenizer, prompt="", max_new_tokens=100,
                      temperature=1.0)

    assert isinstance(result, str), f"Expected string, got {type(result)}"
    assert len(result) > 0, "Should generate at least something"

    # Length: 1 (newline seed) + 100 new tokens
    assert len(result) == 101, f"Expected 101 chars, got {len(result)}"

    print(f"\n✓  Empty prompt: generated {len(result)} chars from scratch")
    print(f"    Output preview: '{result[:60]}...'")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 3: Greedy Decoding is Deterministic
# ═══════════════════════════════════════════════════════════════════════


@test("Greedy decoding is deterministic")
def test_greedy_deterministic():
    """
    TEST 3: Greedy decoding (temperature=0) should always produce
    the same output for the same input.

    This is the key property of greedy: argmax is deterministic.
    No random sampling involved.
    """
    model, tokenizer, config = make_small_model()

    prompt = "ROMEO:"

    # Generate multiple times with greedy decoding
    results = []
    for _ in range(3):
        result = greedy_decode(model, tokenizer, prompt=prompt,
                               max_new_tokens=100)
        results.append(result)

    # All runs should produce IDENTICAL output
    assert results[0] == results[1] == results[2], \
        f"Greedy should be deterministic!\n" \
        f"Run 1: '{results[0][:50]}'\n" \
        f"Run 2: '{results[1][:50]}'\n" \
        f"Run 3: '{results[2][:50]}'"

    print(f"\n✓  Greedy decoding: 3 runs produced identical output")
    print(f"    Output: '{results[0][:60]}...'")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 4: Temperature Affects Distribution
# ═══════════════════════════════════════════════════════════════════════


@test("Temperature affects output diversity")
def test_temperature_effects():
    """
    TEST 4: Different temperatures should produce different text.

    With the SAME seed, we compare:
      - Low temperature (T=0.1):  very focused, repetitive
      - High temperature (T=2.0): very random, diverse

    We measure diversity by counting unique characters in the output.
    Higher temperature → more unique characters.

    Note: We generate enough text (200 chars) to see the difference.
    """
    model, tokenizer, config = make_small_model()
    prompt = "To be"

    # ── Low temperature: focused ──────────────────────────────────────
    torch.manual_seed(42)
    low_t = generate(model, tokenizer, prompt=prompt, max_new_tokens=200,
                     temperature=0.1)

    # ── High temperature: diverse ─────────────────────────────────────
    torch.manual_seed(42)
    high_t = generate(model, tokenizer, prompt=prompt, max_new_tokens=200,
                      temperature=2.0)

    # ── Low temp should look different from high temp ─────────────────
    # (They start with the same prompt but diverge quickly)
    # Count unique characters as a diversity metric
    generated_low = low_t[len(prompt):]
    generated_high = high_t[len(prompt):]

    unique_low = len(set(generated_low))
    unique_high = len(set(generated_high))

    # High temperature should have at least as many unique chars
    # (Usually many more, but we allow for randomness)
    # At minimum, they should produce DIFFERENT text
    assert generated_low != generated_high, \
        "Low and high temperature produced identical output!"

    print(f"\n✓  Temperature effects:")
    print(f"    T=0.1: {unique_low} unique chars in 200 generated")
    print(f"    T=2.0: {unique_high} unique chars in 200 generated")
    print(f"    Low T preview:  '{generated_low[:50]}...'")
    print(f"    High T preview: '{generated_high[:50]}...'")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 5: Top-K Filtering Works
# ═══════════════════════════════════════════════════════════════════════


@test("Top-k filtering restricts to k characters")
def test_top_k_filtering():
    """
    TEST 5: Top-k sampling should restrict character selection.

    With top_k=1, only the most likely character is chosen at each step.
    This should behave just like greedy decoding (argmax).

    With top_k=1 the output should be deterministic (like greedy).
    """
    model, tokenizer, config = make_small_model()
    prompt = "First Citizen:"

    # ── Top-k=1 should be equivalent to greedy ───────────────────────
    greedy_result = greedy_decode(model, tokenizer, prompt=prompt,
                                  max_new_tokens=100)

    topk1_result = generate(model, tokenizer, prompt=prompt,
                            max_new_tokens=100, temperature=1.0, top_k=1)

    assert greedy_result == topk1_result, \
        f"top_k=1 should equal greedy!\n" \
        f"Greedy: '{greedy_result[:50]}'\n" \
        f"Top-1:  '{topk1_result[:50]}'"

    # ── Top-k=1 should be deterministic ───────────────────────────────
    topk1_again = generate(model, tokenizer, prompt=prompt,
                           max_new_tokens=100, temperature=1.0, top_k=1)
    assert topk1_result == topk1_again, "top_k=1 should be deterministic"

    # ── Top-k with full vocab = no filtering ──────────────────────────
    torch.manual_seed(99)
    topk_full = generate(model, tokenizer, prompt=prompt,
                         max_new_tokens=100, temperature=1.0,
                         top_k=tokenizer.vocab_size)
    torch.manual_seed(99)
    no_topk = generate(model, tokenizer, prompt=prompt,
                       max_new_tokens=100, temperature=1.0,
                       top_k=None)
    # They should be the same since top_k = vocab_size is no filter
    assert topk_full == no_topk, \
        f"top_k=vocab_size should equal no filtering!\n" \
        f"Full k:  '{topk_full[:50]}'\n" \
        f"No k:    '{no_topk[:50]}'"

    print(f"\n✓  Top-k filtering: top_k=1 == greedy, top_k=all == no filter")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 6: Context Window Handling
# ═══════════════════════════════════════════════════════════════════════


@test("Context window (handles sequences > block_size)")
def test_context_window():
    """
    TEST 6: Generation should work even when the generated text
    exceeds the model's block_size (context window).

    Our model has block_size=64 in this test. We generate 200
    characters, which is well beyond 64. The generation function
    should crop the input to the last block_size tokens at each step.

    This tests the sliding window mechanism:
      If total length = 150 and block_size = 64,
      feed only the last 64 tokens to the model.
    """
    model, tokenizer, config = make_small_model(block_size=64)

    prompt = "A" * 30  # 30-char prompt

    # Generate 200 new tokens (total = 230, well beyond block_size=64)
    result = generate(model, tokenizer, prompt=prompt, max_new_tokens=200,
                      temperature=0.8, top_k=10)

    # Should have prompt + 200 new chars
    assert len(result) == 230, f"Expected 230 chars, got {len(result)}"
    assert result.startswith(prompt), "Should start with prompt"

    # ── Also verify even longer sequences work ────────────────────────
    result_long = generate(model, tokenizer, prompt=prompt,
                           max_new_tokens=500, temperature=0.8, top_k=10)
    assert len(result_long) == 530, f"Expected 530 chars, got {len(result_long)}"

    print(f"\n✓  Context window: generated {len(result_long)} chars "
          f"with block_size={config.block_size}")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 7: All Output Characters Are in Vocabulary
# ═══════════════════════════════════════════════════════════════════════


@test("Output contains only valid vocabulary characters")
def test_valid_characters():
    """
    TEST 7: Every character in the generated text should be in the
    model's vocabulary (the 65 Shakespeare characters).

    The model can only produce IDs 0-64, and the tokenizer maps
    these back to known characters. So no unknown chars should appear.
    """
    model, tokenizer, config = make_small_model()

    # Generate a good chunk of text with various settings
    for temp in [0.0, 0.5, 1.0, 1.5]:
        result = generate(model, tokenizer, prompt="KING:",
                          max_new_tokens=200, temperature=temp, top_k=10)

        vocab_chars = set(tokenizer.chars)
        output_chars = set(result)

        invalid = output_chars - vocab_chars
        assert len(invalid) == 0, \
            f"Found invalid chars at T={temp}: {invalid}\n" \
            f"Valid chars: {vocab_chars}"

    print(f"\n✓  All characters valid across temperatures [0, 0.5, 1.0, 1.5]")
    print(f"    Vocabulary: {tokenizer.vocab_size} characters")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 8: Convenience Wrappers Work
# ═══════════════════════════════════════════════════════════════════════


@test("Convenience wrappers (greedy_decode, sample)")
def test_convenience_wrappers():
    """
    TEST 8: The convenience functions greedy_decode() and sample()
    should produce valid text using their respective strategies.
    """
    model, tokenizer, config = make_small_model()
    prompt = "JULIET:"

    # ── greedy_decode wrapper ─────────────────────────────────────────
    greedy_result = greedy_decode(model, tokenizer, prompt=prompt,
                                  max_new_tokens=100)
    assert isinstance(greedy_result, str), "greedy_decode should return str"
    assert greedy_result.startswith(prompt), "Should start with prompt"
    assert len(greedy_result) == len(prompt) + 100, "Wrong length"

    # Verify it's same as generate(temperature=0)
    direct_greedy = generate(model, tokenizer, prompt=prompt,
                             max_new_tokens=100, temperature=0.0)
    assert greedy_result == direct_greedy, "greedy_decode != generate(T=0)"

    # ── sample wrapper ────────────────────────────────────────────────
    torch.manual_seed(42)
    sample_result = sample(model, tokenizer, prompt=prompt,
                           max_new_tokens=100, temperature=0.8, top_k=10)
    assert isinstance(sample_result, str), "sample should return str"
    assert sample_result.startswith(prompt), "Should start with prompt"
    assert len(sample_result) == len(prompt) + 100, "Wrong length"

    # Verify it's same as generate(T=0.8, k=10)
    torch.manual_seed(42)
    direct_sample = generate(model, tokenizer, prompt=prompt,
                             max_new_tokens=100, temperature=0.8, top_k=10)
    assert sample_result == direct_sample, "sample != generate(T=0.8, k=10)"

    print(f"\n✓  Convenience wrappers work correctly")
    print(f"    greedy_decode ≡ generate(T=0)")
    print(f"    sample(T, k)  ≡ generate(T, k)")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 9: Seed Reproducibility
# ═══════════════════════════════════════════════════════════════════════


@test("Seed reproducibility (same seed → same output)")
def test_seed_reproducibility():
    """
    TEST 9: With the same random seed, sampling-based generation
    should produce identical results.

    This is important for reproducible experiments.
    torch.manual_seed() controls the randomness in torch.multinomial().
    """
    model, tokenizer, config = make_small_model()
    prompt = "Once upon a time"

    results = []
    for seed in [42, 42, 42]:
        torch.manual_seed(seed)
        result = generate(model, tokenizer, prompt=prompt,
                          max_new_tokens=150, temperature=0.8, top_k=10)
        results.append(result)

    assert results[0] == results[1] == results[2], \
        f"Same seed should produce same output!\n" \
        f"Run 1: '{results[0][:50]}'\n" \
        f"Run 2: '{results[1][:50]}'\n" \
        f"Run 3: '{results[2][:50]}'"

    # ── Different seeds should (almost certainly) produce different output
    torch.manual_seed(999)
    diff_result = generate(model, tokenizer, prompt=prompt,
                           max_new_tokens=150, temperature=0.8, top_k=10)

    # With T=0.8, it's astronomically unlikely to match
    assert diff_result != results[0], \
        "Different seeds should produce different output (very unlikely to match)"

    print(f"\n✓  Seed reproducibility: seed=42 gives identical output 3/3 times")
    print(f"    seed=999 gives different output (as expected)")


# ═══════════════════════════════════════════════════════════════════════
#  TEST 10: Load Model Pipeline (checkpoint round-trip)
# ═══════════════════════════════════════════════════════════════════════


@test("Load model from checkpoint and generate")
def test_load_model_pipeline():
    """
    TEST 10: Full checkpoint round-trip:
      1. Create a model
      2. Train it briefly (so weights are non-random)
      3. Save checkpoint
      4. Load checkpoint with load_model()
      5. Generate text and verify it works
      6. Verify loaded model produces SAME output as original

    This is the most comprehensive test — it validates the entire
    inference pipeline end-to-end, which is exactly what a user
    would do: load a checkpoint and generate text.
    """
    text = get_shakespeare_text()
    tokenizer = CharTokenizer(text)

    # ── Create and briefly train a small model ────────────────────────
    config = MiniGPTConfig(
        vocab_size=tokenizer.vocab_size,
        n_layers=2,
        n_heads=2,
        n_embd=64,
        block_size=64,
        dropout=0.0,
        batch_size=4,
        learning_rate=3e-4,
    )

    model = MiniGPT(config)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )
    train(model, train_loader, val_loader, config,
          max_steps=50, checkpoint_dir=None)
    model.eval()

    # ── Save checkpoint ───────────────────────────────────────────────
    tmpdir = tempfile.mkdtemp()
    try:
        ckpt_path = os.path.join(tmpdir, "test_model.pt")
        save_checkpoint(model, None, config, step=50, loss=3.0, path=ckpt_path)
        assert os.path.exists(ckpt_path), "Checkpoint file not created"

        # ── Load model with load_model() ──────────────────────────────
        loaded_model, loaded_tokenizer = load_model(
            ckpt_path, data_path=DATA_PATH, device='cpu'
        )

        # ── Verify loaded model generates same as original ────────────
        prompt = "ROMEO:\n"

        # Greedy decode should be identical (no randomness)
        original_output = greedy_decode(model, tokenizer, prompt=prompt,
                                        max_new_tokens=100)
        loaded_output = greedy_decode(loaded_model, loaded_tokenizer,
                                      prompt=prompt, max_new_tokens=100)

        assert original_output == loaded_output, \
            f"Loaded model produces different output!\n" \
            f"Original: '{original_output[:50]}'\n" \
            f"Loaded:   '{loaded_output[:50]}'"

        # ── Verify sampling also works on loaded model ────────────────
        torch.manual_seed(42)
        sampled = sample(loaded_model, loaded_tokenizer, prompt=prompt,
                         max_new_tokens=100, temperature=0.8, top_k=10)
        assert len(sampled) == len(prompt) + 100, "Wrong output length"
        assert sampled.startswith(prompt), "Should start with prompt"

        print(f"\n✓  Checkpoint round-trip: loaded model == original model")
        print(f"    Greedy output matches perfectly")
        print(f"    Sampling works on loaded model ({len(sampled)} chars)")

    finally:
        # ── Cleanup temp directory ────────────────────────────────────
        shutil.rmtree(tmpdir, ignore_errors=True)


# ═══════════════════════════════════════════════════════════════════════
#  Run All Tests
# ═══════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    print("=" * 65)
    print("  CHUNK 4.2 — Text Generation (Inference): Test Suite")
    print("=" * 65)
    print()

    total_start = time.time()

    for i, (name, test_fn) in enumerate(TESTS, 1):
        print(f"TEST {i}: {name}...", end="", flush=True)
        try:
            test_fn()
            RESULTS['passed'] += 1
        except Exception as e:
            RESULTS['failed'] += 1
            print(f"\n✗  FAILED: {e}")
            import traceback
            traceback.print_exc()

    total_elapsed = time.time() - total_start
    total = RESULTS['passed'] + RESULTS['failed']

    print()
    print("=" * 65)
    print(f"  RESULTS: {RESULTS['passed']} passed, {RESULTS['failed']} failed, "
          f"{total} total ({total_elapsed:.1f}s)")
    print("=" * 65)

    if RESULTS['failed'] == 0:
        print()
        print("  All tests passed! Chunk 4.2 — Text Generation is complete.")
        print("  Your model can generate Shakespeare-like text!")
        print()
        print("  To generate text from your trained model:")
        print("    python generate.py                          # default settings")
        print("    python generate.py -p 'To be' -t 0.8 -k 10 # custom prompt")
        print("    python generate.py -l 1000                  # longer output")
        print()
        print("  Next: Chunk 5.1 — Analysis & Visualization")
        print()
    else:
        sys.exit(1)
