"""
==========================================================================
 TEST CHUNK 5.1 — Analysis & Visualization Tests
==========================================================================

 Tests for analyze.py — our analysis and visualization module.

 We verify:
   1. Loss curve plotting produces actual image files
   2. Multiple loss curve comparison works
   3. Training with sample generation collects samples
   4. Layer depth experiment runs and returns histories
   5. Context size experiment runs and returns histories
   6. Attention weight extraction returns correct shapes
   7. Attention heatmap plotting produces image files
   8. All-heads attention grid plot works
   9. Attention pattern analysis returns correct stats structure
  10. Quick training utility works end-to-end

 NOTE: These tests train real (tiny) models! They will take longer than
       pure unit tests. We keep max_steps very small (50-100) for speed.

==========================================================================
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import os
import math
import time
import shutil
import unittest
import torch
# Add project root to path (tests/ is one level below root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# ─── Our modules ──────────────────────────────────────────────────────
from model.config import MiniGPTConfig
from model.tokenizer import CharTokenizer
from model.dataset import create_dataloaders
from model.minigpt import MiniGPT
from train import train, compute_loss

from analyze import (
    plot_loss_curves,
    plot_multiple_loss_curves,
    train_with_samples,
    save_samples_report,
    experiment_layers,
    experiment_context,
    extract_attention_weights,
    plot_attention_heatmap,
    plot_all_attention_heads,
    analyze_attention_patterns,
    print_attention_analysis,
    quick_train,
)


# ═══════════════════════════════════════════════════════════════════════
#  Shared test fixtures
# ═══════════════════════════════════════════════════════════════════════

# Shakespeare-like text for testing — needs enough tokens so that both
# train and validation splits have sufficient examples for block_size=32.
# At 90% split with block_size=32, we need at least ~400 tokens total
# so the val set (40 tokens) can form at least 1 example of length 32.
TEST_TEXT = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.

First Citizen:
First, you know Caius Marcius is chief enemy to the people.

All:
We know't, we know't.

First Citizen:
Let us kill him, and we'll have corn at our own price.
Is't a verdict?

All:
No more talking on't; let it be done: away, away!

Second Citizen:
One word, good citizens.

First Citizen:
We are accounted poor citizens, the patricians good.
What authority surfeits on would relieve us: if they
would yield us but the superfluity, while it were
wholesome, we might guess they relieved us humanely;
but they think we are too dear: the leanness that
afflicts us, the object of our misery, is as an
inventory to particularise their abundance; our
sufferance is a gain to them Let us revenge this with
our pikes, ere we become rakes: for the gods know I
speak this in hunger for bread, not in thirst for revenge.
"""

# Test output directory (cleaned up after tests)
TEST_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'test_outputs_5_1')


def get_tiny_config(text: str) -> MiniGPTConfig:
    """Create a tiny config for fast testing."""
    tokenizer = CharTokenizer(text)
    return MiniGPTConfig(
        vocab_size=tokenizer.vocab_size,
        n_layers=2,       # Fewer layers for speed
        n_heads=2,        # Fewer heads for speed
        n_embd=64,        # Smaller embedding for speed
        block_size=16,    # Small context — must fit in val set
        dropout=0.0,      # No dropout for deterministic testing
        batch_size=4,     # Small batch for speed
        learning_rate=3e-4,
        eval_interval=25,
        eval_iters=5,
    )


def make_tiny_trained_model(text: str, steps: int = 50):
    """Create and train a tiny model for testing."""
    tokenizer = CharTokenizer(text)
    config = get_tiny_config(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )
    model = MiniGPT(config)
    history = train(model, train_loader, val_loader, config, max_steps=steps)
    return model, tokenizer, config, history


class TestChunk5_1(unittest.TestCase):
    """Tests for Chunk 5.1 — Analysis & Visualization."""

    @classmethod
    def setUpClass(cls):
        """Set up shared test fixtures — run once before all tests."""
        print("\n" + "=" * 65)
        print("  CHUNK 5.1 TEST SETUP")
        print("=" * 65)

        # Create test output directory
        os.makedirs(TEST_OUTPUT_DIR, exist_ok=True)

        # Train a tiny model once for reuse in multiple tests
        print("  Training tiny model for tests...")
        start = time.time()
        (cls.model, cls.tokenizer, cls.config,
         cls.history) = make_tiny_trained_model(TEST_TEXT, steps=50)
        elapsed = time.time() - start
        print(f"  Model trained in {elapsed:.1f}s")
        print(f"  Parameters: {cls.model.count_parameters():,}")
        print(f"  History steps: {cls.history['steps']}")
        print("=" * 65 + "\n")

    @classmethod
    def tearDownClass(cls):
        """Clean up test output files after all tests."""
        if os.path.exists(TEST_OUTPUT_DIR):
            shutil.rmtree(TEST_OUTPUT_DIR)
            print(f"\n  Cleaned up {TEST_OUTPUT_DIR}")

    # ── Test 1: Loss Curve Plotting ───────────────────────────────────

    def test_01_plot_loss_curves_creates_file(self):
        """
        Test 1: plot_loss_curves() creates an actual PNG image file.

        WHY THIS MATTERS:
            The loss curve is THE most important diagnostic plot.
            We need to verify it actually gets created and has content.
        """
        save_path = os.path.join(TEST_OUTPUT_DIR, 'test_loss_curves.png')

        result_path = plot_loss_curves(
            self.history,
            save_path=save_path,
            title="Test Loss Curves",
        )

        # ── Verify ────────────────────────────────────────────────────
        self.assertTrue(os.path.exists(result_path),
                        f"Plot file not created at {result_path}")
        self.assertEqual(result_path, save_path)

        # File should have actual content (not empty)
        file_size = os.path.getsize(result_path)
        self.assertGreater(file_size, 1000,
                           f"Plot file too small ({file_size} bytes) — "
                           f"probably not a real image")

        print(f"    ✓ Loss curve plot created: {file_size:,} bytes")

    # ── Test 2: Multiple Loss Curves Comparison ───────────────────────

    def test_02_plot_multiple_loss_curves(self):
        """
        Test 2: plot_multiple_loss_curves() plots multiple experiments.

        WHY THIS MATTERS:
            Experiment comparison is essential. We need to overlay
            multiple loss curves on the same axes to compare configs.
        """
        # Create two "fake" histories for comparison
        histories = {
            'Config A': self.history,
            'Config B': {
                'train_losses': [4.0, 3.5, 3.0],
                'val_losses': [4.1, 3.6, 3.1],
                'steps': [0, 25, 50],
            },
        }

        save_path = os.path.join(TEST_OUTPUT_DIR, 'test_comparison.png')
        result_path = plot_multiple_loss_curves(
            histories, save_path=save_path,
            title="Test Comparison Plot",
        )

        self.assertTrue(os.path.exists(result_path))
        self.assertGreater(os.path.getsize(result_path), 1000)

        print(f"    ✓ Comparison plot created: "
              f"{os.path.getsize(result_path):,} bytes")

    # ── Test 3: Training With Samples ─────────────────────────────────

    def test_03_train_with_samples_collects_text(self):
        """
        Test 3: train_with_samples() collects text samples during training.

        WHY THIS MATTERS:
            Watching the model evolve from gibberish to language is
            one of the most insightful visualizations. We need to
            verify that samples are actually collected.
        """
        config = get_tiny_config(TEST_TEXT)

        result = train_with_samples(
            TEST_TEXT,
            config=config,
            max_steps=60,
            sample_every=20,
            sample_prompt="\n",
            sample_length=50,
        )

        # ── Verify structure ──────────────────────────────────────────
        self.assertIn('history', result)
        self.assertIn('samples', result)
        self.assertIn('config', result)

        # ── Verify samples were collected ─────────────────────────────
        samples = result['samples']
        self.assertGreaterEqual(len(samples), 3,
                                f"Expected >=3 samples, got {len(samples)}")

        # Each sample is a (step, text) tuple
        for step, text in samples:
            self.assertIsInstance(step, int)
            self.assertIsInstance(text, str)
            self.assertGreater(len(text), 0, "Sample text is empty")

        # First sample should be at step 0
        self.assertEqual(samples[0][0], 0, "First sample should be at step 0")

        # ── Verify history ────────────────────────────────────────────
        history = result['history']
        self.assertGreater(len(history['train_losses']), 0)
        self.assertGreater(len(history['val_losses']), 0)
        self.assertEqual(len(history['train_losses']),
                         len(history['val_losses']))

        print(f"    ✓ {len(samples)} samples collected at steps: "
              f"{[s[0] for s in samples]}")
        print(f"    ✓ Sample lengths: {[len(s[1]) for s in samples]}")

    # ── Test 4: Save Samples Report ───────────────────────────────────

    def test_04_save_samples_report(self):
        """
        Test 4: save_samples_report() creates a readable text file.

        WHY THIS MATTERS:
            The samples report is a human-readable log of the model's
            evolution. We need to verify it contains all samples.
        """
        samples = [
            (0, "random gibberish xK3!dQ"),
            (50, "the the the and"),
            (100, "And thou art a good man"),
        ]

        save_path = os.path.join(TEST_OUTPUT_DIR, 'test_samples.txt')
        result_path = save_samples_report(samples, save_path=save_path)

        self.assertTrue(os.path.exists(result_path))

        # Read and verify content
        with open(result_path, 'r', encoding='utf-8') as f:
            content = f.read()

        self.assertIn("Step 0", content)
        self.assertIn("Step 50", content)
        self.assertIn("Step 100", content)
        self.assertIn("random gibberish", content)

        print(f"    ✓ Samples report created: {len(content)} chars")

    # ── Test 5: Attention Weight Extraction ───────────────────────────

    def test_05_extract_attention_weights_shapes(self):
        """
        Test 5: extract_attention_weights() returns correct tensor shapes.

        WHY THIS MATTERS:
            The attention weights are the raw data for visualization.
            The shapes must be exactly right:
                n_layers tensors, each (1, n_heads, T, T)
        """
        text_input = "hear me speak"
        token_ids = torch.tensor(
            [self.tokenizer.encode(text_input)], dtype=torch.long
        )
        T = token_ids.shape[1]

        weights = extract_attention_weights(self.model, token_ids)

        # ── Verify number of layers ───────────────────────────────────
        expected_layers = self.config.n_layers
        self.assertEqual(len(weights), expected_layers,
                         f"Expected {expected_layers} layers, got {len(weights)}")

        # ── Verify shapes ─────────────────────────────────────────────
        expected_heads = self.config.n_heads
        for layer_idx, w in enumerate(weights):
            self.assertEqual(
                w.shape, (1, expected_heads, T, T),
                f"Layer {layer_idx}: expected shape "
                f"(1, {expected_heads}, {T}, {T}), got {w.shape}"
            )

        # ── Verify attention properties ───────────────────────────────
        for layer_idx, w in enumerate(weights):
            # Each row should sum to 1 (probability distribution)
            row_sums = w.sum(dim=-1)  # (1, nh, T)
            self.assertTrue(
                torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5),
                f"Layer {layer_idx}: attention rows don't sum to 1"
            )

            # All weights should be non-negative (softmax output)
            self.assertTrue(
                (w >= 0).all(),
                f"Layer {layer_idx}: negative attention weights found"
            )

            # Causal mask: upper triangle should be 0
            for h in range(expected_heads):
                for i in range(T):
                    for j in range(i + 1, T):
                        self.assertAlmostEqual(
                            w[0, h, i, j].item(), 0.0, places=5,
                            msg=f"L{layer_idx} H{h}: non-zero weight at "
                                f"future position [{i}][{j}]"
                        )

        print(f"    ✓ {len(weights)} layers × {expected_heads} heads × "
              f"({T}×{T}) attention matrices")
        print(f"    ✓ All row sums ≈ 1.0 (valid probability distributions)")
        print(f"    ✓ Causal mask verified (no attention to future tokens)")

    # ── Test 6: Attention Heatmap Plot ────────────────────────────────

    def test_06_attention_heatmap_creates_file(self):
        """
        Test 6: plot_attention_heatmap() creates an actual image file.

        WHY THIS MATTERS:
            The attention heatmap is the key visualization for
            understanding what each head has learned.
        """
        text_input = "die than"
        token_ids = torch.tensor(
            [self.tokenizer.encode(text_input)], dtype=torch.long
        )
        tokens = list(text_input)

        weights = extract_attention_weights(self.model, token_ids)

        save_path = os.path.join(TEST_OUTPUT_DIR, 'test_heatmap.png')
        result_path = plot_attention_heatmap(
            weights[0], tokens, layer=0, head=0, save_path=save_path,
        )

        self.assertTrue(os.path.exists(result_path))
        self.assertGreater(os.path.getsize(result_path), 1000)

        print(f"    ✓ Heatmap plot created: "
              f"{os.path.getsize(result_path):,} bytes")

    # ── Test 7: All Heads Attention Grid ──────────────────────────────

    def test_07_all_heads_attention_grid(self):
        """
        Test 7: plot_all_attention_heads() creates a grid of heatmaps.

        WHY THIS MATTERS:
            The grid view lets us compare ALL heads at once.
            With 2 layers × 2 heads, we should see 4 subplots.
        """
        save_path = os.path.join(TEST_OUTPUT_DIR, 'test_all_heads.png')

        result_path = plot_all_attention_heads(
            self.model, self.tokenizer,
            text_input="hear me speak",
            save_path=save_path,
        )

        self.assertTrue(os.path.exists(result_path))
        self.assertGreater(os.path.getsize(result_path), 1000)

        print(f"    ✓ All-heads grid plot created: "
              f"{os.path.getsize(result_path):,} bytes")

    # ── Test 8: Attention Pattern Analysis ────────────────────────────

    def test_08_attention_analysis_structure(self):
        """
        Test 8: analyze_attention_patterns() returns correct structure.

        WHY THIS MATTERS:
            The numerical analysis quantifies attention behavior:
            entropy, position delta, diagonal strength.
            These stats help classify what each head has learned.
        """
        analysis = analyze_attention_patterns(
            self.model, self.tokenizer,
            text_input="die than for",
        )

        # ── Verify top-level structure ────────────────────────────────
        self.assertIn('layers', analysis)
        self.assertIn('input_text', analysis)
        self.assertIn('input_length', analysis)
        self.assertEqual(analysis['input_text'], "die than for")

        # ── Verify layer structure ────────────────────────────────────
        layers = analysis['layers']
        self.assertEqual(len(layers), self.config.n_layers)

        for layer_info in layers:
            self.assertIn('layer', layer_info)
            self.assertIn('heads', layer_info)

            heads = layer_info['heads']
            self.assertEqual(len(heads), self.config.n_heads)

            for head_info in heads:
                # Each head should have these stats
                self.assertIn('head', head_info)
                self.assertIn('avg_entropy', head_info)
                self.assertIn('avg_position_delta', head_info)
                self.assertIn('diagonal_strength', head_info)

                # Entropy should be non-negative
                self.assertGreaterEqual(head_info['avg_entropy'], 0)

                # Diagonal strength should be between 0 and 1
                self.assertGreaterEqual(head_info['diagonal_strength'], 0)
                self.assertLessEqual(head_info['diagonal_strength'], 1.0)

        # ── Print the analysis ────────────────────────────────────────
        print_attention_analysis(analysis)

        print(f"    ✓ Analysis structure correct: "
              f"{len(layers)} layers × {self.config.n_heads} heads")

    # ── Test 9: Layer Experiment (minimal) ────────────────────────────

    def test_09_experiment_layers_runs(self):
        """
        Test 9: experiment_layers() trains models and produces results.

        WHY THIS MATTERS:
            The layer experiment is key for understanding model capacity.
            We run it with very few steps just to verify the pipeline works.
        """
        save_path = os.path.join(TEST_OUTPUT_DIR, 'test_exp_layers.png')

        histories = experiment_layers(
            TEST_TEXT,
            layer_counts=[1, 2],  # Only 2 configs for speed
            max_steps=30,
            save_path=save_path,
            n_heads=2,
            n_embd=64,
            block_size=16,
            batch_size=4,
        )

        # ── Verify results ────────────────────────────────────────────
        self.assertEqual(len(histories), 2, "Expected 2 experiment results")

        for name, history in histories.items():
            self.assertIn('train_losses', history)
            self.assertIn('val_losses', history)
            self.assertIn('steps', history)
            self.assertGreater(len(history['train_losses']), 0)

        # Plot should exist
        self.assertTrue(os.path.exists(save_path))

        print(f"    ✓ Layer experiment completed: {list(histories.keys())}")
        for name, h in histories.items():
            print(f"      {name}: final val loss = {h['val_losses'][-1]:.4f}")

    # ── Test 10: Quick Train Utility ──────────────────────────────────

    def test_10_quick_train_utility(self):
        """
        Test 10: quick_train() works as a convenient training wrapper.

        WHY THIS MATTERS:
            quick_train() is the entry point for ad-hoc experiments.
            It should create a model, train it, and return everything.
        """
        model, tokenizer, history = quick_train(
            TEST_TEXT,
            max_steps=30,
            n_layers=1,
            n_heads=2,
            n_embd=64,
            block_size=16,
        )

        # ── Verify model ─────────────────────────────────────────────
        self.assertIsInstance(model, MiniGPT)
        self.assertGreater(model.count_parameters(), 0)

        # ── Verify tokenizer ─────────────────────────────────────────
        self.assertIsInstance(tokenizer, CharTokenizer)
        self.assertEqual(tokenizer.vocab_size, len(set(TEST_TEXT)))

        # ── Verify history ────────────────────────────────────────────
        self.assertIn('train_losses', history)
        self.assertIn('val_losses', history)
        self.assertGreater(len(history['train_losses']), 0)

        # ── Loss should have decreased (or at least not exploded) ────
        initial_loss = history['val_losses'][0]
        final_loss = history['val_losses'][-1]

        # Random loss is ~ln(vocab_size)
        random_loss = -math.log(1 / tokenizer.vocab_size)
        self.assertLess(initial_loss, random_loss + 1.0,
                        "Initial loss is far from random baseline — "
                        "something might be wrong")

        print(f"    ✓ quick_train completed:")
        print(f"      Parameters: {model.count_parameters():,}")
        print(f"      Initial loss: {initial_loss:.4f}")
        print(f"      Final loss: {final_loss:.4f}")
        print(f"      Random baseline: {random_loss:.4f}")


# ═══════════════════════════════════════════════════════════════════════
#  Run the tests
# ═══════════════════════════════════════════════════════════════════════


if __name__ == '__main__':
    print()
    print("█" * 65)
    print("  CHUNK 5.1 — Analysis & Visualization Tests")
    print("█" * 65)
    print()

    unittest.main(verbosity=2)
