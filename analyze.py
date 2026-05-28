"""
==========================================================================
 CHUNK 5.1 — analyze.py — Analysis & Visualization
==========================================================================

THIS IS WHERE WE BECOME SCIENTISTS!

    We've built the model (Chunks 1-3), trained it (Chunk 4), and can
    generate text (Chunk 4.2). Now we step back and OBSERVE:

        - How did training progress? (loss curves)
        - What does the model produce at different training stages?
        - How do hyperparameters affect learning? (layers, context)
        - What patterns has each attention head learned?

    This is the "understanding" phase — we're not building new things,
    we're analyzing what we've already built.

THE FIVE EXPERIMENTS WE'LL RUN:

    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │  Experiment 1: LOSS CURVES                                      │
    │    Plot training vs validation loss over time.                   │
    │    - Does the model converge?                                   │
    │    - Is it overfitting? (train ↓ but val ↑ = overfitting)       │
    │    - How fast does it learn?                                    │
    │                                                                 │
    │  Experiment 2: SAMPLE TEXT THROUGH TRAINING                     │
    │    Generate text at step 0, 100, 500, 1000, ...                 │
    │    Watch the model evolve from gibberish to Shakespeare!        │
    │    - Step 0:    "jK!3#dQ.xN..."     (random garbage)           │
    │    - Step 100:  "the the the..."    (common chars/words)        │
    │    - Step 500:  "And thou art..."    (grammar forming)          │
    │    - Step 2000: "What light through yonder..." (coherent!)      │
    │                                                                 │
    │  Experiment 3: LAYER DEPTH                                      │
    │    Train models with 2, 4, 8 layers — what changes?             │
    │    - Fewer layers → faster training, less capacity              │
    │    - More layers  → can learn deeper patterns, slower           │
    │    - Diminishing returns: 8 layers ≠ 2× better than 4          │
    │                                                                 │
    │  Experiment 4: CONTEXT SIZE                                     │
    │    Train with block_size=32, 64, 128 — what changes?            │
    │    - Small context → faster but can't "see" far back            │
    │    - Large context → slower but captures long-range patterns    │
    │                                                                 │
    │  Experiment 5: ATTENTION PATTERNS                               │
    │    Visualize which tokens attend to which other tokens.         │
    │    - Some heads learn grammar (nouns → verbs)                   │
    │    - Some heads learn position (attend to recent tokens)        │
    │    - Each head specializes in different patterns!               │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘

WHAT WE LEARN FROM THESE EXPERIMENTS:

    1. LOSS CURVES tell us: "Is training working? When to stop?"
    2. TEXT SAMPLES tell us: "What has the model actually learned?"
    3. LAYER EXPERIMENT tells us: "How deep should a model be?"
    4. CONTEXT EXPERIMENT tells us: "How much history matters?"
    5. ATTENTION ANALYSIS tells us: "What is the model looking at?"

    These are the EXACT questions real ML engineers ask!

==========================================================================
"""

import os
import sys
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Matplotlib — the Python plotting library ────────────────────────
# We use the 'Agg' backend because:
#   - It renders to files (PNG, PDF) without needing a display
#   - Works on servers and in CI/CD (no GUI required)
#   - Perfect for our use case: save plots to disk
#
# If you want interactive plots in a Jupyter notebook, use '%matplotlib inline'
# instead of the Agg backend.
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend — render to file only
import matplotlib.pyplot as plt

from model.config import MiniGPTConfig
from model.tokenizer import CharTokenizer
from model.dataset import create_dataloaders
from model.minigpt import MiniGPT
from train import train, compute_loss, estimate_loss
from generate import generate


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 1: Plot Loss Curves
# ═══════════════════════════════════════════════════════════════════════
#
#  THE MOST IMPORTANT PLOT IN DEEP LEARNING:
#
#    Loss vs. Training Steps
#
#    ┌──────────────────────────────────────────────────┐
#    │  loss ▲                                          │
#    │  4.0  │ ○ ← random (ln(65) ≈ 4.17)             │
#    │       │  ╲                                       │
#    │  3.0  │   ╲ train loss                           │
#    │       │    ╲                                     │
#    │  2.0  │     ╲────────── val loss                 │
#    │       │      ╲──────────────────                 │
#    │  1.5  │       ──────────────────  ← converged    │
#    │       │                                          │
#    │  1.0  │                                          │
#    │       └──────────────────────────────► steps     │
#    │         0    500   1000  1500  2000              │
#    └──────────────────────────────────────────────────┘
#
#  WHAT TO LOOK FOR:
#
#    1. HEALTHY TRAINING:
#       - Both curves go down together
#       - Val loss tracks close to train loss
#       - Curves flatten = model has learned what it can
#
#    2. OVERFITTING (bad):
#       - Train loss keeps going down
#       - Val loss starts going UP
#       - Gap between curves grows
#       - Model is memorizing, not generalizing!
#
#    3. UNDERFITTING (also bad):
#       - Both losses stay high
#       - Model hasn't learned much
#       - Need more capacity (layers, embedding size) or more training
#
# ═══════════════════════════════════════════════════════════════════════


def plot_loss_curves(
    history: dict,
    save_path: str = None,
    title: str = "Training & Validation Loss",
) -> str:
    """
    Plot training and validation loss curves from a training history.

    This creates the single most important visualization in deep learning:
    how the loss changes over time for both training and validation data.

    Args:
        history: Dict returned by train() with keys:
                 'steps'        → list of step numbers
                 'train_losses' → list of corresponding training losses
                 'val_losses'   → list of corresponding validation losses
                 (May also have 'best_val_loss', 'best_step')
        save_path: Where to save the plot image. If None, saves to
                   'outputs/loss_curves.png'.
        title:     Plot title.

    Returns:
        str: Path to the saved plot file.

    THE ANATOMY OF OUR PLOT:

        ┌───────────────────────────────────────────────────────────┐
        │  Title: "Training & Validation Loss"                      │
        │                                                           │
        │  y-axis: Loss value (cross-entropy, lower = better)       │
        │  x-axis: Training step number                             │
        │                                                           │
        │  Blue line:   Training loss                               │
        │  Orange line: Validation loss                             │
        │  Star:        Best validation loss                        │
        │  Dashed line: Random guessing baseline (ln(65) ≈ 4.17)   │
        │                                                           │
        │  Grid + legend for readability                            │
        └───────────────────────────────────────────────────────────┘
    """
    # ─── Set up save path ─────────────────────────────────────────────
    if save_path is None:
        os.makedirs('outputs', exist_ok=True)
        save_path = os.path.join('outputs', 'loss_curves.png')
    else:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

    # ─── Extract data ─────────────────────────────────────────────────
    steps = history['steps']
    train_losses = history['train_losses']
    val_losses = history['val_losses']

    # ─── Create the figure ────────────────────────────────────────────
    #
    # fig, ax = plt.subplots() creates:
    #   fig: the overall figure/canvas
    #   ax:  the axes (where we actually draw)
    #
    # figsize=(10, 6) = 10 inches wide, 6 inches tall
    # This gives a nice widescreen aspect ratio.
    #
    fig, ax = plt.subplots(figsize=(10, 6))

    # ─── Plot the loss curves ─────────────────────────────────────────
    #
    # '-o' means: solid line (-) with circle markers (o)
    # markersize=4: small dots at each measurement point
    # alpha=0.8: slight transparency so lines don't overlap harshly
    #
    ax.plot(steps, train_losses, '-o', label='Train Loss',
            color='#2196F3', markersize=4, alpha=0.8, linewidth=2)
    ax.plot(steps, val_losses, '-o', label='Validation Loss',
            color='#FF9800', markersize=4, alpha=0.8, linewidth=2)

    # ─── Mark the best validation loss ────────────────────────────────
    if 'best_val_loss' in history and 'best_step' in history:
        ax.plot(history['best_step'], history['best_val_loss'],
                '*', color='#4CAF50', markersize=15, zorder=5,
                label=f"Best val loss: {history['best_val_loss']:.4f} "
                      f"(step {history['best_step']})")

    # ─── Add random guessing baseline ─────────────────────────────────
    #
    # At step 0, a random model assigns equal probability to all 65 chars.
    # Cross-entropy of uniform distribution = -ln(1/65) ≈ 4.17
    # Our model should quickly beat this baseline!
    #
    random_loss = -math.log(1 / 65)
    ax.axhline(y=random_loss, color='red', linestyle='--', alpha=0.5,
               label=f'Random baseline: {random_loss:.2f}')

    # ─── Formatting ───────────────────────────────────────────────────
    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel('Loss (Cross-Entropy)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)

    # ─── Set reasonable y-axis limits ─────────────────────────────────
    # Start from 0 or slightly below the minimum loss
    all_losses = train_losses + val_losses
    min_loss = min(all_losses) if all_losses else 0
    max_loss = max(all_losses) if all_losses else 5
    padding = (max_loss - min_loss) * 0.1
    ax.set_ylim(max(0, min_loss - padding), max_loss + padding)

    # ─── Save ─────────────────────────────────────────────────────────
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)  # Free memory — important when making many plots!

    print(f"  Loss curve saved to: {save_path}")
    return save_path


def plot_multiple_loss_curves(
    histories: dict,
    save_path: str = None,
    title: str = "Experiment Comparison",
    ylabel: str = "Validation Loss",
    use_val: bool = True,
) -> str:
    """
    Plot multiple experiments' loss curves on the same axes.

    This is essential for comparing experiments:
        - "Does 4 layers beat 2 layers?"
        - "Is block_size=128 better than 64?"

    Args:
        histories: Dict mapping experiment_name → history dict.
                   e.g. {'2 layers': history_2, '4 layers': history_4}
        save_path: Where to save the plot.
        title:     Plot title.
        ylabel:    Y-axis label.
        use_val:   If True, plot val_losses. If False, plot train_losses.

    Returns:
        str: Path to the saved plot file.

    EXAMPLE COMPARISON PLOT:

        ┌──────────────────────────────────────────────┐
        │  val_loss ▲                                  │
        │  4.0      │  2 layers ──╲                    │
        │           │  4 layers ──╲╲                   │
        │  3.0      │  8 layers ──╲╲╲                  │
        │           │              ╲╲╲                 │
        │  2.0      │               ╲╲───── 2 layers   │
        │           │                ╲────── 4 layers   │
        │  1.5      │                 ───── 8 layers    │
        │           └─────────────────────► steps       │
        └──────────────────────────────────────────────┘

        We can immediately see: 8 layers reaches the lowest loss,
        but the improvement from 4→8 is smaller than 2→4.
    """
    if save_path is None:
        os.makedirs('outputs', exist_ok=True)
        save_path = os.path.join('outputs', 'comparison.png')
    else:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    # ─── Color palette for up to 6 experiments ────────────────────────
    colors = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63', '#9C27B0', '#00BCD4']

    for i, (name, history) in enumerate(histories.items()):
        steps = history['steps']
        losses = history['val_losses'] if use_val else history['train_losses']
        color = colors[i % len(colors)]

        ax.plot(steps, losses, '-o', label=name,
                color=color, markersize=3, alpha=0.8, linewidth=2)

    # ─── Random baseline ─────────────────────────────────────────────
    random_loss = -math.log(1 / 65)
    ax.axhline(y=random_loss, color='red', linestyle='--', alpha=0.4,
               label=f'Random: {random_loss:.2f}')

    ax.set_xlabel('Training Step', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"  Comparison plot saved to: {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 2: Generate Sample Text During Training
# ═══════════════════════════════════════════════════════════════════════
#
#  THE IDEA:
#
#    Numbers (loss values) tell us the model is learning, but they
#    don't tell us WHAT it's learning. By generating text at different
#    training stages, we can watch the model evolve:
#
#    Step 0:   "xK3!.dQ\n#Nw8"          → random character soup
#    Step 50:  "th t e  an the "         → learned spaces + common letters
#    Step 200: "the the the and the"     → common words, but repetitive
#    Step 500: "And thou art a fool"     → grammar emerging!
#    Step 2000: "What light through..."  → coherent Shakespeare-like text
#
#    This is one of the most satisfying things in ML — watching a model
#    go from completely random to generating recognizable language.
#
# ═══════════════════════════════════════════════════════════════════════


def train_with_samples(
    text: str,
    config: MiniGPTConfig = None,
    max_steps: int = 500,
    sample_every: int = 100,
    sample_prompt: str = "\n",
    sample_length: int = 200,
) -> dict:
    """
    Train a model and generate sample text at regular intervals.

    This is a wrapper around train() that pauses periodically to
    generate text, showing how the model's output evolves.

    Args:
        text:           Full training text (e.g., Shakespeare).
        config:         MiniGPTConfig. If None, uses sensible defaults.
        max_steps:      Total training steps.
        sample_every:   Generate a sample every N steps.
        sample_prompt:  The prompt to use for generation.
        sample_length:  How many characters to generate per sample.

    Returns:
        dict with:
            'history':  Training history (from train())
            'samples':  List of (step, generated_text) tuples
            'config':   The config used

    HOW IT WORKS:

        We train in chunks of `sample_every` steps:

        ┌──────────────────────────────────────────────────────────┐
        │  1. Create model and tokenizer                           │
        │  2. Generate sample at step 0 (random model)             │
        │  3. Train for sample_every steps                         │
        │  4. Generate sample                                      │
        │  5. Repeat 3-4 until max_steps                           │
        │  6. Return all samples + training history                │
        └──────────────────────────────────────────────────────────┘

        Because we do our own training loop here (not using train()),
        we can pause at any point to generate text.
    """
    # ─── Setup ────────────────────────────────────────────────────────
    if config is None:
        config = MiniGPTConfig(
            vocab_size=65, n_layers=4, n_heads=4, n_embd=256,
            block_size=128, dropout=0.1, batch_size=32,
            learning_rate=3e-4, eval_interval=100, eval_iters=10,
        )

    # Create tokenizer from text
    tokenizer = CharTokenizer(text)
    config.vocab_size = tokenizer.vocab_size

    # Create data loaders
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    # Create model
    model = MiniGPT(config)
    model.train()

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=0.01
    )

    # ─── Storage ──────────────────────────────────────────────────────
    samples = []
    history = {
        'train_losses': [], 'val_losses': [], 'steps': [],
    }

    # ─── Generate initial sample (random model) ──────────────────────
    model.eval()
    with torch.no_grad():
        initial_text = generate(
            model, tokenizer, prompt=sample_prompt,
            max_new_tokens=sample_length, temperature=0.8
        )
    samples.append((0, initial_text))
    model.train()

    # Initial loss
    init_losses = estimate_loss(model, train_loader, val_loader, eval_iters=10)
    history['train_losses'].append(init_losses['train'])
    history['val_losses'].append(init_losses['val'])
    history['steps'].append(0)

    print(f"\n{'='*65}")
    print(f"  TRAINING WITH SAMPLE GENERATION")
    print(f"  Steps: {max_steps} | Sample every: {sample_every} steps")
    print(f"{'='*65}\n")

    print(f"  [Step 0] Loss: {init_losses['val']:.4f}")
    print(f"  Sample: {repr(initial_text[:80])}...")
    print()

    # ─── Training loop with periodic sampling ─────────────────────────
    global_step = 0
    train_iter = iter(train_loader)
    best_val_loss = float('inf')

    while global_step < max_steps:
        # Train one step
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        logits = model(x)
        loss = compute_loss(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        global_step += 1

        # ── Periodic evaluation and sampling ──────────────────────────
        if global_step % sample_every == 0 or global_step == max_steps:
            # Evaluate
            losses = estimate_loss(model, train_loader, val_loader, eval_iters=10)
            history['train_losses'].append(losses['train'])
            history['val_losses'].append(losses['val'])
            history['steps'].append(global_step)

            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']

            # Generate sample
            model.eval()
            with torch.no_grad():
                sample_text = generate(
                    model, tokenizer, prompt=sample_prompt,
                    max_new_tokens=sample_length, temperature=0.8
                )
            samples.append((global_step, sample_text))
            model.train()

            print(f"  [Step {global_step}] Train: {losses['train']:.4f} | "
                  f"Val: {losses['val']:.4f}")
            print(f"  Sample: {repr(sample_text[:80])}...")
            print()

    print(f"{'='*65}")
    print(f"  DONE. {len(samples)} samples collected.")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"{'='*65}\n")

    history['best_val_loss'] = best_val_loss
    history['best_step'] = history['steps'][
        history['val_losses'].index(min(history['val_losses']))
    ]

    return {
        'history': history,
        'samples': samples,
        'config': config,
    }


def save_samples_report(
    samples: list,
    save_path: str = None,
) -> str:
    """
    Save the text samples from training to a readable text file.

    Args:
        samples: List of (step, generated_text) tuples.
        save_path: Where to save. Defaults to 'outputs/training_samples.txt'.

    Returns:
        str: Path to the saved file.

    The output file looks like:

        ════════════════════════════════════
        Step 0 — Random Model
        ════════════════════════════════════
        xK3!.dQ\n#Nw8zP...

        ════════════════════════════════════
        Step 100 — Early Training
        ════════════════════════════════════
        the the the and...
    """
    if save_path is None:
        os.makedirs('outputs', exist_ok=True)
        save_path = os.path.join('outputs', 'training_samples.txt')
    else:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("=" * 65 + "\n")
        f.write("  TEXT SAMPLES DURING TRAINING\n")
        f.write("  Watch the model evolve from gibberish to Shakespeare!\n")
        f.write("=" * 65 + "\n\n")

        for step, text in samples:
            f.write(f"{'─'*65}\n")
            f.write(f"  Step {step}\n")
            f.write(f"{'─'*65}\n")
            f.write(text + "\n\n")

    print(f"  Samples report saved to: {save_path}")
    return save_path


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 3: Layer Depth Experiment
# ═══════════════════════════════════════════════════════════════════════
#
#  THE QUESTION: How does the NUMBER OF LAYERS affect learning?
#
#    Each TransformerBlock is a "processing step":
#      - Attention: gather info from other tokens
#      - FFN: process that info
#
#    More layers = more processing steps = can learn deeper patterns.
#    But also: more parameters, slower training, risk of overfitting.
#
#    THE TRADE-OFF:
#
#    ┌────────────────────────────────┬────────────────────────────────┐
#    │  Fewer layers (2)             │  More layers (8)               │
#    ├────────────────────────────────┼────────────────────────────────┤
#    │  ✅ Faster per step           │  ✅ More expressive power      │
#    │  ✅ Fewer parameters          │  ✅ Can learn deeper patterns  │
#    │  ✅ Less overfitting risk     │  ❌ Slower per step            │
#    │  ❌ Limited capacity          │  ❌ More parameters            │
#    │  ❌ Can't learn complex       │  ❌ May overfit on small data  │
#    │     patterns                  │                                │
#    └────────────────────────────────┴────────────────────────────────┘
#
# ═══════════════════════════════════════════════════════════════════════


def experiment_layers(
    text: str,
    layer_counts: list = None,
    max_steps: int = 300,
    save_path: str = None,
    n_heads: int = 4,
    n_embd: int = 256,
    block_size: int = 128,
    batch_size: int = 32,
) -> dict:
    """
    Compare models with different numbers of transformer layers.

    Trains multiple models (one per layer count) and plots their
    validation loss curves side by side.

    Args:
        text:         Training text (Shakespeare).
        layer_counts: List of layer counts to try. Default: [2, 4, 8].
        max_steps:    Steps per experiment (keep small — CPU is slow!).
        save_path:    Where to save the comparison plot.

    Returns:
        dict mapping layer_count → training history

    WHAT TO EXPECT:

        - 2 layers: fast training, but higher final loss (limited capacity)
        - 4 layers: good balance (our default)
        - 8 layers: lowest loss eventually, but slower per step and
                    might not see the benefit in only 300 steps
    """
    if layer_counts is None:
        layer_counts = [2, 4, 8]

    if save_path is None:
        os.makedirs('outputs', exist_ok=True)
        save_path = os.path.join('outputs', 'experiment_layers.png')

    # ─── Create tokenizer once (same vocabulary for all experiments) ──
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    histories = {}

    print(f"\n{'='*65}")
    print(f"  LAYER DEPTH EXPERIMENT")
    print(f"  Comparing: {layer_counts} layers")
    print(f"  Steps per experiment: {max_steps}")
    print(f"{'='*65}\n")

    for n_layers in layer_counts:
        print(f"  ── Training with {n_layers} layers ─────────────────────")

        # Create config with this layer count
        config = MiniGPTConfig(
            vocab_size=tokenizer.vocab_size,
            n_layers=n_layers,
            n_heads=n_heads,
            n_embd=n_embd,
            block_size=block_size,
            dropout=0.1,
            batch_size=batch_size,
            learning_rate=3e-4,
            eval_interval=50,
            eval_iters=10,
        )

        # Create data loaders (fresh for each experiment)
        train_loader, val_loader = create_dataloaders(
            data, config.block_size, config.batch_size
        )

        # Create and train model
        model = MiniGPT(config)
        params = model.count_parameters()
        print(f"     Parameters: {params:,}")

        history = train(model, train_loader, val_loader, config,
                        max_steps=max_steps)
        histories[f'{n_layers} layers ({params/1e6:.1f}M)'] = history

        print()

    # ─── Plot comparison ──────────────────────────────────────────────
    plot_multiple_loss_curves(
        histories,
        save_path=save_path,
        title="Layer Depth Experiment: Validation Loss",
        ylabel="Validation Loss (lower = better)",
    )

    # ─── Summary ──────────────────────────────────────────────────────
    print(f"\n  {'─'*55}")
    print(f"  {'Experiment':<30} {'Final Val Loss':>15}")
    print(f"  {'─'*55}")
    for name, h in histories.items():
        final_val = h['val_losses'][-1]
        print(f"  {name:<30} {final_val:>15.4f}")
    print(f"  {'─'*55}\n")

    return histories


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 4: Context Size Experiment
# ═══════════════════════════════════════════════════════════════════════
#
#  THE QUESTION: How does CONTEXT SIZE (block_size) affect learning?
#
#    block_size = how many past tokens the model can "see" at once.
#
#    When predicting the next character in:
#      "To be or not to be, that is the question."
#
#    block_size=8:  model sees "question"       (just the recent word)
#    block_size=32: model sees "that is the question"  (recent phrase)
#    block_size=128: model sees the entire sentence    (full context)
#
#    Larger context → more information → better predictions (usually)
#    But also: quadratic attention cost → O(T²) for sequence length T
#
#    That's why real LLMs invest heavily in efficient attention:
#      - GPT-2: block_size=1024
#      - GPT-3: block_size=2048
#      - GPT-4: block_size=128,000+
#
# ═══════════════════════════════════════════════════════════════════════


def experiment_context(
    text: str,
    context_sizes: list = None,
    max_steps: int = 300,
    save_path: str = None,
    n_layers: int = 4,
    n_heads: int = 4,
    n_embd: int = 256,
    batch_size: int = 32,
) -> dict:
    """
    Compare models with different context window sizes (block_size).

    Args:
        text:          Training text (Shakespeare).
        context_sizes: List of block_size values. Default: [32, 64, 128].
        max_steps:     Steps per experiment.
        save_path:     Where to save the comparison plot.

    Returns:
        dict mapping context_size → training history

    WHAT TO EXPECT:

        - block_size=32:  faster training per step, but limited context
                          → can learn character patterns but not long phrases
        - block_size=64:  middle ground
        - block_size=128: slowest per step, but deepest context
                          → can learn sentence-level patterns
    """
    if context_sizes is None:
        context_sizes = [32, 64, 128]

    if save_path is None:
        os.makedirs('outputs', exist_ok=True)
        save_path = os.path.join('outputs', 'experiment_context.png')

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    histories = {}

    print(f"\n{'='*65}")
    print(f"  CONTEXT SIZE EXPERIMENT")
    print(f"  Comparing block_size: {context_sizes}")
    print(f"  Steps per experiment: {max_steps}")
    print(f"{'='*65}\n")

    for block_size in context_sizes:
        print(f"  ── Training with block_size={block_size} ───────────────")

        config = MiniGPTConfig(
            vocab_size=tokenizer.vocab_size,
            n_layers=n_layers,
            n_heads=n_heads,
            n_embd=n_embd,
            block_size=block_size,
            dropout=0.1,
            batch_size=batch_size,
            learning_rate=3e-4,
            eval_interval=50,
            eval_iters=10,
        )

        train_loader, val_loader = create_dataloaders(
            data, config.block_size, config.batch_size
        )

        model = MiniGPT(config)
        params = model.count_parameters()
        print(f"     Parameters: {params:,}")

        history = train(model, train_loader, val_loader, config,
                        max_steps=max_steps)
        histories[f'context={block_size}'] = history

        print()

    # Plot comparison
    plot_multiple_loss_curves(
        histories,
        save_path=save_path,
        title="Context Size Experiment: Validation Loss",
        ylabel="Validation Loss (lower = better)",
    )

    # Summary
    print(f"\n  {'─'*55}")
    print(f"  {'Experiment':<30} {'Final Val Loss':>15}")
    print(f"  {'─'*55}")
    for name, h in histories.items():
        final_val = h['val_losses'][-1]
        print(f"  {name:<30} {final_val:>15.4f}")
    print(f"  {'─'*55}\n")

    return histories


# ═══════════════════════════════════════════════════════════════════════
#  Experiment 5: Attention Pattern Analysis
# ═══════════════════════════════════════════════════════════════════════
#
#  THE QUESTION: What is each attention head LOOKING AT?
#
#    Each head in multi-head attention learns different patterns.
#    By visualizing the attention weights, we can see:
#
#    ┌──────────────────────────────────────────────────────────────┐
#    │                                                              │
#    │  HEAD 0 — "Positional head"                                 │
#    │  Strongly attends to the immediately previous token.        │
#    │  Like a bigram model within the transformer.                │
#    │                                                              │
#    │  t  h  e     c  a  t                                        │
#    │  ↓  ↓  ↓  ↓  ↓  ↓  ↓                                      │
#    │  ·  ●  ·  ·  ·  ·  ·  ← "e" attends strongly to "h"       │
#    │     ·  ●  ·  ·  ·  ·  ← " " attends to "e"                │
#    │                                                              │
#    │  HEAD 1 — "Keyword head"                                    │
#    │  Attends to specific important tokens (subjects, verbs).    │
#    │                                                              │
#    │  HEAD 2 — "Recent context head"                             │
#    │  Spreads attention over the last 3-5 tokens.                │
#    │                                                              │
#    │  HEAD 3 — "Long-range head"                                 │
#    │  Attends to tokens much earlier in the sequence.            │
#    │                                                              │
#    └──────────────────────────────────────────────────────────────┘
#
#    The VISUALIZATION is an attention heatmap:
#
#        Attention weight matrix (T × T) for one head:
#        Rows = "query token" (the one doing the looking)
#        Cols = "key token"   (the one being looked at)
#
#        Bright = high attention weight (this token matters!)
#        Dark   = low attention weight (this token is ignored)
#
#        Note: upper triangle is always 0 (causal mask — can't see future)
#
# ═══════════════════════════════════════════════════════════════════════


def extract_attention_weights(
    model: MiniGPT,
    token_ids: torch.Tensor,
) -> list:
    """
    Extract attention weights from all layers and heads.

    Runs a forward pass and captures the attention weight matrices
    from every MultiHeadAttention module in the model.

    Args:
        model:     A MiniGPT model (should be in eval mode).
        token_ids: Integer tensor of shape (1, T) — a single sequence.

    Returns:
        List of tensors, one per layer.
        Each tensor has shape (1, n_heads, T, T).

        weights[layer][0][head][query_pos][key_pos] =
            "How much does token at query_pos attend to token at key_pos
             in this layer and head?"

    HOW THIS WORKS:

        We use the get_attention_weights() method that we already built
        into MultiHeadAttention (Chunk 2.2). It computes Q @ K^T, scales,
        masks, and applies softmax — exactly like forward() — but returns
        the weight matrix instead of the output.

        We need to pass the EMBEDDED input (after token + position
        embedding) through each block manually, extracting attention
        weights at each layer.

    ARCHITECTURE WALKTHROUGH:

        token_ids: (1, T)
            ↓
        embedding(token_ids) → x: (1, T, 256)
            ↓
        For each block:
            x_normed = block.norm1(x)
            attn_weights = block.attn.get_attention_weights(x_normed)
            x = x + block.attn(x_normed)     ← continue forward pass
            x = x + block.ffn(block.norm2(x))
            ↓ save attn_weights for this layer
    """
    model.eval()
    all_weights = []

    with torch.no_grad():
        # Step 1: Get embeddings
        x = model.embedding(token_ids)  # (1, T, n_embd)

        # Step 2: Pass through each block, extracting attention weights
        for block in model.blocks:
            # Pre-norm: LayerNorm before attention (GPT-2 pre-norm style)
            x_normed = block.norm1(x)

            # Extract attention weights for this layer
            # get_attention_weights returns (B, n_heads, T, T)
            weights = block.attn.get_attention_weights(x_normed)
            all_weights.append(weights)

            # Continue the forward pass normally
            # (so the next layer gets correct inputs)
            x = x + block.attn(x_normed)
            x = x + block.ffn(block.norm2(x))

    return all_weights


def plot_attention_heatmap(
    weights: torch.Tensor,
    tokens: list,
    layer: int = 0,
    head: int = 0,
    save_path: str = None,
) -> str:
    """
    Visualize one attention head's weight matrix as a heatmap.

    Args:
        weights:   Attention weights of shape (1, n_heads, T, T).
        tokens:    List of token strings (characters) for axis labels.
        layer:     Which layer this is from (for the title).
        head:      Which head to visualize.
        save_path: Where to save the plot.

    Returns:
        str: Path to the saved plot.

    READING THE HEATMAP:

        ┌────────────────────────────────────────────┐
        │                                            │
        │   Key tokens (being attended TO) →         │
        │     T  h  e     c  a  t                    │
        │  T  █  ░  ░  ░  ░  ░  ░                   │
        │  h  ░  █  ░  ░  ░  ░  ░                   │
        │  e  ░  ░  █  ░  ░  ░  ░  ← Query tokens   │
        │     ░  ░  ░  █  ░  ░  ░     (doing the     │
        │  c  ░  ░  ░  ░  █  ░  ░      looking)      │
        │  a  ░  ░  ░  ░  ░  █  ░                   │
        │  t  ░  ░  ░  ░  ░  ░  █                   │
        │                                            │
        │  █ = high attention (looks at this token)  │
        │  ░ = low attention  (ignores this token)   │
        │                                            │
        │  Upper triangle is always ░ (can't see     │
        │  future — that's the causal mask!)         │
        │                                            │
        └────────────────────────────────────────────┘
    """
    if save_path is None:
        os.makedirs('outputs', exist_ok=True)
        save_path = os.path.join('outputs',
                                 f'attention_L{layer}_H{head}.png')
    else:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

    # ─── Extract the specific head's attention matrix ─────────────────
    # weights shape: (1, n_heads, T, T)
    # We want: (T, T) for the specific head
    attn_matrix = weights[0, head].cpu().numpy()  # (T, T)
    T = attn_matrix.shape[0]

    # ─── Limit display to at most 40 tokens for readability ───────────
    max_display = min(T, 40)
    attn_matrix = attn_matrix[:max_display, :max_display]
    display_tokens = tokens[:max_display]

    # ─── Create the heatmap ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))

    # imshow creates the heatmap
    # cmap='Blues' uses a blue color scale (white=0, dark blue=1)
    # vmin=0, vmax sets the color range
    im = ax.imshow(attn_matrix, cmap='Blues', vmin=0,
                   vmax=attn_matrix.max(), aspect='auto')

    # ─── Axis labels ──────────────────────────────────────────────────
    # Show character labels on both axes
    # Replace special chars with visible representations
    display_labels = []
    for ch in display_tokens:
        if ch == '\n':
            display_labels.append('\\n')
        elif ch == ' ':
            display_labels.append('·')
        else:
            display_labels.append(ch)

    ax.set_xticks(range(len(display_labels)))
    ax.set_yticks(range(len(display_labels)))
    ax.set_xticklabels(display_labels, fontsize=7, rotation=90)
    ax.set_yticklabels(display_labels, fontsize=7)

    ax.set_xlabel('Key (attended TO)', fontsize=11)
    ax.set_ylabel('Query (doing the looking)', fontsize=11)
    ax.set_title(f'Attention Weights — Layer {layer}, Head {head}',
                 fontsize=13, fontweight='bold')

    # Color bar shows the scale
    plt.colorbar(im, ax=ax, label='Attention Weight')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"  Attention heatmap saved to: {save_path}")
    return save_path


def plot_all_attention_heads(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    text_input: str = "To be or not to be",
    save_path: str = None,
) -> str:
    """
    Create a grid of attention heatmaps for ALL layers and heads.

    This gives a bird's-eye view of what every attention head has learned.
    Each subplot is one head from one layer.

    Args:
        model:      Trained MiniGPT model.
        tokenizer:  CharTokenizer for encoding the input text.
        text_input: Text to analyze (short works best for readability).
        save_path:  Where to save the plot.

    Returns:
        str: Path to the saved plot.

    THE GRID LAYOUT:

        ┌──────────┬──────────┬──────────┬──────────┐
        │ L0, H0   │ L0, H1   │ L0, H2   │ L0, H3   │  Layer 0
        ├──────────┼──────────┼──────────┼──────────┤
        │ L1, H0   │ L1, H1   │ L1, H2   │ L1, H3   │  Layer 1
        ├──────────┼──────────┼──────────┼──────────┤
        │ L2, H0   │ L2, H1   │ L2, H2   │ L2, H3   │  Layer 2
        ├──────────┼──────────┼──────────┼──────────┤
        │ L3, H0   │ L3, H1   │ L3, H2   │ L3, H3   │  Layer 3
        └──────────┴──────────┴──────────┴──────────┘
                H0       H1       H2       H3
    """
    if save_path is None:
        os.makedirs('outputs', exist_ok=True)
        save_path = os.path.join('outputs', 'attention_all_heads.png')
    else:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

    # ─── Encode input ─────────────────────────────────────────────────
    tokens = list(text_input)
    token_ids = torch.tensor(
        [tokenizer.encode(text_input)], dtype=torch.long
    )  # (1, T)

    # ─── Extract attention weights from all layers ────────────────────
    all_weights = extract_attention_weights(model, token_ids)

    n_layers = len(all_weights)
    n_heads = all_weights[0].shape[1]

    # ─── Create grid of subplots ──────────────────────────────────────
    fig, axes = plt.subplots(
        n_layers, n_heads,
        figsize=(3 * n_heads, 3 * n_layers),
    )

    # Handle case where there's only 1 layer or 1 head
    if n_layers == 1:
        axes = axes[None, :]  # Add row dimension
    if n_heads == 1:
        axes = axes[:, None]  # Add col dimension

    # ─── Token labels ─────────────────────────────────────────────────
    display_labels = []
    for ch in tokens:
        if ch == '\n':
            display_labels.append('\\n')
        elif ch == ' ':
            display_labels.append('·')
        else:
            display_labels.append(ch)

    T = len(tokens)
    max_display = min(T, 30)  # Limit for readability

    # ─── Plot each head ───────────────────────────────────────────────
    for layer_idx in range(n_layers):
        for head_idx in range(n_heads):
            ax = axes[layer_idx, head_idx]
            attn = all_weights[layer_idx][0, head_idx, :max_display, :max_display]
            attn = attn.cpu().numpy()

            ax.imshow(attn, cmap='Blues', vmin=0, vmax=attn.max(),
                      aspect='auto')

            if layer_idx == 0:
                ax.set_title(f'Head {head_idx}', fontsize=9)
            if head_idx == 0:
                ax.set_ylabel(f'Layer {layer_idx}', fontsize=9)

            # Only show tick labels on edges for cleanliness
            if layer_idx == n_layers - 1:
                ax.set_xticks(range(max_display))
                ax.set_xticklabels(display_labels[:max_display],
                                   fontsize=5, rotation=90)
            else:
                ax.set_xticks([])

            if head_idx == 0:
                ax.set_yticks(range(max_display))
                ax.set_yticklabels(display_labels[:max_display],
                                   fontsize=5)
            else:
                ax.set_yticks([])

    fig.suptitle(f'Attention Patterns: "{text_input[:30]}"',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"  All attention heads saved to: {save_path}")
    return save_path


def analyze_attention_patterns(
    model: MiniGPT,
    tokenizer: CharTokenizer,
    text_input: str = "To be or not to be",
) -> dict:
    """
    Analyze attention patterns numerically (without plotting).

    Returns statistics about each head's attention behavior:
      - avg_entropy: how "spread out" the attention is (higher = more uniform)
      - avg_position_delta: average distance of attended positions from
                            the query position (higher = longer-range)
      - diagonal_strength: how much attention goes to the same position

    Args:
        model:      Trained MiniGPT model.
        tokenizer:  CharTokenizer.
        text_input: Text to analyze.

    Returns:
        dict with 'layers' key containing per-layer, per-head stats.

    WHAT THE STATS MEAN:

        avg_entropy:
          - Low (< 1.0):  Head is very focused (attends to 1-2 tokens)
          - High (> 2.5): Head spreads attention widely

        avg_position_delta:
          - Low (< 2):    Head attends to nearby tokens
          - High (> 5):   Head attends to distant tokens

        diagonal_strength:
          - High (> 0.5): Head mainly attends to self (diagonal pattern)
          - Low (< 0.1):  Head mainly attends to OTHER tokens
    """
    tokens = list(text_input)
    token_ids = torch.tensor(
        [tokenizer.encode(text_input)], dtype=torch.long
    )

    all_weights = extract_attention_weights(model, token_ids)

    n_layers = len(all_weights)
    n_heads = all_weights[0].shape[1]
    T = len(tokens)

    results = {'layers': [], 'input_text': text_input, 'input_length': T}

    for layer_idx in range(n_layers):
        layer_stats = []

        for head_idx in range(n_heads):
            w = all_weights[layer_idx][0, head_idx]  # (T, T)

            # ── Entropy: how spread out is the attention? ─────────────
            # High entropy = uniform attention (looking everywhere)
            # Low entropy = focused attention (looking at specific tokens)
            #
            # For each query position, compute entropy of its attention
            # distribution, then average across positions.
            #
            # entropy = -sum(p * log(p))  where p = attention weights
            #
            log_w = torch.log(w + 1e-10)  # Add small eps to avoid log(0)
            entropy_per_pos = -(w * log_w).sum(dim=-1)  # (T,)
            avg_entropy = entropy_per_pos.mean().item()

            # ── Position delta: how far back does each token look? ────
            # For each query position i, compute the weighted average of
            # key positions j (weighted by attention), then average the
            # distances |i - avg_j| across all query positions.
            #
            positions = torch.arange(T, dtype=torch.float)  # [0, 1, 2, ..., T-1]
            weighted_positions = (w * positions.unsqueeze(0)).sum(dim=-1)  # (T,)
            query_positions = positions  # (T,)
            position_deltas = (query_positions - weighted_positions).abs()  # (T,)
            avg_delta = position_deltas.mean().item()

            # ── Diagonal strength: how much attention on self? ────────
            # diagonal[i] = w[i, i] = how much token i attends to itself
            diagonal = torch.diagonal(w)  # (T,)
            avg_diagonal = diagonal.mean().item()

            layer_stats.append({
                'head': head_idx,
                'avg_entropy': avg_entropy,
                'avg_position_delta': avg_delta,
                'diagonal_strength': avg_diagonal,
            })

        results['layers'].append({
            'layer': layer_idx,
            'heads': layer_stats,
        })

    return results


def print_attention_analysis(analysis: dict):
    """
    Pretty-print the attention analysis results.

    Args:
        analysis: Dict returned by analyze_attention_patterns().
    """
    print(f"\n{'='*65}")
    print(f"  ATTENTION PATTERN ANALYSIS")
    print(f"  Input: \"{analysis['input_text'][:40]}\"")
    print(f"  Length: {analysis['input_length']} tokens")
    print(f"{'='*65}\n")

    for layer_info in analysis['layers']:
        layer = layer_info['layer']
        print(f"  Layer {layer}:")
        print(f"  {'  Head':>8} {'Entropy':>10} {'Pos Delta':>12} "
              f"{'Self-Attn':>12}  Pattern")
        print(f"  {'─'*60}")

        for head_info in layer_info['heads']:
            head = head_info['head']
            entropy = head_info['avg_entropy']
            delta = head_info['avg_position_delta']
            diagonal = head_info['diagonal_strength']

            # ── Classify the head's behavior ──────────────────────────
            # This is heuristic — real analysis would be more sophisticated.
            if diagonal > 0.4:
                pattern = "Self-focused"
            elif delta < 1.5:
                pattern = "Local/nearby"
            elif entropy < 1.0:
                pattern = "Focused/specific"
            elif entropy > 2.5:
                pattern = "Broad/distributed"
            else:
                pattern = "Mixed"

            print(f"  {head:>8d} {entropy:>10.3f} {delta:>12.3f} "
                  f"{diagonal:>12.3f}  {pattern}")

        print()

    print(f"  PATTERN KEY:")
    print(f"    Self-focused:     Mainly attends to own position")
    print(f"    Local/nearby:     Attends to recent tokens (like bigram)")
    print(f"    Focused/specific: Strong attention on few specific tokens")
    print(f"    Broad/distributed: Spreads attention widely")
    print(f"    Mixed:            Combination of patterns")
    print()


# ═══════════════════════════════════════════════════════════════════════
#  Utility: Quick Training Setup (for experiments)
# ═══════════════════════════════════════════════════════════════════════


def quick_train(
    text: str,
    max_steps: int = 300,
    n_layers: int = 4,
    n_heads: int = 4,
    n_embd: int = 256,
    block_size: int = 128,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
) -> tuple:
    """
    Quickly train a model with given hyperparameters.

    A convenience function for experiments — creates everything (config,
    tokenizer, dataloaders, model) and trains.

    Args:
        text:          Training text.
        max_steps:     Number of training steps.
        n_layers:      Number of transformer layers.
        n_heads:       Number of attention heads.
        n_embd:        Embedding dimension.
        block_size:    Context window size.
        batch_size:    Batch size.
        learning_rate: Learning rate.

    Returns:
        (model, tokenizer, history) tuple
    """
    tokenizer = CharTokenizer(text)

    config = MiniGPTConfig(
        vocab_size=tokenizer.vocab_size,
        n_layers=n_layers,
        n_heads=n_heads,
        n_embd=n_embd,
        block_size=block_size,
        dropout=0.1,
        batch_size=batch_size,
        learning_rate=learning_rate,
        eval_interval=max(50, max_steps // 6),
        eval_iters=10,
    )

    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    model = MiniGPT(config)
    history = train(model, train_loader, val_loader, config,
                    max_steps=max_steps)

    return model, tokenizer, history


# ═══════════════════════════════════════════════════════════════════════
#  Main — Run All Experiments
# ═══════════════════════════════════════════════════════════════════════


def load_shakespeare() -> str:
    """Load the Shakespeare dataset text."""
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'shakespeare.txt')
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Shakespeare data not found at {data_path}. "
            f"Make sure data/shakespeare.txt exists."
        )
    with open(data_path, 'r', encoding='utf-8') as f:
        return f.read()


if __name__ == '__main__':
    """
    Run all analysis experiments.

    Usage:
        python analyze.py              # Run everything
        python analyze.py --quick      # Quick mode (fewer steps)
    """
    import argparse

    parser = argparse.ArgumentParser(description='MiniGPT Analysis & Experiments')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode with fewer training steps')
    args = parser.parse_args()

    max_steps = 200 if args.quick else 500

    print("\n" + "█" * 65)
    print("  🔬 MiniGPT ANALYSIS & VISUALIZATION — Chunk 5.1")
    print("█" * 65 + "\n")

    # ─── Load data ────────────────────────────────────────────────────
    text = load_shakespeare()
    print(f"  Loaded Shakespeare: {len(text):,} characters\n")

    # ─── Experiment 1: Train and plot loss curves ─────────────────────
    print("━" * 65)
    print("  EXPERIMENT 1: Training Loss Curves")
    print("━" * 65)
    model, tokenizer, history = quick_train(text, max_steps=max_steps)
    plot_loss_curves(history)
    print()

    # ─── Experiment 2: Sample text during training ────────────────────
    print("━" * 65)
    print("  EXPERIMENT 2: Text Samples During Training")
    print("━" * 65)
    result = train_with_samples(
        text, max_steps=max_steps,
        sample_every=max(50, max_steps // 5),
    )
    save_samples_report(result['samples'])
    plot_loss_curves(
        result['history'],
        save_path='outputs/loss_curves_with_samples.png',
        title='Training Loss (with sample generation)',
    )
    print()

    # ─── Experiment 3: Layer depth ────────────────────────────────────
    print("━" * 65)
    print("  EXPERIMENT 3: Layer Depth Experiment")
    print("━" * 65)
    experiment_layers(text, max_steps=max_steps)
    print()

    # ─── Experiment 4: Context size ───────────────────────────────────
    print("━" * 65)
    print("  EXPERIMENT 4: Context Size Experiment")
    print("━" * 65)
    experiment_context(text, max_steps=max_steps)
    print()

    # ─── Experiment 5: Attention analysis ─────────────────────────────
    print("━" * 65)
    print("  EXPERIMENT 5: Attention Pattern Analysis")
    print("━" * 65)
    # Use the model from experiment 1
    plot_all_attention_heads(model, tokenizer, text_input="To be or not to be")
    analysis = analyze_attention_patterns(model, tokenizer, "To be or not to be")
    print_attention_analysis(analysis)

    print("\n" + "█" * 65)
    print("  ALL EXPERIMENTS COMPLETE!")
    print("  Check the 'outputs/' directory for plots and reports.")
    print("█" * 65 + "\n")
