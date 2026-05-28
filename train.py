"""
==========================================================================
 CHUNK 3.2 — train.py — Loss Computation & Training Loop
==========================================================================

THIS IS WHERE LEARNING HAPPENS!

    Up until now, our model is just random numbers. It takes in
    characters and outputs random guesses for the next character.
    Training is the process of adjusting ALL 3.2 million weights
    so the model makes better predictions.

THE TRAINING LOOP — What Happens Every Step:

    ┌─────────────────────────────────────────────────────────────┐
    │                                                             │
    │  1. FORWARD PASS                                            │
    │     Token IDs (B, T) → Model → Logits (B, T, 65)           │
    │     "What does the model predict?"                          │
    │                                                             │
    │  2. COMPUTE LOSS                                            │
    │     CrossEntropyLoss(logits, targets)                       │
    │     "How wrong are those predictions?"                      │
    │                                                             │
    │  3. BACKWARD PASS                                           │
    │     loss.backward()                                         │
    │     "How should each weight change to reduce the loss?"     │
    │     (Chain rule computes ∂loss/∂weight for ALL weights)     │
    │                                                             │
    │  4. GRADIENT CLIPPING                                       │
    │     clip_grad_norm_(parameters, max_norm=1.0)               │
    │     "Don't let any single update be too large"              │
    │     (Prevents training instability from exploding grads)    │
    │                                                             │
    │  5. OPTIMIZER STEP                                          │
    │     optimizer.step()                                        │
    │     "Update every weight: w = w - lr × gradient"            │
    │     (AdamW also uses momentum and per-weight learning rate) │
    │                                                             │
    │  6. ZERO GRADIENTS                                          │
    │     optimizer.zero_grad()                                   │
    │     "Reset gradients so they don't accumulate"              │
    │     (PyTorch accumulates gradients by default)              │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘

    Repeat this thousands of times → the model gradually learns
    Shakespeare-like character patterns.

WHAT IS CROSSENTROPYLOSS?

    CrossEntropyLoss measures how BAD the model's predictions are.

    For ONE prediction at ONE position:
      - Model outputs 65 logits (one per character)
      - The actual next character is, say, 'e' (index 43)
      - CrossEntropyLoss = -log(softmax(logits)[43])

    If the model is CONFIDENT and CORRECT:
      softmax gives 'e' a high probability (say 0.8)
      loss = -log(0.8) = 0.22  (low loss ✓)

    If the model is WRONG:
      softmax gives 'e' a low probability (say 0.01)
      loss = -log(0.01) = 4.6  (high loss ✗)

    Random guessing over 65 chars:
      probability = 1/65 ≈ 0.0154
      loss = -log(1/65) = 4.174  ← this is our starting loss!

    After training, loss should drop to ~1.0-1.5, meaning the model
    assigns ~22-37% probability to the correct next character on average.

WHAT IS AdamW?

    AdamW is the optimizer — it decides HOW to update each weight.

    Plain SGD: w = w - lr × gradient
      Problem: same learning rate for every weight

    Adam (Adaptive Moment estimation):
      - Tracks running average of gradients (momentum)
      - Tracks running average of squared gradients (adaptive lr)
      - Each weight gets its own effective learning rate
      - Weights with consistently large gradients → smaller steps
      - Weights with small/rare gradients → larger steps

    AdamW = Adam + Weight Decay (separate L2 regularization):
      - Gently pushes all weights toward zero
      - Prevents any weight from growing too large
      - This is the optimizer used in GPT-2/3

WHAT IS GRADIENT CLIPPING?

    Sometimes, a batch of data causes very large gradients.
    Large gradients → large weight updates → training blow-up.

    Gradient clipping rescales the gradient vector if its total norm
    exceeds a threshold (we use max_norm=1.0):

      If ||gradient|| > 1.0:
          gradient = gradient × (1.0 / ||gradient||)

    This keeps the update direction but limits its magnitude.
    It's like saying: "Move in the right direction, but slowly."

    We use it because:
    1. Transformer training can have occasional gradient spikes
    2. It makes training more stable/robust
    3. Very little downside — rarely hurts performance

==========================================================================
"""

import os
import sys
import time
import math
import torch
import torch.nn as nn

from model.config import MiniGPTConfig
from model.tokenizer import CharTokenizer
from model.dataset import create_dataloaders
from model.minigpt import MiniGPT


# ═══════════════════════════════════════════════════════════════════════
#  Learning Rate Schedule — Warmup + Cosine Decay
# ═══════════════════════════════════════════════════════════════════════
#
#  WHY A LEARNING RATE SCHEDULE?
#
#    A fixed learning rate has two problems:
#      1. EARLY training: Weights are random, gradients are noisy and large.
#         A full learning rate can cause wild updates → unstable training.
#      2. LATE training: The model is near a good solution. A full learning
#         rate overshoots the optimum → loss oscillates instead of settling.
#
#    Solution: Warmup + Cosine Decay
#
#      Learning Rate
#      │  peak_lr
#      │  ╱‾‾‾╲
#      │ ╱      ╲
#      │╱        ╲              ← cosine curve
#      │          ╲
#      │           ╲_________   ← min_lr (10% of peak)
#      └──────────────────────
#        warmup    decay
#
#    Warmup (first ~10% of steps):
#      LR linearly increases from 0 to peak_lr.
#      Gives the optimizer time to calibrate momentum/variance on small steps.
#
#    Cosine Decay (remaining 90% of steps):
#      LR smoothly decreases from peak_lr to min_lr.
#      The model takes increasingly careful steps as it approaches convergence.
#
#    This is the schedule used by GPT-2, GPT-3, and LLaMA.
#

def get_lr(step: int, total_steps: int, peak_lr: float,
           warmup_steps: int = None, min_lr_ratio: float = 0.1) -> float:
    """
    Compute learning rate at a given step using warmup + cosine decay.

    Args:
        step:          Current training step (0-indexed).
        total_steps:   Total number of training steps.
        peak_lr:       Maximum learning rate (reached after warmup).
        warmup_steps:  Number of linear warmup steps.
                       If None, defaults to 10% of total_steps.
        min_lr_ratio:  Minimum LR as fraction of peak_lr (default 0.1 = 10%).

    Returns:
        The learning rate for this step.
    """
    if warmup_steps is None:
        warmup_steps = max(1, int(0.1 * total_steps))

    min_lr = peak_lr * min_lr_ratio

    # Phase 1: Linear warmup
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    # Phase 2: Cosine decay
    decay_steps = total_steps - warmup_steps
    progress = (step - warmup_steps) / max(1, decay_steps)
    # Cosine goes from 1 → 0 as progress goes 0 → 1
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (peak_lr - min_lr) * cosine_factor


# ═══════════════════════════════════════════════════════════════════════
#  Compute Loss
# ═══════════════════════════════════════════════════════════════════════


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """
    Compute cross-entropy loss between model predictions and targets.

    Args:
        logits:  (B, T, vocab_size) — model's raw predictions
        targets: (B, T) — actual next-token IDs

    Returns:
        Scalar tensor — the average cross-entropy loss.

    WHY WE FLATTEN:

        nn.CrossEntropyLoss expects:
          Input:  (N, C)  where N = number of samples, C = number of classes
          Target: (N,)    where each value is a class index in [0, C)

        Our logits are (B, T, vocab_size) — that's 3D.
        We need to reshape to 2D:
          logits:  (B, T, vocab_size) → (B*T, vocab_size)
          targets: (B, T)             → (B*T,)

        This treats every position in every sequence as a separate
        prediction. For B=32, T=128:
          32 × 128 = 4,096 predictions per training step.

    EXAMPLE:

        Batch of 2 sequences, length 4, vocab_size=65:

        logits shape: (2, 4, 65) → flatten → (8, 65)
        targets shape: (2, 4)    → flatten → (8,)

        logits[0] = [scores for position 0 of sequence 0]  (65 values)
        logits[1] = [scores for position 1 of sequence 0]  (65 values)
        ...
        logits[7] = [scores for position 3 of sequence 1]  (65 values)

        targets[0] = actual next char at position 0 of sequence 0
        targets[1] = actual next char at position 1 of sequence 0
        ...

    VISUALIZATION OF FLATTENING:

        Logits: (B=2, T=4, V=65)

        Sequence 0: [ [s00], [s01], [s02], [s03] ]  ← each [sXX] is 65 logits
        Sequence 1: [ [s10], [s11], [s12], [s13] ]

        Flatten → (8, 65):
        [ [s00], [s01], [s02], [s03], [s10], [s11], [s12], [s13] ]

        Targets: (B=2, T=4)
        Sequence 0: [t00, t01, t02, t03]
        Sequence 1: [t10, t11, t12, t13]

        Flatten → (8,):
        [t00, t01, t02, t03, t10, t11, t12, t13]

        Now: CrossEntropyLoss([s00], t00) + ... + CrossEntropyLoss([s13], t13)
                                averaged over all 8 positions
    """
    # ─── Step 1: Get shapes ───────────────────────────────────────────
    B, T, vocab_size = logits.shape

    # ─── Step 2: Flatten ──────────────────────────────────────────────
    #   logits:  (B, T, vocab_size) → (B*T, vocab_size)
    #   targets: (B, T)             → (B*T,)
    logits_flat = logits.view(B * T, vocab_size)
    targets_flat = targets.view(B * T)

    # ─── Step 3: Compute cross-entropy loss ───────────────────────────
    #
    # CrossEntropyLoss internally computes:
    #   1. softmax(logits) → probabilities
    #   2. -log(probability of correct class)
    #   3. average over all B*T positions
    #
    # It's numerically more stable than doing softmax + log manually
    # because it uses the log-sum-exp trick to avoid overflow/underflow.
    #
    loss = nn.functional.cross_entropy(logits_flat, targets_flat)

    return loss


# ═══════════════════════════════════════════════════════════════════════
#  Estimate Loss (for evaluation — no gradients!)
# ═══════════════════════════════════════════════════════════════════════


@torch.no_grad()  # CRITICAL: no gradient computation during evaluation
def estimate_loss(
    model: MiniGPT,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    eval_iters: int = 20,
) -> dict:
    """
    Estimate average loss on train and validation sets.

    We average over `eval_iters` batches because any single batch
    might have unusually easy or hard examples. Averaging gives a
    more reliable loss estimate.

    Args:
        model:        The MiniGPT model
        train_loader: Training data DataLoader
        val_loader:   Validation data DataLoader
        eval_iters:   Number of batches to average over

    Returns:
        dict with 'train' and 'val' average losses

    WHY @torch.no_grad()?

        During evaluation, we DON'T need gradients. The decorator
        tells PyTorch to skip gradient computation, which:
        1. Uses less memory (no computation graph stored)
        2. Runs faster (no overhead from tracking operations)
        3. We're not updating weights, just measuring performance

    WHY model.eval() / model.train()?

        eval():  Disables dropout (all neurons active)
                 Gives deterministic, reproducible results
        train(): Re-enables dropout (some neurons randomly zeroed)
                 Needed for training to prevent overfitting
    """
    model.eval()  # Switch to evaluation mode (disable dropout)

    losses = {}

    for split_name, loader in [('train', train_loader), ('val', val_loader)]:
        total_loss = 0.0
        num_batches = 0

        # Create an iterator to pull batches one at a time
        loader_iter = iter(loader)

        for _ in range(eval_iters):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                # If we run out of batches, start over
                loader_iter = iter(loader)
                x, y = next(loader_iter)

            logits = model(x)               # Forward pass
            loss = compute_loss(logits, y)   # CrossEntropyLoss
            total_loss += loss.item()
            num_batches += 1

        losses[split_name] = total_loss / max(num_batches, 1)

    model.train()  # Switch back to training mode (re-enable dropout)

    return losses


# ═══════════════════════════════════════════════════════════════════════
#  Training Loop
# ═══════════════════════════════════════════════════════════════════════


def train(
    model: MiniGPT,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config: MiniGPTConfig,
    max_steps: int = None,
    checkpoint_dir: str = None,
) -> dict:
    """
    The main training loop — where the model learns!

    Args:
        model:          MiniGPT model to train
        train_loader:   Training data DataLoader
        val_loader:     Validation data DataLoader
        config:         Hyperparameter configuration
        max_steps:      If set, stop after this many steps (useful for testing)
        checkpoint_dir: If set, auto-save best checkpoint to this directory

    Returns:
        dict with training history:
            'train_losses':         list of training loss values
            'val_losses':           list of validation loss values
            'steps':                list of step numbers when losses were recorded
            'best_val_loss':        best validation loss seen during training
            'best_step':            step number where best val loss occurred
            'best_checkpoint_path': path to saved best checkpoint (if checkpoint_dir)

    THE COMPLETE TRAINING PROCEDURE:

        For each epoch (full pass through the data):
            For each batch (B sequences of T tokens):

                ┌──────────────────────────────────────────────┐
                │ 1. Forward: logits = model(x)                │
                │ 2. Loss:    loss = CrossEntropy(logits, y)    │
                │ 3. Backward: loss.backward()                  │
                │ 4. Clip:   clip_grad_norm_(params, 1.0)       │
                │ 5. Step:   optimizer.step()                   │
                │ 6. Zero:   optimizer.zero_grad(set_to_none)   │
                └──────────────────────────────────────────────┘

                Every eval_interval steps:
                    Pause and estimate train/val loss
                    (to monitor progress)

    WHAT HAPPENS TO THE LOSS:

        Step    0: loss ≈ 4.17 (random guessing: -ln(1/65))
        Step  100: loss ≈ 2.5  (learned common characters)
        Step  500: loss ≈ 1.8  (learned common words)
        Step 2000: loss ≈ 1.5  (learned sentence patterns)

        If val_loss stops decreasing but train_loss does → overfitting
        If both keep decreasing → still learning → keep training!
    """
    # ─── Set up optimizer ─────────────────────────────────────────────
    #
    # AdamW = Adam + weight decay (decoupled L2 regularization).
    #
    # Parameters:
    #   model.parameters() — ALL 3.2M learnable weights
    #   lr = 3e-4          — learning rate (how big each step is)
    #   weight_decay = 0.01 — gently push weights toward zero
    #   betas = (0.9, 0.999) — momentum parameters (defaults)
    #
    # WHY AdamW instead of plain SGD?
    #   SGD: same learning rate for every weight → slow convergence
    #   Adam: adaptive per-weight lr → much faster convergence
    #   AdamW: also decays weights → better generalization
    #
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,    # 3e-4 (will be overridden by schedule)
        weight_decay=0.01,
    )

    # ─── Training history for plotting ────────────────────────────────
    history = {
        'train_losses': [],
        'val_losses': [],
        'steps': [],
    }

    # ─── Training state ───────────────────────────────────────────────
    global_step = 0
    total_steps = max_steps  # None means "train all epochs"
    best_val_loss = float('inf')
    best_step = 0
    start_time = time.time()

    # ─── Compute total steps if not given ─────────────────────────────
    steps_per_epoch = len(train_loader)
    if total_steps is None:
        total_steps = steps_per_epoch * config.num_epochs

    # ─── Learning rate schedule setup ─────────────────────────────────
    # Warmup for 10% of steps, then cosine decay to 10% of peak LR.
    # This improves convergence significantly over a flat learning rate.
    warmup_steps = max(1, int(0.1 * total_steps))

    print()
    print("=" * 65)
    print("  TRAINING BEGINS")
    print("=" * 65)
    print(f"  Model:            {model.count_parameters():,} parameters")
    print(f"  Optimizer:        AdamW (lr={config.learning_rate}, wd=0.01)")
    print(f"  LR schedule:      warmup({warmup_steps} steps) + cosine decay")
    print(f"  Grad clipping:    max_norm=1.0")
    print(f"  Steps per epoch:  {steps_per_epoch}")
    print(f"  Total steps:      {total_steps}")
    print(f"  Eval every:       {config.eval_interval} steps")
    print("=" * 65)
    print()

    # ─── Initial loss estimate ────────────────────────────────────────
    init_losses = estimate_loss(model, train_loader, val_loader,
                                config.eval_iters)
    print(f"  Step {0:>6d} │ "
          f"train loss: {init_losses['train']:.4f} │ "
          f"val loss: {init_losses['val']:.4f} │ "
          f"(initial — should be ≈ {-math.log(1/config.vocab_size):.2f})")

    history['train_losses'].append(init_losses['train'])
    history['val_losses'].append(init_losses['val'])
    history['steps'].append(0)

    # ─── Progress bar helper ───────────────────────────────────────────
    #
    # Prints a live progress bar on the SAME LINE (using \r):
    #
    #   Step  1234/5000 [█████████████░░░░░░░░] 24.7%  loss=1.8432  3.2s/step  ETA: 20m 12s
    #
    def print_progress(step, total, loss_val, step_time, bar_width=30):
        """Print a live progress bar that updates in-place."""
        pct = step / total if total > 0 else 0
        filled = int(bar_width * pct)
        bar = '█' * filled + '░' * (bar_width - filled)

        # ETA calculation
        remaining_steps = total - step
        eta_seconds = remaining_steps * step_time if step_time > 0 else 0
        if eta_seconds >= 3600:
            eta_str = f"{int(eta_seconds//3600)}h {int((eta_seconds%3600)//60)}m"
        elif eta_seconds >= 60:
            eta_str = f"{int(eta_seconds//60)}m {int(eta_seconds%60)}s"
        else:
            eta_str = f"{int(eta_seconds)}s"

        line = (f"\r  Step {step:>5d}/{total} [{bar}] {pct*100:5.1f}%"
                f"  loss={loss_val:.4f}  {step_time:.2f}s/step  ETA: {eta_str}")
        # Pad with spaces to overwrite any leftover characters
        sys.stdout.write(line.ljust(120))
        sys.stdout.flush()

    # ─── The Training Loop ────────────────────────────────────────────
    model.train()  # Enable dropout and training mode
    step_start_time = time.time()
    avg_step_time = 0.0  # exponential moving average of step time

    for epoch in range(config.num_epochs):

        for batch_idx, (x, y) in enumerate(train_loader):

            # ── Check if we've reached max_steps ──────────────────────
            if global_step >= total_steps:
                break

            # ────────────────────────────────────────────────────────
            #  THE 6 SACRED STEPS OF TRAINING
            # ────────────────────────────────────────────────────────

            # Step 1: FORWARD PASS
            # Token IDs → Model → Logits
            # (B, T) → (B, T, vocab_size)
            logits = model(x)

            # Step 2: COMPUTE LOSS
            # Compare predictions against actual next tokens
            # Returns a single scalar: average loss over all positions
            loss = compute_loss(logits, y)

            # Step 3: BACKWARD PASS (Backpropagation)
            # Compute ∂loss/∂weight for every single weight in the model.
            #
            # This is the MAGIC of deep learning:
            #   - The loss tells us "how wrong we are"
            #   - backward() tells us "which direction to adjust each weight"
            #
            # Under the hood, PyTorch walks the computation graph backward:
            #   loss → output_head → final_norm → block4 → ... → embedding
            #   Computing gradients at each step using the chain rule.
            #
            # After this call, every param.grad contains ∂loss/∂param.
            #
            loss.backward()

            # Step 4: GRADIENT CLIPPING
            # Cap the total gradient norm at 1.0 to prevent training blow-ups.
            #
            # How it works:
            #   total_norm = sqrt(sum(grad.norm()^2 for all parameters))
            #   if total_norm > max_norm:
            #       scale each gradient by (max_norm / total_norm)
            #
            # This preserves gradient DIRECTION but limits MAGNITUDE.
            # Like saying: "Go the right way, but not too fast."
            #
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            # Step 5a: UPDATE LEARNING RATE (warmup + cosine decay)
            # Adjust LR before the optimizer step so this step uses
            # the correctly scheduled rate.
            lr = get_lr(global_step, total_steps,
                        config.learning_rate, warmup_steps)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            # Step 5b: OPTIMIZER STEP
            # Actually update the weights using the (clipped) gradients.
            #
            # For each parameter w:
            #   AdamW does approximately:
            #     w = w - effective_lr × direction - weight_decay × w
            #
            #   Where effective_lr is adapted per-parameter.
            #   AdamW maintains momentum (running average of gradients)
            #   and uses it to smooth out noisy updates.
            #
            optimizer.step()

            # Step 6: ZERO GRADIENTS
            # Reset all gradients to None (more memory-efficient than zeros)
            #
            # WHY IS THIS NEEDED?
            #   PyTorch ACCUMULATES gradients by default.
            #   loss.backward() ADDS to param.grad, it doesn't replace it.
            #
            #   Without zeroing, gradients from step N-1 would leak into
            #   step N, making updates incorrect.
            #
            #   set_to_none=True: sets param.grad = None instead of zeros
            #   → slightly faster and uses less memory than setting to zeros.
            #
            optimizer.zero_grad(set_to_none=True)

            global_step += 1

            # ── Update progress bar (every 10 steps to reduce I/O) ───
            step_elapsed = time.time() - step_start_time
            if avg_step_time == 0:
                avg_step_time = step_elapsed
            else:
                avg_step_time = 0.9 * avg_step_time + 0.1 * step_elapsed
            if global_step % 10 == 0 or global_step == 1:
                print_progress(global_step, total_steps, loss.item(),
                               avg_step_time)
            step_start_time = time.time()

            # ── Periodic evaluation ───────────────────────────────────
            if global_step % config.eval_interval == 0:
                # Clear progress bar line before printing eval results
                sys.stdout.write('\r' + ' ' * 120 + '\r')
                sys.stdout.flush()
                elapsed = time.time() - start_time
                losses = estimate_loss(model, train_loader, val_loader,
                                       config.eval_iters)

                history['train_losses'].append(losses['train'])
                history['val_losses'].append(losses['val'])
                history['steps'].append(global_step)

                # Track best validation loss
                if losses['val'] < best_val_loss:
                    best_val_loss = losses['val']
                    best_step = global_step
                    marker = " ★ best"

                    # ── Save best checkpoint ──────────────────────
                    #
                    # WHY save during training?
                    #   Training might be interrupted, or the model
                    #   might overfit later. Saving the best model
                    #   ensures we never lose our best progress.
                    #
                    if checkpoint_dir:
                        best_path = os.path.join(
                            checkpoint_dir, 'best_model.pt'
                        )
                        save_checkpoint(
                            model, optimizer, config,
                            global_step, best_val_loss, best_path,
                        )
                else:
                    marker = ""

                print(f"  Step {global_step:>6d} │ "
                      f"train loss: {losses['train']:.4f} │ "
                      f"val loss: {losses['val']:.4f} │ "
                      f"lr: {lr:.2e} │ "
                      f"grad_norm: {grad_norm:.3f} │ "
                      f"time: {elapsed:.1f}s{marker}")

                model.train()  # Back to training mode after eval

        # Check break condition for outer loop too
        if global_step >= total_steps:
            break

    # ─── Training complete ────────────────────────────────────────────
    # Clear the progress bar line
    sys.stdout.write('\r' + ' ' * 120 + '\r')
    sys.stdout.flush()
    print()

    elapsed = time.time() - start_time

    # Final evaluation
    # Guard: only append if this step wasn't already evaluated
    # (happens when max_steps aligns exactly with eval_interval)
    already_evaluated = (len(history['steps']) > 0
                         and history['steps'][-1] == global_step)

    final_losses = estimate_loss(model, train_loader, val_loader,
                                 config.eval_iters)

    if not already_evaluated:
        history['train_losses'].append(final_losses['train'])
        history['val_losses'].append(final_losses['val'])
        history['steps'].append(global_step)

    print()
    print("=" * 65)
    print("  TRAINING COMPLETE")
    print("=" * 65)
    print(f"  Total steps:      {global_step}")
    print(f"  Time elapsed:     {elapsed:.1f}s")
    print(f"  Final train loss: {final_losses['train']:.4f}")
    print(f"  Final val loss:   {final_losses['val']:.4f}")
    print(f"  Best val loss:    {best_val_loss:.4f}")
    print(f"  Steps/second:     {global_step / elapsed:.1f}")
    print("=" * 65)
    print()

    # ─── Add best model info to history ───────────────────────────────
    history['best_val_loss'] = best_val_loss
    history['best_step'] = best_step
    if checkpoint_dir:
        history['best_checkpoint_path'] = os.path.join(
            checkpoint_dir, 'best_model.pt'
        )

    return history


# ═══════════════════════════════════════════════════════════════════════
#  Save & Load Checkpoints
# ═══════════════════════════════════════════════════════════════════════


def save_checkpoint(
    model: MiniGPT,
    optimizer: torch.optim.Optimizer,
    config: MiniGPTConfig,
    step: int,
    loss: float,
    path: str,
):
    """
    Save model + optimizer state to disk.

    WHY SAVE CHECKPOINTS?
      - Resume training after interruption
      - Use the trained model for text generation
      - Compare models at different training stages
      - Reproduce results exactly

    The checkpoint contains:
      - model_state_dict:  All 3.2M weight values
      - optimizer_state_dict: Adam momentum/variance for each weight
      - config:            Hyperparameters (to recreate model)
      - step:              How many training steps completed
      - loss:              Loss at the time of saving
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict() if optimizer is not None else None,
        'config': vars(config),
        'step': step,
        'loss': loss,
    }

    # Create directory if needed
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    torch.save(checkpoint, path)
    print(f"  [Checkpoint] Saved to {path} (step={step}, loss={loss:.4f})")


def load_checkpoint(
    path: str,
    device: str = 'cpu',
) -> dict:
    """
    Load a saved checkpoint from disk.

    Returns the full checkpoint dict — caller decides what to restore.

    Usage:
        checkpoint = load_checkpoint('checkpoints/best_model.pt')
        config = MiniGPTConfig(**checkpoint['config'])
        model = MiniGPT(config)
        model.load_state_dict(checkpoint['model_state_dict'])
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    print(f"  [Checkpoint] Loaded from {path} "
          f"(step={checkpoint['step']}, loss={checkpoint['loss']:.4f})")
    return checkpoint


# ═══════════════════════════════════════════════════════════════════════
#  Main — Run Training (when called directly)
# ═══════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    """
    ═══════════════════════════════════════════════════════════════
     CHUNK 4.1 — Train MiniGPT on Shakespeare!
    ═══════════════════════════════════════════════════════════════

    Usage:
        python train.py              # Default: 5000 steps
        python train.py 1000         # Quick test: ~1000 steps
        python train.py 10000        # Longer training
        python train.py 0            # Full 10 epochs (slow on CPU!)

    This will:
        1. Load Shakespeare text (~1.1M characters)
        2. Build character-level tokenizer (65 unique chars)
        3. Create train/val DataLoaders (90/10 split)
        4. Build MiniGPT model (3.2M parameters)
        5. Train with AdamW + gradient clipping
        6. Auto-save best checkpoint when validation loss improves
        7. Save final checkpoint when training completes

    WHAT TO EXPECT (approximate):
        Step    0: loss ≈ 4.17 (random guessing: -ln(1/65))
        Step  500: loss ≈ 2.2-2.5 (learned character frequencies)
        Step 1000: loss ≈ 1.8-2.1 (learned common words)
        Step 3000: loss ≈ 1.5-1.7 (learned sentence patterns)
        Step 5000: loss ≈ 1.4-1.6 (recognizable Shakespeare)
    """
    # ─── Parse optional max_steps from command line ───────────────────
    #
    # Examples:
    #   python train.py          → default 5000 steps
    #   python train.py 1000     → quick 1000 steps
    #   python train.py 0        → full 10 epochs (slow on CPU!)
    #
    max_steps = None  # None = use num_epochs from config
    if len(sys.argv) > 1:
        arg = int(sys.argv[1])
        if arg > 0:
            max_steps = arg
        # arg == 0 means "full epochs" (max_steps stays None)
    else:
        # Default: 5000 steps — enough to see real learning on CPU
        max_steps = 5000

    # ─── Load data ────────────────────────────────────────────────────
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "shakespeare.txt")
    if not os.path.exists(data_path):
        print("ERROR: shakespeare.txt not found. Run prepare_data.py first!")
        sys.exit(1)

    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"[Data] Loaded {len(text):,} characters from shakespeare.txt")

    # ─── Build tokenizer ──────────────────────────────────────────────
    tokenizer = CharTokenizer(text)

    # ─── Encode all text ──────────────────────────────────────────────
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # ─── Config ───────────────────────────────────────────────────────
    config = MiniGPTConfig(vocab_size=tokenizer.vocab_size)
    print(f"\n[Config] {config}\n")

    # ─── Create DataLoaders ───────────────────────────────────────────
    train_loader, val_loader = create_dataloaders(
        data, config.block_size, config.batch_size
    )

    # ─── Build model ──────────────────────────────────────────────────
    model = MiniGPT(config)
    print(f"\n{model}\n")
    print(model.parameter_breakdown())

    # ─── Checkpoint directory ─────────────────────────────────────────
    checkpoint_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "checkpoints"
    )
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ─── Train! ───────────────────────────────────────────────────────
    #
    # The train() function will:
    #   - Run the 6-step training loop
    #     (forward, loss, backward, clip, step, zero_grad)
    #   - Evaluate on train+val every eval_interval steps
    #   - Auto-save the best checkpoint when val loss improves
    #   - Return the complete training history
    #
    print(f"\n{'='*65}")
    if max_steps:
        print(f"  Training for {max_steps:,} steps")
    else:
        print(f"  Training for {config.num_epochs} full epochs")
    print(f"  Best checkpoint → checkpoints/best_model.pt")
    print(f"{'='*65}")

    history = train(
        model, train_loader, val_loader, config,
        max_steps=max_steps,
        checkpoint_dir=checkpoint_dir,
    )

    # ─── Save final checkpoint ────────────────────────────────────────
    #
    # This saves the model at the END of training (might not be best).
    # The BEST model was already auto-saved during training.
    #
    final_path = os.path.join(checkpoint_dir, "minigpt_final.pt")
    save_checkpoint(
        model=model,
        optimizer=None,  # Optimizer not needed for inference
        config=config,
        step=history['steps'][-1],
        loss=history['val_losses'][-1],
        path=final_path,
    )

    # ─── Training summary ─────────────────────────────────────────────
    print()
    print("=" * 65)
    print("  TRAINING SUMMARY")
    print("=" * 65)
    print(f"  Initial loss:     {history['val_losses'][0]:.4f}")
    print(f"  Final loss:       {history['val_losses'][-1]:.4f}")
    print(f"  Best val loss:    {history['best_val_loss']:.4f} "
          f"(step {history['best_step']})")
    print(f"  Improvement:      "
          f"{(1 - history['val_losses'][-1] / history['val_losses'][0]) * 100:.1f}%")
    print(f"  Best checkpoint:  checkpoints/best_model.pt")
    print(f"  Final checkpoint: {final_path}")
    print("=" * 65)
    print()
    print("  Done! Your MiniGPT has learned Shakespeare!")
    print("  Next: Chunk 4.2 — Text Generation (generate.py)")
    print()
