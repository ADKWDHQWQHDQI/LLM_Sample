# Mini-GPT: Decoder-Only Transformer — Complete Build Plan

> **Goal:** Build a decoder-only transformer (mini-GPT) from scratch in PyTorch,
> trained with next-token prediction on Shakespeare text, understanding every component deeply.

---

## 1. System Architecture

```
Input Characters  →  "First Citizen"
        ↓
┌─────────────────────────────┐
│  Character-Level Tokenizer  │   "F" → 18, "i" → 47, ...
└─────────────┬───────────────┘
              ↓
┌─────────────────────────────┐
│     Token Embedding         │   integer → 256-dim vector (learnable)
│  +  Positional Encoding     │   inject position info into each vector
└─────────────┬───────────────┘
              ↓
┌─────────────────────────────────────────────┐
│         N × Transformer Blocks              │
│  ┌────────────────────────────────────────┐ │
│  │  LayerNorm                             │ │
│  │  Masked Multi-Head Self-Attention      │ │  "Which previous tokens matter?"
│  │  + Residual Connection                 │ │
│  ├────────────────────────────────────────┤ │
│  │  LayerNorm                             │ │
│  │  Feed-Forward Network (MLP)            │ │  "Process what attention found"
│  │  + Residual Connection                 │ │
│  └────────────────────────────────────────┘ │
│              × 4 blocks                     │
└─────────────┬───────────────────────────────┘
              ↓
┌─────────────────────────────┐
│  Final LayerNorm            │
│  Linear → vocab_size        │   256-dim → 65 logits (one per char)
└─────────────┬───────────────┘
              ↓
┌─────────────────────────────┐
│  Softmax → Probabilities    │   logits → probability distribution
└─────────────┬───────────────┘
              ↓
        Next Token Prediction
        (highest probability character)
```

---

## 2. Hyperparameters

| Parameter        | Value   | Why                                                  |
|-----------------|---------|------------------------------------------------------|
| Layers (N)      | 4       | Enough depth to learn patterns, small enough for CPU |
| Embedding size  | 256     | Each token becomes a 256-dimensional vector          |
| Attention Heads | 4       | 4 parallel attention patterns per layer (256/4=64 each) |
| Vocab size      | ~65     | Number of unique characters in Shakespeare           |
| Context length  | 128     | Model sees 128 chars at a time to predict the next   |
| Batch size      | 32      | 32 sequences processed in parallel per training step |
| Learning rate   | 3e-4    | Standard AdamW rate for small transformers            |
| Dropout         | 0.1     | 10% of neurons randomly zeroed for regularization    |

---

## 3. Project Structure

```
LLM Sample/
├── plan.md                    ← This roadmap
├── prepare_data.py            ← Download Shakespeare dataset
├── test_chunk_1_1.py          ← Chunk 1.1 verification tests
│
├── data/
│   └── shakespeare.txt        ← ~1.1M chars of Shakespeare
│
├── model/
│   ├── __init__.py            ← Package init
│   ├── config.py              ← All hyperparameters (central config)
│   ├── tokenizer.py           ← char→int and int→char mappings
│   ├── dataset.py             ← PyTorch Dataset + DataLoader
│   ├── embedding.py           ← Token + Positional embeddings
│   ├── attention.py           ← Masked Multi-Head Self-Attention
│   ├── feedforward.py         ← 2-layer MLP with GELU
│   ├── transformer_block.py   ← One complete transformer block
│   └── minigpt.py             ← Full MiniGPT model (all blocks stacked)
│
├── train.py                   ← Training loop with loss logging
├── generate.py                ← Autoregressive text generation
└── checkpoints/               ← Saved model checkpoints (created by train.py)
```

---

## 4. Implementation Phases & Checklist

---

### PHASE 1: FOUNDATION

#### ✅ Chunk 1.1 — Data Pipeline & Tokenizer
> **One-liner:** Download Shakespeare, build char-level tokenizer, create shifted input→target pairs, wrap in DataLoader.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Create `config.py` with all hyperparameters in one class | ✅ Done | `model/config.py` |
| 2 | Download Tiny Shakespeare dataset (~1.1M characters) | ✅ Done | `prepare_data.py` → `data/shakespeare.txt` |
| 3 | Build `CharTokenizer`: encode(text→ints), decode(ints→text) | ✅ Done | `model/tokenizer.py` |
| 4 | Build `TextDataset`: returns (input, target) pairs shifted by 1 | ✅ Done | `model/dataset.py` |
| 5 | Build `create_dataloaders()`: train/val split, batching | ✅ Done | `model/dataset.py` |
| 6 | Write and pass verification tests for all above | ✅ Done | `test_chunk_1_1.py` |

**Key concepts learned:**
- Tokenization: `"hello"` → `[46, 43, 50, 50, 53]` → `"hello"` (roundtrip)
- Training objective: at every position, predict the **next** character
- `Input: "First Ci"` → `Target: "irst Cit"` (shifted by 1)
- DataLoader produces batches of shape `(batch_size, block_size)` = `(32, 128)`

---

#### ✅ Chunk 1.2 — Token Embedding + Positional Encoding
> **One-liner:** Convert integer token IDs into learnable 256-dim vectors and add positional information so the model knows token order.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Implement `nn.Embedding(vocab_size, n_embd)` for token lookup | ✅ Done | `model/embedding.py` |
| 2 | Implement `nn.Embedding(block_size, n_embd)` for position lookup | ✅ Done | `model/embedding.py` |
| 3 | Combine: `output = tok_emb(tokens) + pos_emb(positions)` | ✅ Done | `model/embedding.py` |
| 4 | Add dropout after combining embeddings | ✅ Done | `model/embedding.py` |
| 5 | Write shape-verification test (batch, seq_len) → (batch, seq_len, 256) | ✅ Done | `test_chunk_1_2.py` |

**Key concepts to learn:**
- `nn.Embedding` is a lookup table: integer → dense vector (learnable weights)
- Without positional encoding, `"AB"` and `"BA"` look identical to the model
- Token embedding captures **what** a token is; position embedding captures **where** it is
- Both are learned during training (not hardcoded like in original Transformer paper)

---

### PHASE 2: THE TRANSFORMER BLOCK

#### ✅ Chunk 2.1 — Single-Head Masked Self-Attention
> **One-liner:** Implement Q·K^T/√d scaled dot-product attention with a causal mask that prevents each token from seeing future tokens.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Create Q, K, V linear projections (`nn.Linear`) | ✅ Done | `model/attention.py` |
| 2 | Compute attention scores: `QK^T / √d_k` | ✅ Done | `model/attention.py` |
| 3 | Apply causal (lower-triangular) mask: future = -∞ | ✅ Done | `model/attention.py` |
| 4 | Apply softmax to get attention weights | ✅ Done | `model/attention.py` |
| 5 | Multiply weights × V to get output | ✅ Done | `model/attention.py` |
| 6 | Test: verify mask blocks future, output shape correct | ✅ Done | `test_chunk_2_1.py` |

**Key concepts to learn:**
- **Query** = "What am I looking for?", **Key** = "What do I contain?", **Value** = "What do I give?"
- Score = how much token_i should attend to token_j
- Causal mask: token at position 3 can see positions 0,1,2,3 but NOT 4,5,6...
- This is what makes it a **decoder** — it can only look backward

---

#### ✅ Chunk 2.2 — Multi-Head Attention
> **One-liner:** Run multiple attention heads in parallel (each on a slice of the embedding), concatenate results, and project back to full dimension.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Split embedding dim across heads: 256 / 4 = 64 per head | ✅ Done | `model/attention.py` |
| 2 | Run heads in parallel (reshape, not separate modules) | ✅ Done | `model/attention.py` |
| 3 | Concatenate head outputs back to 256-dim | ✅ Done | `model/attention.py` |
| 4 | Apply output projection (`nn.Linear(n_embd, n_embd)`) | ✅ Done | `model/attention.py` |
| 5 | Add attention dropout | ✅ Done | `model/attention.py` |
| 6 | Test: verify multi-head output shape, compare with single-head | ✅ Done | `test_chunk_2_2.py` |

**Key concepts to learn:**
- One head might learn "attend to the previous word"
- Another might learn "attend to the subject of the sentence"
- Multiple heads = multiple relationship patterns learned simultaneously
- Efficient: reshape trick instead of separate modules (same computation, faster)

---

#### ✅ Chunk 2.3 — Feed-Forward Network + LayerNorm
> **One-liner:** Build the MLP that processes each token independently (expand→GELU→contract) and LayerNorm for training stability.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Implement 2-layer MLP: Linear(256→1024) → GELU → Linear(1024→256) | ✅ Done | `model/feedforward.py` |
| 2 | Add dropout after second linear | ✅ Done | `model/feedforward.py` |
| 3 | Understand `nn.LayerNorm` (normalize across embedding dim) | ✅ Done | (tested in `test_chunk_2_3.py`) |
| 4 | Test: verify FFN output shape, LayerNorm behavior | ✅ Done | `test_chunk_2_3.py` |

**Key concepts to learn:**
- Attention figures out **which** tokens to combine; FFN **processes** the result
- Expand to 4× (256→1024) gives the network more capacity to learn complex functions
- GELU activation: smooth version of ReLU, used in GPT-2/3
- LayerNorm: normalize each token's embedding to mean=0, var=1 → stable gradients

---

#### ✅ Chunk 2.4 — Full Transformer Block
> **One-liner:** Assemble one complete block: LayerNorm → MultiHeadAttention → Residual → LayerNorm → FFN → Residual.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Wire up: `x = x + attn(norm1(x))` (pre-norm + residual) | ✅ Done | `model/transformer_block.py` |
| 2 | Wire up: `x = x + ffn(norm2(x))` (pre-norm + residual) | ✅ Done | `model/transformer_block.py` |
| 3 | Test: input shape = output shape, gradient flows | ✅ Done | `test_chunk_2_4.py` |

**Key concepts to learn:**
- **Residual connection** (`x + sublayer(x)`): lets gradients flow directly, prevents vanishing
- **Pre-norm** (norm before attention/FFN): more stable training than post-norm
- This single block is the **repeating unit** — stack 4 of these = our model's core

---

### PHASE 3: THE FULL MODEL

#### ✅ Chunk 3.1 — MiniGPT Model Class *(Done — 14/14 tests pass)*
> **One-liner:** Stack token+position embeddings, 4 transformer blocks, final LayerNorm, and a linear head that outputs logits over the vocabulary.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Token embedding + positional embedding (from Chunk 1.2) | ✅ Done | `model/minigpt.py` |
| 2 | Stack N=4 `TransformerBlock` modules using `nn.ModuleList` | ✅ Done | `model/minigpt.py` |
| 3 | Final `nn.LayerNorm(n_embd)` after all blocks | ✅ Done | `model/minigpt.py` |
| 4 | Output head: `nn.Linear(n_embd, vocab_size)` → logits | ✅ Done | `model/minigpt.py` |
| 5 | `forward(idx)`: full pass from token IDs to logits | ✅ Done | `model/minigpt.py` |
| 6 | Count and print total parameters | ✅ Done | `model/minigpt.py` |
| 7 | Test: verify logits shape `(batch, seq_len, vocab_size)` | ✅ Done | `test_chunk_3_1.py` |

**Results:** 14 tests, 14 passed — 3,204,929 parameters (3.20M) with weight tying. Initial loss ≈ 4.24 (expected ~4.17 for uniform). All gradients flow through 53 parameter groups. Causal property verified.

**Key concepts learned:**
- The model is just: **embed → transform × N → norm → project to vocab**
- Logits = raw scores before softmax (one score per character in vocabulary)
- Parameter count: 3.2M parameters (tiny vs GPT-3's 175B)
- **Weight tying:** output_head.weight = token_embedding.weight saves parameters and improves learning
- **nn.ModuleList:** properly registers sub-modules vs plain Python list
- **Custom init:** Normal(0, 0.02) for weights, ones/zeros for LayerNorm (GPT-2 style)

---

#### ✅ Chunk 3.2 — Loss Computation & Training Loop *(Done — 14/14 tests pass)*
> **One-liner:** Compute CrossEntropyLoss between predicted logits and true next tokens, backpropagate, update weights with AdamW.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Flatten logits to `(B*T, vocab_size)` and targets to `(B*T,)` | ✅ Done | `train.py` |
| 2 | `nn.CrossEntropyLoss()` compares predicted vs actual next token | ✅ Done | `train.py` |
| 3 | `loss.backward()` → compute gradients for all parameters | ✅ Done | `train.py` |
| 4 | `optimizer.step()` → update weights, `optimizer.zero_grad()` | ✅ Done | `train.py` |
| 5 | Implement full training loop with epoch/batch iteration | ✅ Done | `train.py` |
| 6 | Add periodic validation loss evaluation | ✅ Done | `train.py` |
| 7 | Add gradient clipping (`torch.nn.utils.clip_grad_norm_`) | ✅ Done | `train.py` |
| 8 | Test: verify loss decreases over a few steps | ✅ Done | `test_chunk_3_2.py` |

**Results:** 14 tests, 14 passed. `compute_loss` correctly flattens (B,T,V)→(B*T,V). Initial loss ≈ 4.24 (expected ~4.17 for uniform 65-char vocab). Loss decreases 99.8% on overfit test (1.92→0.004 in 369 steps). Full training loop with AdamW (lr=3e-4, wd=0.01), gradient clipping (max_norm=1.0), periodic eval, best-val tracking. Shakespeare mini-training: loss 4.20 → 3.12 (25.7% decrease in 30 steps). Checkpoint save/load roundtrip verified.

**Key concepts learned:**
- CrossEntropyLoss: measures how wrong the prediction probability distribution is
- Initial loss should be ~4.17 (= -ln(1/65), random guess over 65 chars)
- Backpropagation: chain rule computes ∂loss/∂weight for every weight
- AdamW: adaptive learning rate optimizer (better than plain SGD)
- Gradient clipping: cap total gradient norm to prevent exploding gradients
- `@torch.no_grad()`: disable gradient tracking during evaluation for speed/memory
- `set_to_none=True`: more efficient than zeroing gradients

---

### PHASE 4: TRAINING & INFERENCE

#### ✅ Chunk 4.1 — Train on Shakespeare *(Done — 10/10 tests pass)*
> **One-liner:** Run the full training loop for multiple epochs, log loss curves, save model checkpoint.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Enhanced train.py with CLI max_steps, checkpoint_dir, best checkpoint auto-saving | ✅ Done | `train.py` |
| 2 | Print train/val loss every N steps with timing and best markers | ✅ Done | `train.py` |
| 3 | Auto-save best model checkpoint during training (`checkpoint_dir/best_model.pt`) | ✅ Done | `train.py` |
| 4 | Full pipeline verified: loss drops from ~4.17 → ~2.66 (37.6% ↓ in 100 steps, full model) | ✅ Done | `test_chunk_4_1.py` |

**Results:** 10 tests, 10 passed (377.1s). Full data pipeline verified (1.1M chars → DataLoaders). Initial loss ≈ 4.17 (random guess over 65 chars, as expected). Small model (106K params): 28.7% loss decrease in 200 steps at 12-16 steps/sec. Full model (3.2M params): 37.6% loss decrease (4.26 → 2.66) in 100 steps at 0.4 steps/sec. Best checkpoint auto-saved during training. Checkpoint save/load roundtrip preserves learning. Diminishing returns verified (early drops >> later drops). Model prefers Shakespeare over random text (54.8% better). Reproducibility confirmed (same seed → identical results).

**Training speed estimate (full model, CPU):**
- 0.4 steps/sec → 5000 steps ≈ ~216 min (~3.6 hours)
- Run: `python train.py` (5000 steps default) or `python train.py 1000` (quick)

**What was observed:**
- First 50 steps: loss drops rapidly from ~4.17 → ~3.18 (model learns character frequencies)
- Steps 50-200: continued decrease to ~2.97 (common patterns learned)
- Full model learns faster than small model (more capacity → more features captured)
- Diminishing returns: step 0→300 drops 1.33 loss units, but step 300→500 only drops 0.08

---

#### ✅ Chunk 4.2 — Text Generation (Inference) *(Done)*
> **One-liner:** Given a prompt, autoregressively predict one token at a time by feeding model output back as input, with temperature and top-k sampling.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Load trained model in `model.eval()` mode (no gradients) | ✅ Done | `generate.py` |
| 2 | Implement greedy decoding: always pick highest-probability token | ✅ Done | `generate.py` |
| 3 | Implement temperature scaling: control randomness of output | ✅ Done | `generate.py` |
| 4 | Implement top-k sampling: sample from top-k most likely tokens | ✅ Done | `generate.py` |
| 5 | Generate text from various prompts and print results | ✅ Done | `generate.py` |

**Results:** 10 tests, 10 passed (33.1s). Autoregressive generation works end-to-end. Greedy decoding (T=0) is deterministic — 3 identical runs confirmed. Temperature scaling verified: T=0.1 produces 19 unique chars, T=2.0 produces 63 unique chars. Top-k=1 equals greedy (argmax), top_k=vocab_size equals no filtering. Context window sliding works for sequences > block_size (530 chars generated with block_size=64). All output characters stay in vocabulary across all temperatures. Convenience wrappers (greedy_decode, sample) match direct generate() calls. Seed reproducibility confirmed (seed=42 → identical output 3/3). Checkpoint round-trip: loaded model produces identical greedy output as original.

**Key concepts learned:**
- **Autoregressive**: generate one token, append it, generate next, repeat
- **Temperature < 1**: more confident/repetitive, **> 1**: more random/creative
- **Top-k**: only consider the k most likely next tokens (reduces gibberish)
- The generation loop keeps going until max length or end-of-sequence
- Context window cropping: sequences beyond block_size use a sliding window

---

### PHASE 5: OBSERVATION & EXPERIMENTATION

#### ✅ Chunk 5.1 — Analysis & Visualization *(Done)*
> **One-liner:** Plot training/validation loss curves, generate sample outputs at different training stages, experiment with hyperparameters.

| # | Task | Status | File |
|---|------|--------|------|
| 1 | Plot train vs validation loss over time | ✅ Done | `analyze.py` |
| 2 | Save sample generated text every N steps during training | ✅ Done | `analyze.py` |
| 3 | Experiment: what happens with 2 layers vs 8 layers? | ✅ Done | `analyze.py` |
| 4 | Experiment: what happens with larger/smaller context? | ✅ Done | `analyze.py` |
| 5 | Analyze attention patterns (which tokens attend to which?) | ✅ Done | `analyze.py` |

**Results (10/10 tests pass in 13.2s):**
- `plot_loss_curves()` — plots train/val loss with random baseline & best-val star
- `plot_multiple_loss_curves()` — overlays multiple experiments for comparison
- `train_with_samples()` — custom training loop that generates text every N steps
- `save_samples_report()` — writes evolution samples to readable text file
- `experiment_layers()` — trains models with different layer depths, plots comparison
- `experiment_context()` — trains models with different block_sizes, plots comparison
- `extract_attention_weights()` — returns (1, n_heads, T, T) weights per layer
- `plot_attention_heatmap()` — single head visualization
- `plot_all_attention_heads()` — grid of all layers × heads
- `analyze_attention_patterns()` — entropy, position delta, diagonal strength per head
- `quick_train()` — convenience wrapper for ad-hoc experiments

**What a small model CAN learn:**
- ✅ Character-level grammar and spelling
- ✅ Common words and phrases
- ✅ Shakespeare-like sentence structure
- ✅ Speaker labels and stage directions

**What a small model CANNOT learn:**
- ❌ Deep plot coherence
- ❌ Long-range reasoning
- ❌ Factual knowledge
- ❌ These require billions of parameters + massive data

---

## 5. Data Flow Summary (End-to-End)

```
TRAINING:
  "First Citizen" → encode → [18,47,56,57,58,1,15,47,58,47,64,43,52]
       ↓
  Input:  [18,47,56,57,58,1,15,47,58,47,64,43]   (positions 0-11)
  Target: [47,56,57,58,1,15,47,58,47,64,43,52]   (positions 1-12)
       ↓
  Token Embed + Position Embed → (1, 12, 256) tensor
       ↓
  4 × TransformerBlock → (1, 12, 256) tensor
       ↓
  Linear head → (1, 12, 65) logits
       ↓
  CrossEntropyLoss(logits vs target) → scalar loss
       ↓
  loss.backward() → gradients → optimizer.step() → weights updated

INFERENCE:
  "To be" → encode → [32,53,1,40,43]
       ↓
  Model → logits[:, -1, :] → softmax → probabilities for next char
       ↓
  Sample next token → decode → "," (for example)
       ↓
  Append: "To be," → repeat → "To be, or not to be"
```

---

## 6. Progress Log

| Date       | Chunk | Status    | Notes                                          |
|-----------|-------|-----------|-------------------------------------------------|
| 2026-02-24 | 1.1   | ✅ Done   | Config, Shakespeare download, tokenizer, dataset, dataloader, tests pass |
| 2026-02-24 | 1.2   | ✅ Done   | Token + positional embeddings, 8/8 tests pass (shape, dropout, gradients, Shakespeare integration) |
| 2026-02-24 | 2.1   | ✅ Done   | Single-head masked self-attention, 10/10 tests pass (causal mask, scaling, Q/K/V gradients, integration) |
| —          | 2.2   | ✅ Done   | Multi-head attention, efficient reshape trick, 12/12 tests pass (shape, causal mask per head, weights sum to 1, different patterns per head, param count 262K, various head counts, dropout, gradient flow, embedding integration, output projection, √head_dim scaling, single-token edge case) |
| —          | 2.3   | ✅ Done   | FeedForward MLP (256→1024→256, GELU, dropout) + LayerNorm understanding, 14/14 tests pass (shape, params 525K, GELU nonlinearity, dropout, gradient flow, position independence, attention integration, various sizes, LN normalization, per-token independence, learnable γ/β, LN+FFN pipeline) |
| —          | 2.4   | ✅ Done   | TransformerBlock (pre-norm, residual connections), 12/12 tests pass (shape, params 788K, residual, pre-norm, gradient flow, dropout, stackable×4, causal, embedding integration, various configs) |
| —          | 3.1   | ✅ Done   | MiniGPT model class (weight tying, 3.2M params), 14/14 tests pass |
| —          | 3.2   | ✅ Done   | Loss computation & training loop (compute_loss, estimate_loss, train, save/load checkpoint), 14/14 tests pass |
| —          | 4.1   | ✅ Done   | Train on Shakespeare: enhanced train.py (CLI, checkpoint_dir, best auto-save), 10/10 tests pass (377s). Full model 3.2M params: loss 4.26→2.66 (37.6%↓). Speed: 0.4 steps/sec on CPU. |
| —          | 4.2   | ✅ Done   | Text Generation (Inference): generate.py with greedy, temperature, top-k sampling. 10/10 tests pass (33s). Autoregressive generation, context window sliding, seed reproducibility, checkpoint round-trip all verified. |
