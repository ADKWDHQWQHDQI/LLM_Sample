"""
═══════════════════════════════════════════════════════════════════════
 MiniGPT Interactive Chat — Simple Prompt/Response Interface
═══════════════════════════════════════════════════════════════════════

Usage:
    python chat.py                    # Use best checkpoint, default settings
    python chat.py --length 100       # Generate 100 chars per response
    python chat.py --temp 1.0         # More creative responses

"""
import sys
import os
import time

# Ensure UTF-8 output
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

# Import from generate.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate import load_model, generate


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Interactive chat with MiniGPT")
    parser.add_argument(
        '--checkpoint', '-c', 
        default=None,
        help="Path to checkpoint (default: checkpoints/best_model.pt)"
    )
    parser.add_argument(
        '--length', '-l', 
        type=int, 
        default=200,
        help="Response length in characters (default: 200)"
    )
    parser.add_argument(
        '--temperature', '-t', 
        type=float, 
        default=0.8,
        help="Temperature for sampling 0.0-1.5 (default: 0.8)"
    )
    parser.add_argument(
        '--top-k', '-k', 
        type=int, 
        default=10,
        help="Top-k filtering (default: 10)"
    )
    args = parser.parse_args()

    # ─── Find checkpoint ──────────────────────────────────────────────
    if args.checkpoint is None:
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
            print("Run training first: python train.py 5000")
            sys.exit(1)
    else:
        checkpoint_path = args.checkpoint
        if not os.path.exists(checkpoint_path):
            print(f"ERROR: Checkpoint not found: {checkpoint_path}")
            sys.exit(1)

    # ─── Load model ───────────────────────────────────────────────────
    print("═" * 70)
    print("  🎭 MiniGPT Interactive Chat — Shakespeare Edition")
    print("═" * 70)
    print()
    print(f"  Loading model from: {os.path.basename(checkpoint_path)}")
    
    t_load = time.time()
    model, tokenizer = load_model(checkpoint_path)
    load_time = time.time() - t_load
    
    print(f"  Model parameters: {model.count_parameters():,}")
    print(f"  Load time: {load_time:.1f}s")
    print()

    # ─── Settings ─────────────────────────────────────────────────────
    temperature = args.temperature
    top_k = args.top_k
    length = args.length

    print("─" * 70)
    print("  📝 How to use:")
    print("     • Type any prompt and press Enter")
    print("     • Use \\n for newlines (e.g., 'ROMEO:\\nO, ')")
    print("     • Commands: /temp, /topk, /len, /settings, /help, /quit")
    print()
    print(f"  ⚙️  Current settings: T={temperature}, top-k={top_k}, length={length}")
    print(f"  ⏱️  Expected time: ~{length*0.77:.0f}s per response")
    print("─" * 70)
    print()

    # ─── Interactive loop ─────────────────────────────────────────────
    while True:
        try:
            user_input = input("You 💬 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n  👋 Goodbye!")
            sys.exit(0)

        if not user_input:
            continue

        # ─── Commands ─────────────────────────────────────────────────
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()

            if cmd in ("/quit", "/exit", "/q"):
                print("\n  👋 Goodbye!")
                sys.exit(0)

            elif cmd == "/help":
                print()
                print("  Commands:")
                print("    /temp <value>   — set temperature (0.0-1.5)")
                print("    /topk <value>   — set top-k filtering (1-50)")
                print("    /len <value>    — set response length (50-500)")
                print("    /settings       — show current settings")
                print("    /help           — show this help")
                print("    /quit           — exit")
                print()
                print("  Temperature guide:")
                print("    0.3-0.5  → Conservative, coherent")
                print("    0.7-0.9  → Balanced (default)")
                print("    1.0-1.5  → Creative, surprising")
                continue

            elif cmd == "/temp":
                if len(parts) < 2:
                    print(f"  Current temperature: {temperature}")
                else:
                    try:
                        temperature = float(parts[1])
                        temperature = max(0.0, min(2.0, temperature))  # Clamp
                        print(f"  ✓ Temperature set to {temperature:.2f}")
                    except ValueError:
                        print("  ✗ Usage: /temp <number>  (e.g., /temp 0.8)")
                continue

            elif cmd == "/topk":
                if len(parts) < 2:
                    print(f"  Current top-k: {top_k}")
                else:
                    try:
                        top_k = int(parts[1])
                        top_k = max(1, min(65, top_k))  # Clamp to vocab size
                        print(f"  ✓ Top-k set to {top_k}")
                    except ValueError:
                        print("  ✗ Usage: /topk <integer>  (e.g., /topk 10)")
                continue

            elif cmd == "/len":
                if len(parts) < 2:
                    print(f"  Current length: {length} chars (~{length*0.77:.0f}s)")
                else:
                    try:
                        length = int(parts[1])
                        length = max(10, min(1000, length))  # Clamp
                        print(f"  ✓ Length set to {length} chars (~{length*0.77:.0f}s)")
                    except ValueError:
                        print("  ✗ Usage: /len <integer>  (e.g., /len 200)")
                continue

            elif cmd == "/settings":
                print()
                print(f"  Temperature:  {temperature:.2f}")
                print(f"  Top-k:        {top_k}")
                print(f"  Length:       {length} chars (~{length*0.77:.0f}s)")
                print()
                continue

            else:
                print(f"  ✗ Unknown command: {cmd}")
                print(f"  Type /help for available commands")
                continue

        # ─── Generate response from prompt ────────────────────────────
        prompt = user_input.replace("\\n", "\n")

        print()
        print(f"MiniGPT 🎭 > [generating {length} chars...]")
        print()

        t_start = time.time()
        try:
            text = generate(
                model, tokenizer,
                prompt=prompt,
                max_new_tokens=length,
                temperature=temperature,
                top_k=top_k,
            )
            elapsed = time.time() - t_start
            
            print(text)
            print()
            print(f"─ [{length} chars in {elapsed:.1f}s @ {elapsed/length*1000:.0f}ms/char] ─")
            print()
            
        except KeyboardInterrupt:
            print("\n\n  ⚠️  Generation interrupted!")
            print()
            continue
        except Exception as e:
            print(f"\n  ✗ Error during generation: {e}")
            print()
            continue


if __name__ == "__main__":
    main()
