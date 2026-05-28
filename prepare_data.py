"""
==========================================================================
 CHUNK 1.1 — prepare_data.py — Download and Prepare Shakespeare Dataset
==========================================================================

WHAT THIS DOES:
    1. Downloads Shakespeare's complete works (~1MB of text)
    2. Saves it to data/shakespeare.txt
    3. This is the text our Mini-GPT will learn from

WHY SHAKESPEARE?
    - Small enough to train on a laptop CPU in reasonable time
    - Rich enough vocabulary and structure for the model to learn patterns
    - Classic choice used by Karpathy's nanoGPT and many tutorials
    - Has clear stylistic patterns the model can pick up

SOURCE:
    Andrej Karpathy's char-rnn dataset (hosted on GitHub)
    ~1.1MB, ~1.1 million characters, ~40,000 lines
==========================================================================
"""

import os
import requests


def download_shakespeare(save_path: str = "data/shakespeare.txt") -> str:
    """
    Download the Tiny Shakespeare dataset.

    Returns:
        The full text as a string.
    """
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Download only if we don't already have it
    if os.path.exists(save_path):
        print(f"[Data] File already exists: {save_path}")
        with open(save_path, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        print(f"[Data] Downloading Shakespeare dataset...")
        response = requests.get(url)
        response.raise_for_status()
        text = response.text

        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f"[Data] Saved to: {save_path}")

    # Print dataset statistics
    print(f"[Data] Total characters: {len(text):,}")
    print(f"[Data] Total lines:      {text.count(chr(10)):,}")
    print(f"[Data] First 200 chars:")
    print(f"  {repr(text[:200])}")
    print()

    return text


if __name__ == "__main__":
    text = download_shakespeare()
