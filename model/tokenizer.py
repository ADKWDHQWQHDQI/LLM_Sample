"""
==========================================================================
 CHUNK 1.1 — tokenizer.py — Character-Level Tokenizer
==========================================================================

WHAT IS TOKENIZATION?
    A transformer can't read text directly. It needs NUMBERS.
    Tokenization converts text → list of integers, and back.

    There are many tokenization strategies:
    ┌──────────────────────┬──────────────────────────────────────────────┐
    │ Strategy             │ Example: "hello world"                      │
    ├──────────────────────┼──────────────────────────────────────────────┤
    │ Character-level      │ ['h','e','l','l','o',' ','w','o','r','l','d']│
    │ Word-level           │ ['hello', 'world']                          │
    │ Subword (BPE/GPT)    │ ['hel', 'lo', ' world']                    │
    └──────────────────────┴──────────────────────────────────────────────┘

    We use CHARACTER-LEVEL because:
    1. Simplest to understand and implement
    2. No external library needed
    3. Vocabulary is tiny (~65 unique characters for Shakespeare)
    4. Perfect for learning — same concepts apply to BPE at scale

HOW IT WORKS:
    1. Read all text
    2. Find every unique character → that's our vocabulary
    3. Assign each character an integer ID
    4. encode("hello") → [46, 43, 50, 50, 53]   (example IDs)
    5. decode([46, 43, 50, 50, 53]) → "hello"

==========================================================================
"""


class CharTokenizer:
    """
    Character-level tokenizer.

    Builds a vocabulary from a corpus of text, then provides
    encode (text→integers) and decode (integers→text) methods.
    """

    def __init__(self, text: str):
        """
        Build vocabulary from the given text.

        Args:
            text: The full training corpus as a single string.

        Step-by-step:
            1. sorted(set(text)) → unique characters in sorted order
            2. Build two lookup dictionaries:
               - char_to_idx: 'a' → 0, 'b' → 1, ...
               - idx_to_char: 0 → 'a', 1 → 'b', ...
        """
        # Step 1: Extract all unique characters and sort them
        # sorted() gives us a deterministic, reproducible ordering
        self.chars = sorted(set(text))

        # Step 2: The vocabulary size = number of unique characters
        self.vocab_size = len(self.chars)

        # Step 3: Create mapping dictionaries
        # These are the core lookup tables for encoding/decoding
        self.char_to_idx = {ch: i for i, ch in enumerate(self.chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.chars)}

        # Print vocabulary info for learning purposes
        print(f"[Tokenizer] Vocabulary size: {self.vocab_size}")
        print(f"[Tokenizer] Characters: {''.join(self.chars[:20])}...")

    def encode(self, text: str) -> list[int]:
        """
        Convert a string to a list of integer token IDs.

        Example:
            encode("hi") → [46, 47]  (exact IDs depend on vocabulary)

        This is what happens before text enters the model.
        Every character is replaced by its integer ID.
        """
        return [self.char_to_idx[ch] for ch in text]

    def decode(self, indices: list[int]) -> str:
        """
        Convert a list of integer token IDs back to a string.

        Example:
            decode([46, 47]) → "hi"

        This is what happens after the model generates token IDs.
        Every integer ID is replaced by its character.
        """
        return ''.join([self.idx_to_char[i] for i in indices])

    def __repr__(self):
        return f"CharTokenizer(vocab_size={self.vocab_size})"
