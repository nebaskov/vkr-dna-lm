from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable


def word_freqs(sequences: Iterable[str]) -> dict[str, int]:
    freqs: dict[str, int] = defaultdict(int)
    for seq in sequences:
        freqs[" ".join(seq.upper())] += 1
    return dict(freqs)


def pair_stats(freqs: dict[str, int]) -> dict[tuple[str, str], int]:
    pairs: dict[tuple[str, str], int] = defaultdict(int)
    for word, f in freqs.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[symbols[i], symbols[i + 1]] += f
    return dict(pairs)


def merge_pair(pair: tuple[str, str], freqs: dict[str, int]) -> dict[str, int]:
    pattern = re.compile(r"(?<!\S)" + re.escape(" ".join(pair)) + r"(?!\S)")
    joined = "".join(pair)
    return {pattern.sub(joined, w): f for w, f in freqs.items()}


def apply_merges(word: str, merges: list[tuple[str, str]]) -> list[str]:
    if not word:
        return []
    tokens = list(word)
    for a, b in merges:
        new_tokens: list[str] = []
        i = 0
        joined = a + b
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                new_tokens.append(joined)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens
