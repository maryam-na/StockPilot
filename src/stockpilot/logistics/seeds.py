"""Stable deterministic seeds for synthetic logistics scenarios."""

from __future__ import annotations

import hashlib
import random


def stable_seed(random_seed: int, *parts: object) -> int:
    """Return a deterministic 32-bit seed without using Python's hash()."""
    text = "|".join([str(random_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def seeded_rng(random_seed: int, *parts: object) -> random.Random:
    """Return a Random instance backed by a stable seed."""
    return random.Random(stable_seed(random_seed, *parts))
