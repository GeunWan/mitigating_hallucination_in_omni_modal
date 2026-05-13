"""Stratified sampling so each class / noise method contributes roughly equally."""

from __future__ import annotations
import random
from collections import defaultdict
from typing import Iterable


def stratified_indices(
    labels: Iterable[str],
    n_per_class: int,
    seed: int = 42,
) -> list[int]:
    """Return a seed-stable list of indices that draws up to n_per_class per label.

    Classes with fewer samples than n_per_class are taken entirely. Order
    within the returned list is deterministic given the seed.
    """
    buckets: dict[str, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        buckets[str(label)].append(i)

    rng = random.Random(seed)
    picked: list[int] = []
    for label in sorted(buckets):
        pool = buckets[label]
        take = pool if len(pool) <= n_per_class else rng.sample(pool, n_per_class)
        picked.extend(take)
    picked.sort()
    return picked


def uniform_indices(n_total: int, n_pick: int, seed: int = 42) -> list[int]:
    """For ASR/S2TT where no natural class axis exists, just shuffle-and-slice."""
    rng = random.Random(seed)
    idx = list(range(n_total))
    rng.shuffle(idx)
    return sorted(idx[:n_pick])
