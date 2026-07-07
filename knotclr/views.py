"""Random-view generation: the augmentation engine for contrastive training.

Policy (see the plan review, "view-distribution leakage"): every view is
first inflated with crossing-increasing moves to a target size drawn
uniformly from [min_n, max_n] regardless of the base knot's crossing number,
then mixed with a burst of neutral/shuffling moves. This makes the crossing
count of a view (nearly) independent of the base knot, so probes cannot read
minimal crossing number off view statistics.
"""

from __future__ import annotations

import random

from knotclr.diagram import Diagram
from knotclr import reidemeister as R

MIN_VIEW_N = 14
MAX_VIEW_N = 24


def _random_site(diagram: Diagram, kinds: tuple[str, ...], rng: random.Random):
    sites = R.enumerate_moves(diagram, kinds)
    return rng.choice(sites) if sites else None


def random_view(
    base: Diagram,
    rng: random.Random,
    min_n: int = MIN_VIEW_N,
    max_n: int = MAX_VIEW_N,
    mix_moves: int = 8,
) -> Diagram:
    target = rng.randint(min_n, max_n)
    cur = base
    # inflate: R2+ (weight 2) / R1+ (1), with R3 shuffles sprinkled in
    while cur.n < target:
        roll = rng.random()
        if roll < 0.20:
            site = _random_site(cur, ("r3",), rng)
            if site is not None:
                cur = R.apply_move(cur, site)
                continue
        kinds = ("r2+",) if (rng.random() < 0.67 and cur.n + 2 <= target) else ("r1+",)
        site = _random_site(cur, kinds, rng)
        if site is None:
            site = _random_site(cur, ("r1+",), rng)
        cur = R.apply_move(cur, site)
    # mix: neutral-biased shuffling, staying within [3, max_n]
    for _ in range(mix_moves):
        choices: list[tuple[str, ...]] = [("r3",), ("r3",)]
        if cur.n + 2 <= max_n:
            choices.append(("r2+", "r1+"))
        if cur.n - 2 >= min_n:
            choices.append(("r2-", "r1-"))
        site = None
        rng.shuffle(choices)
        for kinds in choices:
            site = _random_site(cur, kinds, rng)
            if site is not None:
                break
        if site is not None:
            cur = R.apply_move(cur, site)
    return cur
