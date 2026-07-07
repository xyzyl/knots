"""Tokenization of PD codes into fixed-length integer sequences.

Sequence layout: [CLS] (SIGN a b c d) x n [SEP] [PAD]...
- SIGN token per crossing (X+ / X-), arc labels 1..2n as offset tokens.
- max_crossings=24 -> seq_len 122, padded to 128; vocab fits in uint8.

Two labeling modes:
- canonical: deterministic arc numbering + sorted crossing order (used by
  the supervised baseline; option (a) in the plan)
- random: random starting edge for arc numbering + shuffled crossing order,
  making the arbitrary PD-code gauge an additional free augmentation for
  contrastive training (option (b))
"""

from __future__ import annotations

import random

import numpy as np

from knotclr.diagram import Diagram

MAX_CROSSINGS = 24
SEQ_LEN = 128

PAD, CLS, SEP, XPOS, XNEG = 0, 1, 2, 3, 4
ARC_BASE = 5  # arc label k (1..2*MAX_CROSSINGS) -> token ARC_BASE + k - 1
VOCAB_SIZE = ARC_BASE + 2 * MAX_CROSSINGS  # 53


def encode(diagram: Diagram, mode: str = "canonical",
           rng: random.Random | None = None) -> np.ndarray:
    """Encode a diagram as a uint8 token sequence of length SEQ_LEN."""
    n = diagram.n
    if n > MAX_CROSSINGS:
        raise ValueError(f"diagram has {n} crossings > {MAX_CROSSINGS}")
    if mode == "canonical":
        pd = list(diagram.canonical_code())
    elif mode == "random":
        assert rng is not None
        starts = [d for d in range(4 * n) if diagram.is_out_dart(d)]
        pd = diagram._pd_from(rng.choice(starts))
        rng.shuffle(pd)
    else:
        raise ValueError(f"unknown mode {mode}")

    out = np.zeros(SEQ_LEN, dtype=np.uint8)
    out[0] = CLS
    i = 1
    for c, tup in enumerate(pd):
        a, b, cc, d = tup
        # sign is recoverable from labels: over enters at slot 3 iff b = d+1
        sign_tok = XPOS if b == d % (2 * n) + 1 else XNEG
        out[i] = sign_tok
        out[i + 1: i + 5] = [ARC_BASE + a - 1, ARC_BASE + b - 1,
                             ARC_BASE + cc - 1, ARC_BASE + d - 1]
        i += 5
    out[i] = SEP
    return out
