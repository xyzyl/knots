"""Datasets over pre-generated canonical-gauge views.

Gauge randomization at batch time: stored views are canonical; a random
cyclic arc-label shift plus a crossing-order shuffle is applied on the token
rows directly (pure numpy). This is exactly the PD gauge group, so every
epoch sees fresh token sequences without regenerating diagrams.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from knotclr.tokenize import ARC_BASE, CLS, PAD, SEP, SEQ_LEN


def gauge_randomize(tokens: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random PD gauge transform of a batch of token rows [B, SEQ_LEN]."""
    out = tokens.copy()
    for row in out:
        sep = int(np.argmax(row == SEP))
        n = (sep - 1) // 5
        if n == 0:
            continue
        body = row[1:sep].reshape(n, 5)
        # cyclic label shift
        shift = int(rng.integers(0, 2 * n))
        arcs = body[:, 1:5].astype(np.int32) - ARC_BASE  # 0..2n-1
        body[:, 1:5] = ((arcs + shift) % (2 * n) + ARC_BASE).astype(np.uint8)
        # crossing order shuffle
        body[:] = body[rng.permutation(n)]
    return out


class ViewStore:
    """Loads tokens_{split}.npy / knot_{split}.npy and label columns."""

    def __init__(self, views_dir: str | Path, db_path: str | Path, split: str):
        views_dir = Path(views_dir)
        self.split = split
        self.tokens = np.load(views_dir / f"tokens_{split}.npy")
        self.knot_ids = np.load(views_dir / f"knot_{split}.npy")
        self.db_path = str(db_path)
        # contiguous class index per knot id (for contrastive / retrieval)
        uniq = np.unique(self.knot_ids)
        self.knot_index = {int(k): i for i, k in enumerate(uniq)}
        self.n_knots = len(uniq)
        self.class_of_view = np.array(
            [self.knot_index[int(k)] for k in self.knot_ids], np.int64
        )
        # view row ranges per class (views are sorted by knot id)
        self.class_starts = np.searchsorted(self.knot_ids, uniq)
        self.class_ends = np.append(self.class_starts[1:], len(self.knot_ids))

    def labels(self, columns: str) -> dict[int, tuple]:
        """knot id -> tuple of requested column values."""
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            f"SELECT id, {columns} FROM knots WHERE split = ?", (self.split,)
        ).fetchall()
        conn.close()
        return {r[0]: r[1:] for r in rows}

    def label_array(self, column: str) -> np.ndarray:
        """Per-view label array aligned with self.tokens."""
        m = self.labels(column)
        return np.array([m[int(k)][0] for k in self.knot_ids])


def contrastive_batches(
    store: ViewStore,
    batch_knots: int,
    rng: np.random.Generator,
    stratify_column: np.ndarray | None = None,
):
    """Yield (tokens_a, tokens_b, class_idx) forever.

    Each batch: `batch_knots` distinct knot classes, two distinct views each.
    If stratify_column (per-class ints, e.g. crossing number) is given,
    batches draw classes evenly across its values to counter census skew.
    """
    n_classes = store.n_knots
    if stratify_column is not None:
        groups = [np.flatnonzero(stratify_column == v)
                  for v in np.unique(stratify_column)]
    while True:
        if stratify_column is None:
            classes = rng.choice(n_classes, size=batch_knots, replace=False)
        else:
            per = max(1, batch_knots // len(groups))
            parts = [g[rng.integers(0, len(g), size=min(per, len(g)))]
                     for g in groups]
            classes = np.unique(np.concatenate(parts))
            if len(classes) > batch_knots:
                classes = rng.choice(classes, size=batch_knots, replace=False)
        rows_a = np.empty(len(classes), np.int64)
        rows_b = np.empty(len(classes), np.int64)
        for i, cls in enumerate(classes):
            s, e = store.class_starts[cls], store.class_ends[cls]
            if e - s >= 2:
                a, b = rng.choice(e - s, size=2, replace=False)
            else:
                a = b = 0
            rows_a[i], rows_b[i] = s + a, s + b
        ta = gauge_randomize(store.tokens[rows_a], rng)
        tb = gauge_randomize(store.tokens[rows_b], rng)
        yield ta, tb, classes
