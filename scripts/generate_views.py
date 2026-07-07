"""Pre-generate tokenized diagram views for all splits.

Views are stored in CANONICAL gauge (deterministic arc numbering); the
training dataloader applies random cyclic label shifts + crossing-order
shuffles at batch time, which is exactly the PD-code gauge group, so stored
views still yield fresh token sequences every epoch.

Output per split: data/views/tokens_{split}.npy  [N, SEQ_LEN] uint8
                  data/views/knot_{split}.npy    [N] int32 (knots.id)

Usage: python scripts/generate_views.py [--db data/knots.sqlite]
           [--out data/views] [--train 50 --val 12 --test 12 --ood 6]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knotclr.diagram import Diagram
from knotclr.tokenize import SEQ_LEN, encode
from knotclr.views import random_view


def make_views(task):
    knot_id, pd_json, n_views, seed = task
    rng = random.Random(seed)
    base = Diagram.from_pd([tuple(t) for t in json.loads(pd_json)])
    toks = np.zeros((n_views, SEQ_LEN), np.uint8)
    for i in range(n_views):
        toks[i] = encode(random_view(base, rng), "canonical")
    return knot_id, toks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/knots.sqlite")
    ap.add_argument("--out", default="data/views")
    ap.add_argument("--train", type=int, default=50)
    ap.add_argument("--val", type=int, default=12)
    ap.add_argument("--test", type=int, default=12)
    ap.add_argument("--ood", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20260707)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(args.db)

    for split in ("train", "val", "test", "ood"):
        n_views = getattr(args, split)
        rows = conn.execute(
            "SELECT id, pd FROM knots WHERE split = ? ORDER BY id", (split,)
        ).fetchall()
        tasks = [
            (kid, pd, n_views, hash((args.seed, split, kid)) & 0x7FFFFFFF)
            for kid, pd in rows
        ]
        t0 = time.time()
        all_ids = []
        all_toks = []
        with mp.Pool(args.workers) as pool:
            for i, (kid, toks) in enumerate(
                pool.imap_unordered(make_views, tasks, chunksize=16)
            ):
                all_ids.append(np.full(len(toks), kid, np.int32))
                all_toks.append(toks)
                if (i + 1) % 2000 == 0:
                    rate = (i + 1) / (time.time() - t0)
                    print(f"  {split}: {i+1}/{len(tasks)} knots ({rate:.0f}/s)", flush=True)
        ids = np.concatenate(all_ids)
        toks = np.concatenate(all_toks)
        order = np.argsort(ids, kind="stable")
        np.save(out / f"tokens_{split}.npy", toks[order])
        np.save(out / f"knot_{split}.npy", ids[order])
        print(
            f"{split}: {len(ids)} views of {len(tasks)} knots "
            f"in {time.time()-t0:.0f}s -> {out}/tokens_{split}.npy",
            flush=True,
        )


if __name__ == "__main__":
    main()
