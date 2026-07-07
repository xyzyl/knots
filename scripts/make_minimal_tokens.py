"""Control dataset: canonical tokens of the MINIMAL census diagrams
(no view inflation). One row per knot type, same file layout as
generate_views.py so ViewStore can load it via --views.

Usage: python scripts/make_minimal_tokens.py [--out data/views_minimal]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knotclr.diagram import Diagram
from knotclr.tokenize import SEQ_LEN, encode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/knots.sqlite")
    ap.add_argument("--out", default="data/views_minimal")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(args.db)
    for split in ("train", "val", "test", "ood"):
        rows = conn.execute(
            "SELECT id, pd FROM knots WHERE split = ? ORDER BY id", (split,)
        ).fetchall()
        toks = np.zeros((len(rows), SEQ_LEN), np.uint8)
        ids = np.zeros(len(rows), np.int32)
        for i, (kid, pd) in enumerate(rows):
            d = Diagram.from_pd([tuple(t) for t in json.loads(pd)])
            toks[i] = encode(d, "canonical")
            ids[i] = kid
        np.save(out / f"tokens_{split}.npy", toks)
        np.save(out / f"knot_{split}.npy", ids)
        print(f"{split}: {len(rows)} minimal diagrams")


if __name__ == "__main__":
    main()
