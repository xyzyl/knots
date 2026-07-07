"""Assemble the headline table: SSL linear probe vs supervised ceiling vs
raw floor, per invariant (plan §5 Phase 3.3 / §6).

Reads probe_results.json (from probe.linear_probes) and supervised run
metrics from runs.sqlite. Prints a markdown table ranked by
(SSL linear) / (supervised ceiling) on the test split, with OOD alongside.

Usage: python -m probe.report --probe runs/contrastive/base/probe_results.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# probe target -> (supervised run name, metric key)
CEILING_MAP = {
    "signature": ("signature", "acc"),
    "alternating": ("alternating", "acc"),
    "det_mod3": ("det_mod3", "acc"),
    "det_mod5": ("det_mod5", "acc"),
    "det_mod7": ("det_mod7", "acc"),
    "volume": ("volume", "r2"),
}
PROBE_KEY = {  # which probe metric compares to the ceiling
    "signature": "exact",
    "alternating": "acc",
    "det_mod3": "acc",
    "det_mod5": "acc",
    "det_mod7": "acc",
    "volume": "r2",
}


def supervised_ceilings(db: str) -> dict:
    conn = sqlite3.connect(db)
    out = {}
    for name, metrics in conn.execute(
        "SELECT name, metrics FROM runs WHERE kind='supervised' AND metrics IS NOT NULL"
    ):
        m = json.loads(metrics)
        if "final" in m:
            out[name] = m["final"]
    conn.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--runs-db", default="runs.sqlite")
    args = ap.parse_args()

    probe = json.loads(Path(args.probe).read_text())
    ceilings = supervised_ceilings(args.runs_db)

    rows = []
    for target, res in probe.items():
        if not isinstance(res, dict) or target in ("ckpt", "step"):
            continue
        key = PROBE_KEY.get(target)
        metric = key or ("acc" if f"ssl_linear_test" in res and "acc" in res["ssl_linear_test"] else "r2")
        def get(tag, ev):
            d = res.get(f"{tag}_{ev}", {})
            return d.get(metric if key else metric, d.get("r2", d.get("acc")))
        ssl_lin = get("ssl_linear", "test")
        ssl_mlp = get("ssl_mlp", "test")
        ssl_ood = get("ssl_linear", "ood")
        raw = get("raw_linear", "test")
        ceil = None
        if target in CEILING_MAP:
            run_name, ck = CEILING_MAP[target]
            ceil = ceilings.get(run_name, {}).get("test", {}).get(ck)
        ratio = (ssl_lin / ceil) if (ceil and ssl_lin is not None and ceil > 0) else None
        rows.append((target, ssl_lin, ssl_mlp, ssl_ood, raw, ceil, ratio))

    rows.sort(key=lambda r: (r[6] is None, -(r[6] or 0)))
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    print("| invariant | SSL linear | SSL MLP | SSL OOD | raw floor | ceiling | ratio |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join([r[0]] + [fmt(v) for v in r[1:]]) + " |")


if __name__ == "__main__":
    main()
