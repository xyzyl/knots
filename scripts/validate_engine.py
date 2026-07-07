"""M1 oracle validation: long random move sequences with invariant checks.

For each sampled census knot, run a random Reidemeister walk. After EVERY
move: structural validation (done inside apply_move), Goeritz determinant
against KnotInfo ground truth, and — while the diagram is small enough for
the bracket state sum — the Jones evaluation at a generic unit-circle point
against the base diagram's value.

Usage: python scripts/validate_engine.py [total_moves] [seed]
"""

from __future__ import annotations

import cmath
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knotclr.census import load_census
from knotclr.invariants import goeritz_determinant, jones_value
from knotclr import reidemeister as R

A_GENERIC = cmath.exp(0.7j)
BRACKET_CAP = 13
MAX_CROSSINGS = 24
WALK_LEN = 40


def main() -> None:
    total_moves = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20260706
    rng = random.Random(seed)

    census = [k for k in load_census() if k.crossing_number <= 10]
    rng.shuffle(census)

    moves_done = 0
    kind_counts: dict[str, int] = {}
    walks = 0
    t0 = time.time()
    idx = 0
    while moves_done < total_moves:
        k = census[idx % len(census)]
        idx += 1
        base = k.diagram()
        v0 = jones_value(base, A_GENERIC)
        cur = base
        for step in range(WALK_LEN):
            sites = R.enumerate_moves(cur)
            usable = [
                m for m in sites
                if not (m[0] == "r1+" and cur.n + 1 > MAX_CROSSINGS)
                and not (m[0] == "r2+" and cur.n + 2 > MAX_CROSSINGS)
            ]
            move = rng.choice(usable)
            cur = R.apply_move(cur, move)  # validates structure internally
            kind_counts[move[0]] = kind_counts.get(move[0], 0) + 1
            moves_done += 1
            det = goeritz_determinant(cur)
            if det != k.determinant:
                raise SystemExit(
                    f"FAIL: determinant {det} != {k.determinant} for {k.name} "
                    f"after {move} at step {step} (seed {seed}, walk {walks})"
                )
            if cur.n <= BRACKET_CAP:
                v = jones_value(cur, A_GENERIC)
                if abs(v - v0) > 1e-6:
                    raise SystemExit(
                        f"FAIL: jones drift for {k.name} after {move} "
                        f"at step {step} (seed {seed}, walk {walks})"
                    )
        walks += 1
        if walks % 25 == 0:
            rate = moves_done / (time.time() - t0)
            print(f"  {moves_done} moves / {walks} walks, {rate:.0f} moves/s", flush=True)

    dt = time.time() - t0
    print(f"PASS: {moves_done} moves over {walks} walks in {dt:.1f}s")
    print(f"move mix: {dict(sorted(kind_counts.items()))}")


if __name__ == "__main__":
    main()
