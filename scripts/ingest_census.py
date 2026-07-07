"""Build data/knots.sqlite from the KnotInfo census.

One row per knot TYPE (the contrastive class label). Chiral and reversible
knots additionally get a mirror row (PD tuples read clockwise: (a,b,c,d) ->
(a,d,c,b)); amphicheiral knots do NOT, since their mirror is the same knot
and would poison in-batch negatives. Mirror rows negate the signature; other
stored invariants are mirror-insensitive or flagged via is_mirror (Jones
needs t -> 1/t at probe time).

Splits are assigned per knot type: knots <= 12 crossings go 80/10/10 to
train/val/test (seeded, stratified by crossing number); all 13-crossing
knots form the out-of-distribution split. Mirror rows inherit the parent's
split so a chiral pair never straddles splits.

Usage: python scripts/ingest_census.py [db_path]
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knotclr.census import load_census, parse_pd_string
from knotclr.diagram import Diagram
from knotclr.invariants import goeritz_determinant

SCHEMA = """
CREATE TABLE knots (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    base_name TEXT NOT NULL,
    is_mirror INTEGER NOT NULL,
    crossing_number INTEGER NOT NULL,
    pd TEXT NOT NULL,
    determinant INTEGER NOT NULL,
    signature INTEGER NOT NULL,
    volume REAL,
    alternating INTEGER NOT NULL,
    symmetry_type TEXT,
    fibered INTEGER,
    unknotting_number TEXT,
    three_genus TEXT,
    braid_index TEXT,
    jones_vector TEXT,
    alexander_vector TEXT,
    split TEXT NOT NULL
);
CREATE INDEX idx_split ON knots(split);
CREATE INDEX idx_crossing ON knots(crossing_number);
"""


def mirror_pd(pd):
    return tuple((a, d, c, b) for a, b, c, d in pd)


def opt_float(s: str):
    try:
        v = float(s)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def main() -> None:
    db_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/knots.sqlite")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    import database_knotinfo

    raw = {r["name"]: r for r in database_knotinfo.link_list()}
    census = load_census()

    rng = random.Random(20260707)
    split_of: dict[str, str] = {}
    by_crossing: dict[int, list[str]] = {}
    for k in census:
        by_crossing.setdefault(k.crossing_number, []).append(k.name)
    for cn, names in sorted(by_crossing.items()):
        if cn >= 13:
            for n in names:
                split_of[n] = "ood"
            continue
        names = names[:]
        rng.shuffle(names)
        n_val = max(1, round(0.10 * len(names)))
        n_test = max(1, round(0.10 * len(names)))
        for i, n in enumerate(names):
            split_of[n] = "val" if i < n_val else "test" if i < n_val + n_test else "train"

    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    rows = []
    mirrors = 0
    for k in census:
        rec = raw[k.name]
        sym = rec.get("symmetry_type", "").strip()
        vol = opt_float(rec.get("volume", ""))
        base = dict(
            base_name=k.name,
            crossing_number=k.crossing_number,
            determinant=k.determinant,
            volume=vol,
            alternating=int(k.alternating),
            symmetry_type=sym,
            fibered={"Y": 1, "N": 0}.get(rec.get("fibered", "").strip()),
            unknotting_number=rec.get("unknotting_number", "").strip() or None,
            three_genus=rec.get("three_genus", "").strip() or None,
            braid_index=rec.get("braid_index", "").strip() or None,
            jones_vector=rec.get("jones_polynomial_vector", "").strip() or None,
            alexander_vector=rec.get("alexander_polynomial_vector", "").strip() or None,
            split=split_of[k.name],
        )
        rows.append(dict(base, name=k.name, is_mirror=0,
                         pd=json.dumps([list(t) for t in k.pd]),
                         signature=k.signature))
        if sym in ("chiral", "reversible"):
            rows.append(dict(base, name=k.name + "!m", is_mirror=1,
                             pd=json.dumps([list(t) for t in mirror_pd(k.pd)]),
                             signature=-k.signature))
            mirrors += 1

    cols = list(rows[0])
    conn.executemany(
        f"INSERT INTO knots ({','.join(cols)}) VALUES ({','.join(':' + c for c in cols)})",
        rows,
    )
    conn.commit()

    # sanity: mirror PDs import cleanly, flip writhe sign context, keep det
    check = rng.sample([r for r in rows if r["is_mirror"]], 25)
    for r in check:
        d = Diagram.from_pd([tuple(t) for t in json.loads(r["pd"])])
        assert goeritz_determinant(d) == r["determinant"], r["name"]
        orig = Diagram.from_pd([tuple(t) for t in json.loads(
            next(x for x in rows if x["name"] == r["base_name"])["pd"])])
        assert d.writhe() == -orig.writhe(), r["name"]

    n_total = conn.execute("SELECT COUNT(*) FROM knots").fetchone()[0]
    per_split = dict(conn.execute(
        "SELECT split, COUNT(*) FROM knots GROUP BY split").fetchall())
    print(f"wrote {n_total} knot types ({mirrors} mirrors) to {db_path}")
    print(f"splits: {per_split}")
    conn.close()


if __name__ == "__main__":
    main()
