"""KnotInfo census access: parsed PD codes + invariant ground truth.

Wraps `database_knotinfo` (pure-data pip package, no Regina/SnapPy needed).
Records are filtered to actual knots with usable PD codes (the table's first
row is a header and 0_1 has no crossings).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from knotclr.diagram import Diagram


@dataclass(frozen=True)
class CensusKnot:
    name: str
    crossing_number: int
    pd: tuple[tuple[int, int, int, int], ...]
    determinant: int
    signature: int
    alternating: bool

    def diagram(self) -> Diagram:
        return Diagram.from_pd(list(self.pd))


def parse_pd_string(s: str) -> tuple[tuple[int, int, int, int], ...]:
    data = json.loads(s)
    return tuple(tuple(x) for x in data)


@lru_cache(maxsize=1)
def load_census(max_crossings: int = 13) -> list[CensusKnot]:
    import database_knotinfo

    out = []
    for rec in database_knotinfo.link_list():
        name = rec.get("name", "")
        cat = rec.get("category", "").rstrip("an")
        if not cat.isdigit() or int(cat) < 3 or int(cat) > max_crossings:
            continue
        try:
            pd = parse_pd_string(rec["pd_notation"])
        except (KeyError, json.JSONDecodeError):
            continue
        out.append(
            CensusKnot(
                name=name,
                crossing_number=int(cat),
                pd=pd,
                determinant=int(rec["determinant"]),
                signature=int(rec["signature"]),
                alternating=rec.get("alternating", "") == "Y",
            )
        )
    return out
