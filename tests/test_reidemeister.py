"""Reidemeister move correctness: invariance, inverses, structural validity.

Every apply_* already runs Diagram.validate() (involution, in/out pairing,
connectivity, planarity). These tests add the semantic checks: knot-type
invariants must be preserved, and add/remove moves must invert each other.
"""

import cmath
import random

import pytest

from knotclr.census import load_census
from knotclr.diagram import Diagram
from knotclr.invariants import goeritz_determinant, jones_value
from knotclr import reidemeister as R

A_GENERIC = cmath.exp(0.7j)  # generic point: jones_value here is a strong invariant
BRACKET_CAP = 13


@pytest.fixture(scope="session")
def sample_knots():
    census = load_census()
    picks = [
        "3_1", "4_1", "5_1", "5_2", "6_1", "6_2", "6_3",
        "7_4", "7_7", "8_19", "8_20", "8_21", "8_5", "8_18",
    ]
    by_name = {k.name: k for k in census}
    return [by_name[n] for n in picks]


def test_random_walks_preserve_invariants(sample_knots):
    rng = random.Random(1234)
    for k in sample_knots:
        base = k.diagram()
        v0 = jones_value(base, A_GENERIC)
        cur = base
        for step in range(40):
            moves = R.enumerate_moves(cur)
            by_kind = {}
            for m in moves:
                by_kind.setdefault(m[0], []).append(m)
            kind = rng.choice(sorted(by_kind))
            cur = R.apply_move(cur, rng.choice(by_kind[kind]))
            assert goeritz_determinant(cur) == k.determinant, (k.name, step, kind)
            if cur.n <= BRACKET_CAP:
                v = jones_value(cur, A_GENERIC)
                assert abs(v - v0) < 1e-6, (k.name, step, kind)


def test_r1_add_remove_round_trip(sample_knots):
    for k in sample_knots[:6]:
        d = k.diagram()
        for site in R.enumerate_r1_add(d)[::5]:
            d2 = R.apply_r1_add(d, site[1], site[2])
            assert d2.n == d.n + 1
            # removing the new kink must restore the original diagram
            restored = [
                R.apply_r1_remove(d2, m[1]) for m in R.enumerate_r1_remove(d2)
            ]
            assert any(r.is_isomorphic(d) for r in restored), (k.name, site)


def test_r2_add_remove_round_trip(sample_knots):
    rng = random.Random(7)
    for k in sample_knots[:6]:
        d = k.diagram()
        sites = R.enumerate_r2_add(d)
        for site in rng.sample(sites, min(12, len(sites))):
            d2 = R.apply_r2_add(d, site[1], site[2], site[3])
            assert d2.n == d.n + 2
            assert sum(d2.sign(c) for c in range(d2.n)) == d.writhe()
            restored = [
                R.apply_r2_remove(d2, m[1]) for m in R.enumerate_r2_remove(d2)
            ]
            assert any(r.is_isomorphic(d) for r in restored), (k.name, site)


def test_r3_is_involution_and_preserves_counts(sample_knots):
    rng = random.Random(99)
    found = 0
    for k in sample_knots:
        # walk a bit to generate R3 sites (minimal alternating diagrams have none)
        cur = k.diagram()
        for _ in range(25):
            sites = R.enumerate_r3(cur)
            for s in sites:
                d2 = R.apply_r3(cur, s[1])
                assert d2.n == cur.n
                assert d2.writhe() == cur.writhe()
                # flipping the new triangle somewhere must give back the original
                back = [R.apply_r3(d2, t[1]) for t in R.enumerate_r3(d2)]
                assert any(b.is_isomorphic(cur) for b in back), (k.name, s)
                found += 1
            moves = R.enumerate_moves(cur, ("r1+", "r2+"))
            cur = R.apply_move(cur, rng.choice(moves))
            if cur.n > 12:
                break
    assert found >= 20, f"only exercised {found} R3 sites"


def test_random_walk_helper(sample_knots):
    rng = random.Random(5)
    k = sample_knots[0]
    d = R.random_walk(k.diagram(), 30, rng, max_crossings=20)
    assert d.n <= 20
    assert goeritz_determinant(d) == k.determinant
