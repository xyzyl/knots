"""Invariant oracles vs. KnotInfo ground truth."""

import cmath

import pytest

from knotclr.census import load_census
from knotclr.diagram import Diagram
from knotclr.invariants import bracket_determinant, goeritz_determinant, jones_value


@pytest.fixture(scope="session")
def census():
    return load_census()


def test_goeritz_determinant_matches_knotinfo(census):
    bad = []
    for k in census:
        if goeritz_determinant(k.diagram()) != k.determinant:
            bad.append(k.name)
    assert not bad, f"{len(bad)} mismatches, first: {bad[:10]}"


def test_bracket_determinant_matches_knotinfo(census):
    for k in census:
        if k.crossing_number > 10:
            continue
        assert bracket_determinant(k.diagram()) == k.determinant, k.name


def test_jones_value_is_mirror_symmetric_at_root(census):
    # |V| at exp(i pi/4) must be determinant regardless of chirality reading
    a = cmath.exp(1j * cmath.pi / 4)
    for k in census[:30]:
        d = k.diagram()
        v = jones_value(d, a)
        assert abs(abs(v) - k.determinant) < 1e-6, k.name


def test_unknot_diagrams():
    # 1-crossing unknot (kink): determinant 1
    d = Diagram.from_pd([(1, 2, 2, 1)])
    assert goeritz_determinant(d) == 1
    assert bracket_determinant(d) == 1
