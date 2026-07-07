"""Structural tests: PD import, validation, round-trip, canonical codes."""

import pytest

from knotclr.census import load_census
from knotclr.diagram import Diagram


@pytest.fixture(scope="session")
def census():
    return load_census()


def test_census_loaded(census):
    assert len(census) > 12000
    names = {k.name for k in census}
    assert {"3_1", "4_1", "12n_100", "13n_5110"} <= names


def test_import_and_validate_all(census):
    for k in census:
        d = k.diagram()  # from_pd validates internally
        assert d.n == k.crossing_number


def test_pd_round_trip_all(census):
    for k in census:
        d = k.diagram()
        d2 = Diagram.from_pd(d.to_pd())
        assert d.canonical_code() == d2.canonical_code(), k.name


def test_canonical_code_start_independent(census):
    for k in census[:50]:
        d = k.diagram()
        # re-import from a PD emitted with a different starting edge
        alt = Diagram.from_pd(d._pd_from(next(
            dd for dd in range(4 * d.n - 1, -1, -1) if d.is_out_dart(dd)
        )))
        assert d.is_isomorphic(alt)


def test_distinct_knots_have_distinct_codes(census):
    # canonical codes must separate at least these small knots' minimal diagrams
    small = [k for k in census if k.crossing_number <= 8]
    codes = {}
    for k in small:
        code = k.diagram().canonical_code()
        assert code not in codes, f"{k.name} collides with {codes[code]}"
        codes[code] = k.name
