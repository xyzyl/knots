"""View generation and tokenization tests."""

import random

import numpy as np
import pytest

from knotclr.census import load_census
from knotclr.diagram import Diagram
from knotclr.invariants import goeritz_determinant
from knotclr.tokenize import SEQ_LEN, VOCAB_SIZE, encode
from knotclr.views import MAX_VIEW_N, MIN_VIEW_N, random_view


@pytest.fixture(scope="session")
def some_knots():
    census = load_census()
    by_name = {k.name: k for k in census}
    return [by_name[n] for n in ["3_1", "5_2", "8_19", "10_124", "12n_242", "13n_100"]]


def test_random_views_preserve_knot_and_normalize_size(some_knots):
    rng = random.Random(42)
    for k in some_knots:
        base = k.diagram()
        for _ in range(6):
            v = random_view(base, rng)
            assert MIN_VIEW_N - 2 <= v.n <= MAX_VIEW_N  # mix phase may shrink slightly
            assert goeritz_determinant(v) == k.determinant, k.name


def test_view_size_distribution_is_base_independent(some_knots):
    rng = random.Random(7)
    means = []
    for k in (some_knots[0], some_knots[-1]):  # 3 vs 13 crossings
        sizes = [random_view(k.diagram(), rng).n for _ in range(40)]
        means.append(sum(sizes) / len(sizes))
    assert abs(means[0] - means[1]) < 2.5, means


def test_encode_shapes_and_vocab(some_knots):
    rng = random.Random(3)
    for k in some_knots:
        v = random_view(k.diagram(), rng)
        for mode in ("canonical", "random"):
            t = encode(v, mode=mode, rng=rng)
            assert t.shape == (SEQ_LEN,) and t.dtype == np.uint8
            assert t.max() < VOCAB_SIZE
            assert t[0] == 1  # CLS
            assert (t == 2).sum() == 1  # exactly one SEP


def test_encode_random_mode_varies_canonical_does_not(some_knots):
    rng = random.Random(11)
    d = some_knots[1].diagram()
    canon = [encode(d, "canonical").tobytes() for _ in range(3)]
    assert len(set(canon)) == 1
    randoms = {encode(d, "random", rng).tobytes() for _ in range(10)}
    assert len(randoms) > 5


def test_random_encoding_recoverable(some_knots):
    # tokens encode a valid PD of the same knot regardless of gauge
    rng = random.Random(13)
    for k in some_knots[:3]:
        v = random_view(k.diagram(), rng)
        t = encode(v, "random", rng)
        # decode back to tuples
        i = 1
        tuples = []
        while t[i] != 2:
            tuples.append(tuple(int(x) - 5 + 1 for x in t[i + 1: i + 5]))
            i += 5
        d2 = Diagram.from_pd(tuples)
        assert d2.is_isomorphic(v)
