"""Reidemeister moves on the combinatorial-map diagram representation.

Move sites are enumerated as descriptor tuples; `apply_move` dispatches and
returns a NEW validated Diagram. Descriptors:

    ("r1+", out_dart, variant)   variant in 0..3: (side, sign) combinations
    ("r1-", monogon_dart)
    ("r2+", f1, f2, x_over)      f1, f2 darts on a common face; the edge of
                                 f1 pokes across the edge of f2
    ("r2-", bigon_dart)          min dart of a removable bigon orbit
    ("r3", triangle_dart)        min dart of a movable triangle orbit

All geometric derivations (compass frames, face-on-right convention, the R3
stub-inheritance rule) are documented in docs/conventions.md.
"""

from __future__ import annotations

import random

from knotclr.diagram import Diagram, rot, rot_inv

# compass encoding: E=0, N=1, W=2, S=3 (units of 90 deg, CCW positive)
_E, _N, _W, _S = 0, 1, 2, 3


def _opp(compass: int) -> int:
    return (compass + 2) & 3


class _NewCrossing:
    """Helper: build a normalized crossing from strand travel directions.

    under_dir / over_dir are compass directions of travel (perpendicular).
    Slot k sits at compass (opp(under_dir) + k) mod 4  [slot 0 = under entry
    side, slots CCW = +90 deg steps].
    """

    def __init__(self, index: int, under_dir: int, over_dir: int):
        self.index = index
        self.slot0_compass = _opp(under_dir)
        self.over_in = (over_dir - under_dir) & 3
        if self.over_in not in (1, 3):
            raise ValueError("under and over directions must be perpendicular")
        self.under_dir = under_dir
        self.over_dir = over_dir

    def dart_at_compass(self, compass: int) -> int:
        return 4 * self.index + ((compass - self.slot0_compass) & 3)

    def in_dart(self, travel_dir: int) -> int:
        """Dart where a strand traveling in travel_dir enters this crossing."""
        return self.dart_at_compass(_opp(travel_dir))

    def out_dart(self, travel_dir: int) -> int:
        return self.dart_at_compass(travel_dir)


# ---------------------------------------------------------------- R1 add

# variant -> (first_pass_is_under, over_in). Loop corner / writhe:
#   0: under first, over_in=1  (loop NE, right of travel, sign -1)
#   1: under first, over_in=3  (loop NW, left,  sign +1)
#   2: over first,  over_in=1  (loop SW, left,  sign -1)
#   3: over first,  over_in=3  (loop SE, right, sign +1)
_R1_VARIANTS = ((True, 1), (True, 3), (False, 1), (False, 3))


def enumerate_r1_add(diagram: Diagram) -> list[tuple]:
    return [
        ("r1+", d, v)
        for d in range(4 * diagram.n)
        if diagram.is_out_dart(d)
        for v in range(4)
    ]


def apply_r1_add(diagram: Diagram, out_dart: int, variant: int) -> Diagram:
    under_first, over_in = _R1_VARIANTS[variant]
    n = diagram.n
    theta = diagram.theta + [-1, -1, -1, -1]
    over = diagram.over_in + [over_in]
    m = 4 * n  # dart base of the new crossing
    h = diagram.theta[out_dart]  # in-dart the edge used to feed
    over_out = 4 - over_in
    if under_first:
        first_in, first_out = m + 0, m + 2
        second_in, second_out = m + over_in, m + over_out
    else:
        first_in, first_out = m + over_in, m + over_out
        second_in, second_out = m + 0, m + 2
    # loop edge connects first_out to second_in (adjacent slots by design)
    if (first_out - second_in) & 3 not in (1, 3):
        raise AssertionError("R1 loop slots not adjacent")
    _link(theta, out_dart, first_in)
    _link(theta, first_out, second_in)
    _link(theta, second_out, h)
    result = Diagram(theta, over)
    result.validate()
    return result


# ------------------------------------------------------------- R1 remove


def enumerate_r1_remove(diagram: Diagram) -> list[tuple]:
    if diagram.n < 2:
        return []
    theta = diagram.theta
    return [("r1-", d) for d in range(4 * diagram.n) if theta[d] == rot_inv(d)]


def apply_r1_remove(diagram: Diagram, monogon_dart: int) -> Diagram:
    d = monogon_dart
    if diagram.theta[d] != rot_inv(d):
        raise ValueError("dart is not a monogon site")
    c = d >> 2
    s = d & 3
    # loop occupies slots s-1, s; externals s+1, s+2 pass through to each other
    pairing = {
        (s - 1) & 3: s,
        s: (s - 1) & 3,
        (s + 1) & 3: (s + 2) & 3,
        (s + 2) & 3: (s + 1) & 3,
    }
    return _delete_crossings(diagram, {c: pairing})


# ------------------------------------------------------------- R2 remove


def _bigon_sites(diagram: Diagram):
    for orbit in diagram.faces():
        if len(orbit) != 2:
            continue
        d1, d2 = orbit
        if (d1 >> 2) == (d2 >> 2):
            continue  # both corners at one crossing: not a removable bigon
        t1, t2 = diagram.theta[d1], diagram.theta[d2]
        e1_over = (d1 & 1, t1 & 1)  # odd slot <=> over-strand
        e2_over = (d2 & 1, t2 & 1)
        if e1_over in ((1, 1), (0, 0)) and e2_over in ((1, 1), (0, 0)) \
                and e1_over != e2_over:
            yield min(d1, d2)


def enumerate_r2_remove(diagram: Diagram) -> list[tuple]:
    if diagram.n < 3:
        return []
    return [("r2-", d) for d in _bigon_sites(diagram)]


def apply_r2_remove(diagram: Diagram, bigon_dart: int) -> Diagram:
    d1 = bigon_dart
    d2 = rot(diagram.theta[d1])
    if rot(diagram.theta[d2]) != d1:
        raise ValueError("dart is not on a bigon face")
    ca, cb = d1 >> 2, d2 >> 2
    if ca == cb:
        raise ValueError("degenerate bigon (single crossing)")
    passthrough = {0: 2, 2: 0, 1: 3, 3: 1}
    return _delete_crossings(diagram, {ca: passthrough, cb: passthrough})


# ---------------------------------------------------------------- R2 add


def enumerate_r2_add(diagram: Diagram) -> list[tuple]:
    sites = []
    for orbit in diagram.faces():
        if len(orbit) < 2:
            continue
        for f1 in orbit:
            t1 = diagram.theta[f1]
            for f2 in orbit:
                if f2 == f1 or f2 == t1:
                    continue
                sites.append(("r2+", f1, f2, True))
                sites.append(("r2+", f1, f2, False))
    return sites


def apply_r2_add(diagram: Diagram, f1: int, f2: int, x_over: bool) -> Diagram:
    """Poke the edge of dart f1 across the edge of dart f2 (over iff x_over),
    through their common face.

    Face-local frame (face-on-right traversal, true plane orientation):
    e1 at bottom traversed leftward, e2 at top traversed rightward, face
    between them. The finger pokes upward, crossing e2 at p (left) and q
    (right). Along e1's traversal: q then p; along e2's: p then q.
    X (e1's strand) is vertical at both new crossings; Y horizontal.
    """
    theta_old = diagram.theta
    # confirm same face orbit
    d = f1
    ok = False
    for _ in range(4 * diagram.n):
        d = rot(theta_old[d])
        if d == f2:
            ok = True
        if d == f1:
            break
    if not ok:
        raise ValueError("f1 and f2 are not on a common face")
    if f2 == f1 or f2 == theta_old[f1]:
        raise ValueError("f1 and f2 must lie on different edges")

    o1 = diagram.is_out_dart(f1)  # strand direction of e1 matches face traversal
    o2 = diagram.is_out_dart(f2)
    t1 = f1 if o1 else theta_old[f1]
    h1 = theta_old[t1]
    t2 = f2 if o2 else theta_old[f2]
    h2 = theta_old[t2]

    n = diagram.n
    theta = theta_old + [-1] * 8
    over = diagram.over_in[:]

    # strand travel directions at the two new crossings
    x_dir_q = _N if o1 else _S   # X face-dir is north at q
    x_dir_p = _S if o1 else _N   # ... and south at p
    y_dir = _E if o2 else _W     # Y face-dir is east at both

    def build(index: int, x_dir: int) -> _NewCrossing:
        if x_over:
            return _NewCrossing(index, under_dir=y_dir, over_dir=x_dir)
        return _NewCrossing(index, under_dir=x_dir, over_dir=y_dir)

    cp = build(n, x_dir_p)
    cq = build(n + 1, x_dir_q)
    over.append(cp.over_in)
    over.append(cq.over_in)

    def x_in(c: _NewCrossing) -> int:
        return c.in_dart(c.over_dir if x_over else c.under_dir)

    def x_out(c: _NewCrossing) -> int:
        return c.out_dart(c.over_dir if x_over else c.under_dir)

    def y_in(c: _NewCrossing) -> int:
        return c.in_dart(c.under_dir if x_over else c.over_dir)

    def y_out(c: _NewCrossing) -> int:
        return c.out_dart(c.under_dir if x_over else c.over_dir)

    x_first, x_second = (cq, cp) if o1 else (cp, cq)
    y_first, y_second = (cp, cq) if o2 else (cq, cp)

    _link(theta, t1, x_in(x_first))
    _link(theta, x_out(x_first), x_in(x_second))
    _link(theta, x_out(x_second), h1)
    _link(theta, t2, y_in(y_first))
    _link(theta, y_out(y_first), y_in(y_second))
    _link(theta, y_out(y_second), h2)

    result = Diagram(theta, over)
    result.validate()
    return result


# --------------------------------------------------------------------- R3


def _triangle_sites(diagram: Diagram):
    theta = diagram.theta
    for orbit in diagram.faces():
        if len(orbit) != 3:
            continue
        crossings = {d >> 2 for d in orbit}
        if len(crossings) != 3:
            continue
        # movable iff some side's strand is over at both its corners or
        # under at both (non-cyclic over/under pattern)
        for d in orbit:
            if (d & 1) == (theta[d] & 1):
                yield min(orbit)
                break


def enumerate_r3(diagram: Diagram) -> list[tuple]:
    return [("r3", d) for d in _triangle_sites(diagram)]


def apply_r3(diagram: Diagram, triangle_dart: int) -> Diagram:
    theta_old = diagram.theta
    d1 = triangle_dart
    d2 = rot(theta_old[d1])
    d3 = rot(theta_old[d2])
    if rot(theta_old[d3]) != d1:
        raise ValueError("dart is not on a triangle face")
    orbit = (d1, d2, d3)
    if len({d >> 2 for d in orbit}) != 3:
        raise ValueError("degenerate triangle (repeated crossing)")
    if not any((d & 1) == (theta_old[d] & 1) for d in orbit):
        raise ValueError("triangle has cyclic over/under pattern; R3 not applicable")

    sides = [(d, theta_old[d]) for d in orbit]
    # stub inheritance: external connection formerly at u^2 moves to v
    rho = {}
    for u, v in sides:
        rho[u ^ 2] = v
        rho[v ^ 2] = u

    new_edges = []
    for u, v in sides:
        new_edges.append((u ^ 2, v ^ 2))
    seen_stub_pairs = set()
    for s, inherited in rho.items():
        t = theta_old[s]
        if t in rho:
            key = (min(s, t), max(s, t))
            if key in seen_stub_pairs:
                continue
            seen_stub_pairs.add(key)
            new_edges.append((rho[s], rho[t]))
        else:
            new_edges.append((inherited, t))

    theta = theta_old[:]
    for x, y in new_edges:
        _link(theta, x, y)
    result = Diagram(theta, diagram.over_in[:])
    result.validate()
    return result


# ---------------------------------------------------------------- helpers


def _link(theta: list[int], x: int, y: int) -> None:
    theta[x] = y
    theta[y] = x


def _delete_crossings(diagram: Diagram, doomed: dict[int, dict[int, int]]) -> Diagram:
    """Remove crossings, passing strands through them via the given per-
    crossing slot pairings. Resolves chains through consecutive doomed
    crossings."""
    n = diagram.n
    theta_old = diagram.theta
    keep = [c for c in range(n) if c not in doomed]
    if not keep:
        raise ValueError("cannot delete every crossing")
    remap = {c: i for i, c in enumerate(keep)}
    theta = [-1] * (4 * len(keep))
    for c in keep:
        for s in range(4):
            d = 4 * c + s
            e = theta_old[d]
            hops = 0
            while (e >> 2) in doomed:
                pairing = doomed[e >> 2]
                e = theta_old[(e & ~3) | pairing[e & 3]]
                hops += 1
                if hops > 4 * len(doomed) + 4:
                    raise ValueError("pass-through walk did not terminate")
            theta[4 * remap[c] + (d & 3)] = 4 * remap[e >> 2] + (e & 3)
    over = [diagram.over_in[c] for c in keep]
    result = Diagram(theta, over)
    result.validate()
    return result


# ------------------------------------------------------------- dispatch


def apply_move(diagram: Diagram, move: tuple) -> Diagram:
    kind = move[0]
    if kind == "r1+":
        return apply_r1_add(diagram, move[1], move[2])
    if kind == "r1-":
        return apply_r1_remove(diagram, move[1])
    if kind == "r2+":
        return apply_r2_add(diagram, move[1], move[2], move[3])
    if kind == "r2-":
        return apply_r2_remove(diagram, move[1])
    if kind == "r3":
        return apply_r3(diagram, move[1])
    raise ValueError(f"unknown move kind {kind}")


def enumerate_moves(diagram: Diagram, kinds: tuple[str, ...] | None = None) -> list[tuple]:
    out = []
    if kinds is None or "r1+" in kinds:
        out += enumerate_r1_add(diagram)
    if kinds is None or "r1-" in kinds:
        out += enumerate_r1_remove(diagram)
    if kinds is None or "r2+" in kinds:
        out += enumerate_r2_add(diagram)
    if kinds is None or "r2-" in kinds:
        out += enumerate_r2_remove(diagram)
    if kinds is None or "r3" in kinds:
        out += enumerate_r3(diagram)
    return out


def random_walk(
    diagram: Diagram,
    steps: int,
    rng: random.Random,
    max_crossings: int = 24,
    kind_weights: dict[str, float] | None = None,
) -> Diagram:
    """Apply `steps` random moves, biased by kind_weights, capping size."""
    weights = kind_weights or {"r1+": 1.5, "r1-": 1.0, "r2+": 2.0, "r2-": 1.0, "r3": 3.0}
    current = diagram
    for _ in range(steps):
        kinds = list(weights)
        rng.shuffle(kinds)
        kinds.sort(key=lambda k: -weights[k] * rng.random())
        applied = False
        for kind in kinds:
            if kind in ("r1+",) and current.n + 1 > max_crossings:
                continue
            if kind in ("r2+",) and current.n + 2 > max_crossings:
                continue
            sites = enumerate_moves(current, (kind,))
            if not sites:
                continue
            current = apply_move(current, rng.choice(sites))
            applied = True
            break
        if not applied:
            raise RuntimeError("no applicable moves (should not happen)")
    return current
