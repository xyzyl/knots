"""Diagram invariants used as oracles for Reidemeister-move validation.

Two independent computations of the knot determinant:

- goeritz_determinant: checkerboard coloring + Goeritz matrix, exact integer
  arithmetic, O(n^3). Cheap enough to run on every generated view.
- jones_value / bracket_determinant: Kauffman bracket state sum, O(2^n).
  jones_value(D, A) is invariant under all Reidemeister moves for any A, so
  evaluating at a generic complex A gives a near-complete invariant check for
  small diagrams. |jones_value(D, exp(i*pi/4))| equals the determinant.

The two share only the combinatorial map structure, so agreement across
hundreds of census knots is a strong correctness signal for both.
"""

from __future__ import annotations

import cmath

from knotclr.diagram import Diagram

_BRACKET_MAX_N = 18


def _int_det(m: list[list[int]]) -> int:
    """Exact integer determinant (Bareiss fraction-free elimination)."""
    k = len(m)
    if k == 0:
        return 1
    a = [row[:] for row in m]
    sign = 1
    prev = 1
    for i in range(k - 1):
        if a[i][i] == 0:
            for r in range(i + 1, k):
                if a[r][i] != 0:
                    a[i], a[r] = a[r], a[i]
                    sign = -sign
                    break
            else:
                return 0
        for r in range(i + 1, k):
            for c in range(i + 1, k):
                a[r][c] = (a[r][c] * a[i][i] - a[r][i] * a[i][c]) // prev
            a[r][i] = 0
        prev = a[i][i]
    return sign * a[-1][-1]


def _checkerboard(diagram: Diagram) -> tuple[list[int], list[int], int]:
    """Return (face_of, color per face, face count). Colors are 0/1."""
    faces = diagram.faces()
    face_of = [-1] * (4 * diagram.n)
    for i, orbit in enumerate(faces):
        for d in orbit:
            face_of[d] = i
    nf = len(faces)
    color = [-1] * nf
    color[0] = 0
    stack = [0]
    # adjacency: each edge {d, theta[d]} separates face_of[d] and face_of[theta[d]]
    adj: list[list[int]] = [[] for _ in range(nf)]
    for d in range(4 * diagram.n):
        e = diagram.theta[d]
        if d < e:
            adj[face_of[d]].append(face_of[e])
            adj[face_of[e]].append(face_of[d])
    while stack:
        f = stack.pop()
        for g in adj[f]:
            if color[g] == -1:
                color[g] = 1 - color[f]
                stack.append(g)
            elif color[g] == color[f]:
                raise ValueError("diagram is not checkerboard colorable")
    return face_of, color, nf


def goeritz_determinant(diagram: Diagram) -> int:
    """|det of the reduced Goeritz matrix| = knot determinant."""
    face_of, color, nf = _checkerboard(diagram)
    white = [i for i in range(nf) if color[i] == 0]
    windex = {f: i for i, f in enumerate(white)}
    m = len(white)
    g = [[0] * m for _ in range(m)]
    for c in range(diagram.n):
        # corner between slots s-1 and s belongs to the face of dart 4c+s:
        # SE <-> 4c+1, NE <-> 4c+2, NW <-> 4c+3, SW <-> 4c+0
        f_se, f_ne, f_nw, f_sw = (
            face_of[4 * c + 1],
            face_of[4 * c + 2],
            face_of[4 * c + 3],
            face_of[4 * c + 0],
        )
        if color[f_se] == 0:
            wi, wj = f_se, f_nw
            eta = 1
        else:
            wi, wj = f_ne, f_sw
            eta = -1
        if wi == wj:
            continue
        a, b = windex[wi], windex[wj]
        g[a][b] -= eta
        g[b][a] -= eta
        g[a][a] += eta
        g[b][b] += eta
    reduced = [row[1:] for row in g[1:]]
    return abs(_int_det(reduced))


def jones_value(diagram: Diagram, a: complex) -> complex:
    """(-A^3)^(-writhe) * Kauffman bracket at A. Reidemeister invariant."""
    n = diagram.n
    if n > _BRACKET_MAX_N:
        raise ValueError(f"bracket state sum limited to n <= {_BRACKET_MAX_N}")
    theta = diagram.theta
    # quotient darts by edges once; smoothings then join edge classes
    edge_id = [-1] * (4 * n)
    ne = 0
    for d in range(4 * n):
        if d < theta[d]:
            edge_id[d] = edge_id[theta[d]] = ne
            ne += 1
    # per crossing, the edge classes at slots 0..3
    slots = [[edge_id[4 * c + s] for s in range(4)] for c in range(n)]

    delta = -(a * a) - 1 / (a * a)
    powers_a: dict[int, complex] = {}

    def apow(k: int) -> complex:
        if k not in powers_a:
            powers_a[k] = a ** k
        return powers_a[k]

    total = 0j
    parent = list(range(ne))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for state in range(1 << n):
        for i in range(ne):
            parent[i] = i
        exp = 0
        loops = ne
        for c in range(n):
            s0, s1, s2, s3 = slots[c]
            if (state >> c) & 1:  # A-smoothing: join (0,1) and (2,3)
                exp += 1
                joins = ((s0, s1), (s2, s3))
            else:  # B-smoothing: join (1,2) and (3,0)
                exp -= 1
                joins = ((s1, s2), (s3, s0))
            for x, y in joins:
                rx, ry = find(x), find(y)
                if rx != ry:
                    parent[rx] = ry
                    loops -= 1
        total += apow(exp) * delta ** (loops - 1)
    w = diagram.writhe()
    return (-(a ** 3)) ** (-w) * total


def bracket_determinant(diagram: Diagram) -> int:
    """Knot determinant via |V(-1)| from the Kauffman bracket."""
    v = jones_value(diagram, cmath.exp(1j * cmath.pi / 4))
    return round(abs(v))
