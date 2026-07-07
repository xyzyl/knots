"""Dart-based combinatorial map representation of knot diagrams.

See docs/conventions.md for the full convention reference. Summary:

- dart d = 4*c + s: crossing c, slot s in CCW order (0=S, 1=E, 2=N, 3=W)
- under-strand enters slot 0, exits slot 2; over-strand on slots 1/3 with
  over_in[c] in {1,3} marking where it enters; sign = +1 iff over_in == 3
- theta: fixed-point-free involution pairing out-darts with in-darts
- faces: orbits of phi(d) = rot(theta[d]); traversal keeps the face on the
  right; the orbit dart (c, s) marks the corner between slots s-1 and s
"""

from __future__ import annotations


def rot(d: int) -> int:
    """Next slot counterclockwise at the same crossing."""
    return (d & ~3) | ((d + 1) & 3)


def rot_inv(d: int) -> int:
    return (d & ~3) | ((d - 1) & 3)


class Diagram:
    __slots__ = ("n", "theta", "over_in")

    def __init__(self, theta: list[int], over_in: list[int]):
        self.n = len(over_in)
        self.theta = theta
        self.over_in = over_in

    # ------------------------------------------------------------- basics

    def copy(self) -> "Diagram":
        return Diagram(self.theta[:], self.over_in[:])

    def sign(self, c: int) -> int:
        return 1 if self.over_in[c] == 3 else -1

    def writhe(self) -> int:
        return sum(1 if o == 3 else -1 for o in self.over_in)

    def is_in_dart(self, d: int) -> bool:
        s = d & 3
        return s == 0 or s == self.over_in[d >> 2]

    def is_out_dart(self, d: int) -> bool:
        return not self.is_in_dart(d)

    # ------------------------------------------------------------- faces

    def faces(self) -> list[list[int]]:
        """Orbits of phi(d) = rot(theta[d])."""
        theta = self.theta
        seen = [False] * (4 * self.n)
        out = []
        for d0 in range(4 * self.n):
            if seen[d0]:
                continue
            orbit = []
            d = d0
            while not seen[d]:
                seen[d] = True
                orbit.append(d)
                d = rot(theta[d])
            out.append(orbit)
        return out

    def face_of(self) -> list[int]:
        """Map dart -> face index (indices match self.faces() order)."""
        fo = [-1] * (4 * self.n)
        for i, orbit in enumerate(self.faces()):
            for d in orbit:
                fo[d] = i
        return fo

    # --------------------------------------------------------- validation

    def validate(self) -> None:
        n, theta = self.n, self.theta
        if n < 1:
            raise ValueError("empty diagram not supported")
        if len(theta) != 4 * n:
            raise ValueError("theta has wrong length")
        for c in range(n):
            if self.over_in[c] not in (1, 3):
                raise ValueError(f"bad over_in at crossing {c}")
        for d in range(4 * n):
            e = theta[d]
            if not 0 <= e < 4 * n or e == d or theta[e] != d:
                raise ValueError(f"theta not a fixed-point-free involution at dart {d}")
            if self.is_in_dart(d) == self.is_in_dart(e):
                raise ValueError(f"edge {d}-{e} does not join an out-dart to an in-dart")
        # single component: strand walk from dart 2 (an out-dart) covers 2n edges
        edges = 0
        d = 2
        while True:
            d = theta[d] ^ 2  # cross edge, pass through crossing
            edges += 1
            if d == 2:
                break
            if edges > 2 * n:
                raise ValueError("strand walk did not close properly")
        if edges != 2 * n:
            raise ValueError(f"diagram is not a single connected knot ({edges} of {2*n} edges)")
        # planarity (sphere): Euler formula for 4-valent map
        if len(self.faces()) != n + 2:
            raise ValueError("diagram is not planar (face count != n + 2)")

    # ---------------------------------------------------------- PD import

    @staticmethod
    def from_pd(tuples: list[tuple[int, int, int, int]]) -> "Diagram":
        """Build from a PD code: (a,b,c,d) per crossing, under-in at a, CCW.

        Arc labels must be 1..2n, increasing along the orientation (so the
        outgoing label at any passage is incoming mod 2n plus one).
        """
        n = len(tuples)
        if n < 1:
            raise ValueError("empty PD code")
        N = 2 * n
        over_in: list[int] = []
        for a, b, c, d in tuples:
            if c != a % N + 1:
                raise ValueError(f"under-strand labels violate a->a+1: {(a,b,c,d)}")
            if d == b % N + 1:
                over_in.append(1)
            elif b == d % N + 1:
                over_in.append(3)
            else:
                raise ValueError(f"over-strand labels inconsistent: {(a,b,c,d)}")
        # collect dart occurrences per label
        occ: dict[int, list[int]] = {}
        for c_i, tup in enumerate(tuples):
            for s in range(4):
                lab = tup[s]
                if not 1 <= lab <= N:
                    raise ValueError(f"arc label {lab} out of range 1..{N}")
                occ.setdefault(lab, []).append(4 * c_i + s)
        theta = [-1] * (4 * n)
        diag = Diagram(theta, over_in)  # theta filled below; is_in_dart needs over_in only
        for lab, darts in occ.items():
            if len(darts) != 2:
                raise ValueError(f"arc label {lab} appears {len(darts)} times, expected 2")
            d1, d2 = darts
            i1, i2 = diag.is_in_dart(d1), diag.is_in_dart(d2)
            if i1 == i2:
                raise ValueError(f"arc {lab} does not join an out-dart to an in-dart")
            theta[d1], theta[d2] = d2, d1
        diag.validate()
        return diag

    # ---------------------------------------------------------- PD export

    def _edge_labels_from(self, start_out: int) -> list[int]:
        """Arc label per dart (both darts of an edge share the label),
        walking the strand from the given out-dart."""
        theta = self.theta
        lab = [0] * (4 * self.n)
        d = start_out
        k = 0
        while True:
            k += 1
            lab[d] = k
            e = theta[d]
            lab[e] = k
            d = e ^ 2
            if d == start_out:
                break
        return lab

    def _pd_from(self, start_out: int) -> list[tuple[int, int, int, int]]:
        lab = self._edge_labels_from(start_out)
        return [
            (lab[4 * c], lab[4 * c + 1], lab[4 * c + 2], lab[4 * c + 3])
            for c in range(self.n)
        ]

    def to_pd(self) -> list[tuple[int, int, int, int]]:
        return self._pd_from(2)

    def canonical_code(self) -> tuple:
        """Deterministic code for oriented-diagram isomorphism testing."""
        best = None
        for d in range(4 * self.n):
            if self.is_in_dart(d):
                continue
            code = tuple(sorted(self._pd_from(d)))
            if best is None or code < best:
                best = code
        return best

    def is_isomorphic(self, other: "Diagram") -> bool:
        return self.n == other.n and self.canonical_code() == other.canonical_code()

    def __repr__(self) -> str:
        return f"Diagram(n={self.n}, writhe={self.writhe()})"
