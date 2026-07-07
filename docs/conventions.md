# Diagram conventions

Everything in `knotclr` uses one internal representation: a **dart-based
combinatorial map**. All geometric conventions are fixed here; every module
must agree with this file.

## Darts and slots

- A diagram with `n` crossings has `4n` darts. Dart `d = 4*c + s` is the
  edge-end at crossing `c`, slot `s ∈ {0,1,2,3}`.
- Slots are in **counterclockwise** order around the crossing (standard plane
  orientation). Mnemonic compass layout: slot 0 = South, 1 = East, 2 = North,
  3 = West.
- **Normalization:** the under-strand always enters at slot 0 and exits at
  slot 2. The over-strand occupies slots 1 and 3; `over_in[c] ∈ {1,3}` is the
  slot where the over-strand *enters*.
- Crossing **sign** is `+1` iff `over_in == 3` (over-strand travels W→E while
  under travels S→N; the frame (over, under) is right-handed).

## Edges

- `theta` is a fixed-point-free involution on darts pairing the two ends of
  each edge. `theta` always maps an out-dart (strand leaving its crossing) to
  an in-dart (strand arriving).
- In-darts at crossing `c`: slots `{0, over_in[c]}`. Out-darts:
  `{2, 4 - over_in[c]}` (i.e. `slot ^ 2`).
- Passing straight through a crossing is `d ^ 2` (slot s ↔ s+2 mod 4), for
  both strands.

## Faces

- Faces are orbits of `phi(d) = rot(theta[d])` where `rot` increments the
  slot mod 4 (CCW).
- A `phi`-orbit traverses its face boundary **with the face on the right**
  (clockwise around the face in standard orientation). Verified on the
  1-crossing lemniscate.
- The face orbit containing dart `(c, s)` touches the corner of crossing `c`
  between slots `s-1` and `s`. Corner ↔ dart lookup:
  SE corner (slots 0,1) ↔ dart `4c+1`, NE (1,2) ↔ `4c+2`,
  NW (2,3) ↔ `4c+3`, SW (3,0) ↔ `4c+0`.
- Euler check: a connected diagram is planar (sphere) iff #faces = n + 2.

## PD codes

- Tuple `(a,b,c,d)` = arc labels at slots (0,1,2,3): under enters at `a`,
  exits at `c`; labels are 1..2n increasing along the knot orientation, so
  `c = a mod 2n + 1` always holds.
- Over direction from labels: `d = b mod 2n + 1` ⇒ over enters at slot 1
  (`over_in = 1`, negative crossing); `b = d mod 2n + 1` ⇒ `over_in = 3`
  (positive). For the 1-crossing unknot both hold; we pick `over_in = 1`.
- **Mirror caveat:** reading a PD code with the opposite chirality convention
  (CW vs CCW) imports the mirror knot. Determinant and |Jones at roots on the
  unit circle| are mirror-insensitive; signature is not. Signature code must
  be calibrated against KnotInfo before use.

## Kauffman bracket

- A-smoothing at a crossing joins slots (0,1) and (2,3) — this merges the two
  corners swept when rotating the over-strand counterclockwise (NE and SW in
  the compass picture).
- `jones_value(D, A) = (-A^3)^(-writhe) * bracket(D, A)` is invariant under
  all Reidemeister moves. `determinant = |jones_value(D, exp(iπ/4))|`.

## Reidemeister moves

- R1−: monogon face = fixed point of `phi`; loop edge joins adjacent slots.
- R2−: bigon face (orbit length 2) with two distinct crossings, one edge
  over at both ends, the other under at both. Removal uses the generic
  "delete crossings with pass-through" walker, which resolves chains through
  deleted crossings (handles small/degenerate diagrams).
- R2+: poke dart-f1's edge across dart-f2's edge through their common face;
  wiring derived in face-local compass coordinates using the face-on-right
  convention. Both (which strand goes over) variants exist.
- R3: triangle face (orbit length 3, three distinct crossings) is movable iff
  the over/under pattern is non-cyclic (some strand is top-or-bottom at both
  of its triangle crossings). The flip is symmetric — one move per triangle,
  independent of which strand "slides". Rewiring rule: for each side with
  internal darts {u, v}: new edge {u^2, v^2}; external stubs are inherited
  via rho = {u^2 → v, v^2 → u}, with stub-to-stub edges resolved through rho
  on both ends. Crossing signs and over_in are unchanged.
