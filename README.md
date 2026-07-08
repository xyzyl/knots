# KnotCLR: What does a model learn when it only learns knot equivalence?

Contrastive self-supervised learning on knot diagrams, where the
augmentation group is **exact**: two PD codes related by Reidemeister moves
are the same knot by definition, not by heuristic. Every negative pair is a
provably distinct knot type from the KnotInfo census. Trained only to answer
"same knot or different knot," the encoder is then interrogated with frozen
probes: which classical invariants did it learn as a byproduct?

Hardware: one RTX 4060 (8 GB). Encoder: 4.8M-parameter transformer over
tokenized PD codes.

## Results

**Retrieval** (does equivalence learning work): a single view of an unseen
knot retrieves a second view from a 597-knot gallery at **99.5% @1** after
200k InfoNCE steps (batch 512 knot pairs, τ=0.1).

**Frozen-probe table** (test split; views size-normalized to 14–24
crossings so crossing number cannot leak through diagram size — the raw
floor confirms this):

| invariant | raw-stats floor | SSL linear | SSL MLP | supervised ceiling |
|---|---|---|---|---|
| signature (R² / exact) | 0.82 / 56% | 0.90 / 70% | **0.94 / 79%** | 0.76 / 51% |
| hyperbolic volume R² | 0.00 | 0.38 | **0.46** | 0.04 |
| unknotting number R² | −0.01 | **0.55** | 0.55 | — |
| braid index R² | −0.01 | 0.63 | **0.69** | — |
| three-genus R² | −0.02 | 0.39 | 0.45 | — |
| fibered (acc) | 0.55 | 0.72 | 0.75 | — |
| alternating (acc) | 0.64 | 0.66 | 0.71 | **0.86** |
| det mod 3 / 5 / 7 (acc) | floor | floor | floor | floor |
| log determinant R² | 0.00 | 0.15 | 0.12 | — |

Three findings:

1. **A double dissociation between supervision and equivalence learning.**
   The SSL embedding supports *better* signature and volume prediction than
   an identical encoder trained directly on those targets (signature R²
   0.94 vs 0.76; volume 0.46 vs 0.04). Alternating-ness reverses: directly
   learnable (0.86) but barely encoded by equivalence training (0.71).
   "Learnable from diagrams" and "learned from equivalence alone" are
   different properties, in both directions.

2. **Unknotting number is encoded — and not as a signature proxy.** The
   plan predicted u(K) as the null result (it is not diagrammatically
   local). Instead it probes at R² 0.55 (holding at 0.53 out-of-
   distribution), and after partialling signature and writhe out of the
   embeddings, the residual still predicts u(K) at R² 0.42. Caveats: census
   u(K) is known only for a subset of knots and correlates with genus; a
   genus-partial-out has not yet been run.

3. **Everything determinant-derived is absent.** Determinant residues
   mod 3/5/7 and log-determinant probe at floor for the SSL encoder *and*
   for direct supervision. This converges with Halverson–Ruehle's
   observation (arXiv:2504.12390, braid words, different losses, different
   negatives) that Alexander-polynomial data fails to appear — evidence the
   gap is real, not an artifact of one setup.

Embedding-space structure: signature + writhe explain only 6% of embedding
variance; the CCA spectrum against the invariant vector is
(0.97, 0.82, 0.79, 0.60, 0.50). UMAP shows a global signature gradient with
mirror symmetry (mirrors of chiral knots are separate classes with negated
signature). See `docs/results/`.

## Honest scope notes

- Contrastive learning of knot equivalence is not new: Halverson & Ruehle
  (2025) did it with braid words and Markov moves. What is new here:
  Reidemeister moves on planar diagram codes, **exact census negatives**
  (their synthetic classes cannot rule out false negatives), size-
  normalized views as a shortcut control, and the quantitative
  probe-vs-ceiling-vs-floor ranking. See `docs/prior_art.md`.
- The supervised "ceilings" for volume and determinant targets are
  themselves near floor at this model/data scale, so "SSL/ceiling ratio"
  framing is only meaningful for signature and alternating. For the rest,
  the honest claim is the triple comparison (floor / SSL / supervised).
- The supervised signature baseline plateaued at R² 0.76 despite
  regression framing, curriculum, dropout, and gauge augmentation; the
  95%-exact-match milestone in the original plan assumed minimal-diagram
  difficulty and was not met on size-normalized views by either training
  mode (SSL probes reach 79% exact).
- Signature *linear* decodability peaked mid-training (R² 0.92 at 60k vs
  0.90 at 200k) while MLP probes kept improving — late contrastive
  training compresses information into less linearly accessible form.

## Reproduce

```
python scripts/ingest_census.py          # KnotInfo -> data/knots.sqlite (+mirrors, splits)
python scripts/generate_views.py         # Reidemeister view pools (CPU, parallel)
python scripts/validate_engine.py        # 10k-move oracle validation (M1 gate)
python -m train.supervised --target signature ...   # Phase 1 ceilings
python -m train.contrastive --steps 200000 ...      # Phase 2 (about 20h on a 4060)
python -m probe.linear_probes --ckpt runs/contrastive/base/last.pt --raw-floor
python -m probe.archaeology   --ckpt runs/contrastive/base/last.pt
```

The move engine (`knotclr/diagram.py`, `knotclr/reidemeister.py`) is
oracle-validated: every move preserves the Goeritz determinant and a
generic-point Jones evaluation, and PD round-trips + determinants were
checked against all 12,965 KnotInfo census knots (3–13 crossings).
Conventions: `docs/conventions.md`.
