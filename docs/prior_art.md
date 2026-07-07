# Prior art and positioning

Searched 2026-07-07, before any public claims. Summary: contrastive learning
on knot equivalence **exists** (Halverson–Ruehle 2025). KnotCLR's claims must
be scoped to what is genuinely new: exact census negatives, Reidemeister
moves on planar diagrams, and the quantitative free-invariant ranking
against supervised ceilings.

## Directly overlapping

**Halverson & Ruehle, "Learning Topological Invariance"
([arXiv:2504.12390](https://arxiv.org/abs/2504.12390), Apr 2025).**
Contrastive (semi-hard triplet + a novel centroid loss) and generative
models mapping knot representatives to shared embedding points.
- Representation: **braid words** (5-strand seeds, 20–50 letters),
  augmented by **Markov moves** — not PD codes / Reidemeister moves.
- Negatives: 50k **synthetic random classes** with *no guarantee of
  distinctness* — they explicitly lack ground-truth knot types. Two classes
  can silently be the same knot (false negatives).
- Interpretation: student–teacher distillation; find Goeritz matrix
  correlates strongly, Alexander polynomial notably absent. **No linear
  probes, no supervised-ceiling comparison, no systematic invariant
  ranking** (limitation acknowledged in-paper).
- Application: Jones unknot conjecture counterexample search (negative).

**KnotCLR differentiators (rewrite pitch around these):**
1. **Exact negatives**: every class is a tabulated, provably distinct knot
   type (census + chirality handling). Their setup cannot rule out
   false negatives; ours can — and the effect of exact vs. noisy negatives
   is itself measurable (ablation idea: retrain with random-braid classes).
2. **Diagram-native symmetry**: Reidemeister moves on PD codes, with a
   size-normalized view distribution to kill crossing-number shortcuts
   (cf. shortcut-learning concerns in Mihajlovic & Michieletto 2026).
3. **Quantitative latent archaeology**: per-invariant linear probe vs.
   supervised ceiling vs. raw-statistics floor, on KnotInfo ground truth
   with an OOD-by-crossing-number split. This is the systematic analysis
   they explicitly did not do. Their Goeritz finding is a nice convergence
   check: our Phase 3 should confirm or refine it (determinant/signature
   are Goeritz-derived).

## Adjacent work to cite

- Davies et al., Nature 600, 70–74 (2021): supervised; signature ↔
  hyperbolic geometry via attribution. Our supervised baselines replicate
  the spirit; the SSL question is the delta.
- Gukov, Halverson, Manolescu, Ruehle, "[Learning to unknot](https://www.osti.gov/servlets/purl/1833708)"
  (MLST 2021): RL on braid words; Phase 4 prior art.
- "[On the Learnability of Knot Invariants](https://arxiv.org/abs/2502.12243)"
  (2025): which invariants are predictable from braid words — relevant
  baseline landscape for Phase 1/3 target choices.
- "[Variational autoencoders understand knot topology](https://arxiv.org/abs/2504.04179)"
  (2025): unsupervised latent structure from knot data.
- Mihajlovic & Michieletto, "[Shortcut learning in geometric knot
  classification](https://arxiv.org/abs/2602.17350)" (Feb 2026): ML knot
  classifiers exploit non-topological shortcuts; directly motivates our
  view-size normalization and raw-statistics floor.
- "[Illuminating new and known relations between knot invariants](https://arxiv.org/abs/2211.01404)"
  (2022), Craven–Jejjala–Kar and Hughes lines: supervised invariant
  prediction context.

## Honest framing sentence

"Reidemeister moves are an augmentation family with a correctness proof —
and, unlike prior contrastive work on knots (Halverson–Ruehle 2025, braid
words with unverified negatives), every negative pair in KnotCLR is a
provably distinct knot type from the census. We use this exactness to
measure, invariant by invariant, how much classical knot theory a model
learns for free."
