"""Phase 3.4: unsupervised structure of the embedding space.

- Per-knot mean embeddings (test + val + ood splits, canonical views).
- UMAP 2D colored by signature, log-determinant, volume, alternating,
  crossing number -> runs/.../umap_<color>.png
- CCA between embeddings and the invariant vector -> canonical correlations.
- Residual analysis: orthogonalize embeddings against the linear signature
  and writhe directions, re-fit probes for the other invariants; what
  survives is structure independent of the two dominant known signals.

Usage: python -m probe.archaeology --ckpt runs/contrastive/base/last.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probe.linear_probes import embed_all, raw_statistics
from train.dataset import ViewStore
from train.model import KnotEncoder

INVARIANT_COLS = "signature, determinant, volume, alternating, crossing_number, unknotting_number"


def per_knot_embeddings(store: ViewStore, encoder, device):
    emb = embed_all(encoder, store.tokens, device)
    n_knots = store.n_knots
    d = emb.shape[1]
    out = np.zeros((n_knots, d), np.float32)
    raw = raw_statistics(store.tokens)
    raw_out = np.zeros((n_knots, raw.shape[1]), np.float32)
    for cls in range(n_knots):
        s, e = store.class_starts[cls], store.class_ends[cls]
        out[cls] = emb[s:e].mean(0)
        raw_out[cls] = raw[s:e].mean(0)
    labels = store.labels(INVARIANT_COLS)
    uniq = sorted(store.knot_index, key=store.knot_index.get)
    def _f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return np.nan

    inv = np.array(
        [[labels[k][0],
          np.log(float(labels[k][1])),
          labels[k][2] if labels[k][2] is not None else np.nan,
          labels[k][3],
          labels[k][4],
          _f(labels[k][5])] for k in uniq],
        np.float64,
    )
    return out, raw_out, inv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--views", default="data/views")
    ap.add_argument("--db", default="data/knots.sqlite")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--umap-max", type=int, default=6000)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    encoder = KnotEncoder().to(device)
    encoder.load_state_dict(ck["encoder"])
    out_dir = Path(args.ckpt).parent

    embs, raws, invs = [], [], []
    for split in args.splits.split(","):
        store = ViewStore(args.views, args.db, split.strip())
        e, r, i = per_knot_embeddings(store, encoder, device)
        embs.append(e); raws.append(r); invs.append(i)
    emb = np.concatenate(embs)
    inv = np.concatenate(invs)
    names = ["signature", "log_det", "volume", "alternating", "crossing_number",
             "unknotting_number"]
    results: dict = {"ckpt": args.ckpt, "n_knots": len(emb)}

    # ---- UMAP
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import umap

    sub = np.random.default_rng(0).permutation(len(emb))[: args.umap_max]
    proj = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(emb[sub])
    for j, name in enumerate(names):
        c = inv[sub, j]
        fig, ax = plt.subplots(figsize=(7, 6))
        m = np.isfinite(c)
        sc = ax.scatter(proj[m, 0], proj[m, 1], c=c[m], s=3, cmap="coolwarm")
        fig.colorbar(sc, ax=ax, label=name)
        ax.set_title(f"UMAP of knot embeddings, colored by {name}")
        fig.tight_layout()
        fig.savefig(out_dir / f"umap_{name}.png", dpi=130)
        plt.close(fig)

    # ---- CCA
    from sklearn.cross_decomposition import CCA

    m = np.isfinite(inv).all(1)
    x = emb[m] - emb[m].mean(0)
    y = inv[m] - inv[m].mean(0)
    cca = CCA(n_components=min(5, y.shape[1]), max_iter=2000).fit(x, y)
    xs, ys = cca.transform(x, y)
    results["cca_spectrum"] = [
        float(np.corrcoef(xs[:, i], ys[:, i])[0, 1]) for i in range(xs.shape[1])
    ]

    # ---- residual probes: partial signature + writhe OUT of the embeddings
    # (regress every embedding dimension on [signature, writhe]; what remains
    # is embedding variance not linearly explained by those two signals)
    from sklearn.linear_model import Ridge

    raw = np.concatenate(raws)
    writhe = raw[:, 1]
    z = np.column_stack([inv[:, 0], writhe, np.ones(len(emb))])
    coef, *_ = np.linalg.lstsq(z, emb, rcond=None)
    emb_res = emb - z @ coef

    rng = np.random.default_rng(0)

    def probe_r2(x, yv):
        mm = np.isfinite(yv)
        idx = rng.permutation(np.flatnonzero(mm))
        k = int(0.8 * len(idx))
        tr, ev = idx[:k], idx[k:]
        true = yv[ev]
        denom = ((true - true.mean()) ** 2).sum()
        if denom == 0:
            return float("nan")
        model = Ridge(alpha=1.0).fit(x[tr], yv[tr])
        pred = model.predict(x[ev])
        return float(1 - ((pred - true) ** 2).sum() / denom)

    results["residual_r2"] = {}
    for j, name in enumerate(names):
        results["residual_r2"][name] = {
            "full": probe_r2(emb, inv[:, j]),
            "after_sig_writhe_removal": probe_r2(emb_res, inv[:, j]),
        }
    # residual variance fraction: how much embedding variance survives
    results["residual_variance_fraction"] = float(
        (emb_res ** 2).sum() / ((emb - emb.mean(0)) ** 2).sum()
    )

    (out_dir / "archaeology.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    print(f"plots + archaeology.json in {out_dir}")


if __name__ == "__main__":
    main()
