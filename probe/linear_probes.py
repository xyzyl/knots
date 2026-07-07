"""Phase 3: frozen-encoder probes over every tabulated invariant.

For a given encoder checkpoint:
1. Embed all views (canonical gauge) of train/val/test/ood splits.
2. For each invariant: fit a LINEAR probe (ridge / logistic) and a small MLP
   probe on train-split embeddings, evaluate on val/test/ood.
3. Also fit the same probes on RAW diagram statistics (crossing count,
   writhe, sign counts) — the sanity floor.

Output: probe_results.json in the checkpoint's directory + rows in
runs.sqlite. The headline table (SSL linear / supervised ceiling per
invariant) is assembled by probe/report.py once supervised ceilings exist.

Usage: python -m probe.linear_probes --ckpt runs/contrastive/base/last.pt
       [--encoder-key encoder] [--targets signature,alternating,...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knotclr.runlog import RunLog
from knotclr.tokenize import SEP, XNEG, XPOS
from train.dataset import ViewStore
from train.model import KnotEncoder

DEFAULT_TARGETS = (
    "signature", "determinant_log", "det_mod3", "det_mod5", "det_mod7",
    "volume", "alternating", "fibered", "three_genus", "unknotting_number",
    "braid_index", "crossing_number",
)
CATEGORICAL = {"det_mod3", "det_mod5", "det_mod7", "alternating", "fibered"}


def raw_statistics(tokens: np.ndarray) -> np.ndarray:
    """Sanity-floor features: crossing count, writhe, sign counts."""
    n_pos = (tokens == XPOS).sum(1).astype(np.float32)
    n_neg = (tokens == XNEG).sum(1).astype(np.float32)
    n = n_pos + n_neg
    writhe = n_pos - n_neg
    return np.stack([n, writhe, n_pos, n_neg, writhe / np.maximum(n, 1)], 1)


def load_target_per_knot(store: ViewStore, target: str):
    """Return per-view (y, mask). None-labeled knots are masked out."""
    def col(c):
        return store.label_array(c)

    if target == "signature":
        return col("signature").astype(np.float32), None
    if target == "crossing_number":
        return col("crossing_number").astype(np.float32), None
    if target == "determinant_log":
        return np.log(col("determinant").astype(np.float32)), None
    if target.startswith("det_mod"):
        k = int(target.removeprefix("det_mod"))
        return (col("determinant").astype(np.int64) % k), None
    if target == "alternating":
        return col("alternating").astype(np.int64), None
    if target == "fibered":
        v = col("fibered")
        mask = np.array([x is not None for x in v])
        return np.array([int(x) if x is not None else 0 for x in v]), mask
    if target == "volume":
        v = col("volume")
        mask = np.array([x is not None for x in v])
        return np.array([float(x) if x is not None else 0 for x in v], np.float32), mask
    if target in ("three_genus", "unknotting_number", "braid_index"):
        vals, mask = [], []
        for x in col(target):
            try:
                vals.append(float(x))
                mask.append(True)
            except (TypeError, ValueError):
                vals.append(0.0)
                mask.append(False)
        return np.array(vals, np.float32), np.array(mask)
    raise ValueError(target)


@torch.no_grad()
def embed_all(encoder: KnotEncoder, tokens: np.ndarray, device: str) -> np.ndarray:
    encoder.eval()
    out = []
    for i in range(0, len(tokens), 1024):
        t = torch.from_numpy(tokens[i: i + 1024].astype(np.int64)).to(device)
        if device == "cuda":
            with torch.autocast(device, dtype=torch.bfloat16):
                z = encoder(t)
        else:
            z = encoder(t)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def fit_linear(x_tr, y_tr, x_ev, categorical: bool):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(x_tr)
    x_tr, x_ev = sc.transform(x_tr), sc.transform(x_ev)
    if categorical:
        m = LogisticRegression(max_iter=2000, C=1.0).fit(x_tr, y_tr)
        return m.predict(x_ev)
    m = Ridge(alpha=1.0).fit(x_tr, y_tr)
    return m.predict(x_ev)


def fit_mlp(x_tr, y_tr, x_ev, categorical: bool, device: str, seed: int = 0):
    torch.manual_seed(seed)
    x_mu, x_sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    xt = torch.tensor((x_tr - x_mu) / x_sd, dtype=torch.float32, device=device)
    xe = torch.tensor((x_ev - x_mu) / x_sd, dtype=torch.float32, device=device)
    if categorical:
        classes = np.unique(y_tr)
        idx = {v: i for i, v in enumerate(classes)}
        yt = torch.tensor([idx[v] for v in y_tr], device=device)
        n_out = len(classes)
    else:
        y_mu, y_sd = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-6
        yt = torch.tensor((y_tr - y_mu) / y_sd, dtype=torch.float32, device=device)
        n_out = 1
    net = torch.nn.Sequential(
        torch.nn.Linear(xt.shape[1], 256), torch.nn.GELU(),
        torch.nn.Linear(256, n_out),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(xt)
    for epoch in range(60):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 4096):
            b = perm[i: i + 4096]
            out = net(xt[b])
            if categorical:
                loss = torch.nn.functional.cross_entropy(out, yt[b])
            else:
                loss = torch.nn.functional.mse_loss(out.squeeze(1), yt[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        out = net(xe)
    if categorical:
        return classes[out.argmax(1).cpu().numpy()]
    return out.squeeze(1).cpu().numpy() * y_sd + y_mu


def score(y_true, y_pred, target: str) -> dict:
    if target in CATEGORICAL:
        return {"acc": float((y_pred == y_true).mean())}
    resid = y_pred - y_true
    denom = ((y_true - y_true.mean()) ** 2).sum()
    r2 = float(1 - (resid ** 2).sum() / denom) if denom > 0 else float("nan")
    out = {"r2": r2, "mae": float(np.abs(resid).mean())}
    if target == "signature":
        # signature is an even integer: exact match after rounding to even
        rounded = 2 * np.round(y_pred / 2)
        out["exact"] = float((rounded == y_true).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--encoder-key", default="encoder")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    ap.add_argument("--views", default="data/views")
    ap.add_argument("--db", default="data/knots.sqlite")
    ap.add_argument("--raw-floor", action="store_true",
                    help="also fit probes on raw diagram statistics")
    ap.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    ap.add_argument("--skip-mlp", action="store_true")
    ap.add_argument("--train-views-cap", type=int, default=0,
                    help="use at most N views per train knot (0 = all)")
    args = ap.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    encoder = KnotEncoder().to(device)
    encoder.load_state_dict(ck[args.encoder_key])

    stores = {s: ViewStore(args.views, args.db, s) for s in ("train", "val", "test", "ood")}
    rows_sel = {}
    for s, st in stores.items():
        if s == "train" and args.train_views_cap > 0:
            rows_sel[s] = np.concatenate([
                np.arange(a, min(a + args.train_views_cap, b))
                for a, b in zip(st.class_starts, st.class_ends)
            ])
        else:
            rows_sel[s] = np.arange(len(st.tokens))
    emb = {s: embed_all(encoder, st.tokens[rows_sel[s]], device) for s, st in stores.items()}
    raw = {s: raw_statistics(st.tokens[rows_sel[s]]) for s, st in stores.items()}

    results: dict = {"ckpt": str(args.ckpt), "step": ck.get("step")}
    for target in args.targets.split(","):
        target = target.strip()
        cat = target in CATEGORICAL
        ys, ms = {}, {}
        for s, st in stores.items():
            y, m = load_target_per_knot(st, target)
            ys[s] = y[rows_sel[s]]
            ms[s] = m[rows_sel[s]] if m is not None else None
        res_t: dict = {}
        tr_mask = ms["train"] if ms["train"] is not None else np.ones(len(ys["train"]), bool)
        for feats, tag in ([(emb, "ssl")] + ([(raw, "raw")] if args.raw_floor else [])):
            x_tr, y_tr = feats["train"][tr_mask], ys["train"][tr_mask]
            for ev in ("val", "test", "ood"):
                m = ms[ev] if ms[ev] is not None else np.ones(len(ys[ev]), bool)
                if m.sum() == 0:
                    continue
                x_ev, y_ev = feats[ev][m], ys[ev][m]
                pred_lin = fit_linear(x_tr, y_tr, x_ev, cat)
                res_t[f"{tag}_linear_{ev}"] = score(y_ev, pred_lin, target)
                if tag == "ssl" and not args.skip_mlp:
                    pred_mlp = fit_mlp(x_tr, y_tr, x_ev, cat, device)
                    res_t[f"{tag}_mlp_{ev}"] = score(y_ev, pred_mlp, target)
        results[target] = res_t
        print(f"{target}: {json.dumps(res_t)}", flush=True)

    out_path = Path(args.ckpt).parent / "probe_results.json"
    out_path.write_text(json.dumps(results, indent=1))
    RunLog("probe", Path(args.ckpt).parent.name, vars(args)).log_metrics(results)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
