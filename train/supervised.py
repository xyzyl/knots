"""Phase 1: supervised baselines — one target per run, same encoder as SSL.

These numbers are the ceiling that frozen SSL probes get compared against.
M2 gate: signature exact-match > 95% on the in-distribution val split.

Usage:
    python -m train.supervised --target signature [--steps 30000] ...
Targets: signature, alternating, det_mod3, det_mod5, det_mod7, volume
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knotclr.runlog import RunLog
from train.dataset import ViewStore, gauge_randomize
from train.model import KnotEncoder, param_count

REGRESSION_TARGETS = {"volume", "signature"}  # plan: signature is regression


def load_target(store: ViewStore, target: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (per-view labels, valid mask)."""
    if target == "signature":
        y = store.label_array("signature").astype(np.float32)
        return y, np.ones(len(y), bool)
    if target == "signature_cls":
        y = store.label_array("signature").astype(np.int64)
        return y, np.ones(len(y), bool)
    if target == "alternating":
        return store.label_array("alternating").astype(np.int64), np.ones(len(store.knot_ids), bool)
    if target.startswith("det_mod"):
        k = int(target.removeprefix("det_mod"))
        det = store.label_array("determinant").astype(np.int64)
        return det % k, np.ones(len(det), bool)
    if target == "volume":
        v = store.label_array("volume")
        mask = np.array([x is not None for x in v])
        y = np.array([float(x) if x is not None else 0.0 for x in v], np.float32)
        return y, mask
    raise ValueError(f"unknown target {target}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--gauge", choices=("canonical", "random"), default="canonical",
                    help="plan option (a): canonical numbering for supervised baselines")
    ap.add_argument("--mix-minimal", type=float, default=0.0,
                    help="initial probability of drawing a batch from minimal "
                         "census diagrams (curriculum), linearly decayed to 0")
    ap.add_argument("--mix-decay-steps", type=int, default=0)
    ap.add_argument("--minimal-views", default="data/views_minimal")
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--views", default="data/views")
    ap.add_argument("--db", default="data/knots.sqlite")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    regression = args.target in REGRESSION_TARGETS

    stores = {s: ViewStore(args.views, args.db, s) for s in ("train", "val", "test", "ood")}
    labels, masks = {}, {}
    for s, st in stores.items():
        labels[s], masks[s] = load_target(st, args.target)

    mix_store = None
    if args.mix_minimal > 0 and args.target not in REGRESSION_TARGETS:
        raise SystemExit("--mix-minimal currently supports regression targets only")
    if args.mix_minimal > 0:
        mix_store = ViewStore(args.minimal_views, args.db, "train")
        mix_labels, mix_mask = load_target(mix_store, args.target)
        mix_rows = np.flatnonzero(
            mix_mask if mix_mask is not None else np.ones(len(mix_labels), bool)
        )

    if regression:
        tr = labels["train"][masks["train"]]
        mu, sd = float(tr.mean()), float(tr.std())
        n_out = 1
        classes = None
    else:
        classes = np.unique(np.concatenate([labels[s] for s in stores]))
        cls_index = {int(v): i for i, v in enumerate(classes)}
        for s in stores:
            labels[s] = np.array([cls_index[int(v)] for v in labels[s]], np.int64)
        n_out = len(classes)
        mu = sd = None

    encoder = KnotEncoder(dropout=args.dropout).to(device)
    head = nn.Linear(encoder.d_model, n_out).to(device)
    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * step / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * t))

    run = RunLog("supervised", args.target, vars(args))
    out_dir = Path(args.out) / f"sup_{args.target}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = np.flatnonzero(masks["train"])
    y_train = labels["train"]

    @torch.no_grad()
    def evaluate(split: str) -> dict:
        st, y, m = stores[split], labels[split], masks[split]
        rows = np.flatnonzero(m)
        encoder.eval(); head.eval()
        preds = []
        for i in range(0, len(rows), 1024):
            idx = rows[i: i + 1024]
            t = torch.from_numpy(st.tokens[idx].astype(np.int64)).to(device)
            with torch.autocast(device, dtype=torch.bfloat16):
                out = head(encoder(t))
            preds.append(out.float().cpu())
        out = torch.cat(preds)
        encoder.train(); head.train()
        if regression:
            pred = out.squeeze(1).numpy() * sd + mu
            true = y[rows]
            resid = pred - true
            ss = 1 - (resid ** 2).sum() / ((true - true.mean()) ** 2).sum()
            res = {"mae": float(np.abs(resid).mean()), "r2": float(ss)}
            if args.target == "signature":
                res["exact"] = float((2 * np.round(pred / 2) == true).mean())
            return res
        pred = out.argmax(1).numpy()
        return {"acc": float((pred == y[rows]).mean())}

    best_val = -1e9
    t0 = time.time()
    metrics_history = {}
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        p_mix = 0.0
        if mix_store is not None and args.mix_decay_steps > 0:
            p_mix = args.mix_minimal * max(0.0, 1 - step / args.mix_decay_steps)
        if mix_store is not None and rng.random() < p_mix:
            idx = rng.choice(mix_rows, size=min(args.batch, len(mix_rows)), replace=False)
            toks = mix_store.tokens[idx]
            y_batch = mix_labels[idx]
        else:
            idx = rng.choice(train_rows, size=args.batch, replace=False)
            toks = stores["train"].tokens[idx]
            y_batch = y_train[idx]
        if args.gauge == "random":
            toks = gauge_randomize(toks, rng)
        t = torch.from_numpy(toks.astype(np.int64)).to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            z = head(encoder(t))
            if regression:
                target = torch.from_numpy(
                    ((y_batch.astype(np.float32) - mu) / sd)
                ).to(device)
                loss = nn.functional.mse_loss(z.squeeze(1).float(), target)
            else:
                target = torch.from_numpy(y_batch).to(device)
                loss = nn.functional.cross_entropy(z.float(), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps:
            ev = {s: evaluate(s) for s in ("val", "ood")}
            key = "r2" if regression else "acc"
            rate = step / (time.time() - t0)
            print(
                f"step {step} loss {loss.item():.4f} "
                f"val {ev['val']} ood {ev['ood']} ({rate:.1f} it/s)",
                flush=True,
            )
            metrics_history[step] = ev
            if ev["val"][key] > best_val:
                best_val = ev["val"][key]
                torch.save(
                    {"encoder": encoder.state_dict(), "head": head.state_dict(),
                     "step": step, "args": vars(args),
                     "classes": None if classes is None else classes.tolist(),
                     "mu": mu, "sd": sd},
                    out_dir / "best.pt",
                )
            run.log_metrics({"history": metrics_history, "best_val": best_val})

    final = {s: evaluate(s) for s in ("val", "test", "ood")}
    print(f"FINAL {args.target}: {final} (params {param_count(encoder)})")
    run.log_metrics({"history": metrics_history, "best_val": best_val, "final": final})


if __name__ == "__main__":
    main()
