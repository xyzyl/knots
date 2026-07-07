"""Phase 2: contrastive pretraining (NT-Xent / InfoNCE).

Positives: two independently generated views of the same knot type, each
under a fresh random PD gauge. Negatives: all other knots in the batch —
exact by construction, since every class is a distinct census knot type
(or a mirror of a chiral one). Batches are stratified by crossing number
to counter the census's exponential skew toward 12-13 crossings.

Online eval every --eval-every steps: retrieval@1/@5 on held-out knots
(val split): one view per knot forms the gallery, a second view queries it.
M3 gate: retrieval@1 > 90% on training-distribution knots within 50k steps.

Usage: python -m train.contrastive [--steps 200000] [--temp 0.1] ...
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
from train.dataset import ViewStore, contrastive_batches, gauge_randomize
from train.model import KnotEncoder, ProjectionHead, param_count


def nt_xent(za: torch.Tensor, zb: torch.Tensor, temp: float) -> torch.Tensor:
    """Symmetric InfoNCE over a batch of positive pairs."""
    za = nn.functional.normalize(za, dim=1)
    zb = nn.functional.normalize(zb, dim=1)
    logits = za @ zb.t() / temp
    target = torch.arange(len(za), device=za.device)
    return 0.5 * (
        nn.functional.cross_entropy(logits, target)
        + nn.functional.cross_entropy(logits.t(), target)
    )


@torch.no_grad()
def retrieval_eval(encoder: KnotEncoder, store: ViewStore, device: str,
                   rng: np.random.Generator, max_knots: int = 2000) -> dict:
    """retrieval@1/@5: view A of each knot queries a gallery of view Bs."""
    encoder.eval()
    classes = np.arange(store.n_knots)
    if len(classes) > max_knots:
        classes = rng.choice(classes, size=max_knots, replace=False)
    rows_q, rows_g = [], []
    for cls in classes:
        s, e = store.class_starts[cls], store.class_ends[cls]
        if e - s >= 2:
            a, b = rng.choice(e - s, size=2, replace=False)
        else:
            a = b = 0
        rows_q.append(s + a)
        rows_g.append(s + b)

    def embed(rows):
        out = []
        for i in range(0, len(rows), 1024):
            t = torch.from_numpy(
                store.tokens[np.array(rows[i: i + 1024])].astype(np.int64)
            ).to(device)
            with torch.autocast(device, dtype=torch.bfloat16):
                z = encoder(t)
            out.append(nn.functional.normalize(z.float(), dim=1).cpu())
        return torch.cat(out)

    q, g = embed(rows_q), embed(rows_g)
    sim = q @ g.t()
    rank_of_true = (sim >= sim.diag()[:, None]).sum(1)  # 1 = best
    encoder.train()
    return {
        "r@1": float((rank_of_true <= 1).float().mean()),
        "r@5": float((rank_of_true <= 5).float().mean()),
        "n": len(classes),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch-knots", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--ckpt-every", type=int, default=10000)
    ap.add_argument("--views", default="data/views")
    ap.add_argument("--db", default="data/knots.sqlite")
    ap.add_argument("--out", default="runs/contrastive")
    ap.add_argument("--name", default="base")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_store = ViewStore(args.views, args.db, "train")
    val_store = ViewStore(args.views, args.db, "val")
    # per-class crossing number for stratified batching
    cn_map = train_store.labels("crossing_number")
    uniq = sorted(train_store.knot_index, key=train_store.knot_index.get)
    strat = np.array([cn_map[k][0] for k in uniq], np.int64)

    encoder = KnotEncoder().to(device)
    proj = ProjectionHead(encoder.d_model).to(device)
    params = list(encoder.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    start_step = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["encoder"])
        proj.load_state_dict(ck["proj"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"]
        print(f"resumed from {args.resume} at step {start_step}", flush=True)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * step / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * t))

    run = RunLog("contrastive", args.name, vars(args))
    out_dir = Path(args.out) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"encoder params: {param_count(encoder)}, device {device}", flush=True)

    batches = contrastive_batches(train_store, args.batch_knots, rng, strat)
    history = {}
    t0 = time.time()
    loss_acc = 0.0
    for step in range(start_step + 1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        ta, tb, _ = next(batches)
        ta = torch.from_numpy(ta.astype(np.int64)).to(device)
        tb = torch.from_numpy(tb.astype(np.int64)).to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            za = proj(encoder(ta))
            zb = proj(encoder(tb))
            loss = nt_xent(za.float(), zb.float(), args.temp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        loss_acc += loss.item()

        if step % 500 == 0:
            rate = (step - start_step) / (time.time() - t0)
            print(f"step {step} loss {loss_acc/500:.4f} ({rate:.1f} it/s)", flush=True)
            loss_acc = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            ev_tr = retrieval_eval(encoder, train_store, device, rng)
            ev_va = retrieval_eval(encoder, val_store, device, rng)
            print(f"step {step} retrieval train {ev_tr} val {ev_va}", flush=True)
            history[step] = {"train": ev_tr, "val": ev_va}
            run.log_metrics({"history": history})
        if step % args.ckpt_every == 0 or step == args.steps:
            torch.save(
                {"encoder": encoder.state_dict(), "proj": proj.state_dict(),
                 "opt": opt.state_dict(), "step": step, "args": vars(args)},
                out_dir / f"step{step:07d}.pt",
            )
            torch.save(
                {"encoder": encoder.state_dict(), "proj": proj.state_dict(),
                 "opt": opt.state_dict(), "step": step, "args": vars(args)},
                out_dir / "last.pt",
            )

    print("done", flush=True)


if __name__ == "__main__":
    main()
