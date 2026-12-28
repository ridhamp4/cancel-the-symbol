"""Additional fair fine-tuning baseline: short-rollout (unrolled) fine-tuning
on the same 50 reference samples used to calibrate the Fourier corrector."""
import argparse
import copy
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(1)

from solvers import BurgersSolver
from suite import get_net, surrogate_calib_states, rollout_eval, relerr, save_rows
from models import op_of
from review_surrogates import get_setup, eval_method

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def net_step(net, u):
    """u: (B,N) -> next state (B,N)."""
    return net(u[:, None, :])[:, 0, :]


def rollout_finetune(net, kind, X0, Yseq, H=6, epochs=12, lr=1e-4, seed=0):
    """Fine-tune all weights of a copied network on short reference rollouts.

    X0: (S,N) calibration initial states (same 50 reference samples).
    Yseq: (H,S,N) reference targets at steps 1..H.
    """
    torch.manual_seed(seed)
    n2 = copy.deepcopy(net)
    for p in n2.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(n2.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    x = torch.tensor(X0, dtype=torch.float32)
    y = torch.tensor(Yseq, dtype=torch.float32)
    scale = y.pow(2).mean(dim=(1, 2)).clamp_min(1e-12)
    for ep in range(epochs):
        u = x
        loss = 0.0
        for t in range(H):
            u = net_step(n2, u)
            loss = loss + ((u - y[t]).pow(2).mean(dim=-1) / scale[t]).mean()
        loss = loss / H
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(n2.parameters(), 1.0)
        opt.step(); sched.step()
    return n2


def make_targets(spec, X0, H):
    cur = np.array(X0, dtype=float)
    out = []
    for _ in range(H):
        cur = spec.step(cur)
        out.append(cur.copy())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--H", type=int, default=6)
    args = ap.parse_args()
    spec, band, held, yref, ic_state = get_setup()
    rows = []
    cells = [(k, c, s) for k in ("cnn", "fno")
             for c in ("spectral", "upwind", "centered") for s in (0, 1)]
    for i, (kind, corpus, seed) in enumerate(cells):
        if args.limit and i >= args.limit:
            break
        t = time.time()
        net = get_net(kind, corpus, seed)
        op = op_of(net)
        cal_ref = surrogate_calib_states(op, spec.step, ic_state[:1], "ref", 50)
        Yseq = make_targets(spec, cal_ref, args.H)
        n2 = rollout_finetune(net, kind, cal_ref, Yseq, H=args.H,
                              epochs=args.epochs, lr=1e-4, seed=seed)
        r = eval_method(op_of(n2), spec, ic_state, held, yref, band)
        rows.append(dict(section="review_finetune", arch=kind, corpus=corpus,
                         seed=seed, method=f"ft50_rollout_H{args.H}", **r))
        print(f"{kind} {corpus} s{seed} rollout-ft 1s={r['corr_1step']:.3e} "
              f"roll={r['roll200']:.3e} ls={r['logspec']:.4f} "
              f"[{time.time()-t:.0f}s]", flush=True)
        save_rows("review_finetune", rows)


if __name__ == "__main__":
    main()
