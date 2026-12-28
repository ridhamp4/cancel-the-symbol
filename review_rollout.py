"""Reviewer item 4.2: rollout-aware refinement of the closed-form Fourier
corrector evaluated on the same 12 surrogate cells."""
import argparse
import copy
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(1)

from suite import get_net, surrogate_calib_states, rollout_eval, relerr, save_rows
from models import op_of
from corrector import transfer_correction, apply_correction
from rollout_calibration import (SurrogateStep, optimize_rollout_C_bounded,
                                 make_reference_targets)
from review_surrogates import get_setup

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--H", type=int, default=8)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--scale_mag", type=float, default=0.3)
    ap.add_argument("--scale_phase", type=float, default=0.1)
    ap.add_argument("--lam_anchor", type=float, default=0.05)
    ap.add_argument("--lam_one", type=float, default=1.0)
    ap.add_argument("--lam_spec", type=float, default=0.0)
    ap.add_argument("--n_ic", type=int, default=6)
    ap.add_argument("--out", type=str, default="review_rollout")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    spec, band, held, yref, ic_state = get_setup()
    path = os.path.join(RES, args.out + ".csv")
    rows = []
    done = set()
    if args.resume and os.path.exists(path):
        import pandas as pd
        df = pd.read_csv(path)
        rows = df.to_dict("records")
        done = {(r["arch"], r["corpus"], int(r["seed"])) for r in rows}
    cells = [(k, c, s) for k in ("cnn", "fno")
             for c in ("spectral", "upwind", "centered") for s in (0, 1)]
    for i, (kind, corpus, seed) in enumerate(cells):
        if args.limit and i >= args.limit:
            break
        if (kind, corpus, seed) in done:
            continue
        t = time.time()
        net = get_net(kind, corpus, seed)
        op = op_of(net)
        cal_ref = surrogate_calib_states(op, spec.step, ic_state[:1], "ref", 50)
        C0, coh, comp = transfer_correction(
            op, spec.step, cal_ref, lam_rel=1e-3, cap=3.0, return_components=True)
        r0 = rollout_eval(apply_correction(op, C0), spec.step, ic_state, 200, band)
        rows.append(dict(arch=kind, corpus=corpus, seed=seed,
                         method="closed_form_ref", corr_1step=relerr(apply_correction(op, C0)(held), yref),
                         roll200=r0["roll"], logspec=r0["logspec"], finite=r0["finite"],
                         alpha=np.nan, H=args.H, iters=args.iters,
                         scale_mag=args.scale_mag, scale_phase=args.scale_phase,
                         lam_anchor=args.lam_anchor, lam_one=args.lam_one,
                         lam_spec=args.lam_spec))
        cal_ic = cal_ref[::max(1, 50 // args.n_ic)][:args.n_ic].copy()
        targets = make_reference_targets(spec.step, cal_ic, args.H)
        step = SurrogateStep(copy.deepcopy(net).float())
        mode_mask = (comp["active_o"] & comp["active_r"]).astype(float)
        C = optimize_rollout_C_bounded(
            step, torch.tensor(cal_ic, dtype=torch.float32), targets, C0,
            H=args.H, iters=args.iters, lr=args.lr,
            lam_anchor=args.lam_anchor, lam_one=args.lam_one,
            scale_mag=args.scale_mag, scale_phase=args.scale_phase,
            lam_spec=args.lam_spec, mode_mask=mode_mask,
            verbose=False, dtype=torch.float32)
        corr = apply_correction(op, C)
        r = rollout_eval(corr, spec.step, ic_state, 200, band)
        rows.append(dict(arch=kind, corpus=corpus, seed=seed,
                         method="rollout_refined", corr_1step=relerr(corr(held), yref),
                         roll200=r["roll"], logspec=r["logspec"], finite=r["finite"],
                         alpha=np.nan, H=args.H, iters=args.iters,
                         scale_mag=args.scale_mag, scale_phase=args.scale_phase,
                         lam_anchor=args.lam_anchor, lam_one=args.lam_one,
                         lam_spec=args.lam_spec))
        print(f"{kind} {corpus} s{seed}: C0 roll={r0['roll']:.3e} ls={r0['logspec']:.4f} "
              f"-> refined roll={r['roll']:.3e} ls={r['logspec']:.4f} "
              f"1s={rows[-1]['corr_1step']:.3e} [{time.time()-t:.0f}s]", flush=True)
        save_rows(args.out, rows)


if __name__ == "__main__":
    main()
