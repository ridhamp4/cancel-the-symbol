"""Increment-domain and two-component variants on the primary surrogate set.

Evaluates the variants introduced for nonlinear 2D Navier-Stokes on the 12
Burgers CNN/FNO cells (same splits, calibration states, and metrics as
Table 2) and on the upwind-KS CNN surrogate.  Reference-state calibration
is used throughout (same 50 pairs as the main surrogate table).

Writes results/review_surrogate_variants.csv.
"""
import csv
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(1)

from solvers import BurgersSolver, KSSolver
from suite import (get_net, surrogate_calib_states, rollout_eval, relerr,
                   save_rows)
from models import op_of
from review_surrogates import get_setup, eval_method
from review_scope import get_ks_net, torch_op
from corrector import (transfer_correction, transfer_correction_increment,
                       apply_correction, apply_increment_correction,
                       two_component_correction, apply_two_component_correction)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    t0 = time.time()
    rows = []
    spec, band, held, yref, ic_state = get_setup()
    cells = [(k, c, s) for k in ("cnn", "fno")
             for c in ("spectral", "upwind", "centered") for s in (0, 1)]
    for kind, corpus, seed in cells:
        net = get_net(kind, corpus, seed)
        op = op_of(net)
        cal = surrogate_calib_states(op, spec.step, ic_state[:1], "ref", 50)
        Cd, _ = transfer_correction_increment(op, spec.step, cal,
                                              lam_rel=1e-3, cap=3.0)
        A_anchor, B_anchor, _ = two_component_correction(
            op, spec.step, cal, lam_rel=0.5, cap=3.0, anchor=Cd - 1.0, return_components=True)
        A_raw, B_raw, _ = two_component_correction(
            op, spec.step, cal, lam_rel=0.5, cap=3.0, anchor=None, return_components=True)
        A_anchor_s, B_anchor_s, _ = two_component_correction(
            op, spec.step, cal, lam_rel=0.5, cap=3.0, anchor=Cd - 1.0,
            feature_scaling=True, return_components=True)
        A_raw_s, B_raw_s, _ = two_component_correction(
            op, spec.step, cal, lam_rel=0.5, cap=3.0, anchor=None,
            feature_scaling=True, return_components=True)
        variants = {
            "inc_ref": apply_increment_correction(op, Cd),
            "2c_anchor_ref": apply_two_component_correction(
                op, A_anchor, B_anchor),
            "2c_raw_ref": apply_two_component_correction(op, A_raw, B_raw),
            "2c_anchor_scaled_ref": apply_two_component_correction(
                op, A_anchor_s, B_anchor_s),
            "2c_raw_scaled_ref": apply_two_component_correction(
                op, A_raw_s, B_raw_s),
        }
        for mname, op_eval in variants.items():
            r = eval_method(op_eval, spec, ic_state, held, yref, band)
            rows.append(dict(section="surrogate_variants", arch=kind,
                             corpus=corpus, seed=seed, method=mname, **r))
            print(f"{kind} {corpus} s{seed} {mname:22s} "
                  f"1s={r['corr_1step']:.3e} roll={r['roll200']:.3e} "
                  f"ls={r['logspec']:.4f} fin={r['finite']}", flush=True)
        save_rows("review_surrogate_variants", rows)

    # ---------------- KS CNN surrogate ---------------------------------
    kspec = KSSolver(convection="spectral", linear="spectral")
    band_k = (4, 32)
    ics = []
    for i in range(4):
        u0 = (np.cos(kspec.x + 0.5 * i) +
              0.3 * np.sin(2 * kspec.x + 0.9 * i))[None, :]
        ics.append(kspec.rollout(u0, 1, warmup=400)[-1])
    ic_state_k = np.concatenate(ics)
    held_list = []
    for i in range(4):
        tr = kspec.rollout(ics[i], 120)[:, 0, :]
        held_list.append(tr[::15])
    held_k = np.concatenate(held_list)[:32]
    yref_k = kspec.step(held_k)
    u0c = (np.cos(kspec.x + 1.7) + 0.4 * np.sin(3 * kspec.x + 0.4))[None, :]
    u = kspec.rollout(u0c, 1, warmup=400)[-1]
    cal_k = []
    for i in range(50 * 4):
        u = kspec.step(u)
        if i % 4 == 0:
            cal_k.append(u[0].copy())
    cal_k = np.array(cal_k)
    net = get_ks_net(0)
    op = torch_op(net)
    Cd, _ = transfer_correction_increment(op, kspec.step, cal_k,
                                          lam_rel=1e-3, cap=3.0)
    A_anchor, B_anchor, _ = two_component_correction(
        op, kspec.step, cal_k, lam_rel=0.5, cap=3.0, anchor=Cd - 1.0, return_components=True)
    A_raw, B_raw, _ = two_component_correction(
        op, kspec.step, cal_k, lam_rel=0.5, cap=3.0, anchor=None, return_components=True)
    A_anchor_s, B_anchor_s, _ = two_component_correction(
        op, kspec.step, cal_k, lam_rel=0.5, cap=3.0, anchor=Cd - 1.0,
        feature_scaling=True, return_components=True)
    variants = {
        "inc_ref": apply_increment_correction(op, Cd),
        "2c_anchor_ref": apply_two_component_correction(
            op, A_anchor, B_anchor),
        "2c_raw_ref": apply_two_component_correction(op, A_raw, B_raw),
        "2c_anchor_scaled_ref": apply_two_component_correction(
            op, A_anchor_s, B_anchor_s),
    }
    for mname, op_eval in variants.items():
        rd = rollout_eval(op_eval, kspec.step, ic_state_k, 200, band_k)
        r = dict(corr_1step=relerr(op_eval(held_k), yref_k),
                 roll200=rd["roll"], logspec=rd["logspec"],
                 finite=rd["finite"])
        rows.append(dict(section="surrogate_variants", arch="cnn_ks",
                         corpus="upwind_fd", seed=0, method=mname, **r))
        print(f"KS cnn {mname:22s} 1s={r['corr_1step']:.3e} "
              f"roll={r['roll200']:.3e} ls={r['logspec']:.4f} "
              f"fin={r['finite']}", flush=True)
    path = os.path.join(RES, "review_surrogate_variants.csv")
    keys = ["section", "arch", "corpus", "seed", "method", "corr_1step",
            "roll200", "logspec", "finite"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
