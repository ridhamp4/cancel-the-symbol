"""Reviewer-revision surrogate experiments.

Adds: fair 50-sample fine-tuning baselines (full, last-layer, LoRA), additive
Fourier residual, small convolutional post-hoc adapter, ungated/non-regularised
regression, classical 2/3 dealiasing, gain-only/phase-only factorial cells,
and coherence validation data.
"""
import argparse
import copy
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(1)

from solvers import BurgersSolver
from suite import get_net, surrogate_calib_states, rollout_eval, relerr, save_rows
from models import op_of
from corrector import (transfer_correction, transfer_correction_2d,
                       apply_correction, apply_correction_2d)
from review_baselines import (finetune_full, finetune_last, train_lora,
                              train_conv_adapter, adapter_op,
                              additive_fourier, dealias_op)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def get_setup():
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    band = (16, 40)
    held_ics = []
    for s in range(4):
        held_ics.append((np.sin(spec.x + 7 + s) + 0.5 * np.sin(2 * spec.x + 3 + s))[None, :])
    held_ics = np.concatenate(held_ics)
    # Batch the four independent reference rollouts (identical to per-row
    # execution for this deterministic solver) to keep setup cheap.
    tr_all = spec.rollout(held_ics, 120, warmup=800)  # (T, 4, N)
    held_states = [tr_all[::20, s, :] for s in range(4)]
    held = np.concatenate(held_states)[:32]
    yref = spec.step(held)
    ic_state = spec.rollout(held_ics, 1, warmup=800)[-1]
    return spec, band, held, yref, ic_state


def eval_method(op, spec, ic_state, held, yref, band):
    r = rollout_eval(op, spec.step, ic_state, 200, band)
    return dict(corr_1step=relerr(op(held), yref), roll200=r["roll"],
                logspec=r["logspec"], finite=r["finite"])


def coherence_data(kind, corpus, seed, C, coh, comp, op, spec, held):
    """Return per-mode rows comparing calibration coherence with held-out residual."""
    Yo = np.fft.rfft(op(held), axis=-1)
    Yr = np.fft.rfft(spec.step(held), axis=-1)
    eo = np.sum(np.abs(Yo) ** 2, axis=0)
    er = np.sum(np.abs(Yr) ** 2, axis=0)
    res = np.sum(np.abs(C * Yo - Yr) ** 2, axis=0)
    num = np.sum(np.conj(Yo) * Yr, axis=0)
    rho_h = np.abs(num) / np.sqrt(np.maximum(eo * er, 1e-300))
    floor = max(1e-30, 1e-12 * max(eo.max(), er.max()))
    active_h = (eo >= floor) & (er >= floor)
    rows = []
    for k in range(len(C)):
        if k == 0:
            continue
        rows.append(dict(arch=kind, corpus=corpus, seed=seed, k=k,
                         rho_cal=float(coh[k]),
                         pred_res=float(1.0 - coh[k] ** 2),
                         actual_res=float(res[k] / max(er[k], 1e-300)),
                         rho_held=float(rho_h[k]),
                         oracle_res=float(1.0 - rho_h[k] ** 2),
                         energy_ref=float(er[k]),
                         active_cal=bool(comp["active_o"][k] and comp["active_r"][k]),
                         active_held=bool(active_h[k]),
                         baseline_err=float(np.sum(np.abs(Yo[:, k] - Yr[:, k]) ** 2) / max(er[k], 1e-300))))
    return rows


def run_cell(kind, corpus, seed, setup, rows, coh_rows, methods=None):
    spec, band, held, yref, ic_state = setup
    n, nu = 128, 0.04
    net = get_net(kind, corpus, seed)
    op = op_of(net)
    cal_ref = surrogate_calib_states(op, spec.step, ic_state[:1], "ref", 50)
    cal_op = surrogate_calib_states(op, spec.step, ic_state[:1], "op_rollout", 50)
    Xref = cal_ref
    Yref = spec.step(cal_ref)

    def add(method, op_eval):
        r = eval_method(op_eval, spec, ic_state, held, yref, band)
        rows.append(dict(section="review_surrogates", arch=kind, corpus=corpus,
                         seed=seed, method=method, **r))
        print(f"{kind} {corpus} s{seed} {method:18s} 1s={r['corr_1step']:.3e} "
              f"roll={r['roll200']:.3e} ls={r['logspec']:.4f}", flush=True)

    # base and full transfer on both calibration distributions
    add("none", op)
    C_ref, coh_ref, comp_ref = transfer_correction(
        op, spec.step, cal_ref, lam_rel=1e-3, cap=3.0, return_components=True)
    add("transfer_ref", apply_correction(op, C_ref))
    if cal_op is not None:
        C_op, _ = transfer_correction(op, spec.step, cal_op, lam_rel=1e-3, cap=3.0)
        add("transfer_op", apply_correction(op, C_op))
    else:
        C_op = None

    # factorial phase/gain ablation
    for name, cal, C0 in [("ref", cal_ref, C_ref), ("op", cal_op, C_op)]:
        if cal is None:
            continue
        Cg, _ = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0,
                                    gain_only=True)
        add(f"gain_only_{name}", apply_correction(op, Cg))
        Cp, _ = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0,
                                    phase_only=True)
        add(f"phase_only_{name}", apply_correction(op, Cp))

    # gating/regularisation ladder on reference calibration
    C_plain, _ = transfer_correction(op, spec.step, cal_ref, ridge=False, gate=False,
                                     use_cap=False)
    add("plain_ls_ref", apply_correction(op, C_plain))
    C_ridge, _ = transfer_correction(op, spec.step, cal_ref, ridge=True, gate=False,
                                     use_cap=False)
    add("ridge_only_ref", apply_correction(op, C_ridge))
    C_gated, _ = transfer_correction(op, spec.step, cal_ref, ridge=True, gate=True,
                                     use_cap=False)
    add("gated_nocap_ref", apply_correction(op, C_gated))

    # classical spectral smoothing and additive Fourier residual
    add("dealias23", dealias_op(op, n))
    add("additive_fourier_ref", additive_fourier(op, spec.step, cal_ref,
                                                 lam_rel=1e-3, cap=3.0))

    # fine-tuning baselines on identical 50 reference pairs
    net_ft = finetune_full(copy.deepcopy(net), Xref, Yref, epochs=200, lr=1e-3)
    add("ft50_full", op_of(net_ft))
    net_last = finetune_last(copy.deepcopy(net), kind, Xref, Yref, epochs=300, lr=5e-3)
    add("ft50_last", op_of(net_last))
    net_lora = train_lora(copy.deepcopy(net), kind, Xref, Yref, rank=2,
                          epochs=300, lr=5e-3)
    add("lora50", op_of(net_lora))

    # small convolutional post-hoc adapter
    Yop_cal = op(Xref)
    ad = train_conv_adapter(Yop_cal, Yref, width=8, epochs=300, lr=1e-2)
    add("conv_adapter50", adapter_op(ad, op))

    # coherence validation rows for full reference fit
    coh_rows.extend(coherence_data(kind, corpus, seed, C_ref, coh_ref, comp_ref,
                                   op, spec, held))
    return rows, coh_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="process first N cells only")
    ap.add_argument("--resume", action="store_true", help="skip cells already in CSV")
    args = ap.parse_args()
    setup = get_setup()
    cells = [(k, c, s) for k in ("cnn", "fno")
             for c in ("spectral", "upwind", "centered") for s in (0, 1)]
    existing = set()
    path = os.path.join(RES, "review_surrogates.csv")
    if args.resume and os.path.exists(path):
        import pandas as pd
        df = pd.read_csv(path)
        existing = {(r.arch, r.corpus, r.seed) for r in df.itertuples()}
    rows, coh_rows = [], []
    if args.resume and os.path.exists(path):
        import pandas as pd
        df = pd.read_csv(path)
        rows = df.to_dict("records")
    # coherence always rebuilt fully below; cheap
    for i, (kind, corpus, seed) in enumerate(cells):
        if args.limit and i >= args.limit:
            break
        if args.resume and (kind, corpus, seed) in existing:
            continue
        t = time.time()
        rows, coh_rows = run_cell(kind, corpus, seed, setup, rows, coh_rows)
        print(f"[cell {kind} {corpus} s{seed} took {time.time()-t:.0f}s]", flush=True)
        save_rows("review_surrogates", rows)
        if coh_rows:
            # accumulate coherence separately
            keys = list(coh_rows[0].keys())
            import csv
            with open(os.path.join(RES, "coherence_validation.csv"), "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                if f.tell() == 0:
                    w.writeheader()
                w.writerows(coh_rows)
            coh_rows = []
    if not coh_rows:
        pass


if __name__ == "__main__":
    main()
