"""Coherence predicts held-out correction success under calibration noise.

Sweep noise added to deployed outputs during calibration; for each mode
compare calibration coherence rho_cal with the held-out residual after the
fitted corrector, normalized by the uncorrected residual. Also record global
one-step and rollout errors.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from suite import get_net, surrogate_calib_states, rollout_eval, relerr, save_rows
from models import op_of
from corrector import transfer_correction, apply_correction
from review_surrogates import get_setup

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    spec, band, held, yref, ic_state = get_setup()
    cells = [(k, c, s) for k in ("cnn", "fno")
             for c in ("spectral", "upwind", "centered") for s in (0, 1)]
    rows = []
    glob_rows = []
    for kind, corpus, seed in cells:
        net = get_net(kind, corpus, seed)
        op = op_of(net)
        cal = surrogate_calib_states(op, spec.step, ic_state[:1], "ref", 50)
        Yo = np.fft.rfft(op(held), axis=-1)
        Yr = np.fft.rfft(spec.step(held), axis=-1)
        eo = np.sum(np.abs(Yo) ** 2, axis=0)
        er = np.sum(np.abs(Yr) ** 2, axis=0)
        base_modal = np.sum(np.abs(Yo - Yr) ** 2, axis=0)
        for noise in (0.0, 0.01, 0.03, 0.1, 0.3):
            rng = np.random.default_rng(1000 + seed)
            sd0 = float(np.std(cal))
            def cal_op(u, _op=op, _noise=noise, _rng=rng, _sd=sd0):
                y = _op(u)
                if _noise > 0:
                    y = y + _noise * _sd * _rng.normal(size=y.shape)
                return y
            C, rho, comp = transfer_correction(
                cal_op, spec.step, cal, lam_rel=1e-3, cap=3.0,
                return_components=True)
            corr = apply_correction(op, C)
            res_modal = np.sum(np.abs(C * Yo - Yr) ** 2, axis=0)
            active = comp["active_o"] & comp["active_r"]
            for k in range(1, len(C)):
                if er[k] <= 0:
                    continue
                rows.append(dict(arch=kind, corpus=corpus, seed=seed,
                                 noise=noise, k=k,
                                 rho_cal=float(rho[k]),
                                 pred_res=float(1.0 - rho[k] ** 2),
                                 held_res=float(res_modal[k] / max(er[k], 1e-300)),
                                 held_base=float(base_modal[k] / max(er[k], 1e-300)),
                                 res_ratio=float(res_modal[k] / max(base_modal[k], 1e-300)),
                                 active=bool(active[k])))
            r = rollout_eval(corr, spec.step, ic_state, 200, band)
            rows_global = dict(arch=kind, corpus=corpus, seed=seed, noise=noise,
                               corr_1step=relerr(corr(held), yref),
                               roll200=r["roll"], logspec=r["logspec"],
                               finite=r["finite"])
            glob_rows.append(rows_global)
            save_rows("review_coherence_curve", rows)
            save_rows("review_coherence_global", glob_rows)
            print(kind, corpus, seed, noise, rows_global, flush=True)
    print("coherence curve rows", len(rows), flush=True)


if __name__ == "__main__":
    main()
