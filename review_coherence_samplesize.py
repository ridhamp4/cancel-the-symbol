"""Finite-sample behaviour: calibration coherence and held-out correction
success as a function of n_cal, on all 12 surrogate cells."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from suite import get_net, surrogate_calib_states, rollout_eval, relerr, save_rows
from models import op_of
from corrector import transfer_correction, apply_correction
from review_surrogates import get_setup

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def modal_stats(op, ref, held, C, rho, comp):
    Yo = np.fft.rfft(op(held), axis=-1)
    Yr = np.fft.rfft(ref(held), axis=-1)
    eo = np.sum(np.abs(Yo) ** 2, axis=0)
    er = np.sum(np.abs(Yr) ** 2, axis=0)
    res = np.sum(np.abs(C * Yo - Yr) ** 2, axis=0)
    active = comp["active_o"] & comp["active_r"]
    if not np.any(active):
        return dict(rho_cal_mean=np.nan, rho_held_mean=np.nan,
                    res_cal_mean=np.nan, res_held_mean=np.nan, n_active=0)
    rho_held = np.abs(np.sum(np.conj(Yo) * Yr, axis=0)) / np.sqrt(
        np.maximum(eo * er, 1e-300))
    return dict(rho_cal_mean=float(np.mean(rho[active])),
                rho_held_mean=float(np.mean(rho_held[active])),
                res_cal_mean=float(np.mean(1.0 - rho[active] ** 2)),
                res_held_mean=float(np.mean(res[active] / np.maximum(er[active], 1e-300))),
                n_active=int(np.sum(active)))


def main():
    spec, band, held, yref, ic_state = get_setup()
    rows = []
    cells = [(k, c, s) for k in ("cnn", "fno")
             for c in ("spectral", "upwind", "centered") for s in (0, 1)]
    for kind, corpus, seed in cells:
        net = get_net(kind, corpus, seed)
        op = op_of(net)
        cal = surrogate_calib_states(op, spec.step, ic_state[:1], "ref", 200)
        for ncal in (5, 10, 25, 50, 100, 200):
            C, rho, comp = transfer_correction(
                op, spec.step, cal[:ncal], lam_rel=1e-3, cap=3.0,
                return_components=True)
            st = modal_stats(op, spec.step, held, C, rho, comp)
            corr = apply_correction(op, C)
            r = rollout_eval(corr, spec.step, ic_state, 200, band)
            rows.append(dict(arch=kind, corpus=corpus, seed=seed, n_cal=ncal,
                             corr_1step=relerr(corr(held), yref),
                             roll200=r["roll"], logspec=r["logspec"],
                             finite=r["finite"], max_C=float(np.max(np.abs(C))),
                             **st))
            print(kind, corpus, seed, ncal, rows[-1]["corr_1step"], r["roll"],
                  r["logspec"], flush=True)
        save_rows("review_coherence_samplesize", rows)


if __name__ == "__main__":
    main()
