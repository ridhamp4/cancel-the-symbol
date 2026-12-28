"""Per-mode validation that calibration coherence predicts held-out
correction success, across calibration sizes and output noise levels.

For each of the 12 surrogate cells we fit C on n_cal reference states (with
optional noise on the deployed output during fitting only), then evaluate
the per-mode residual of C*Yo - Yr on held-out states.  Saves per-mode rows
and per-cell summaries.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(1)

from suite import get_net, surrogate_calib_states, relerr, save_rows
from models import op_of
from corrector import transfer_correction
from review_surrogates import get_setup

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    spec, band, held, yref, ic_state = get_setup()
    rows = []
    sums = []
    cells = [(k, c, s) for k in ("cnn", "fno")
             for c in ("spectral", "upwind", "centered") for s in (0, 1)]
    conditions = [("clean", n, 0.0) for n in (2, 5, 10, 25, 50, 200)]
    conditions += [("noisy_0.05", 50, 0.05), ("noisy_0.1", 50, 0.10),
                   ("noisy_0.2", 50, 0.20)]
    for kind, corpus, seed in cells:
        t0 = time.time()
        net = get_net(kind, corpus, seed)
        op = op_of(net)
        cal_all = surrogate_calib_states(op, spec.step, ic_state[:1], "ref", 200)
        Yo = np.fft.rfft(op(held), axis=-1)
        Yr = np.fft.rfft(spec.step(held), axis=-1)
        eo = np.sum(np.abs(Yo) ** 2, axis=0)
        er = np.sum(np.abs(Yr) ** 2, axis=0)
        base = np.sum(np.abs(Yo - Yr) ** 2, axis=0)
        num = np.sum(np.conj(Yo) * Yr, axis=0)
        rho_h = np.abs(num) / np.sqrt(np.maximum(eo * er, 1e-300))
        floor_h = max(1e-30, 1e-12 * float(max(eo.max(), er.max())))
        active_h = (eo >= floor_h) & (er >= floor_h)
        base1 = relerr(op(held), yref)
        for cond, n_cal, noise in conditions:
            idx = np.linspace(0, len(cal_all) - 1, min(n_cal, len(cal_all))).round().astype(int)
            cal = cal_all[idx]
            rng = np.random.default_rng(1000 + n_cal + int(noise * 1000))
            if noise > 0:
                def op_fit(u, _op=op, _sd=noise, _rng=rng):
                    y = _op(u)
                    return y + _sd * np.std(y) * _rng.normal(size=y.shape)
            else:
                op_fit = op
            C, coh, comp = transfer_correction(
                op_fit, spec.step, cal, lam_rel=1e-3, cap=3.0,
                return_components=True)
            res = np.sum(np.abs(C * Yo - Yr) ** 2, axis=0)
            corr1 = relerr(np.fft.irfft(C * Yo, n=held.shape[-1], axis=-1), yref)
            act = comp["active_o"] & comp["active_r"]
            for k in range(1, len(C)):
                rows.append(dict(
                    arch=kind, corpus=corpus, seed=seed, condition=cond,
                    n_cal=n_cal, noise=noise, k=k,
                    rho_cal=float(coh[k]),
                    pred_res=float(1.0 - coh[k] ** 2),
                    actual_res_ref=float(res[k] / max(er[k], 1e-300)),
                    residual_ratio=float(res[k] / max(base[k], 1e-300)),
                    base_err_ref=float(base[k] / max(er[k], 1e-300)),
                    rho_held=float(rho_h[k]),
                    active_cal=bool(comp["active_o"][k] and comp["active_r"][k]),
                    active_held=bool(active_h[k]),
                    improved=bool(res[k] < base[k]),
                    energy_ref=float(er[k])))
            if np.any(act):
                sums.append(dict(
                    arch=kind, corpus=corpus, seed=seed, condition=cond,
                    n_cal=n_cal, noise=noise, base_1step=base1,
                    corr_1step=corr1, ratio_1step=corr1 / max(base1, 1e-30),
                    mean_rho_cal=float(np.mean(coh[act])),
                    mean_pred_res=float(np.mean(1 - coh[act] ** 2)),
                    mean_actual_res=float(np.mean(res[act] / np.maximum(er[act], 1e-300))),
                    mean_rho_held=float(np.mean(rho_h[act])),
                    n_active=int(np.sum(act))))
            else:
                sums.append(dict(arch=kind, corpus=corpus, seed=seed, condition=cond,
                                 n_cal=n_cal, noise=noise, base_1step=base1,
                                 corr_1step=corr1, ratio_1step=corr1 / max(base1, 1e-30),
                                 mean_rho_cal=np.nan, mean_pred_res=np.nan,
                                 mean_actual_res=np.nan, mean_rho_held=np.nan,
                                 n_active=0))
            print(kind, corpus, seed, cond, n_cal, f"1s={corr1:.3e}",
                  f"ratio={corr1/max(base1,1e-30):.3f}", flush=True)
        save_rows("coherence_validation_scatter", rows)
        save_rows("coherence_validation_summary", sums)
        print(f"[{kind} {corpus} s{seed} {time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
