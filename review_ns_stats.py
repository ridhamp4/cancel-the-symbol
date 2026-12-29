"""Larger independent perturbed Navier--Stokes test set and paired uncertainty.

Calibration uses the same perturbed-equilibrium calibration batch as
review_ns_methods.py.  Evaluation uses 32 fresh perturbed states and 16
independent rollout initial conditions obtained by adding new mode-1..4
perturbations (seeds 500+) to independently spun-up held equilibrium fields;
these states are disjoint from calibration and from the original Table 3
evaluation perturbations.  We report per-IC errors, paired improvement
ratios, percentile-bootstrap 95% CIs, and exact paired sign tests.

Writes results/review_ns_stats.csv and results/review_ns_stats_ic.csv.
"""
import csv
import math
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from solvers import NavierStokes2D
from review_scope import (ns_setup, get_ns_net, torch_op2d, relerr)
from review_ns_methods import (_grid, perturbed_setup, guarded_operator,
                               rollout_metrics)
from corrector import (transfer_correction_2d, apply_correction_2d,
                       transfer_correction_increment_2d,
                       apply_increment_correction_2d,
                       two_component_correction_2d,
                       apply_two_component_correction_2d)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def relerr_batch(a, b):
    axes = tuple(range(1, a.ndim))
    return np.sqrt(np.mean((a - b) ** 2, axis=axes)) / (
        np.sqrt(np.mean(b ** 2, axis=axes)) + 1e-30)


def bootstrap_ci(x, n_boot=10000, seed=12345):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    vals = np.mean(x[idx], axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def sign_test(wins, n):
    if n <= 0:
        return float("nan")
    k = max(wins, n - wins)
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * p))


def make_fresh_test(base_held, n_ic=16, n_states=32):
    """Fresh perturbed test states on the held equilibrium fields."""
    n = base_held.shape[-1]
    k = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    kk = np.sqrt(KX ** 2 + KY ** 2)
    mask = (kk >= 1) & (kk <= 4)
    states = []
    for j in range(n_states):
        rng = np.random.default_rng(500 + j)
        Wh = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * mask
        w = np.real(np.fft.ifft2(Wh))
        w = w / np.sqrt(np.mean(w ** 2)) * 0.5
        states.append(base_held[j % len(base_held)] + w)
    states = np.array(states)
    return states[:n_ic].copy(), states


def rollout_errors_per_ic(op, spec, ics, steps=40):
    uc = ics.copy()
    ur = ics.copy()
    horizon = np.full(len(ics), steps, dtype=int)
    finite = np.ones(len(ics), dtype=bool)
    errs = np.full(len(ics), np.nan)
    for t in range(steps):
        ur = spec.step(ur)
        uc = op(uc)
        for i in range(len(ics)):
            if finite[i] and not np.all(np.isfinite(uc[i])):
                finite[i] = False
                horizon[i] = t + 1
        if t == steps - 1:
            for i in range(len(ics)):
                if finite[i]:
                    errs[i] = relerr_batch(uc[i:i + 1], ur[i:i + 1])[0]
    return errs, finite, horizon


def summarize(metric, arch, method, vals, base_vals, finite_mask=None):
    if finite_mask is None:
        finite_mask = np.isfinite(vals)
    if not np.all(finite_mask):
        n = int(finite_mask.sum())
        return dict(metric=metric, arch=arch, method=method,
                    n=int(len(vals)), n_finite=n,
                    mean_err=float(np.mean(vals[finite_mask])) if n else float("nan"),
                    median_err=float(np.median(vals[finite_mask])) if n else float("nan"),
                    p90_err=float(np.percentile(vals[finite_mask], 90)) if n else float("nan"),
                    gmean_ratio=float("nan"), ci_low=float("nan"),
                    ci_high=float("nan"), wins=0, win_rate=0.0,
                    sign_p=float("nan"))
    ratio = base_vals / vals
    logr = np.log(ratio)
    gmean = float(np.exp(np.mean(logr)))
    lo, hi = bootstrap_ci(logr)
    ratio_lo = float(np.exp(lo)) if np.isfinite(lo) else float("nan")
    ratio_hi = float(np.exp(hi)) if np.isfinite(hi) else float("nan")
    wins = int(np.sum(ratio > 1.0))
    return dict(metric=metric, arch=arch, method=method, n=int(len(vals)),
                n_finite=int(np.sum(np.isfinite(vals))),
                mean_err=float(np.mean(vals)),
                median_err=float(np.median(vals)),
                p90_err=float(np.percentile(vals, 90)),
                gmean_ratio=gmean, ci_low=ratio_lo, ci_high=ratio_hi,
                wins=wins, win_rate=wins / len(vals),
                sign_p=sign_test(wins, len(vals)))


def main():
    t0 = time.time()
    basespec, base_cal, base_held, base_ics = ns_setup()
    pspec, pcal, pheld, pics = perturbed_setup(base_cal, base_held, base_ics)
    wE = _grid(32)[3]
    wZ = _grid(32)[4]
    ics_test, held_test = make_fresh_test(base_held, n_ic=16, n_states=32)
    yref = pspec.step(held_test)

    ops = {
        "upwind": NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                                 kind="upwind", drag=0.2).step,
        "centered": NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                                   kind="centered", drag=0.2).step,
        "cnn": torch_op2d(get_ns_net(0)),
    }
    summary_rows = []
    ic_rows = []
    for name, op in ops.items():
        C, _, _ = transfer_correction_2d(op, pspec.step, pcal,
                                         lam_rel=1e-3, cap=3.0,
                                         return_components=True)
        Cd, _, _ = transfer_correction_increment_2d(
            op, pspec.step, pcal, lam_rel=1e-3, cap=3.0,
            return_components=True)
        A_anchor, B_anchor, _ = two_component_correction_2d(
            op, pspec.step, pcal, lam_rel=0.5, cap=3.0, anchor=Cd - 1.0,
            return_components=True)
        A_raw, B_raw, _ = two_component_correction_2d(
            op, pspec.step, pcal, lam_rel=0.5, cap=3.0, anchor=None,
            return_components=True)
        variants = {
            "none": op,
            "frozen": lambda u: u,
            "post_state": apply_correction_2d(op, C),
            "increment": apply_increment_correction_2d(op, Cd),
            "2c_anchor": apply_two_component_correction_2d(
                op, A_anchor, B_anchor),
            "2c_raw": apply_two_component_correction_2d(op, A_raw, B_raw),
            "physics_guard": guarded_operator(
                op, C, pspec, wE, wZ, margin=0.0, use_forcing=True),
        }
        # one-step error per sample on 32 held test states
        one_base = relerr_batch(ops[name](held_test), yref)
        one_by_method = {}
        for mname, o in variants.items():
            e = relerr_batch(o(held_test), yref)
            one_by_method[mname] = e
            print("one_step", name, mname, "median", round(float(np.median(e)), 5),
                  flush=True)
        # 40-step rollouts on 16 fresh ICs
        roll_by_method = {}
        for mname, o in variants.items():
            errs, finite, horizon = rollout_errors_per_ic(o, pspec, ics_test, 40)
            roll_by_method[mname] = (errs, finite, horizon)
            for i in range(len(ics_test)):
                ic_rows.append(dict(arch=name, method=mname, ic=i,
                                    err=float(errs[i]), finite=bool(finite[i]),
                                    horizon=int(horizon[i])))
            print("roll40", name, mname,
                  {k: (round(float(v), 5) if np.isfinite(v) else v)
                   for k, v in summarize("roll40", name, mname, errs,
                                         roll_by_method["none"][0]).items()
                   if k in ("n_finite", "gmean_ratio", "ci_low", "ci_high",
                            "wins", "sign_p")}, flush=True)
        for mname, o in variants.items():
            e = one_by_method[mname]
            summary_rows.append(summarize("one_step", name, mname, e, one_base))
            errs, finite, _ = roll_by_method[mname]
            summary_rows.append(summarize("roll40", name, mname, errs,
                                          roll_by_method["none"][0],
                                          finite_mask=finite))

    keys = ["metric", "arch", "method", "n", "n_finite", "mean_err",
            "median_err", "p90_err", "gmean_ratio", "ci_low", "ci_high",
            "wins", "win_rate", "sign_p"]
    path = os.path.join(RES, "review_ns_stats.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary_rows)
    path_ic = os.path.join(RES, "review_ns_stats_ic.csv")
    with open(path_ic, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arch", "method", "ic", "err",
                                          "finite", "horizon"])
        w.writeheader()
        w.writerows(ic_rows)
    print("wrote", path, len(summary_rows), "rows and", path_ic,
          len(ic_rows), "rows in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
