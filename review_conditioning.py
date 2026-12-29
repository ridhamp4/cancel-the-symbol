"""Conditioning diagnostics and feature-scaled/orthogonalised 2C fits.

Distinguishes scale imbalance (||increment|| << ||state||) from genuine
collinearity between the state and increment features in the two-component
1D/2D fit, reports per-mode Gram condition numbers, and evaluates normalised
and orthogonalised versions of the two-component correction on stationary
and perturbed 2D Navier--Stokes.

Writes results/review_conditioning.csv.
"""
import csv
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from solvers import NavierStokes2D
from review_scope import (ns_setup, get_ns_net, torch_op2d)
from review_ns_methods import (perturbed_setup, rollout_metrics, _grid,
                               evaluate as _unused)
from corrector import (transfer_correction_increment_2d,
                       two_component_correction_2d,
                       apply_two_component_correction_2d)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def cond_summary(info):
    active = np.asarray(info["active"], dtype=bool)
    cond_raw = np.asarray(info["cond_raw"], dtype=float)[active]
    cond_scaled = np.asarray(info["cond_scaled"], dtype=float)[active]
    den_u = np.asarray(info["den_u"], dtype=float)[active]
    den_d = np.asarray(info["den_d"], dtype=float)[active]
    den_u = np.maximum(den_u, 1e-300)
    den_d = np.maximum(den_d, 1e-300)
    scale_ratio = np.sqrt(den_d / den_u)
    cross = np.asarray(info.get("cross", np.zeros_like(den_u)), dtype=complex)[active]
    rho = np.clip(np.abs(cross) / np.sqrt(den_u * den_d), 0.0, 1.0)
    trace = den_u + den_d
    disc = np.sqrt(np.maximum(trace ** 2 - 4.0 * (den_u * den_d - np.abs(cross) ** 2), 0.0))
    cond_pure = (trace + disc) / np.maximum(trace - disc, 1e-300)
    cond_corr = (1.0 + rho) / np.maximum(1.0 - rho, 1e-300)
    return dict(
        active_modes=int(active.sum()),
        cond_raw_median=float(np.median(cond_raw)),
        cond_raw_p90=float(np.percentile(cond_raw, 90)),
        cond_raw_max=float(np.max(cond_raw)),
        cond_scaled_median=float(np.median(cond_scaled)),
        cond_scaled_p90=float(np.percentile(cond_scaled, 90)),
        cond_scaled_max=float(np.max(cond_scaled)),
        cond_gram_pure_median=float(np.median(cond_pure)),
        cond_gram_pure_p90=float(np.percentile(cond_pure, 90)),
        cond_gram_pure_max=float(np.max(cond_pure)),
        rho_abs_median=float(np.median(rho)),
        rho_abs_p90=float(np.percentile(rho, 90)),
        cond_corr_median=float(np.median(cond_corr)),
        cond_corr_p90=float(np.percentile(cond_corr, 90)),
        scale_ratio_median=float(np.median(scale_ratio)),
        scale_ratio_p10=float(np.percentile(scale_ratio, 10)),
        scale_ratio_p90=float(np.percentile(scale_ratio, 90)),
    )


def main():
    t0 = time.time()
    rows = []
    spec, cal, held, ics = ns_setup()
    pspec, pcal, pheld, pics = perturbed_setup(cal, held, ics)
    wE = _grid(32)[3]
    wZ = _grid(32)[4]
    ops = {
        "upwind": NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                                 kind="upwind", drag=0.2).step,
        "centered": NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                                   kind="centered", drag=0.2).step,
        "cnn": torch_op2d(get_ns_net(0)),
    }
    protocols = {
        "stationary": (spec, cal, held, ics),
        "perturbed": (pspec, pcal, pheld, pics),
    }
    for protocol, (sp, c_states, h_states, ic_states) in protocols.items():
        yref = sp.step(h_states)
        for name, op in ops.items():
            Cd, _, _ = transfer_correction_increment_2d(
                op, sp.step, c_states, lam_rel=1e-3, cap=3.0,
                return_components=True)
            _, _, info = two_component_correction_2d(
                op, sp.step, c_states, lam_rel=0.5, cap=3.0, anchor=None,
                return_components=True)
            stats = cond_summary(info)
            for k, v in stats.items():
                rows.append(dict(section="cond_stats", protocol=protocol,
                                 arch=name, method=k, value=v))
            # also raw-anchor condition uses the same design matrix; row
            for lam_rel in (0.1, 0.5):
                for anchor_name, anchor in (("anchor", Cd - 1.0), ("raw", None)):
                    for feat_name, kwargs in (
                            ("scaled", dict(feature_scaling=True)),
                            ("orth", dict(orthogonalize=True))):
                        A, B, _ = two_component_correction_2d(
                            op, sp.step, c_states, lam_rel=lam_rel, cap=3.0,
                            anchor=anchor, return_components=True, **kwargs)
                        corr = apply_two_component_correction_2d(op, A, B)
                        rm = rollout_metrics(corr, sp, ic_states, wE, wZ, 40)
                        mname = f"2c_{anchor_name[0]}_{feat_name}_r{lam_rel:g}"
                        row = dict(section="ns_variant", protocol=protocol,
                                   arch=name, method=mname,
                                   corr_1step=float(np.sqrt(np.mean(
                                       (corr(h_states) - yref) ** 2)) /
                                       (np.sqrt(np.mean(yref ** 2)) + 1e-30)),
                                   **rm)
                        rows.append(row)
                        print(protocol, name, mname,
                              {k: row[k] for k in ("corr_1step", "roll",
                                                   "radial_logspec",
                                                   "finite")}, flush=True)
            # uncorrected reference row
            rm = rollout_metrics(op, sp, ic_states, wE, wZ, 40)
            rows.append(dict(section="ns_variant", protocol=protocol, arch=name,
                             method="none",
                             corr_1step=float(np.sqrt(np.mean(
                                 (op(h_states) - yref) ** 2)) /
                                 (np.sqrt(np.mean(yref ** 2)) + 1e-30)),
                             **rm))
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    path = os.path.join(RES, "review_conditioning.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
