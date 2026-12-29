"""Independent fine-grid reference checks and fine-target retargeting.

Resolves the reference-resolution ambiguity in the Burgers table: the
correction in Table 2 targets an N=128 spectral reference, which itself
differs from the converged N=256 solution by ~1.87e-3 in one step.  We
therefore report, on identical held states/horizons, errors against both
references and also fit a correction whose target is the N=256 solution
restricted to the N=128 grid.  We add grid/timestep convergence checks for
Burgers, KS and 2D Navier-Stokes.

Writes results/review_reference.csv.
"""
import csv
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from solvers import BurgersSolver, KSSolver, NavierStokes2D
from corrector import (transfer_correction, apply_correction,
                       transfer_correction_2d, apply_correction_2d)
from suite import relerr

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def prolong_1d(u, n_out):
    B, n_in = u.shape
    Uh = np.fft.rfft(u, axis=-1)
    out = np.zeros((B, n_out // 2 + 1), dtype=complex)
    m = min(Uh.shape[1], out.shape[1])
    out[:, :m] = Uh[:, :m]
    return np.fft.irfft(out, n=n_out, axis=-1) * (n_out / n_in)


def restrict_1d(u, n_out):
    B, n_in = u.shape
    Uh = np.fft.rfft(u, axis=-1)
    return np.fft.irfft(Uh[:, :n_out // 2 + 1], n=n_out, axis=-1) * (n_out / n_in)


def prolong_2d(w, n_out):
    B, n_in, _ = w.shape
    Wh = np.fft.fft2(w, axes=(-2, -1))
    out = np.zeros((B, n_out, n_out), dtype=complex)
    m = n_in // 2
    out[:, :m, :m] = Wh[:, :m, :m]
    out[:, :m, -m:] = Wh[:, :m, -m:]
    out[:, -m:, :m] = Wh[:, -m:, :m]
    out[:, -m:, -m:] = Wh[:, -m:, -m:]
    return np.real(np.fft.ifft2(out, axes=(-2, -1))) * (n_out / n_in) ** 2


def restrict_2d(w, n_out):
    B, n_in, _ = w.shape
    Wh = np.fft.fft2(w, axes=(-2, -1))
    m = n_out // 2
    out = np.zeros((B, n_out, n_out), dtype=complex)
    out[:, :m, :m] = Wh[:, :m, :m]
    out[:, :m, -m:] = Wh[:, :m, -m:]
    out[:, -m:, :m] = Wh[:, -m:, :m]
    out[:, -m:, -m:] = Wh[:, -m:, -m:]
    return np.real(np.fft.ifft2(out, axes=(-2, -1))) * (n_out / n_in) ** 2


def fine_burgers_step(spec_fine, n_coarse):
    def step(u):
        return restrict_1d(spec_fine.step(prolong_1d(u, spec_fine.n)), n_coarse)
    return step


def rollout_traj(op, u0, steps):
    u = np.array(u0, dtype=float)
    out = []
    for _ in range(steps):
        u = op(u)
        out.append(u.copy())
    return np.array(out)


def main():
    t0 = time.time()
    rows = []

    def add(section, system, scheme, seed, method, ref, metric, value):
        rows.append(dict(section=section, system=system, scheme=scheme,
                         seed=seed, method=method, ref=ref, metric=metric,
                         value=float(value)))

    # ---------------- Burgers: fine-grid verification and retargeting ----
    n, nu = 128, 0.04
    for seed in (0, 1, 2):
        spec = BurgersSolver(n=n, nu=nu, convection="spectral")
        spec256 = BurgersSolver(n=256, nu=nu, convection="spectral")
        spec512 = BurgersSolver(n=512, nu=nu, convection="spectral")
        fine_step = fine_burgers_step(spec256, n)
        u0 = (np.sin(spec.x + 7 + seed) + 0.5 * np.sin(2 * spec.x + 3 + seed))[None, :]
        traj = spec.rollout(u0, 300, warmup=800)[:, 0, :]
        held = traj[::15][:16]
        u0c = (np.sin(spec.x + 100 + seed) +
               0.5 * np.sin(2 * spec.x + 3 + 100 + seed))[None, :]
        cal_ref = spec.rollout(u0c, 300, warmup=800)[:, 0, :][100:300:4][:50]
        ics = held[:4].copy()
        traj128 = rollout_traj(spec.step, ics, 100)
        # fine trajectory from the same prolonged initial states
        b = prolong_1d(ics, 256)
        traj256_full = []
        for _ in range(100):
            b = spec256.step(b)
            traj256_full.append(b.copy())
        traj256 = np.array([restrict_1d(x, n) for x in traj256_full])

        y128 = spec.step(held)
        y256 = restrict_1d(spec256.step(prolong_1d(held, 256)), n)
        y512 = restrict_1d(spec512.step(prolong_1d(held, 512)), n)
        add("convergence", "burgers", "spectral", seed, "N128_vs_N256", "one_step",
            "relative_diff", relerr(y256, y128))
        add("convergence", "burgers", "spectral", seed, "N256_vs_N512", "one_step",
            "relative_diff", relerr(y512, y256))
        add("convergence", "burgers", "spectral", seed, "N128_vs_N256", "rollout100",
            "final_rel_diff", relerr(traj256[-1], traj128[-1]))

        # Fine-grid calibration: reference operator on N=128 grid is the
        # N=256 solution restricted after each macro-step.
        for scheme in ("upwind", "centered"):
            fd = BurgersSolver(n=n, nu=nu, convection=scheme)
            C128, _ = transfer_correction(fd.step, spec.step, cal_ref,
                                          lam_rel=1e-3, cap=3.0)
            C256, _ = transfer_correction(fd.step, fine_step, cal_ref,
                                          lam_rel=1e-3, cap=3.0)
            variants = {
                "none": fd.step,
                "post_ref128": apply_correction(fd.step, C128),
                "post_fine256": apply_correction(fd.step, C256),
            }
            for mname, op in variants.items():
                e1_128 = relerr(op(held), y128)
                e1_256 = relerr(op(held), y256)
                add("correction", "burgers", scheme, seed, mname, "ref128",
                    "one_step", e1_128)
                add("correction", "burgers", scheme, seed, mname, "ref256",
                    "one_step", e1_256)
                # 100-step rollout errors against both reference trajectories
                uc = ics.copy()
                err128, err256 = [], []
                for t in range(100):
                    uc = op(uc)
                    err128.append(relerr(uc, traj128[t]))
                    err256.append(relerr(uc, traj256[t]))
                add("correction", "burgers", scheme, seed, mname, "ref128",
                    "roll100", err128[-1])
                add("correction", "burgers", scheme, seed, mname, "ref256",
                    "roll100", err256[-1])
            print(f"burgers seed={seed} {scheme} done", flush=True)

    # ---------------- KS fine-grid check --------------------------------
    ks128 = KSSolver(n=128, convection="spectral", linear="spectral")
    ks192 = KSSolver(n=192, convection="spectral", linear="spectral")
    ks256 = KSSolver(n=256, convection="spectral", linear="spectral")
    ks_fd = KSSolver(n=128, convection="upwind", linear="fd")
    u0 = (np.cos(ks128.x) + 0.4 * np.sin(2 * ks128.x + 1.1))[None, :]
    ks_traj = ks128.rollout(u0, 300, warmup=400)[:, 0, :]
    ks_cal = ks_traj[100:300:4][:50]
    ks_ics = ks128.rollout((np.cos(ks128.x + 0.3) +
                            0.3 * np.sin(2 * ks128.x + 0.9))[None, :],
                           1, warmup=400)[-1]
    y128 = ks128.step(ks_cal[:16])
    y192 = restrict_1d(ks192.step(prolong_1d(ks_cal[:16], 192)), 128)
    y256 = restrict_1d(ks256.step(prolong_1d(ks_cal[:16], 256)), 128)
    add("convergence", "ks", "spectral", 0, "N128_vs_N192", "one_step",
        "relative_diff", relerr(y192, y128))
    add("convergence", "ks", "spectral", 0, "N128_vs_N256", "one_step",
        "relative_diff", relerr(y256, y128))
    tr192 = []
    b = prolong_1d(ks_ics, 192)
    for _ in range(100):
        b = ks192.step(b)
        tr192.append(restrict_1d(b, 128))
    tr192 = np.array(tr192)
    a = ks_ics.copy()
    for t in range(100):
        a = ks128.step(a)
    add("convergence", "ks", "spectral", 0, "N128_vs_N192", "rollout100",
        "final_rel_diff", relerr(tr192[-1], a))
    Ck, _ = transfer_correction(ks_fd.step, ks128.step, ks_cal,
                                lam_rel=1e-3, cap=3.0)
    for mname, op in [("none", ks_fd.step),
                      ("post_ref128", apply_correction(ks_fd.step, Ck))]:
        add("correction", "ks", "upwind", 0, mname, "ref128", "one_step",
            relerr(op(ks_cal[:16]), y128))
        add("correction", "ks", "upwind", 0, mname, "ref192", "one_step",
            relerr(op(ks_cal[:16]), y192))

    # ---------------- 2D NS fine-grid check (perturbed batch) ------------
    from review_ns_methods import perturbed_setup
    from review_scope import ns_setup
    base_spec, base_cal, base_held, base_ics = ns_setup()
    pspec, pcal, pheld, pics = perturbed_setup(base_cal, base_held, base_ics)
    ns48 = NavierStokes2D(n=48, nu=0.02, dt_step=0.05, sub=10,
                          kind="spectral", drag=0.2)
    yn32 = pspec.step(pheld[:16])
    yn48 = restrict_2d(ns48.step(prolong_2d(pheld[:16], 48)), 32)
    add("convergence", "ns2d", "spectral", 0, "N32_vs_N48", "one_step",
        "relative_diff", relerr(yn48, yn32))
    # 40-step reference trajectory difference on 4 perturbed ICs
    tr32 = rollout_traj(pspec.step, pics, 40)
    b = prolong_2d(pics, 48)
    tr48 = []
    for _ in range(40):
        b = ns48.step(b)
        tr48.append(restrict_2d(b, 32))
    add("convergence", "ns2d", "spectral", 0, "N32_vs_N48", "rollout40",
        "final_rel_diff", relerr(np.array(tr48)[-1], tr32[-1]))
    print("KS/NS reference checks done", flush=True)

    keys = ["section", "system", "scheme", "seed", "method", "ref", "metric", "value"]
    path = os.path.join(RES, "review_reference.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
