"""Transient broadband Burgers benchmark and frozen-state diagnostics.

The forced Burgers benchmark operates on a statistically steady attractor.
Here we add an unforced, decaying broadband benchmark (random initial modes
1..24, no forcing, nu=0.02) with a converged N=256 spectral reference, and
report both short-horizon and long-horizon behaviour.  We also report
persistence/frozen-state baselines for forced Burgers and KS so that corrected
rollout errors can be read against how much the state actually changes.

Writes results/review_transient.csv.
"""
import csv
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from solvers import BurgersSolver, KSSolver
from corrector import (transfer_correction, transfer_correction_increment,
                       apply_correction, apply_increment_correction)
from suite import relerr, logspec_err

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def prolong(u, n_out):
    B, n_in = u.shape
    Uh = np.fft.rfft(u, axis=-1)
    out = np.zeros((B, n_out // 2 + 1), dtype=complex)
    m = min(Uh.shape[1], out.shape[1])
    out[:, :m] = Uh[:, :m]
    return np.fft.irfft(out, n=n_out, axis=-1) * (n_out / n_in)


def restrict(u, n_out):
    B, n_in = u.shape
    Uh = np.fft.rfft(u, axis=-1)
    return np.fft.irfft(Uh[:, : n_out // 2 + 1], n=n_out, axis=-1) * (n_out / n_in)


def broadband_ic(n, seed, batch, amp=1.0, kmax=24, slope=0.7):
    rng = np.random.default_rng(seed)
    modes = np.arange(1, kmax + 1)
    amp_k = amp / modes ** slope
    out = []
    for _ in range(batch):
        ph = rng.uniform(0, 2 * np.pi, len(modes))
        Uh = np.zeros(n // 2 + 1, dtype=complex)
        Uh[1:kmax + 1] = amp_k * np.exp(1j * ph)
        u = np.fft.irfft(Uh, n=n) * n / 2
        u = u / np.sqrt(np.mean(u ** 2)) * amp
        out.append(u)
    return np.array(out)


def traj_of(op, u0, steps):
    u = np.array(u0, dtype=float)
    out = []
    for _ in range(steps):
        u = op(u)
        out.append(u.copy())
    return np.array(out)


def main():
    t0 = time.time()
    rows = []

    def add(section, system, seed, method, metric, value):
        rows.append(dict(section=section, system=system, seed=seed,
                         method=method, metric=metric, value=float(value)))

    # ---------------- transient broadband Burgers ----------------------
    n, nu = 128, 0.02
    spec = BurgersSolver(n=n, nu=nu, convection="spectral",
                         forcing=np.zeros(n))
    fd = BurgersSolver(n=n, nu=nu, convection="upwind",
                       forcing=np.zeros(n))
    spec256 = BurgersSolver(n=256, nu=nu, convection="spectral",
                            forcing=np.zeros(256))

    def fine_step(u):
        return restrict(spec256.step(prolong(u, 256)), n)

    cal_ics = broadband_ic(n, 10, 16, amp=1.0)
    u = cal_ics.copy()
    cal = []
    for t in range(30):
        u = spec.step(u)
        if t % 2 == 0:
            cal.extend(list(u))
    cal = np.array(cal[:64])
    held_ics = broadband_ic(n, 100, 4, amp=1.0)
    y128 = spec.step(held_ics)
    y256 = fine_step(held_ics)
    add("transient_ref", "burgers_unforced", 0, "reference", "one_step_ref_gap",
        relerr(y256, y128))

    C_ref, _ = transfer_correction(fd.step, spec.step, cal,
                                   lam_rel=1e-3, cap=3.0)
    Cd_ref, _ = transfer_correction_increment(fd.step, spec.step, cal,
                                              lam_rel=1e-3, cap=3.0)
    C_fine, _ = transfer_correction(fd.step, fine_step, cal,
                                    lam_rel=1e-3, cap=3.0)
    Cd_fine, _ = transfer_correction_increment(fd.step, fine_step, cal,
                                               lam_rel=1e-3, cap=3.0)
    variants = {
        "none": fd.step,
        "frozen": lambda u: u,
        "post_ref128": apply_correction(fd.step, C_ref),
        "inc_ref128": apply_increment_correction(fd.step, Cd_ref),
        "post_fine256": apply_correction(fd.step, C_fine),
        "inc_fine256": apply_increment_correction(fd.step, Cd_fine),
    }
    # one-step errors against both references
    for name, op in variants.items():
        add("transient_burgers", "burgers_unforced", 0, name, "one_step_ref128",
            relerr(op(held_ics), y128))
        add("transient_burgers", "burgers_unforced", 0, name, "one_step_ref256",
            relerr(op(held_ics), y256))
    # fine reference trajectories
    ref_trajs = {}
    b = prolong(held_ics, 256)
    tr = []
    for t in range(100):
        b = spec256.step(b)
        tr.append(restrict(b, n))
    ref_trajs[100] = np.array(tr)
    for steps in (20, 50, 100):
        tr_ref = ref_trajs[100][:steps]
        for name, op in variants.items():
            uc = held_ics.copy()
            for t in range(steps):
                uc = op(uc)
            add("transient_burgers", "burgers_unforced", 0, name,
                f"roll{steps}", relerr(uc, tr_ref[-1]))
            if steps in (20, 100):
                add("transient_burgers", "burgers_unforced", 0, name,
                    f"logspec{steps}", logspec_err(uc, tr_ref[-1], (4, 40)))
    print("transient broadband done", flush=True)

    # ---------------- frozen-state baselines ---------------------------
    # Forced Burgers, same seed/protocol as the FD table (seeds 0..2).
    n, nu = 128, 0.04
    bspec = BurgersSolver(n=n, nu=nu, convection="spectral")
    for seed in (0, 1, 2):
        u0 = (np.sin(bspec.x + 7 + seed) +
              0.5 * np.sin(2 * bspec.x + 3 + seed))[None, :]
        traj = bspec.rollout(u0, 300, warmup=800)[:, 0, :]
        held = traj[::15][:16]
        ics = held[:4].copy()
        yref = bspec.step(held)
        add("frozen", "burgers_forced", seed, "frozen", "one_step",
            relerr(held, yref))
        tr = traj_of(bspec.step, ics, 100)
        add("frozen", "burgers_forced", seed, "frozen", "roll100",
            relerr(ics, tr[-1]))

    # Main Burgers surrogate protocol (same held states / ICs as
    # review_surrogates.py): frozen persistence diagnostic.
    from review_surrogates import get_setup
    bspec2, band2, held2, yref2, ic_state2 = get_setup()
    add("frozen", "burgers_surrogate_protocol", 0, "frozen", "one_step",
        relerr(held2, yref2))
    tr = traj_of(bspec2.step, ic_state2, 200)
    add("frozen", "burgers_surrogate_protocol", 0, "frozen", "roll200",
        relerr(ic_state2, tr[-1]))
    add("frozen", "burgers_surrogate_protocol", 0, "frozen", "logspec200",
        logspec_err(ic_state2, tr[-1], (16, 40)))

    # KS, same protocol as the KS scope/diagnostics evaluation.
    kspec = KSSolver(convection="spectral", linear="spectral")
    ics = []
    for i in range(4):
        u0 = (np.cos(kspec.x + 0.5 * i) +
              0.3 * np.sin(2 * kspec.x + 0.9 * i))[None, :]
        ics.append(kspec.rollout(u0, 1, warmup=400)[-1])
    ic_state = np.concatenate(ics)
    held_list = []
    for i in range(4):
        tr = kspec.rollout(ics[i], 120)[:, 0, :]
        held_list.append(tr[::15])
    held = np.concatenate(held_list)[:32]
    yref = kspec.step(held)
    add("frozen", "ks", 0, "frozen", "one_step", relerr(held, yref))
    tr = traj_of(kspec.step, ic_state, 200)
    add("frozen", "ks", 0, "frozen", "roll200", relerr(ic_state, tr[-1]))
    add("frozen", "ks", 0, "frozen", "logspec200",
        logspec_err(ic_state, tr[-1], (4, 32)))

    keys = ["section", "system", "seed", "method", "metric", "value"]
    path = os.path.join(RES, "review_transient.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
