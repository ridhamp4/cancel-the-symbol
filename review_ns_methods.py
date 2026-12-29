"""Navier--Stokes corrections beyond the state-domain post-step multiplier.

Compares, on the equilibrated stress test and on a non-equilibrium perturbed
trajectory test:
  * frozen (identity) and uncorrected baselines,
  * state-domain post-step transfer correction,
  * increment-domain transfer correction,
  * two-component correction (raw and increment-anchored),
  * physics-constrained scaling with a one-step energy/enstrophy budget
    computed from the known forcing, drag, viscosity and timestep.

Writes results/review_ns_methods.csv.
"""
import csv
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(1)

from solvers import NavierStokes2D
from review_scope import (ns_setup, relerr, get_ns_net, torch_op2d,
                          radial_spectrum)
from review_diagnostics import ns_fields
from corrector import (transfer_correction_2d, apply_correction_2d,
                       transfer_correction_increment_2d,
                       apply_increment_correction_2d,
                       two_component_correction_2d,
                       apply_two_component_correction_2d)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def _grid(n):
    k = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    K2s = np.where(K2 == 0, 1.0, K2)
    wE = np.where(K2 > 0, 1.0 / K2s, 0.0) / n ** 4
    wZ = np.ones_like(K2) / n ** 4
    return KX, KY, K2, wE, wZ


def quadratic_energy_enstrophy(w, wE, wZ):
    Wh = np.fft.fft2(w, axes=(-2, -1))
    E = 0.5 * np.sum(np.abs(Wh) ** 2 * wE, axis=(-2, -1))
    Z = 0.5 * np.sum(np.abs(Wh) ** 2 * wZ, axis=(-2, -1))
    return E, Z, Wh


def physical_budget(u, spec, wE, wZ, margin=0.0, use_forcing=True):
    """Per-state one-step energy/enstrophy budget from the PDE budgets.

    dE/dt = power - 2*nu*Z - 2*drag*E,
    dZ/dt = <w f> - 2*nu*P - 2*drag*Z.
    The budget is the larger of the current and predicted next-step value, so
    a forced system is not forced to lose energy.
    """
    flds = ns_fields(u, spec.nu, spec.drag,
                     np.broadcast_to(spec.f, u.shape))
    E, Z, P = flds["K"], flds["Om"], flds["P"]
    edot = (flds["power"] if use_forcing else 0.0) - 2 * spec.nu * Z - 2 * spec.drag * E
    zdot = (flds["injOm"] if use_forcing else 0.0) - 2 * spec.nu * P - 2 * spec.drag * Z
    Ep = E + spec.dt_step * edot
    Zp = Z + spec.dt_step * zdot
    return np.maximum(E, Ep) * (1.0 + margin), np.maximum(Z, Zp) * (1.0 + margin)


def _quadratic_feasible_interval(a, b, c, tol=0.0):
    """Solve a*alpha^2 + b*alpha + c <= 0 intersected with [0, 1].

    Returns (lo, hi); lo > hi denotes an empty feasible set.
    """
    a = max(float(a), 0.0)
    eps = 1e-14 * max(1.0, abs(a), abs(b), abs(c))
    if a <= eps:
        if abs(b) <= eps:
            if c <= tol:
                return 0.0, 1.0
            return 1.0, 0.0
        root = -c / b
        if b > 0:
            return 0.0, min(1.0, root)
        return max(0.0, root), 1.0
    disc = b * b - 4.0 * a * c
    if disc < -tol:
        return 1.0, 0.0
    root = np.sqrt(max(disc, 0.0))
    r1 = (-b - root) / (2.0 * a)
    r2 = (-b + root) / (2.0 * a)
    lo = max(0.0, r1)
    hi = min(1.0, r2)
    if lo > hi:
        return 1.0, 0.0
    return lo, hi


def admissible_alpha(y, delta, Ebud, Zbud, wE, wZ):
    """Largest alpha in [0,1] satisfying both energy and enstrophy budgets.

    Each budget is an exact scalar quadratic inequality in alpha in Fourier
    space.  We compute each feasible interval analytically, intersect them
    with [0,1], take the upper endpoint of the intersection, and fall back
    to alpha=0 when the intersection is empty.
    """
    Ey, Zy, Yh = quadratic_energy_enstrophy(y, wE, wZ)
    Ed, Zd, Dh = quadratic_energy_enstrophy(delta, wE, wZ)
    cross = np.real(np.conj(Yh) * Dh)
    E1 = np.sum(cross * wE, axis=(-2, -1))
    Z1 = np.sum(cross * wZ, axis=(-2, -1))
    B = np.broadcast_shapes(Ey.shape, Ebud.shape)
    Ebud = np.broadcast_to(Ebud, B)
    Zbud = np.broadcast_to(Zbud, B)
    Ey = np.broadcast_to(Ey, B); Zy = np.broadcast_to(Zy, B)
    Ed = np.broadcast_to(Ed, B); Zd = np.broadcast_to(Zd, B)
    E1 = np.broadcast_to(E1, B); Z1 = np.broadcast_to(Z1, B)
    out = np.zeros(B, dtype=float)
    for idx in np.ndindex(B):
        sl = idx[0] if len(B) == 1 else idx
        tolE = 1e-12 * max(1e-30, abs(float(Ebud[sl])), abs(float(Ey[sl])),
                           abs(float(Ed[sl])), abs(float(E1[sl])))
        tolZ = 1e-12 * max(1e-30, abs(float(Zbud[sl])), abs(float(Zy[sl])),
                           abs(float(Zd[sl])), abs(float(Z1[sl])))
        loE, hiE = _quadratic_feasible_interval(
            Ed[sl], E1[sl], Ey[sl] - Ebud[sl], tolE)
        if loE > hiE:
            continue
        loZ, hiZ = _quadratic_feasible_interval(
            Zd[sl], Z1[sl], Zy[sl] - Zbud[sl], tolZ)
        if loZ > hiZ:
            continue
        lo = max(0.0, loE, loZ)
        hi = min(1.0, hiE, hiZ)
        if lo <= hi + 1e-14:
            out[sl] = min(1.0, max(0.0, hi if hi >= lo else 0.5 * (lo + hi)))
    return out


def guarded_operator(op, C, spec, wE, wZ, margin=0.0,
                     use_forcing=True, baseline="op"):
    """Scale the post-step correction to satisfy the physical budget."""
    def guarded(u):
        y = op(u)
        Y = np.fft.rfft2(y, axes=(-2, -1))
        d = np.fft.irfft2((C - 1.0) * Y, s=y.shape[-2:], axes=(-2, -1))
        base = y if baseline == "op" else u
        if baseline == "op":
            eb, zb = physical_budget(u, spec, wE, wZ, margin, use_forcing)
            alpha = admissible_alpha(y, d, eb, zb, wE, wZ)
            return y + alpha[:, None, None] * d
        # Baseline u: project the full corrected output toward u.
        eb, zb = physical_budget(u, spec, wE, wZ, margin, use_forcing)
        alpha = admissible_alpha(u, d, eb, zb, wE, wZ)
        return u + alpha[:, None, None] * d
    return guarded


def perturbed_setup(base_cal, base_held, base_ics, n=32, amp=0.5):
    """Non-equilibrium protocol: perturb equilibrated fields and evolve."""
    spec = NavierStokes2D(n=n, nu=0.02, dt_step=0.05, sub=10,
                          kind="spectral", drag=0.2)
    k = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    kk = np.sqrt(KX ** 2 + KY ** 2)
    mask = (kk >= 1) & (kk <= 4)

    def perturb(seed):
        rng = np.random.default_rng(seed)
        Wh = (rng.normal(size=(n, n)) +
              1j * rng.normal(size=(n, n))) * mask
        w = np.real(np.fft.ifft2(Wh))
        return w / np.sqrt(np.mean(w ** 2)) * amp

    cal = []
    for j in range(4):
        w = spec.step((base_cal[j * 10] + perturb(100 + j))[None])
        for t in range(100):
            if t % 4 == 0 and len(cal) < 100:
                cal.append(w[0].copy())
            w = spec.step(w)
    held = []
    for j in range(4):
        w = spec.step((base_held[j * 5 + 1] + perturb(200 + j))[None])
        for t in range(32):
            if t % 4 == 0 and len(held) < 32:
                held.append(w[0].copy())
            w = spec.step(w)
    ics = np.array([base_ics[j] + perturb(300 + j) for j in range(4)])
    return spec, np.array(cal), np.array(held), ics


def rollout_metrics(op, spec, ics, wE, wZ, steps=40, threshold=0.1):
    uc, ur = ics.copy(), ics.copy()
    errs = []
    maxE = maxZ = 0.0
    finite = True
    for _ in range(steps):
        uc = op(uc)
        ur = spec.step(ur)
        if not np.all(np.isfinite(uc)):
            finite = False
            break
        errs.append(float(relerr(uc, ur)))
        E, Z, _ = quadratic_energy_enstrophy(uc, wE, wZ)
        maxE = max(maxE, float(np.max(E)))
        maxZ = max(maxZ, float(np.max(Z)))
    if not finite or not errs:
        return dict(roll=float("nan"), radial_logspec=float("nan"),
                    max_energy=float("nan"), max_enstrophy=float("nan"),
                    final_energy=float("nan"), final_enstrophy=float("nan"),
                    horizon=0, finite=False)
    sr = radial_spectrum(uc)
    sr0 = radial_spectrum(ur)
    ls = float(np.mean(np.abs(np.log(sr + 1e-12) - np.log(sr0 + 1e-12))))
    fld = ns_fields(uc, spec.nu, spec.drag,
                    np.broadcast_to(spec.f, uc.shape))
    horizon = next((i + 1 for i, e in enumerate(errs) if e > threshold), steps)
    return dict(roll=errs[-1], radial_logspec=ls, max_energy=maxE,
                max_enstrophy=maxZ, final_energy=float(np.mean(fld["K"])),
                final_enstrophy=float(np.mean(fld["Om"])),
                horizon=horizon, finite=True)


def evaluate(protocol, name, op, spec, cal, held, yref, ics, wE, wZ):
    rows = []
    C, _, _ = transfer_correction_2d(op, spec.step, cal, lam_rel=1e-3,
                                     cap=3.0, return_components=True)
    Cd, _, _ = transfer_correction_increment_2d(op, spec.step, cal,
                                                lam_rel=1e-3, cap=3.0,
                                                gate=True, return_components=True)
    A_anchor, B_anchor, _ = two_component_correction_2d(
        op, spec.step, cal, lam_rel=0.5, cap=3.0, anchor=Cd - 1.0,
        return_components=True)
    A_raw, B_raw, _ = two_component_correction_2d(
        op, spec.step, cal, lam_rel=0.5, cap=3.0, anchor=None,
        return_components=True)
    A_anchor01, B_anchor01, _ = two_component_correction_2d(
        op, spec.step, cal, lam_rel=0.1, cap=3.0, anchor=Cd - 1.0,
        return_components=True)
    A_raw01, B_raw01, _ = two_component_correction_2d(
        op, spec.step, cal, lam_rel=0.1, cap=3.0, anchor=None,
        return_components=True)
    variants = {
        "frozen": lambda u: u,
        "none": op,
        "post_transfer2d": apply_correction_2d(op, C),
        "inc_transfer2d": apply_increment_correction_2d(op, Cd),
        "two_component_anchor": apply_two_component_correction_2d(
            op, A_anchor, B_anchor),
        "two_component_anchor_r0.1": apply_two_component_correction_2d(
            op, A_anchor01, B_anchor01),
        "two_component_raw": apply_two_component_correction_2d(
            op, A_raw, B_raw),
        "two_component_raw_r0.1": apply_two_component_correction_2d(
            op, A_raw01, B_raw01),
        "physics_guard_state": guarded_operator(
            op, C, spec, wE, wZ, margin=0.0, use_forcing=True),
        "physics_guard_state_m0.1": guarded_operator(
            op, C, spec, wE, wZ, margin=0.1, use_forcing=True),
        "physics_guard_state_m0.25": guarded_operator(
            op, C, spec, wE, wZ, margin=0.25, use_forcing=True),
    }
    for method, o in variants.items():
        rm = rollout_metrics(o, spec, ics, wE, wZ, 40)
        row = dict(protocol=protocol, arch=name, method=method,
                   corr_1step=relerr(o(held), yref), **rm)
        rows.append(row)
        print(protocol, name, method, row, flush=True)
    return rows


def main():
    t0 = time.time()
    spec, cal, held, ics = ns_setup()
    wE = _grid(32)[3]
    wZ = _grid(32)[4]
    yref = spec.step(held)
    all_rows = []
    ops = {
        "upwind": NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                                 kind="upwind", drag=0.2).step,
        "centered": NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                                   kind="centered", drag=0.2).step,
        "cnn": torch_op2d(get_ns_net(0)),
    }
    for name, op in ops.items():
        all_rows += evaluate("stationary", name, op, spec, cal, held, yref,
                             ics, wE, wZ)
    pspec, pcal, pheld, pics = perturbed_setup(cal, held, ics)
    pyref = pspec.step(pheld)
    for name, op in ops.items():
        all_rows += evaluate("perturbed", name, op, pspec, pcal, pheld, pyref,
                             pics, wE, wZ)
    path = os.path.join(RES, "review_ns_methods.csv")
    keys = []
    for r in all_rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_rows)
    print("wrote", path, len(all_rows), "rows in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
