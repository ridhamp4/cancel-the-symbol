"""Phase/gain evidence for the reviewer revision.

Computes fitted phase of the Fourier correction and compares it against the
analytically expected numerical dispersion for linear advection schemes,
and records phases of nonlinear transfer corrections (Burgers FD/surrogates).
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solvers import BurgersSolver, advection_symbol_cn, advection_symbol_laxwendroff
from suite import fd_advdiff_op, exact_symbol, get_net, save_rows
from corrector import probe_symbol, wiener_correction, transfer_correction
from models import op_of

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def rk4_symbol(lam, dt, nsub):
    z = dt * lam
    P = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
    return P ** nsub


def linear_phase_rows():
    n, L, c = 128, 1.0, 1.0
    sigma = 0.5
    dx = L / n
    dtm = sigma * dx / c
    nsub = 4
    dt = dtm / nsub
    kk = np.arange(n // 2 + 1)
    phi = 2 * np.pi * kk / n
    kphys = 2 * np.pi * kk / L
    Gref = np.exp(-1j * c * kphys * dtm)
    rows = []
    # upwind FD + RK4 (as in suite.fd_advdiff_op, nu=0)
    lam_u = -c * (1 - np.exp(-1j * phi)) / dx
    op_u = fd_advdiff_op(n, sigma, 0.0, "upwind")
    # centered FD + RK4
    lam_c = -1j * c * np.sin(phi) / dx
    op_c = fd_advdiff_op(n, sigma, 0.0, "centered")
    schemes = {
        "upwind_fd": (op_u, rk4_symbol(lam_u, dt, nsub)),
        "centered_fd": (op_c, rk4_symbol(lam_c, dt, nsub)),
        "cn": (None, advection_symbol_cn(n, sigma)),
        "lax_wendroff": (None, advection_symbol_laxwendroff(n, sigma)),
    }
    x = np.arange(n) / n
    rng = np.random.default_rng(0)
    # Broadband real states with energy in every retained mode, so the
    # transfer-regression fit is determined on the full rfft band.
    states = np.zeros((128, n))
    for m in range(1, n // 2):
        a = rng.normal(0, 1, (128, 1)) / np.sqrt(m)
        p = rng.uniform(0, 2 * np.pi, (128, 1))
        states += a * np.cos(2 * np.pi * m * x[None, :] + p)

    for name, (op, Gop) in schemes.items():
        if op is None:
            from solvers import multiplier_op
            op = multiplier_op(Gop)
        Gm = probe_symbol(op, n)
        C = wiener_correction(Gm, Gref, lam_rel=0.0, cap=1e9)
        exp_ph = np.unwrap(np.angle(Gref / Gop))
        fit_ph = np.unwrap(np.angle(C))
        # also a transfer-regression fit
        corr_ref = lambda u, _G=Gref: np.fft.irfft(
            np.fft.rfft(u, axis=-1) * _G, n=n, axis=-1)
        Ct, _ = transfer_correction(op, corr_ref, states, lam_rel=0.0,
                                    gate=False, use_cap=False)
        fit_tr = np.unwrap(np.angle(Ct))
        for k in range(1, n // 2):
            rows.append(dict(kind="linear", scheme=name, k=k,
                             expected_phase=float(exp_ph[k]),
                             fitted_phase=float(fit_ph[k]),
                             transfer_phase=float(fit_tr[k]),
                             phase_error=float(fit_ph[k] - exp_ph[k]),
                             abs_C=float(abs(C[k])),
                             expected_gain=float(abs(Gref[k] / Gop[k])),
                             fitted_gain=float(abs(C[k]))))
    return rows


def nonlinear_phase_rows():
    rows = []
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
    traj = spec.rollout(u0, 300, warmup=800)[:, 0, :]
    cal = traj[100:300:4][:50]
    ops = {
        "fd_upwind": BurgersSolver(n=n, nu=nu, convection="upwind").step,
        "fd_centered": BurgersSolver(n=n, nu=nu, convection="centered").step,
        "cnn_upwind_s0": op_of(get_net("cnn", "upwind", 0)),
        "fno_upwind_s0": op_of(get_net("fno", "upwind", 0)),
    }
    for name, op in ops.items():
        C, coh = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0)
        ph = np.unwrap(np.angle(C))
        for k in range(1, n // 2):
            rows.append(dict(kind="burgers", scheme=name, k=k,
                             expected_phase=np.nan,
                             fitted_phase=float(ph[k]),
                             transfer_phase=float(ph[k]),
                             phase_error=np.nan,
                             abs_C=float(abs(C[k])),
                             expected_gain=np.nan,
                             fitted_gain=float(abs(C[k]))))
    return rows


if __name__ == "__main__":
    rows = linear_phase_rows() + nonlinear_phase_rows()
    save_rows("phase", rows)
