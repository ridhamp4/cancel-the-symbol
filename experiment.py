"""Prototype: blind symbol correction of (a) linear-advection schemes and
(b) nonlinear Burgers FD solvers, vs dealiased spectral reference.
Run: .venv/bin/python experiment.py"""
import time
import numpy as np
from corrector import (probe_symbol, wiener_correction, apply_correction, exact_symbol,
                       probe_symbols_per_base, ensemble_wiener)
from solvers import upwind_op, cn_op, lw_op, exact_advection_op, BurgersSolver

rng = np.random.default_rng(0)


def relerr(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-30))


def bandlimited(batch, n, kmax, rng):
    x = np.arange(n)
    u = np.zeros((batch, n))
    for m in range(1, kmax + 1):
        a = rng.normal(0, 1 / np.sqrt(kmax), (batch, 1))
        p = rng.uniform(0, 2 * np.pi, (batch, 1))
        u += a * np.cos(2 * np.pi * m * x / n + p)
    return u


def advection_test():
    print("== linear advection (paper setting: N=64..128, sigma=0.5) ==")
    for n, sigma in [(128, 0.5), (128, 0.25)]:
        L, c = 1.0, 1.0
        dx = L / n; dt_step = sigma * dx / c
        exact = exact_advection_op(n, L, c, dt_step)
        print(f"-- N={n} sigma={sigma}")
        for name, op in [("upwind", upwind_op(n, sigma)), ("CN", cn_op(n, sigma)),
                         ("LaxWendroff", lw_op(n, sigma))]:
            test = bandlimited(64, n, n // 2 - 1, rng)
            y_ref = exact(test)
            base_err = relerr(op(test), y_ref)
            G_meas = probe_symbol(op, n)
            G_tgt = exact_symbol(np.arange(n // 2 + 1), n, L, dt_step, c=c)
            for lam in [0.0, 1e-4, 1e-2]:
                C = wiener_correction(G_meas, G_tgt, lam_rel=lam, cap=50)
                corr = apply_correction(op, C)
                # rollout 200 steps
                u_c, u_r = test[:8].copy(), test[:8].copy()
                for _ in range(200):
                    u_c = corr(u_c); u_r = exact(u_r)
                print(f"  {name:12s} lam={lam:<6g} 1step {base_err:.3e} -> "
                      f"{relerr(corr(test), y_ref):.3e}   rollout200 {relerr(u_c, u_r):.3e}  max|C|={np.max(np.abs(C)):.1f}")


def _rollout_err(op, u0, ref_op, steps, hi):
    uc, ur = u0.copy(), u0.copy()
    for _ in range(steps):
        uc = op(uc); ur = ref_op(ur)
    sc = np.abs(np.fft.rfft(uc, axis=-1)).mean(0)
    sr = np.abs(np.fft.rfft(ur, axis=-1)).mean(0)
    lo, hik = hi
    serr = float(np.mean(np.abs(np.log(sc[lo:hik] + 1e-12) - np.log(sr[lo:hik] + 1e-12))))
    return relerr(uc, ur), serr, bool(np.all(np.isfinite(uc)))


def burgers_test(n=128, m_sub=15, nu=0.04, warmup=2000):
    print(f"== forced Burgers N={n} M={m_sub} nu={nu}: FD + blind correction vs spectral ==")
    spec = BurgersSolver(n=n, nu=nu, m_sub=m_sub, convection="spectral")
    u0 = np.sin(spec.x)[None, :] + 0.5 * np.sin(2 * spec.x + 1)[None, :]
    warm = spec.rollout(u0, 1, warmup=warmup)[-1]
    traj = spec.rollout(warm, 400)[:, 0, :]  # (400, n) states from spectral attractor
    held = traj[::20][:16]             # held-out spectral states
    bases = traj[::40][:10]
    y_ref = spec.step(held)
    Gs_tgt = probe_symbols_per_base(spec.step, n, bases)
    ks = [k for k in (1, 5, 10, 20, 40) if k < n // 2]
    print(f"  |G_tgt| at k={ks}:", [round(float(np.abs(Gs_tgt[:, k]).mean()), 3) for k in ks])
    hi = (max(4, n // 8), min(40, n // 3))
    for name in ["upwind", "centered"]:
        fd = BurgersSolver(n=n, nu=nu, m_sub=m_sub, convection=name)
        Gs_meas = probe_symbols_per_base(fd.step, n, bases)
        print(f"  {name}: |G_meas|/|G_tgt| at k={ks}:",
              [round(float(np.abs(Gs_meas[:, k]).mean() / np.abs(Gs_tgt[:, k]).mean()), 3) for k in ks])
        r0, s0, _ = _rollout_err(fd.step, held[:4], spec.step, 100, hi)
        print(f"  {name:9s} BASELINE 1step {relerr(fd.step(held), y_ref):.3e} rollout100 {r0:.3e} logspec {s0:.3f}")
        for lam, cap in [(0.0, 50), (1e-3, 10)]:
            C = ensemble_wiener(Gs_meas, Gs_tgt, lam_rel=lam, cap=cap, smooth=3)
            corr = apply_correction(fd.step, C)
            r, s, fin = _rollout_err(corr, held[:4], spec.step, 100, hi)
            print(f"  {name:9s} lam={lam:<6g} cap={cap:<3g} 1step {relerr(fd.step(held), y_ref):.3e} -> {relerr(corr(held), y_ref):.3e}"
                  f"  rollout100 {r:.3e}  logspec {s:.3f}  finite={fin}")
    # crude timing: 50 macro-steps, batch 4
    for name, op in [("spectral", spec.step), ("upwind", BurgersSolver(n=n, nu=nu, m_sub=m_sub, convection='upwind').step)]:
        t = time.perf_counter()
        u = held[:4].copy()
        for _ in range(50):
            u = op(u)
        print(f"  timing {name}: {(time.perf_counter()-t)/50*1e3:.1f} ms/macrostep (batch4)")


if __name__ == "__main__":
    advection_test()
    burgers_test()
