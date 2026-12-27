"""RHS-level correction for FD Burgers solvers.

Instead of post-step filtering of the (already mode-coupled) output, add a
spectrally fitted linear term to the RHS:
    rhs_corr(u) = rhs_fd(u) + F^{-1}[ A(k) F[u] ],
    A(k) = log C(k) / T_macro,
where C is the gated ensemble-Wiener correction fitted by probing.
This is deferred/modified-equation correction: the anti-diffusion and
phase-speed terms act inside the dynamics, so nonlinear coupling sees a
corrected linear operator instead of a post-hoc rescaled output.
Run: .venv/bin/python rhs_correction_test.py [n] [m_sub] [nu]
"""
import sys
import numpy as np
from corrector import probe_symbols_per_base, ensemble_wiener, transfer_correction
from solvers import BurgersSolver
from experiment import relerr, _rollout_err


class CorrectedBurgers(BurgersSolver):
    def __init__(self, *a, A=None, **kw):
        super().__init__(*a, **kw)
        self.A = A

    def rhs(self, u):
        r = super().rhs(u)
        if self.A is not None:
            r = r + np.fft.irfft(self.A * np.fft.rfft(u, axis=-1), n=self.n, axis=-1)
        return r


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    m_sub = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    nu = float(sys.argv[3]) if len(sys.argv) > 3 else 0.04
    dt_macro = 1.5e-3 * m_sub
    spec = BurgersSolver(n=n, nu=nu, m_sub=m_sub, convection="spectral")
    u0 = np.sin(spec.x)[None, :] + 0.5 * np.sin(2 * spec.x + 1)[None, :]
    warm = spec.rollout(u0, 1, warmup=1000)[-1]
    traj = spec.rollout(warm, 400)[:, 0, :]
    held, bases = traj[::20][:16], traj[::40][:10]
    y_ref = spec.step(held)
    Gs_tgt = probe_symbols_per_base(spec.step, n, bases)
    hi = (max(4, n // 8), min(40, n // 3))
    print(f"== RHS correction, Burgers N={n} M={m_sub} nu={nu} ==")
    cal = traj[100:300:4][:50]
    for name in ["upwind", "centered"]:
        fd = BurgersSolver(n=n, nu=nu, m_sub=m_sub, convection=name)
        r0, s0, _ = _rollout_err(fd.step, held[:4], spec.step, 100, hi)
        print(f"  {name:9s} BASE  1step {relerr(fd.step(held), y_ref):.3e} rollout100 {r0:.3e} logspec {s0:.3f}")
        for lam, cap, gate in [(1e-3, 3, 1e-2), (1e-2, 2, 1e-1)]:
            C, _coh = transfer_correction(fd.step, spec.step, cal, lam_rel=lam, cap=cap)
            A = np.log(C) / dt_macro
            corr = CorrectedBurgers(n=n, nu=nu, m_sub=m_sub, convection=name, A=A)
            r, s, fin = _rollout_err(corr.step, held[:4], spec.step, 100, hi)
            print(f"  {name:9s} RHS lam={lam:g} cap={cap:g}: 1step {relerr(corr.step(held), y_ref):.3e} -> {relerr(corr.step(held), y_ref):.3e}"
                  f"  rollout100 {r:.3e} logspec {s:.3f} finite={fin} max|A|dt={np.max(np.abs(A))*1.5e-3:.2f}")


if __name__ == "__main__":
    main()
