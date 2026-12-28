"""Stability analysis and stability-aware correction experiments.

1) Linear operator: gain cap |C|<=3 does not bound |C G_op|; a symbol-based
   projection enforces |C G_op|<=1.
2) Nonlinear operators: pilot guard selects a shrinkage alpha in
   C_alpha = 1 + alpha (C-1) on short reference trajectories starting from
   calibration states; also measures finite-difference Jacobian spectral radii.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solvers import BurgersSolver, NavierStokes2D
from suite import (get_net, fd_advdiff_op, exact_symbol, bandlimited,
                   rollout_eval, relerr, save_rows, surrogate_calib_states)
from models import op_of
from corrector import (probe_symbol, wiener_correction, transfer_correction,
                       transfer_correction_2d, apply_correction,
                       apply_correction_2d)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def per_sample_rel(a, b):
    axes = tuple(range(1, a.ndim))
    return np.sqrt(np.mean((a - b) ** 2, axis=axes)) / (
        np.sqrt(np.mean(b ** 2, axis=axes)) + 1e-30)


def pilot_select(C, op, ref, pilot_ics, horizon,
                 alphas=(1.0, 0.75, 0.5, 0.25, 0.125, 0.0),
                 apply_op=apply_correction, max_growth=50.0):
    """Pick alpha minimizing finite-horizon pilot rollout error.

    pilot_ics: (B,N) or (B,Nx,Ny). Returns chosen alpha, diagnostics dict.
    """
    ur_ref = pilot_ics.copy()
    ref_traj = []
    for _ in range(horizon):
        ur_ref = ref(ur_ref)
        ref_traj.append(ur_ref.copy())
    ref_traj = np.array(ref_traj)
    scale0 = float(np.sqrt(np.mean(pilot_ics ** 2)) + 1e-30)
    results = []
    for alpha in alphas:
        Ca = 1.0 + alpha * (C - 1.0)
        corr = apply_op(op, Ca)
        uc = pilot_ics.copy(); ok = True; errs = []
        for t in range(horizon):
            uc = corr(uc)
            if not np.all(np.isfinite(uc)):
                ok = False; break
            rms = float(np.sqrt(np.mean(uc ** 2)))
            if rms > max_growth * max(scale0 * 10, 1.0):
                ok = False; break
            errs.append(float(np.mean(per_sample_rel(uc, ref_traj[t]))))
        score = float(np.mean(errs)) if ok and errs else float("inf")
        results.append(dict(alpha=alpha, score=score, ok=ok))
    good = [r for r in results if np.isfinite(r["score"])]
    best = min(good, key=lambda r: r["score"]) if good else dict(alpha=0.0)
    return float(best["alpha"]), results


def jacobian_spectral_radius(op, u, eps=1e-5):
    """Spectral radius of the finite-difference Jacobian at state u (1D)."""
    n = u.shape[-1]
    base = op(u[None, :])[0]
    probes = u[None, :] + eps * np.eye(n)
    outs = op(probes)
    J = ((outs - base[None, :]) / eps).T
    ev = np.linalg.eigvals(J)
    return float(np.max(np.abs(ev)))


def run_linear(rows):
    n, L, c, sigma, nu = 128, 1.0, 1.0, 0.5, 0.0
    dx = L / n
    dtm = sigma * dx / c
    rng = np.random.default_rng(42)
    test = bandlimited(64, n, n // 2 - 2, rng, L)
    kk = np.arange(n // 2 + 1)
    Gexact = exact_symbol(kk, n, L, dtm, c=c, nu=nu)
    exact_op = lambda u: np.fft.irfft(np.fft.rfft(u, axis=-1) * Gexact, n=n, axis=-1)
    yref = exact_op(test)
    for scheme in ("upwind", "centered"):
        op = fd_advdiff_op(n, sigma, nu, scheme)
        Gclean = probe_symbol(op, n)
        base = relerr(op(test), yref)
        r0 = rollout_eval(op, exact_op, test[:8], 100, (8, 40))
        rows.append(dict(section="linear", scheme=scheme, noise=0.0,
                         method="none", corr_1step=base, roll100=r0["roll"],
                         max_CG=float(np.max(np.abs(Gclean))),
                         finite=r0["finite"], alpha=np.nan))
        for noise in (0.01, 0.05, 0.1):
            nrng = np.random.default_rng(7)
            def op_noisy(u, _op=op, _sd=noise, _rng=nrng):
                y = _op(u)
                return y + _sd * np.std(y) * _rng.normal(size=y.shape)
            Gm = probe_symbol(op_noisy, n)
            for lam in (1e-3, 1e-1):
                C = wiener_correction(Gm, Gexact, lam_rel=lam, cap=3.0)
                variants = [("capped", C)]
                # symbol-based stability projection using clean probe of the
                # deployed linear symbol: enforce |C(k) G(k)| <= 1
                magCG = np.abs(C * Gclean)
                Cstab = C.copy()
                over = magCG > 1.0
                Cstab[over] = Cstab[over] / magCG[over]
                variants.append(("stab_proj", Cstab))
                for mname, Cf in variants:
                    corr = apply_correction(op, Cf)
                    r = rollout_eval(corr, exact_op, test[:8], 100, (8, 40))
                    rows.append(dict(section="linear", scheme=scheme,
                                     noise=noise, lam_rel=lam, method=mname,
                                     corr_1step=relerr(corr(test), yref),
                                     roll100=r["roll"],
                                     max_CG=float(np.max(np.abs(Cf * Gclean))),
                                     max_C=float(np.max(np.abs(Cf))),
                                     finite=r["finite"], alpha=np.nan))
                    print("linear", rows[-1], flush=True)
        save_rows("review_stability", rows)


def eval_1d(corr, ref_step, ics, steps, band):
    r = rollout_eval(corr, ref_step, ics, steps, band)
    return r


def run_burgers(rows):
    band = (16, 40)
    # well-resolved upwind FD
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
    traj = spec.rollout(u0, 300, warmup=800)[:, 0, :]
    held = traj[::15][:16]
    yref = spec.step(held)
    ics = traj[:4].copy()
    # disjoint reference calibration trajectory
    u0c = (np.sin(spec.x + 107) + 0.5 * np.sin(2 * spec.x + 3 + 107))[None, :]
    cal_traj = spec.rollout(u0c, 300, warmup=800)[:, 0, :]
    cal = cal_traj[100:300:4][:50]
    pilot_ics = cal[::12][:4].copy()
    fd = BurgersSolver(n=n, nu=nu, convection="upwind")
    C, _ = transfer_correction(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
    for label, op, Cuse, ref_step, eval_ics, steps, pilot_h in [
        ("n128_nu004_upwind", fd.step, C, spec.step, ics, 100, 20),
    ]:
        base_op = op
        corr_full = apply_correction(op, Cuse)
        alpha, results = pilot_select(Cuse, op, ref_step, pilot_ics, pilot_h)
        pilot_op = apply_correction(op, 1.0 + alpha * (Cuse - 1.0))
        for mname, o in [("none", base_op), ("full", corr_full),
                         (f"pilot_a{alpha:g}", pilot_op)]:
            r = eval_1d(o, ref_step, eval_ics, steps, band)
            rows.append(dict(section="pilot", case=label, method=mname,
                             alpha=alpha if mname.startswith("pilot") else np.nan,
                             corr_1step=relerr(o(held), yref), roll=r["roll"],
                             logspec=r["logspec"], finite=r["finite"]))
            print("pilot", rows[-1], flush=True)
        for mname, o in [("none", base_op), ("full", corr_full),
                         (f"pilot_a{alpha:g}", pilot_op)]:
            sr = max(jacobian_spectral_radius(o, u) for u in cal[:2])
            rows.append(dict(section="jacobian", case=label, method=mname,
                             spectral_radius=sr, alpha=alpha if mname.startswith("pilot") else np.nan))
            print("jac", rows[-1], flush=True)
    save_rows("review_stability", rows)

    # coarse low-viscosity cases (retained failures)
    for n, nu in ((64, 0.01),):
        spec = BurgersSolver(n=n, nu=nu, convection="spectral")
        band_l = (8, 24)
        u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
        traj = spec.rollout(u0, 300, warmup=800)[:, 0, :]
        held = traj[::15][:16]
        yref = spec.step(held)
        ics = traj[:4].copy()
        u0c = (np.sin(spec.x + 107) + 0.5 * np.sin(2 * spec.x + 3 + 107))[None, :]
        cal_traj = spec.rollout(u0c, 300, warmup=800)[:, 0, :]
        cal = cal_traj[100:300:4][:50]
        pilot_ics = cal[::12][:4].copy()
        for scheme in ("upwind", "centered"):
            fd = BurgersSolver(n=n, nu=nu, convection=scheme)
            C, _ = transfer_correction(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
            alpha, _ = pilot_select(C, fd.step, spec.step, pilot_ics, 20)
            for mname, a in [("none", None), ("full", 1.0), (f"pilot_a{alpha:g}", alpha)]:
                o = fd.step if a is None else apply_correction(fd.step, 1.0 + a * (C - 1.0))
                r = rollout_eval(o, spec.step, ics, 100, band_l)
                rows.append(dict(section="pilot", case=f"{scheme}_N64_nu001",
                                 method=mname, alpha=alpha if a is not None else np.nan,
                                 corr_1step=relerr(o(held), yref), roll=r["roll"],
                                 logspec=r["logspec"], finite=r["finite"]))
                print("coarse pilot", rows[-1], flush=True)
            save_rows("review_stability", rows)


def run_surrogate(rows):
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    band = (16, 40)
    held_ics = []
    for s in range(4):
        held_ics.append((np.sin(spec.x + 7 + s) + 0.5 * np.sin(2 * spec.x + 3 + s))[None, :])
    held_ics = np.concatenate(held_ics)
    held_states = [spec.rollout(held_ics[s:s + 1], 120, warmup=800)[:, 0, :][::20]
                   for s in range(4)]
    held = np.concatenate(held_states)[:32]
    yref = spec.step(held)
    ic_state = np.concatenate([spec.rollout(held_ics[s:s + 1], 1, warmup=800)[-1]
                               for s in range(4)])
    for kind, corpus in (("cnn", "upwind"), ("fno", "upwind")):
        net = get_net(kind, corpus, 0)
        op = op_of(net)
        cal = surrogate_calib_states(op, spec.step, ic_state[:1], "ref", 50)
        pilot_ics = cal[::12][:4].copy()
        C, _ = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0)
        alpha, _ = pilot_select(C, op, spec.step, pilot_ics, 20)
        for mname, a in [("none", None), ("full", 1.0), (f"pilot_a{alpha:g}", alpha)]:
            o = op if a is None else apply_correction(op, 1.0 + a * (C - 1.0))
            r = rollout_eval(o, spec.step, ic_state, 200, band)
            rows.append(dict(section="pilot", case=f"{kind}_{corpus}_s0",
                             method=mname, alpha=alpha if a is not None else np.nan,
                             corr_1step=relerr(o(held), yref), roll=r["roll"],
                             logspec=r["logspec"], finite=r["finite"]))
            print("surrogate pilot", rows[-1], flush=True)
        # Jacobian spectral radii at 2 calibration states
        for mname, o in [("none", op), ("full", apply_correction(op, C))]:
            sr = max(jacobian_spectral_radius(o, u) for u in cal[:2])
            rows.append(dict(section="jacobian", case=f"{kind}_{corpus}_s0",
                             method=mname, spectral_radius=sr, alpha=np.nan))
            print("jac surr", rows[-1], flush=True)
        save_rows("review_stability", rows)


def ns_setup():
    spec = NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10, kind="spectral", drag=0.2)
    rng = np.random.default_rng(0)
    n = 32
    kk = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    kk2 = np.sqrt(KX ** 2 + KY ** 2)
    mask = ((kk2 >= 1) & (kk2 <= 4)).astype(float)
    def ic(batch):
        out = []
        for _ in range(batch):
            Wh = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * mask
            Wh = Wh / max(np.sqrt(np.mean(np.abs(Wh) ** 2)), 1e-12) * 0.8
            out.append(np.real(np.fft.ifft2(Wh)))
        return np.array(out)
    w = ic(1)
    for _ in range(600):
        w = spec.step(w)
    cal = []
    for i in range(400):
        w = spec.step(w)
        if i % 4 == 0:
            cal.append(w[0].copy())
    cal = np.array(cal[:100])
    ics = ic(4)
    for _ in range(300):
        ics = spec.step(ics)
    return spec, cal, ics


def run_ns(rows):
    spec, cal, ics = ns_setup()
    pilot_ics = cal[::25][:4].copy()
    for scheme in ("upwind", "centered"):
        fd = NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                            kind=scheme, drag=0.2)
        C, _ = transfer_correction_2d(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
        alpha, _ = pilot_select(C, fd.step, spec.step, pilot_ics, 20,
                                apply_op=apply_correction_2d)
        yref_ns = spec.step(cal[:16])
        for mname, a in [("none", None), ("full", 1.0), (f"pilot_a{alpha:g}", alpha)]:
            o = fd.step if a is None else apply_correction_2d(
                fd.step, 1.0 + a * (C - 1.0))
            uc, ur = ics.copy(), ics.copy()
            for _ in range(40):
                uc = o(uc); ur = spec.step(ur)
            fin = bool(np.all(np.isfinite(uc)))
            uc_cal, ur_cal = o(cal[:16]), yref_ns
            fin1 = bool(np.all(np.isfinite(uc_cal)) and fin)
            rows.append(dict(section="pilot", case=f"ns2d_{scheme}",
                             method=mname, alpha=alpha if a is not None else np.nan,
                             corr_1step=relerr(uc_cal, ur_cal) if fin1 else float("nan"),
                             roll=relerr(uc, ur) if fin1 else float("nan"),
                             logspec=float("nan"), finite=fin))
            print("ns pilot", rows[-1], flush=True)
        save_rows("review_stability", rows)


if __name__ == "__main__":
    rows = []
    t = time.time()
    run_linear(rows)
    run_burgers(rows)
    run_surrogate(rows)
    run_ns(rows)
    print("stability took", time.time() - t, flush=True)
