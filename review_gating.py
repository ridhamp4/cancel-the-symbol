"""Stress tests for coherence gating and the regularisation ladder.

Compares plain least squares, ridge-only, ridge+gate (no cap), and full
SymCancel under clean calibration, noisy calibration, forcing shift, and an
under-resolved low-viscosity coarse grid.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solvers import BurgersSolver
from suite import get_net, surrogate_calib_states, rollout_eval, relerr, save_rows
from models import op_of
from corrector import transfer_correction, apply_correction

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def make_setup(n=128, nu=0.04, forcing=None, seed_ic=7):
    spec = BurgersSolver(n=n, nu=nu, convection="spectral", forcing=forcing)
    u0 = (np.sin(spec.x + seed_ic) + 0.5 * np.sin(2 * spec.x + 3 + seed_ic))[None, :]
    traj = spec.rollout(u0, 300, warmup=800)[:, 0, :]
    held = traj[::15][:16]
    ic = traj[:4]
    # Disjoint reference-attractor calibration trajectory (different IC), so
    # calibration states never overlap held states or rollout initial states.
    u0c = (np.sin(spec.x + 100 + seed_ic)
           + 0.5 * np.sin(2 * spec.x + 3 + 100 + seed_ic))[None, :]
    trc = spec.rollout(u0c, 400, warmup=800)[:, 0, :]
    cal = trc[100:300:4][:50]
    return spec, cal, held, ic


def op_cal_states(op_factory, n, nu, seed_ic=207, n_cal=50):
    """Collect n_cal states along the deployed operator's own attractor."""
    rng = np.random.default_rng(seed_ic)
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    u = (np.sin(x + seed_ic) + 0.5 * np.sin(2 * x + 3 + seed_ic))[None, :]
    # For surrogates we use the actual operator; for FD solvers a fresh solver
    # object with the same scheme is supplied by the caller.
    op = op_factory
    try:
        for _ in range(600):
            u = op(u)
            if not np.all(np.isfinite(u)):
                return None
        states = []
        for i in range(n_cal * 4):
            u = op(u)
            if not np.all(np.isfinite(u)):
                break
            if i % 4 == 0:
                states.append(u[0].copy())
        return np.array(states) if len(states) >= 10 else None
    except Exception:
        return None


def variants(op, ref, cal, held, yref, ic, band, steps, eval_ref=None):
    ref_eval = ref if eval_ref is None else eval_ref
    out = []
    configs = [
        ("none", None),
        ("plain_ls", dict(ridge=False, gate=False, use_cap=False)),
        ("ridge_only", dict(ridge=True, gate=False, use_cap=False)),
        ("gated_nocap", dict(ridge=True, gate=True, use_cap=False)),
        ("full", dict(ridge=True, gate=True, use_cap=True)),
    ]
    for name, kw in configs:
        if kw is None:
            eval_op = op
        else:
            C, coh = transfer_correction(op, ref, cal, lam_rel=1e-3,
                                         cap=3.0, **kw)
            eval_op = apply_correction(op, C)
        with np.errstate(all="ignore"):
            r = rollout_eval(eval_op, ref_eval, ic, steps, band)
            e1 = relerr(eval_op(held), yref)
        out.append(dict(method=name, corr_1step=e1, roll=r["roll"],
                        logspec=r["logspec"], finite=r["finite"]))
            # record max gain as well
        if kw is not None:
            out[-1]["max_gain"] = float(np.max(np.abs(C)))
        else:
            out[-1]["max_gain"] = 1.0
    return out


def main():
    rows = []
    # 1) well-resolved FD and surrogate upwind under clean/noisy calibration
    spec, cal, held, ic = make_setup()
    yref = spec.step(held)
    band = (16, 40)
    fd = BurgersSolver(n=128, nu=0.04, convection="upwind")
    ops = {"fd_upwind": fd.step}
    for kind in ("cnn", "fno"):
        ops[f"{kind}_upwind_s0"] = op_of(get_net(kind, "upwind", 0))

    cal_ref = cal
    for oname, op in ops.items():
        if oname == "fd_upwind":
            cal_op = op_cal_states(op, 128, 0.04, seed_ic=207)
        else:
            cal_op = surrogate_calib_states(op, spec.step, ic[:1], "op_rollout", 50)
        with np.errstate(all="ignore"):
            for cond, cal_use, op_use in [
                ("clean_ref", cal_ref, op),
                ("clean_op", cal_op, op),
            ]:
                if cal_use is None:
                    continue
                for r in variants(op_use, spec.step, cal_use, held, yref, ic,
                                  band, 100 if oname.startswith("fd") else 200):
                    rows.append(dict(section="gating", case=oname, condition=cond,
                                     noise=0.0, n=128, nu=0.04, **r))
                    print(oname, cond, r, flush=True)
            # noisy calibration: noise on deployed output during fitting only
            for noise in (0.02, 0.05, 0.10):
                rng = np.random.default_rng(123)
                def noisy_op(u, _op=op, _sd=noise, _rng=rng):
                    y = _op(u)
                    return y + _sd * np.std(y) * _rng.normal(size=y.shape)
                for r in variants(noisy_op, spec.step, cal_ref, held, yref, ic,
                                  band, 100 if oname.startswith("fd") else 200):
                    # evaluate with the actual deployment operator, not noisy one
                    if r["method"] == "none":
                        eval_op = op
                        r2 = rollout_eval(eval_op, spec.step, ic,
                                          100 if oname.startswith("fd") else 200, band)
                        e1 = relerr(eval_op(held), yref)
                        r.update(corr_1step=e1, roll=r2["roll"],
                                 logspec=r2["logspec"], finite=r2["finite"])
                    else:
                        C, _ = transfer_correction(
                            noisy_op, spec.step, cal_ref, lam_rel=1e-3, cap=3.0,
                            **({"ridge": False, "gate": False, "use_cap": False}
                               if r["method"] == "plain_ls" else
                               {"ridge": True, "gate": False, "use_cap": False}
                               if r["method"] == "ridge_only" else
                               {"ridge": True, "gate": True, "use_cap": False}
                               if r["method"] == "gated_nocap" else {}))
                        eval_op = apply_correction(op, C)
                        with np.errstate(all="ignore"):
                            rr = rollout_eval(eval_op, spec.step, ic,
                                              100 if oname.startswith("fd") else 200, band)
                            e1 = relerr(eval_op(held), yref)
                        r.update(corr_1step=e1, roll=rr["roll"],
                                 logspec=rr["logspec"], finite=rr["finite"],
                                 max_gain=float(np.max(np.abs(C))))
                    rows.append(dict(section="gating", case=oname,
                                     condition=f"noisy_{noise:g}", noise=noise,
                                     n=128, nu=0.04, **r))
                    print(oname, f"noisy_{noise:g}", r, flush=True)
            save_rows("review_gating", rows)

    # 2) forcing distribution shift (fit at f, deploy at 1.5f and reverse)
    x = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    f1 = 0.3 * (np.sin(x) + np.sin(2 * x + 1) + 0.5 * np.sin(3 * x + 2))
    s1, c1, h1, ic1 = make_setup(forcing=f1, seed_ic=7)
    s15, c15, h15, ic15 = make_setup(forcing=1.5 * f1, seed_ic=7)
    ops_shift = {"fd_upwind": BurgersSolver(n=128, nu=0.04, convection="upwind").step,
                 "cnn_upwind_s0": op_of(get_net("cnn", "upwind", 0))}
    for oname, op in ops_shift.items():
        with np.errstate(all="ignore"):
            rows_local = []
            def r_shift(cond, fit_spec, fit_cal, test_spec, test_held, test_ic):
                y = test_spec.step(test_held)
                for r in variants(op, fit_spec.step, fit_cal, test_held, y, test_ic,
                                  (16, 40), 100, eval_ref=test_spec.step):
                    rows_local.append(dict(section="gating", case=oname,
                                           condition=cond, noise=0.0, n=128,
                                           nu=0.04, **r))
            r_shift("shift_1.0_to_1.5", s1, c1, s15, h15, ic15)
            r_shift("shift_1.5_to_1.0", s15, c15, s1, h1, ic1)
            for r in rows_local:
                rows.append(r); print(oname, r["condition"], r["method"],
                                      r["corr_1step"], r["roll"], r["logspec"],
                                      flush=True)
            save_rows("review_gating", rows)

    # 3) low-viscosity coarse grid (dead-mode boundary)
    with np.errstate(all="ignore"):
        sl, cl, hl, icl = make_setup(n=64, nu=0.01, seed_ic=7)
        yl = sl.step(hl)
        for scheme in ("upwind", "centered"):
            fd = BurgersSolver(n=64, nu=0.01, convection=scheme)
            opl = fd.step
            cal_op = op_cal_states(opl, 64, 0.01, seed_ic=207)
            for cond, cal_use in [("coarse_ref", cl), ("coarse_op", cal_op)]:
                if cal_use is None:
                    continue
                for r in variants(opl, sl.step, cal_use, hl, yl, icl, (16, 40), 100):
                    rows.append(dict(section="gating", case=f"fd_{scheme}_N64_nu001",
                                     condition=cond, noise=0.0, n=64, nu=0.01, **r))
                    print("coarse", scheme, cond, r, flush=True)
        save_rows("review_gating", rows)

    # 4) low-energy / band-limited calibration: modes 9..63 are set to zero in
    # the calibration states, then held states contain broadband content.
    spec, cal, held, ic = make_setup()
    yref = spec.step(held)
    def bandlimit(states, kmax=8):
        Uh = np.fft.rfft(states, axis=-1)
        Uh[:, kmax + 1:] = 0.0
        return np.fft.irfft(Uh, n=states.shape[-1], axis=-1)
    cal_low = bandlimit(cal, 8)
    for oname, op in [("fd_upwind", BurgersSolver(n=128, nu=0.04, convection="upwind").step),
                      ("cnn_upwind_s0", op_of(get_net("cnn", "upwind", 0)))]:
        with np.errstate(all="ignore"):
            for r in variants(op, spec.step, cal_low, held, yref, ic,
                              (16, 40), 100 if oname.startswith("fd") else 200):
                rows.append(dict(section="gating", case=oname,
                                 condition="low_energy_cal", noise=0.0, n=128,
                                 nu=0.04, **r))
                print(oname, "low_energy_cal", r, flush=True)
    save_rows("review_gating", rows)


if __name__ == "__main__":
    main()
