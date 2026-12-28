"""Full experiment suite for IJCAI AI4Science submission.
Usage: .venv/bin/python suite.py <section>   section in
  linear | burgers_fd | surrogates | ablations | ks | twod | cost | all
Writes results/<section>.csv and prints tables. Deterministic seeds.
"""
import os, sys, time, json, csv, copy
import numpy as np
import torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corrector import (probe_symbol, wiener_correction, ensemble_wiener,
                       transfer_correction, transfer_correction_2d,
                       apply_correction, apply_correction_2d, exact_symbol,
                       log_multiplier)
from solvers import (BurgersSolver, KSSolver, AdvDiff2D, upwind_op, cn_op,
                     lw_op, exact_advection_op, _etdrk4_coeffs)
from surrogate_experiment import collect, rollout_stats
from models import make_model, train_model, finetune, op_of
from rhs_correction_test import CorrectedBurgers

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
NETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nets")
os.makedirs(RES, exist_ok=True); os.makedirs(NETS, exist_ok=True)


def relerr(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-30))


def logspec_err(uc, ur, band):
    sc = np.abs(np.fft.rfft(uc, axis=-1)).mean(0)
    sr = np.abs(np.fft.rfft(ur, axis=-1)).mean(0)
    lo, hi = band
    return float(np.mean(np.abs(np.log(sc[lo:hi] + 1e-12) - np.log(sr[lo:hi] + 1e-12))))


def rollout_eval(op, ref, u0, steps, band):
    """Returns dict pointwise@steps, logspec, finite. u0: (B,N)."""
    uc, ur = u0.copy(), u0.copy()
    for _ in range(steps):
        uc = op(uc); ur = ref(ur)
    fin = bool(np.all(np.isfinite(uc)))
    if not fin:
        return dict(roll=float("nan"), logspec=float("nan"), finite=False)
    return dict(roll=relerr(uc, ur), logspec=logspec_err(uc, ur, band), finite=True)


def save_rows(name, rows):
    path = os.path.join(RES, f"{name}.csv")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow(r)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)
    return rows


def bandlimited(batch, n, kmax, rng, L=1.0):
    x = np.arange(n) / n * L
    u = np.zeros((batch, n))
    for m in range(1, kmax + 1):
        a = rng.normal(0, 1 / np.sqrt(kmax), (batch, 1))
        p = rng.uniform(0, 2 * np.pi, (batch, 1))
        u += a * np.cos(2 * np.pi * m * x / L + p)
    return u


def attractor_states(step_fn, u0, warmup, n_collect, stride=5):
    u = np.array(u0, dtype=float)
    for _ in range(warmup): u = step_fn(u)
    states = []
    for i in range(n_collect * stride):
        u = step_fn(u)
        if i % stride == 0: states.append(u[0].copy())
    return np.array(states)


# ---------------- S1: linear advection-diffusion ----------------

def fd_advdiff_op(n, sigma, nu, scheme, L=1.0, c=1.0, nsub=4):
    """Physical-space FD advection-diffusion, RK4 substeps, macro dt=sigma*dx/c."""
    dx = L / n; dtm = sigma * dx / c; dt = dtm / nsub
    d2 = nu * (2 - 2 * np.cos(2 * np.pi * np.arange(n // 2 + 1) / n)) / dx**2
    def rhs(u):
        if scheme == "upwind":
            adv = c * (u - np.roll(u, 1, -1)) / dx
        else:
            adv = c * (np.roll(u, -1, -1) - np.roll(u, 1, -1)) / (2 * dx)
        diff = np.fft.irfft(-d2 * np.fft.rfft(u, axis=-1), n=n, axis=-1) if nu > 0 else 0.0
        return -adv + diff
    def op(u):
        v = np.array(u, dtype=float)
        for _ in range(nsub):
            k1 = rhs(v); k2 = rhs(v + 0.5 * dt * k1); k3 = rhs(v + 0.5 * dt * k2); k4 = rhs(v + dt * k3)
            v = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return v
    return op


def sec_linear():
    rows = []
    n, L, c = 128, 1.0, 1.0
    rng = np.random.default_rng(42)
    test = bandlimited(64, n, n // 2 - 2, rng, L)
    for sigma in (0.5, 0.25):
        dx = L / n; dtm = sigma * dx / c
        for nu in (0.0, 0.005, 0.02):
            kk = np.arange(n // 2 + 1)
            Gt = exact_symbol(kk, n, L, dtm, c=c, nu=nu)
            exact = exact_advection_op(n, L, c, dtm) if nu == 0 else \
                (lambda G: (lambda u: np.fft.irfft(np.fft.rfft(u, axis=-1) * G, n=n, axis=-1)))(Gt)
            yref = exact(test)
            ops = {}
            if nu == 0:
                ops["cn"] = cn_op(n, sigma); ops["lw"] = lw_op(n, sigma)
            ops["upwind_fd"] = fd_advdiff_op(n, sigma, nu, "upwind")
            ops["centered_fd"] = fd_advdiff_op(n, sigma, nu, "centered")
            for sname, op in ops.items():
                base = relerr(op(test), yref)
                Gm = probe_symbol(op, n)
                Gt_fd = exact_symbol(kk, n, L, dtm, c=c, nu=nu) if nu > 0 else Gt
                for method, lam in [("probe_wiener", 0.0), ("probe_wiener", 1e-3)]:
                    C = wiener_correction(Gm, Gt_fd, lam_rel=lam, cap=50)
                    corr = apply_correction(op, C)
                    r = rollout_eval(corr, exact, test[:8], 100, (8, 40))
                    rows.append(dict(section="linear", scheme=sname, sigma=sigma, nu=nu,
                                     method=method, lam=lam, base_1step=base,
                                     corr_1step=relerr(corr(test), yref), roll100=r["roll"]))
                # noisy probe robustness
                nrng = np.random.default_rng(7)
                def op_noisy(u, _op=op):
                    y = _op(u); return y + 1e-3 * np.std(y) * nrng.normal(size=y.shape)
                Gm_n = probe_symbol(op_noisy, n)
                for lam in (1e-3, 1e-1):
                    C = wiener_correction(Gm_n, Gt_fd, lam_rel=lam, cap=10)
                    corr = apply_correction(op, C)
                    r = rollout_eval(corr, exact, test[:8], 100, (8, 40))
                    rows.append(dict(section="linear", scheme=sname, sigma=sigma, nu=nu,
                                     method="probe_noisy1e-3", lam=lam, base_1step=base,
                                     corr_1step=relerr(corr(test), yref), roll100=r["roll"]))
                for row in rows[-4:]:
                    print(row, flush=True)
    return save_rows("linear", rows)


# ---------------- S2: Burgers FD solvers ----------------

def burgers_calib_states(fd_step, x, seed_ic, n_cal=50):
    rng = np.random.default_rng(seed_ic)
    u0 = (np.sin(x + seed_ic) + 0.5 * np.sin(2 * x + 1 + seed_ic))[None, :].astype(float)
    u = u0.copy()
    for _ in range(600): u = fd_step(u)
    states = []
    for i in range(n_cal * 4):
        u = fd_step(u)
        if i % 4 == 0: states.append(u[0].copy())
    return np.array(states)


def sec_burgers_fd():
    rows = []
    for nu in (0.01, 0.04, 0.1):
        for n in (64, 128):
            spec = BurgersSolver(n=n, nu=nu, convection="spectral")
            band = (max(4, n // 8), min(40, n // 3))
            for seed in (0, 1, 2):
                u0 = (np.sin(spec.x + 7 + seed) + 0.5 * np.sin(2 * spec.x + 3 + seed))[None, :]
                traj = spec.rollout(u0, 300, warmup=800)[:, 0, :]
                held = traj[::15][:16]; yref = spec.step(held)
                for sname in ("upwind", "centered"):
                    fd = BurgersSolver(n=n, nu=nu, convection=sname)
                    cal = burgers_calib_states(fd.step, spec.x, 100 + seed, 50)
                    # Reference-attractor states from a disjoint initial
                    # condition (never the held trajectory or rollout ICs).
                    u0c = (np.sin(spec.x + 100 + seed)
                           + 0.5 * np.sin(2 * spec.x + 3 + 100 + seed))[None, :]
                    trc = spec.rollout(u0c, 300, warmup=800)[:, 0, :]
                    cal_ref = trc[100:300:4][:50]
                    dtm = 1.5e-3 * 15
                    variants = {}
                    variants["none"] = fd.step
                    C, coh = transfer_correction(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
                    variants["post_transfer"] = apply_correction(fd.step, C)
                    C_ref, _ = transfer_correction(fd.step, spec.step, cal_ref, lam_rel=1e-3, cap=3.0)
                    variants["post_transfer_refcal"] = apply_correction(fd.step, C_ref)
                    A_ref = log_multiplier(C_ref, dtm)
                    variants["rhs_transfer_refcal"] = CorrectedBurgers(n=n, nu=nu, convection=sname, A=A_ref).step
                    A = log_multiplier(C, dtm)
                    variants["rhs_transfer"] = CorrectedBurgers(n=n, nu=nu, convection=sname, A=A).step
                    # probe-based (Jacobian) post-step baseline
                    bases = cal[::5][:10]
                    Gs_m = probe_symbols_wrapper(fd.step, n, bases)
                    Gs_t = probe_symbols_wrapper(spec.step, n, bases)
                    Cp = ensemble_wiener(Gs_m, Gs_t, lam_rel=1e-3, cap=3.0, smooth=3, gate_rel=1e-2)
                    variants["post_probe"] = apply_correction(fd.step, Cp)
                    # oracle diagonal ceiling: fit C on held states themselves
                    Co, _ = transfer_correction(fd.step, spec.step, held, lam_rel=1e-4, cap=5.0)
                    variants["post_oracle"] = apply_correction(fd.step, Co)
                    for mname, op in variants.items():
                        r = rollout_eval(op, spec.step, held[:4], 100, band)
                        row = dict(section="burgers_fd", nu=nu, n=n, seed=seed, scheme=sname,
                                   method=mname, base_1step=relerr(fd.step(held), yref),
                                   corr_1step=relerr(op(held), yref), roll100=r["roll"],
                                   logspec=r["logspec"], finite=r["finite"])
                        rows.append(row); print(row, flush=True)
    return save_rows("burgers_fd", rows)


def probe_symbols_wrapper(op, n, bases, eps=1e-2):
    """Batched per-base diagonal probe (one op call per base)."""
    x = np.arange(n)
    modes = np.arange(1, n // 2)
    basis = np.cos(2 * np.pi * np.outer(modes, x) / n)
    out = np.ones((len(bases), n // 2 + 1), dtype=complex)
    for bi, u0 in enumerate(bases):
        probes = np.asarray(u0)[None, :] + eps * basis
        o = op(probes) - op(np.asarray(u0)[None, :])
        G = np.fft.rfft(o, axis=-1)[:, 1:n // 2] / (eps * n / 2)
        out[bi, 1:n // 2] = np.diag(G)
    return out


# ---------------- S3: surrogates ----------------

_CORPORA = {}


def get_corpus(name):
    if name not in _CORPORA:
        path = os.path.join(RES, f"corpus_{name}.npz")
        if os.path.exists(path):
            d = np.load(path); _CORPORA[name] = (d["X"], d["Y"])
        else:
            X, Y = collect(name)
            np.savez_compressed(path, X=X, Y=Y); _CORPORA[name] = (X, Y)
    return _CORPORA[name]


def get_net(kind, corpus, seed):
    path = os.path.join(NETS, f"{kind}_{corpus}_s{seed}.pt")
    legacy = {"cnn_spectral_s0": "net_spectral.pt", "cnn_upwind_s0": "net_upwind.pt"}
    key = f"{kind}_{corpus}_s{seed}"
    if os.path.exists(path):
        net = make_model(kind); net.load_state_dict(torch.load(path)); return net
    if key in legacy and os.path.exists(legacy[key]):
        net = make_model(kind); net.load_state_dict(torch.load(legacy[key]))
        torch.save(net.state_dict(), path); return net
    X, Y = get_corpus(corpus)
    net = train_model(kind, X, Y, epochs=60, seed=seed)
    torch.save(net.state_dict(), path); return net


def surrogate_calib_states(op, ref, held_ic, source, n_cal=50):
    if source == "ref":
        u = held_ic.copy()
        for _ in range(800): u = ref(u)
        states = []
        for i in range(n_cal * 4):
            u = ref(u)
            if i % 4 == 0: states.append(u[0].copy())
        return np.array(states)
    else:  # op_rollout: deployable calibration inputs
        u = held_ic.copy()
        for _ in range(50): u = op(u)  # brief settle (surrogate may drift; guarded below)
        states = []
        for i in range(n_cal * 4):
            u = op(u)
            if not np.all(np.isfinite(u)): break
            if i % 4 == 0: states.append(u[0].copy())
        return np.array(states) if len(states) >= 10 else None


def sec_surrogates():
    rows = []
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    upw = BurgersSolver(n=n, nu=nu, convection="upwind")
    band = (16, 40)
    held_ics = []
    for s in range(4):
        held_ics.append((np.sin(spec.x + 7 + s) + 0.5 * np.sin(2 * spec.x + 3 + s))[None, :])
    held_ics = np.concatenate(held_ics)
    # held states from ref rollouts (fresh ICs)
    held_states = []
    for s in range(4):
        tr = spec.rollout(held_ics[s:s + 1], 120, warmup=800)[:, 0, :]
        held_states.append(tr[::20])
    held = np.concatenate(held_states)[:32]
    yref = spec.step(held)
    ic_state = np.concatenate([spec.rollout(held_ics[s:s + 1], 1, warmup=800)[-1] for s in range(4)])
    for kind in ("cnn", "fno"):
        for corpus in ("spectral", "upwind", "centered"):
            for seed in (0, 1):
                net = get_net(kind, corpus, seed)
                op = op_of(net)
                base1 = relerr(op(held), yref)
                r0 = rollout_eval(op, spec.step, ic_state, 200, band)
                print(f"{kind} {corpus} s{seed}: base1={base1:.3e} roll={r0['roll']:.3e} logspec={r0['logspec']:.3f}", flush=True)
                rows.append(dict(section="surrogates", arch=kind, corpus=corpus, seed=seed,
                                 method="none", corr_1step=base1, roll200=r0["roll"],
                                 logspec=r0["logspec"], finite=r0["finite"]))
                for src in ("op_rollout", "ref"):
                    cal = surrogate_calib_states(op, spec.step, ic_state[:1], src, 50)
                    if cal is None: continue
                    C, coh = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0)
                    corr = apply_correction(op, C)
                    r = rollout_eval(corr, spec.step, ic_state, 200, band)
                    rows.append(dict(section="surrogates", arch=kind, corpus=corpus, seed=seed,
                                     method=f"transfer_{src}", corr_1step=relerr(corr(held), yref),
                                     roll200=r["roll"], logspec=r["logspec"], finite=r["finite"]))
                    print(f"  transfer_{src}: 1step={rows[-1]['corr_1step']:.3e} roll={r['roll']:.3e} logspec={r['logspec']:.3f} fin={r['finite']}", flush=True)
                # probe-based baseline (expected failure for nonlinear op)
                bases = held[::3][:10]
                Gs_m = probe_symbols_wrapper(op, n, bases)
                Gs_t = probe_symbols_wrapper(spec.step, n, bases)
                Cp = ensemble_wiener(Gs_m, Gs_t, lam_rel=1e-2, cap=2.0, smooth=3, gate_rel=1e-1)
                cor_p = apply_correction(op, Cp)
                r = rollout_eval(cor_p, spec.step, ic_state, 200, band)
                rows.append(dict(section="surrogates", arch=kind, corpus=corpus, seed=seed,
                                 method="probe_post", corr_1step=relerr(cor_p(held), yref),
                                 roll200=r["roll"], logspec=r["logspec"], finite=r["finite"]))
                print(f"  probe_post: 1step={rows[-1]['corr_1step']:.3e} roll={r['roll']:.3e} logspec={r['logspec']:.3f} fin={r['finite']}", flush=True)
                # gain-only transfer
                cal = surrogate_calib_states(op, spec.step, ic_state[:1], "op_rollout", 50)
                if cal is not None:
                    Cg, _ = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0, gain_only=True)
                    corr_g = apply_correction(op, Cg)
                    r = rollout_eval(corr_g, spec.step, ic_state, 200, band)
                    rows.append(dict(section="surrogates", arch=kind, corpus=corpus, seed=seed,
                                     method="transfer_gainonly", corr_1step=relerr(corr_g(held), yref),
                                     roll200=r["roll"], logspec=r["logspec"], finite=r["finite"]))
                save_rows("surrogates", rows)
    # fine-tune baseline (25 exact samples) for CNN seed0 spectral/upwind corpora
    Xs, Ys = get_corpus("spectral")
    for corpus in ("spectral", "upwind"):
        net = get_net("cnn", corpus, 0)
        net_ft = copy.deepcopy(net)
        idx = np.random.default_rng(0).choice(len(Xs), 25, replace=False)
        finetune(net_ft, Xs[idx], Ys[idx], epochs=30, lr=1e-4)
        op = op_of(net_ft)
        r = rollout_eval(op, spec.step, ic_state, 200, band)
        rows.append(dict(section="surrogates", arch="cnn", corpus=corpus, seed=0,
                         method="finetune25_exact", corr_1step=relerr(op(held), yref),
                         roll200=r["roll"], logspec=r["logspec"], finite=r["finite"]))
        print(f"finetune25 {corpus}: {rows[-1]}", flush=True)
    return save_rows("surrogates", rows)


# ---------------- S4: ablations ----------------

def sec_ablations():
    rows = []
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    band = (16, 40)
    u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
    traj = spec.rollout(u0, 300, warmup=800)[:, 0, :]
    held = traj[::15][:16]; yref = spec.step(held)
    ic = traj[:4]
    # representative ops: FD upwind, CNN upwind s0, FNO upwind s0
    fd = BurgersSolver(n=n, nu=nu, convection="upwind")
    ops = {"fd_upwind": fd.step}
    for kind in ("cnn", "fno"):
        net = get_net(kind, "upwind", 0)
        ops[f"{kind}_upwind"] = op_of(net)
    for oname, op in ops.items():
        r0 = rollout_eval(op, spec.step, ic, 200, band)
        rows.append(dict(op=oname, factor="base", value="-", corr_1step=relerr(op(held), yref),
                         roll200=r0["roll"], logspec=r0["logspec"]))
        # calibration states pool from op rollout (200 states)
        cal_pool = surrogate_calib_states(op, spec.step, ic[:1], "op_rollout", 200)
        if cal_pool is None: continue
        def ev(C, factor, value):
            corr = apply_correction(op, C)
            r = rollout_eval(corr, spec.step, ic, 200, band)
            rows.append(dict(op=oname, factor=factor, value=str(value),
                             corr_1step=relerr(corr(held), yref), roll200=r["roll"],
                             logspec=r["logspec"], finite=r["finite"]))
            print(oname, factor, value, rows[-1]["corr_1step"], r["roll"], flush=True)
        for ncal in (5, 10, 25, 50, 100, 200):
            C, _ = transfer_correction(op, spec.step, cal_pool[:ncal], lam_rel=1e-3, cap=3.0)
            ev(C, "n_cal", ncal)
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            C, _ = transfer_correction(op, spec.step, cal_pool[:50], lam_rel=lam, cap=3.0)
            ev(C, "lam_rel", lam)
        for cap in (1.5, 3.0, 10.0, 100.0):
            C, _ = transfer_correction(op, spec.step, cal_pool[:50], lam_rel=1e-3, cap=cap)
            ev(C, "cap", cap)
        for cohmin in (0.0, 0.5, 0.9, 0.99):
            C, _ = transfer_correction(op, spec.step, cal_pool[:50], lam_rel=1e-3, cap=3.0, coh_min=cohmin)
            ev(C, "coh_min", cohmin)
        for sm in (1, 5):
            C, _ = transfer_correction(op, spec.step, cal_pool[:50], lam_rel=1e-3, cap=3.0, smooth=sm)
            ev(C, "smooth", sm)
        save_rows("ablations", rows)
    return rows


# ---------------- S5: KS ----------------

def sec_ks():
    rows = []
    spec = KSSolver(convection="spectral", linear="spectral")
    band = (4, 32)
    x = spec.x
    u0 = np.cos(x)[None, :]
    warm = spec.rollout(u0, 1, warmup=400)[-1]
    traj = spec.rollout(warm, 400)[:, 0, :]
    held = traj[::20][:16]; yref = spec.step(held)
    ic = traj[:4]
    dtm = spec.dt
    for sname, conv in [("centered_fd", "centered"), ("upwind_fd", "upwind")]:
        fd = KSSolver(convection=conv, linear="fd")
        # calibration from fd attractor
        cal = attractor_states(fd.step, warm, 200, 50, stride=4)
        C, coh = transfer_correction(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
        A = log_multiplier(C, dtm)
        rhs_corr = KSSolver(convection=conv, linear="fd")
        rhs_corr.Lop = rhs_corr.Lop + A
        rhs_corr.coeffs = _etdrk4_coeffs(rhs_corr.Lop, rhs_corr.dt)
        variants = {"none": fd.step, "post_transfer": apply_correction(fd.step, C),
                    "rhs_transfer": rhs_corr.step}
        Co, _ = transfer_correction(fd.step, spec.step, held, lam_rel=1e-4, cap=5.0)
        variants["post_oracle"] = apply_correction(fd.step, Co)
        for mname, op in variants.items():
            r = rollout_eval(op, spec.step, ic, 200, band)
            row = dict(section="ks", scheme=sname, method=mname,
                       base_1step=relerr(fd.step(held), yref), corr_1step=relerr(op(held), yref),
                       roll200=r["roll"], logspec=r["logspec"], finite=r["finite"])
            rows.append(row); print(row, flush=True)
    return save_rows("ks", rows)


# ---------------- S6: 2D ----------------

def sec_twod():
    rows = []
    n = 64
    spec = AdvDiff2D(n=n, kind="spectral")
    rng = np.random.default_rng(3)
    def rand_states(B):
        u = rng.normal(size=(B, n, n))
        Uh = np.fft.fft2(u, axes=(-2, -1))
        kx = np.fft.fftfreq(n) * n
        KX, KY = np.meshgrid(kx, kx, indexing="ij")
        filt = np.exp(-(KX**2 + KY**2) / 80.0)
        return np.real(np.fft.ifft2(Uh * filt, axes=(-2, -1)))
    cal = rand_states(200)
    held = rand_states(32); yref = spec.step(held)
    def eval2d(op, u0, steps=20):
        uc, ur = u0.copy(), u0.copy()
        for _ in range(steps):
            uc = op(uc); ur = spec.step(ur)
        fin = bool(np.all(np.isfinite(uc)))
        if not fin: return float("nan"), float("nan"), False
        # radial spectrum log err, modes 4..20
        def radial(v):
            P = np.abs(np.fft.fft2(v, axes=(-2, -1)))**2
            kx = np.fft.fftfreq(n) * n; KX, KY = np.meshgrid(kx, kx, indexing="ij")
            R = np.sqrt(KX**2 + KY**2)
            out = []
            for r0 in range(4, 20):
                m = (R >= r0) & (R < r0 + 1)
                out.append(P[:, m].mean())
            return np.array(out)
        serr = float(np.mean(np.abs(np.log(radial(uc) + 1e-12) - np.log(radial(ur) + 1e-12))))
        return relerr(uc, ur), serr, True
    for sname in ("upwind", "centered"):
        fd = AdvDiff2D(n=n, kind=sname)
        C, coh = transfer_correction_2d(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
        variants = {"none": fd.step, "post_transfer2d": apply_correction_2d(fd.step, C)}
        Co, _ = transfer_correction_2d(fd.step, spec.step, held, lam_rel=1e-4, cap=5.0)
        variants["post_oracle2d"] = apply_correction_2d(fd.step, Co)
        for mname, op in variants.items():
            r, s, fin = eval2d(op, held[:4])
            row = dict(section="twod", scheme=sname, method=mname,
                       base_1step=relerr(fd.step(held), yref), corr_1step=relerr(op(held), yref),
                       roll20=r, logspec_radial=s, finite=fin)
            rows.append(row); print(row, flush=True)
    return save_rows("twod", rows)


# ---------------- S7: cost Pareto ----------------

def prolong(u, n_out):
    """FFT zero-pad prolongation (B,N)->(B,n_out)."""
    B, n = u.shape
    Uh = np.fft.rfft(u, axis=-1)
    out = np.zeros((B, n_out // 2 + 1), dtype=complex)
    m = min(Uh.shape[1], out.shape[1]); out[:, :m] = Uh[:, :m]
    return np.fft.irfft(out, n=n_out, axis=-1) * (n_out / n)


def time_op(op, u, reps=5):
    op(u); t = time.perf_counter()
    for _ in range(reps): op(u)
    return (time.perf_counter() - t) / reps * 1000


def sec_cost():
    rows = []
    nu = 0.04
    ref256 = BurgersSolver(n=256, nu=nu, convection="spectral")
    x256 = ref256.x
    u0_256 = (np.sin(x256 + 7) + 0.5 * np.sin(2 * x256 + 3))[None, :]
    warm = ref256.rollout(u0_256, 1, warmup=500)[-1]
    traj = ref256.rollout(warm, 200)[:, 0, :]
    held256 = traj[::20][:8]
    dtm = 1.5e-3 * 15
    # transform counts per macro-step (structural): spectral RK4: 4 RHS evals x15 substeps
    # x (rfft+2 irfft+... ) ~ 6 transforms/RHS = 360. FD: 0. FD+RHS: 2/RHS=120. FD+post: 2.
    configs = []
    for n in (32, 64, 128):
        spec_n = BurgersSolver(n=n, nu=nu, convection="spectral")
        configs.append((f"spectral_N{n}", spec_n.step, 360 * n * np.log2(n)))
        fd = BurgersSolver(n=n, nu=nu, convection="upwind")
        cal256 = None
        # calibration states at this N: sample analytic IC function on grid, warm with fd
        x_n = np.linspace(0, 2 * np.pi, n, endpoint=False)
        u0n = (np.sin(x_n + 1) + 0.5 * np.sin(2 * x_n + 2))[None, :]
        cal = attractor_states(fd.step, u0n, 400, 50, stride=4)
        spec_same = BurgersSolver(n=n, nu=nu, convection="spectral")
        C, _ = transfer_correction(fd.step, spec_same.step, cal, lam_rel=1e-3, cap=3.0)
        configs.append((f"fd_upwind_N{n}_post", apply_correction(fd.step, C), 2 * n * np.log2(n)))
        A = log_multiplier(C, dtm)
        configs.append((f"fd_upwind_N{n}_rhs",
                        CorrectedBurgers(n=n, nu=nu, convection="upwind", A=A).step,
                        120 * n * np.log2(n)))
    # reference outputs at 256
    yref256 = ref256.step(held256)
    band = (16, 40)
    for name, op, flops_note in configs:
        n = int(name.split("_N")[1].split("_")[0])
        # initial states: prolong held256 down by truncation (rfft slice)
        def restrict(u256):
            Uh = np.fft.rfft(u256, axis=-1)
            return np.fft.irfft(Uh[:, :n // 2 + 1], n=n, axis=-1) * (n / 256)
        u0n = restrict(held256)
        y_n = op(u0n)
        y256 = prolong(y_n, 256)
        e1 = relerr(y256, yref256)
        # rollout 50 steps at native N vs ref256 (compare prolonged)
        uc, ur = u0n.copy(), held256.copy()
        for _ in range(50):
            uc = op(uc); ur = ref256.step(ur)
        uc256 = prolong(uc, 256)
        fin = bool(np.all(np.isfinite(uc256)))
        e50 = relerr(uc256, ur) if fin else float("nan")
        ls = logspec_err(uc256, ur, band) if fin else float("nan")
        batch = np.repeat(u0n[:1], 16, axis=0)
        ms = time_op(op, batch, reps=3)
        row = dict(section="cost", config=name, n=n, err1_vs256=e1, err50_vs256=e50,
                   logspec50=ls, ms_per_macrostep_batch16=ms, finite=fin)
        rows.append(row); print(row, flush=True)
    # surrogate inference timing (batch16) + correction FFT pair
    for kind in ("cnn", "fno"):
        net = get_net(kind, "spectral", 0)
        op = op_of(net)
        u = np.repeat(held256[:1], 16, axis=0)[:, :128] if False else np.random.default_rng(0).normal(size=(16, 128)) * 0.1
        ms = time_op(op, u, reps=5)
        C1 = np.ones(65, dtype=complex)
        msc = time_op(apply_correction(lambda z: z, C1), u, reps=20)
        print(f"{kind} inference batch16: {ms:.2f} ms; FFT-pair correction: {msc:.3f} ms", flush=True)
        rows.append(dict(section="cost", config=f"{kind}_inference", n=128, err1_vs256=np.nan,
                         err50_vs256=np.nan, logspec50=np.nan, ms_per_macrostep_batch16=ms, finite=True))
        rows.append(dict(section="cost", config="correction_fft_pair", n=128, err1_vs256=np.nan,
                         err50_vs256=np.nan, logspec50=np.nan, ms_per_macrostep_batch16=msc, finite=True))
    return save_rows("cost", rows)


SECTIONS = dict(linear=sec_linear, burgers_fd=sec_burgers_fd, surrogates=sec_surrogates,
                ablations=sec_ablations, ks=sec_ks, twod=sec_twod, cost=sec_cost)


if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(SECTIONS.keys())
    for nm in names:
        print(f"===== {nm} =====", flush=True)
        t = time.time(); SECTIONS[nm](); print(f"[{nm} took {time.time()-t:.0f}s]", flush=True)
