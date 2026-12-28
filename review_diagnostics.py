"""Physical diagnostics, long-time statistics, forecast horizons, and
reference-convergence checks for the reviewer revision."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solvers import BurgersSolver, KSSolver, NavierStokes2D
from suite import get_net, surrogate_calib_states, save_rows, relerr
from models import op_of
from corrector import (transfer_correction, transfer_correction_2d,
                       apply_correction, apply_correction_2d, log_multiplier)

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def relerr_batch(a, b):
    """Per-sample relative L2 errors, shape (B,)."""
    return np.sqrt(np.mean((a - b) ** 2, axis=tuple(range(1, a.ndim)))) / (
        np.sqrt(np.mean(b ** 2, axis=tuple(range(1, b.ndim)))) + 1e-30)


# ---------------- 1D quantities ----------------

def one_d_fields(u, L, nu, kind, forcing=None, kphys=None):
    n = u.shape[-1]
    if kphys is None:
        k = 2 * np.pi * np.arange(n // 2 + 1) / L
        kphys = k
    uh = np.fft.rfft(u, axis=-1)
    ux = np.fft.irfft(1j * kphys * uh, n=n, axis=-1)
    uxx = np.fft.irfft(-(kphys ** 2) * uh, n=n, axis=-1)
    E = np.mean(u ** 2, axis=-1)
    grad = np.mean(ux ** 2, axis=-1)
    if kind == "burgers":
        diss = 2 * nu * grad
        inj = 2 * np.mean(u * forcing, axis=-1) if forcing is not None else 0.0
    else:  # KS
        diss = 2 * np.mean(uxx ** 2, axis=-1)
        inj = 2 * grad
    skew = np.mean(u ** 3, axis=-1) / (np.mean(u ** 2, axis=-1) ** 1.5 + 1e-30)
    return dict(E=E, diss=diss, inj=inj, grad=grad, skew=skew, ux=ux)


def energy_flux_1d(u, kind="burgers", L=2 * np.pi):
    """Cumulative nonlinear energy flux across mode k (full FFT, mean per state)."""
    B, N = u.shape
    U = np.fft.fft(u, axis=-1)
    mode = np.fft.fftfreq(N) * N
    U_k = 1j * (2 * np.pi * mode / L) * U
    ux = np.fft.ifft(U_k, axis=-1).real
    Nlh = np.fft.fft(u * ux, axis=-1)
    contrib = 2 * np.real(np.conj(U) * Nlh) / N ** 2  # (B,N)
    idx = np.abs(np.fft.fftfreq(N) * N).astype(int)
    kmax = N // 2
    flux = np.zeros((B, kmax))
    for k in range(1, kmax + 1):
        flux[:, k - 1] = np.sum(contrib[:, idx <= k], axis=-1)
    return flux.mean(axis=0)


def phase_velocity_1d(traj, L, dtm, modes=(1, 2, 3)):
    """Phase velocity from temporal cross-spectrum of Fourier modes."""
    # traj: (T, B, N)
    U = np.fft.rfft(traj, axis=-1)
    n = traj.shape[-1]
    kphys = 2 * np.pi * np.arange(n // 2 + 1) / L
    out = {}
    for k in modes:
        cs = np.mean(np.conj(U[:-1, :, k]) * U[1:, :, k])
        om = -np.angle(cs) / dtm
        out[k] = float(om / max(kphys[k], 1e-30))
    return out


def rollout_diagnostics_1d(op, ref_step, ics, steps, L, nu, kind, forcing=None,
                           threshold=0.1, dtm=1.0):
    """Roll out operator and reference, return trajectories + metrics."""
    B = ics.shape[0]
    uc = ics.copy(); ur = ics.copy()
    traj_c = [uc.copy()]; traj_r = [ur.copy()]
    errs = []
    for t in range(steps):
        uc = op(uc); ur = ref_step(ur)
        traj_c.append(uc.copy()); traj_r.append(ur.copy())
        if np.all(np.isfinite(uc)):
            e = relerr_batch(uc, ur)
            errs.append(float(np.mean(e)))
        else:
            errs.append(float("nan"))
    traj_c = np.array(traj_c); traj_r = np.array(traj_r)
    errs = np.array(errs)
    hor = steps
    if np.all(np.isfinite(errs)):
        idx = np.where(errs > threshold)[0]
        if len(idx):
            hor = int(idx[0] + 1)
    else:
        bad = np.where(~np.isfinite(errs))[0]
        hor = int(bad[0] + 1) if len(bad) else steps
    stock = {}
    if np.all(np.isfinite(traj_c)):
        f_c = one_d_fields(traj_c, L, nu, kind, forcing=forcing)
        f_r = one_d_fields(traj_r, L, nu, kind, forcing=forcing)
        # finite-difference balances
        dE_c = (f_c["E"][1:] - f_c["E"][:-1]) / dtm
        dE_r = (f_r["E"][1:] - f_r["E"][:-1]) / dtm
        if kind == "burgers":
            bal_c = -f_c["diss"][:-1] + f_c["inj"][:-1]
            bal_r = -f_r["diss"][:-1] + f_r["inj"][:-1]
        else:
            bal_c = f_c["inj"][:-1] - f_c["diss"][:-1]
            bal_r = f_r["inj"][:-1] - f_r["diss"][:-1]
        res_c = np.sqrt(np.mean((dE_c - bal_c) ** 2)) / (np.sqrt(np.mean(bal_c ** 2)) + 1e-30)
        res_r = np.sqrt(np.mean((dE_r - bal_r) ** 2)) / (np.sqrt(np.mean(bal_r ** 2)) + 1e-30)
        pv_c = phase_velocity_1d(traj_c, L, dtm)
        pv_r = phase_velocity_1d(traj_r, L, dtm)
        station_c = {k: (float(np.mean(v)), float(np.std(v))) for k, v in f_c.items()
                     if k in ("E", "diss", "grad", "skew")}
        station_r = {k: (float(np.mean(v)), float(np.std(v))) for k, v in f_r.items()
                     if k in ("E", "diss", "grad", "skew")}
        flux_c = energy_flux_1d(traj_c[-1], kind=kind, L=L)
        flux_r = energy_flux_1d(traj_r[-1], kind=kind, L=L)
        stock = dict(station_c=station_c, station_r=station_r, res_c=res_c, res_r=res_r,
                     pv_c=pv_c, pv_r=pv_r, flux_c=flux_c, flux_r=flux_r)
    return dict(traj_c=traj_c, traj_r=traj_r, errs=errs, horizon=hor, **stock)


def summarize_1d(system, method, run, L, nu, kind, forcing=None):
    """Build a summary row from a run."""
    row = dict(system=system, method=method,
               mean_E=np.nan, std_E=np.nan, mean_diss=np.nan, std_diss=np.nan,
               mean_grad=np.nan, std_grad=np.nan, skew=np.nan,
               phase_speed_k1=np.nan, phase_speed_k2=np.nan, phase_speed_k3=np.nan,
               conservation_residual=np.nan, horizon_0p1=run["horizon"],
               final_rel_error=float(run["errs"][-1]) if len(run["errs"]) else np.nan,
               finite=bool(np.all(np.isfinite(run["traj_c"]))))
    if "station_c" in run:
        sc = run["station_c"]; sr = run["station_r"]
        row.update(mean_E=sc["E"][0], std_E=sc["E"][1],
                   mean_diss=sc["diss"][0], std_diss=sc["diss"][1],
                   mean_grad=sc["grad"][0], std_grad=sc["grad"][1],
                   skew=sc["skew"][0], conservation_residual=run["res_c"],
                   phase_speed_k1=run["pv_c"][1], phase_speed_k2=run["pv_c"][2],
                   phase_speed_k3=run["pv_c"][3])
        row["ref_mean_E"] = sr["E"][0]
        row["ref_mean_diss"] = sr["diss"][0]
        row["ref_conservation_residual"] = run["res_r"]
        row["ref_phase_speed_k1"] = run["pv_r"][1]
    return row


# ---------------- 2D NS quantities ----------------

def ns_fields(w, nu, drag, f):
    n = w.shape[-1]
    k = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    K2s = np.where(K2 == 0, 1.0, K2)
    Wh = np.fft.fft2(w, axes=(-2, -1))
    psi = np.where(K2 > 0, -Wh / K2s, 0.0)
    uh = -1j * KY * psi
    vh = 1j * KX * psi
    u = np.real(np.fft.ifft2(uh, axes=(-2, -1)))
    v = np.real(np.fft.ifft2(vh, axes=(-2, -1)))
    wx_h = 1j * KX * Wh
    wy_h = 1j * KY * Wh
    wpx = np.real(np.fft.ifft2(wx_h, axes=(-2, -1)))
    wpy = np.real(np.fft.ifft2(wy_h, axes=(-2, -1)))
    K = 0.5 * np.mean(u ** 2 + v ** 2, axis=(-2, -1))
    Om = 0.5 * np.mean(w ** 2, axis=(-2, -1))
    P = 0.5 * np.mean(wpx ** 2 + wpy ** 2, axis=(-2, -1))
    dissK = 2 * nu * Om
    dissOm = 2 * nu * P
    injOm = np.mean(w * f, axis=(-2, -1))
    # forcing velocity from streamfunction
    fh = np.fft.fft2(f)
    psi_f = np.where(K2 > 0, -fh / K2s, 0.0)
    fuh = -1j * KY * psi_f
    fvh = 1j * KX * psi_f
    fu = np.real(np.fft.ifft2(fuh, axes=(-2, -1)))
    fv = np.real(np.fft.ifft2(fvh, axes=(-2, -1)))
    power = np.mean(u * fu + v * fv, axis=(-2, -1))
    return dict(K=K, Om=Om, P=P, dissK=dissK, dissOm=dissOm,
                injOm=injOm, power=power, u=u, v=v, ux=None)


def ns_flux(w):
    """Radial cumulative energy and enstrophy flux profiles (averaged per state)."""
    B, n, _ = w.shape
    k = np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    K2 = KX ** 2 + KY ** 2
    K2s = np.where(K2 == 0, 1.0, K2)
    R = np.sqrt(K2)
    Wh = np.fft.fft2(w, axes=(-2, -1))
    psi = np.where(K2 > 0, -Wh / K2s, 0.0)
    uh = -1j * KY * psi; vh = 1j * KX * psi
    u = np.real(np.fft.ifft2(uh, axes=(-2, -1)))
    v = np.real(np.fft.ifft2(vh, axes=(-2, -1)))
    ux = np.real(np.fft.ifft2(1j * KX * uh, axes=(-2, -1)))
    uy = np.real(np.fft.ifft2(1j * KY * uh, axes=(-2, -1)))
    vx = np.real(np.fft.ifft2(1j * KX * vh, axes=(-2, -1)))
    vy = np.real(np.fft.ifft2(1j * KY * vh, axes=(-2, -1)))
    # enstrophy flux from vorticity equation
    NLw = u * np.real(np.fft.ifft2(1j * KX * Wh, axes=(-2, -1))) + \
          v * np.real(np.fft.ifft2(1j * KY * Wh, axes=(-2, -1)))
    Nlwh = np.fft.fft2(NLw, axes=(-2, -1))
    contrib_w = 2 * np.real(np.conj(Wh) * Nlwh) / n ** 4
    # energy flux from projected velocity nonlinearity
    Nu = u * ux + v * uy
    Nv = u * vx + v * vy
    Nuh = np.fft.fft2(Nu, axes=(-2, -1))
    Nvh = np.fft.fft2(Nv, axes=(-2, -1))
    # pressure projection eliminates compressive part
    dot = KX * Nuh + KY * Nvh
    Puh = Nuh - KX * dot / K2s
    Pvh = Nvh - KY * dot / K2s
    Puh = np.where(K2 > 0, Puh, 0.0); Pvh = np.where(K2 > 0, Pvh, 0.0)
    contrib_u = 2 * np.real(np.conj(uh) * Puh + np.conj(vh) * Pvh) / n ** 4
    rmax = n // 2
    fw = np.zeros((B, rmax)); fu = np.zeros((B, rmax))
    for rr in range(1, rmax + 1):
        mask = R <= rr
        fw[:, rr - 1] = np.sum(contrib_w[:, mask], axis=-1)
        fu[:, rr - 1] = np.sum(contrib_u[:, mask], axis=-1)
    return fu.mean(axis=0), fw.mean(axis=0)


def main():
    rows = []
    flux_rows = []
    conv_rows = []
    t0 = time.time()

    # ================= Burgers diagnostics =================
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    fd = BurgersSolver(n=n, nu=nu, convection="upwind")
    # reference calibration states and held ICs
    u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
    traj = spec.rollout(u0, 300, warmup=800)[:, 0, :]
    cal = traj[100:300:4][:50]
    ics = np.concatenate([spec.rollout(
        (np.sin(spec.x + 7 + s) + 0.5 * np.sin(2 * spec.x + 3 + s))[None, :],
        1, warmup=800)[-1] for s in range(4)])
    C, _ = transfer_correction(fd.step, spec.step, cal, lam_rel=1e-3, cap=3.0)
    ops = {
        "none": fd.step,
        "post_ref": apply_correction(fd.step, C),
    }
    # RHS corrected variant
    from rhs_correction_test import CorrectedBurgers
    dtm_b = 1.5e-3 * 15
    A = log_multiplier(C, dtm_b)
    ops["rhs_ref"] = CorrectedBurgers(n=n, nu=nu, convection="upwind", A=A).step
    max_steps = 300
    dtm_b = 1.5e-3 * 15
    ts_clean = []
    for mname, op in [("reference", spec.step)] + list(ops.items()):
        run = rollout_diagnostics_1d(op, spec.step, ics, max_steps, 2 * np.pi, nu,
                                     "burgers", forcing=spec.f, dtm=dtm_b)
        fts = one_d_fields(run["traj_c"], 2 * np.pi, nu, "burgers", forcing=spec.f)
        for t in range(len(fts["E"])):
            ts_clean.append(dict(system="burgers", method=mname, step=t,
                                 mean_E=float(np.mean(fts["E"][t])),
                                 mean_diss=float(np.mean(fts["diss"][t])),
                                 mean_grad=float(np.mean(fts["grad"][t])),
                                 rel_error=(float(run["errs"][t - 1]) if t > 0 else 0.0)))
        if mname in ("reference", "post_ref", "none"):
            flux = run.get("flux_c")
            if flux is not None:
                for k in range(1, min(len(flux), 48) + 1):
                    flux_rows.append(dict(system="burgers", method=mname, k=k,
                                          flux=float(flux[k - 1])))
        row = summarize_1d("burgers_upwind", mname, run, 2 * np.pi, nu, "burgers",
                           forcing=spec.f)
        rows.append(row)
        print("Burgers", mname, {k: row[k] for k in ("mean_E", "mean_diss",
              "conservation_residual", "horizon_0p1", "final_rel_error")}, flush=True)

    # ================= KS diagnostics =================
    ks_spec = KSSolver(convection="spectral", linear="spectral")
    ks_fd = KSSolver(convection="upwind", linear="fd")
    ks_u0 = (np.cos(ks_spec.x) + 0.4 * np.sin(2 * ks_spec.x + 1.1))[None, :]
    ks_traj = ks_spec.rollout(ks_u0, 300, warmup=400)[:, 0, :]
    ks_cal = ks_traj[100:300:4][:50]
    ks_ics = np.concatenate([ks_spec.rollout(
        (np.cos(ks_spec.x + 0.5 * s) + 0.3 * np.sin(2 * ks_spec.x + 0.9 * s))[None, :],
        1, warmup=400)[-1] for s in range(4)])
    Ck, _ = transfer_correction(ks_fd.step, ks_spec.step, ks_cal, lam_rel=1e-3, cap=3.0)
    ks_ops = {"none": ks_fd.step, "post_ref": apply_correction(ks_fd.step, Ck)}
    for mname, op in [("reference", ks_spec.step)] + list(ks_ops.items()):
        run = rollout_diagnostics_1d(op, ks_spec.step, ks_ics, 300, ks_spec.L, 0.0,
                                     "ks", forcing=None, dtm=ks_spec.dt)
        row = summarize_1d("ks_upwind", mname, run, ks_spec.L, 0.0, "ks")
        row["horizon_0p1"] = run["horizon"]
        rows.append(row)
        print("KS", mname, {k: row[k] for k in ("mean_E", "mean_diss",
              "conservation_residual", "horizon_0p1", "final_rel_error")}, flush=True)
        if mname in ("reference", "none", "post_ref") and "flux_c" in run:
            flux = run["flux_c"]
            # KS rfft band modes 1..63
            for k in range(1, min(len(flux), 64) + 1):
                flux_rows.append(dict(system="ks", method=mname, k=k,
                                      flux=float(flux[k - 1])))
        fts = one_d_fields(run["traj_c"], ks_spec.L, 0.0, "ks")
        for t in range(len(fts["E"])):
            ts_clean.append(dict(system="ks", method=mname, step=t,
                                 mean_E=float(np.mean(fts["E"][t])),
                                 mean_diss=float(np.mean(fts["diss"][t])),
                                 mean_grad=float(np.mean(fts["grad"][t])),
                                 rel_error=(float(run["errs"][t - 1]) if t > 0 else 0.0)))

    # ================= 2D NS diagnostics =================
    ns_spec = NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                             kind="spectral", drag=0.2)
    rng = np.random.default_rng(0)
    n2 = 32
    kk = np.fft.fftfreq(n2, d=1.0 / n2)
    KX, KY = np.meshgrid(kk, kk, indexing="ij")
    kk2 = np.sqrt(KX ** 2 + KY ** 2)
    mask = ((kk2 >= 1) & (kk2 <= 4)).astype(float)

    def ns_ic(batch):
        out = []
        for _ in range(batch):
            Wh = (rng.normal(size=(n2, n2)) + 1j * rng.normal(size=(n2, n2))) * mask
            Wh = Wh / max(np.sqrt(np.mean(np.abs(Wh) ** 2)), 1e-12) * 0.8
            out.append(np.real(np.fft.ifft2(Wh)))
        return np.array(out)

    w = ns_ic(1)
    for _ in range(600):
        w = ns_spec.step(w)
    cal2 = []
    for i in range(400):
        w = ns_spec.step(w)
        if i % 4 == 0:
            cal2.append(w[0].copy())
    cal2 = np.array(cal2[:100])
    ics2 = ns_ic(4)
    for _ in range(300):
        ics2 = ns_spec.step(ics2)

    ns_ops = {"reference": ns_spec.step}
    for scheme in ("upwind", "centered"):
        fdn = NavierStokes2D(n=32, nu=0.02, dt_step=0.05, sub=10,
                             kind=scheme, drag=0.2)
        Cn, _ = transfer_correction_2d(fdn.step, ns_spec.step, cal2,
                                       lam_rel=1e-3, cap=3.0)
        alpha = 0.5 if scheme == "upwind" else 1.0
        Ca = 1.0 + alpha * (Cn - 1.0)
        ns_ops[f"fd_{scheme}_none"] = fdn.step
        ns_ops[f"fd_{scheme}_a{alpha:g}"] = apply_correction_2d(fdn.step, Ca)

    steps_ns = 120
    for label, op in ns_ops.items():
        uc = ics2.copy(); ur = ics2.copy()
        tc = [uc.copy()]; tr = [ur.copy()]
        errs = []
        for t in range(steps_ns):
            uc = op(uc); ur = ns_spec.step(ur)
            tc.append(uc.copy()); tr.append(ur.copy())
            if np.all(np.isfinite(uc)):
                errs.append(float(np.mean(relerr_batch(uc, ur))))
            else:
                errs.append(float("nan"))
        tc = np.array(tc); tr = np.array(tr)
        errs = np.array(errs)
        finite = bool(np.all(np.isfinite(tc)))
        hor = steps_ns
        if finite:
            idx = np.where(errs > 0.1)[0]
            if len(idx):
                hor = int(idx[0] + 1)
        else:
            hor = int(np.where(~np.isfinite(errs))[0][0] + 1)
        row = dict(system="ns2d", method=label,
                   mean_E=np.nan, std_E=np.nan, mean_diss=np.nan,
                   std_diss=np.nan, mean_grad=np.nan, std_grad=np.nan,
                   skew=np.nan, phase_speed_k1=np.nan,
                   phase_speed_k2=np.nan, phase_speed_k3=np.nan,
                   conservation_residual=np.nan,
                   horizon_0p1=hor,
                   final_rel_error=float(errs[-1]), finite=finite)
        if finite:
            fc = ns_fields(tc, 0.02, 0.2, ns_spec.f)
            fr = ns_fields(tr, 0.02, 0.2, ns_spec.f)
            dK_c = (fc["K"][1:] - fc["K"][:-1]) / 0.05
            balK_c = -fc["dissK"][:-1] - 2 * 0.2 * fc["K"][:-1] + fc["power"][:-1]
            dOm_c = (fc["Om"][1:] - fc["Om"][:-1]) / 0.05
            balOm_c = -fc["dissOm"][:-1] - 2 * 0.2 * fc["Om"][:-1] + fc["injOm"][:-1]
            dK_r = (fr["K"][1:] - fr["K"][:-1]) / 0.05
            balK_r = -fr["dissK"][:-1] - 2 * 0.2 * fr["K"][:-1] + fr["power"][:-1]
            dOm_r = (fr["Om"][1:] - fr["Om"][:-1]) / 0.05
            balOm_r = -fr["dissOm"][:-1] - 2 * 0.2 * fr["Om"][:-1] + fr["injOm"][:-1]
            res_c = 0.5 * (np.sqrt(np.mean((dK_c - balK_c) ** 2)) /
                           (np.sqrt(np.mean(balK_c ** 2)) + 1e-30) +
                           np.sqrt(np.mean((dOm_c - balOm_c) ** 2)) /
                           (np.sqrt(np.mean(balOm_c ** 2)) + 1e-30))
            res_r = 0.5 * (np.sqrt(np.mean((dK_r - balK_r) ** 2)) /
                           (np.sqrt(np.mean(balK_r ** 2)) + 1e-30) +
                           np.sqrt(np.mean((dOm_r - balOm_r) ** 2)) /
                           (np.sqrt(np.mean(balOm_r ** 2)) + 1e-30))
            row.update(mean_E=float(np.mean(fc["K"])), std_E=float(np.std(fc["K"])),
                       mean_diss=float(np.mean(fc["dissK"])),
                       std_diss=float(np.std(fc["dissK"])),
                       mean_grad=float(np.mean(fc["Om"])),
                       std_grad=float(np.std(fc["Om"])),
                       conservation_residual=float(res_c),
                       ref_mean_E=float(np.mean(fr["K"])),
                       ref_mean_diss=float(np.mean(fr["dissK"])),
                       ref_mean_grad=float(np.mean(fr["Om"])),
                       ref_conservation_residual=float(res_r))
            if label in ("reference", "fd_upwind_none", "fd_upwind_a0.5",
                         "fd_centered_none", "fd_centered_a1"):
                fu, fw = ns_flux(tc[-1])
                fur, fwr = ns_flux(tr[-1])
                for rr in range(1, 9):
                    flux_rows.append(dict(system="ns2d", method=label, k=rr,
                                          flux=float(fw[rr - 1]),
                                          energy_flux=float(fu[rr - 1])))
                    if label == "reference":
                        flux_rows.append(dict(system="ns2d_ref", method="reference",
                                              k=rr, flux=float(fwr[rr - 1]),
                                              energy_flux=float(fur[rr - 1])))
        rows.append(row)
        print("NS", label, {k: row[k] for k in ("mean_E", "mean_grad",
              "conservation_residual", "horizon_0p1", "final_rel_error", "finite")},
              flush=True)
        # timeseries for first 120 steps
        if label in ("reference", "fd_upwind_none", "fd_upwind_a0.5",
                     "fd_centered_none", "fd_centered_a1"):
            fts = ns_fields(tc, 0.02, 0.2, ns_spec.f)
            for t in range(len(fts["K"])):
                ts_clean.append(dict(system="ns2d", method=label, step=t,
                                     mean_E=float(np.mean(fts["K"][t])),
                                     mean_diss=float(np.mean(fts["dissK"][t])),
                                     mean_grad=float(np.mean(fts["Om"][t])),
                                     rel_error=(float(errs[t - 1]) if t > 0 else 0.0)))

    # ================= perturbation growth =================
    # Twin trajectories under the reference, relative perturbation 1e-6.
    pert_rows = []
    for sysname, step_fn, ic, steps in [
        ("burgers", spec.step, ics[:1], 300),
        ("ks", ks_spec.step, ks_ics[:1], 300),
        ("ns2d", ns_spec.step, ics2[:1], 120),
    ]:
        rms = np.sqrt(np.mean(ic ** 2))
        rngp = np.random.default_rng(99)
        dp = rngp.normal(size=ic.shape) / np.sqrt(np.prod(ic.shape[1:]))
        dp = dp / (np.sqrt(np.mean(dp ** 2)) + 1e-30) * (1e-6 * rms)
        a = ic.copy(); b = ic + dp
        for t in range(steps):
            a = step_fn(a); b = step_fn(b)
            growth = float(np.sqrt(np.mean((b - a) ** 2)) / (1e-6 * rms + 1e-30))
            pert_rows.append(dict(system=sysname, step=t + 1, growth=growth))
    print("perturbation rows", len(pert_rows), flush=True)

    # ================= reference convergence =================
    # Burgers: N=128 vs N=256 one-step, dt vs dt/2
    u128 = cal[:8]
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
    ref128 = BurgersSolver(n=128, nu=nu, convection="spectral")
    ref256 = BurgersSolver(n=256, nu=nu, convection="spectral")
    ref128_fine = BurgersSolver(n=128, nu=nu, convection="spectral", dt=0.75e-3, m_sub=30)
    y128 = ref128.step(u128)
    y256 = restrict_1d(ref256.step(prolong_1d(u128, 256)), 128)
    y128fine = ref128_fine.step(u128)
    conv_rows.append(dict(system="burgers", comparison="N128_vs_N256_one_step",
                          metric="relative_diff", value=relerr(y256, y128)))
    conv_rows.append(dict(system="burgers", comparison="dt_vs_dt_half_one_step",
                          metric="relative_diff", value=relerr(y128fine, y128)))
    # Long-time stat convergence (100-step trajectory from held IC, N=256 vs 128)
    traj256 = []
    traj128 = []
    a = u128.copy(); b = prolong_1d(u128, 256)
    for _ in range(100):
        a = ref128.step(a); b = ref256.step(b)
        traj128.append(a.copy()); traj256.append(restrict_1d(b, 128))
    traj128 = np.array(traj128); traj256 = np.array(traj256)
    f128 = one_d_fields(traj128, 2 * np.pi, nu, "burgers", forcing=ref128.f)
    f256 = one_d_fields(traj256, 2 * np.pi, nu, "burgers", forcing=ref128.f)
    conv_rows.append(dict(system="burgers", comparison="N128_vs_N256_100step_E",
                          metric="rel_diff_mean_E",
                          value=float(abs(f128["E"].mean() - f256["E"].mean()) /
                                      (abs(f256["E"].mean()) + 1e-30))))
    conv_rows.append(dict(system="burgers", comparison="N128_vs_N256_100step_diss",
                          metric="rel_diff_mean_diss",
                          value=float(abs(f128["diss"].mean() - f256["diss"].mean()) /
                                      (abs(f256["diss"].mean()) + 1e-30))))

    # KS: N=128 vs N=192 one-step and dt vs dt/2
    ks_s128 = KSSolver(n=128, L=22.0, dt=0.05, convection="spectral", linear="spectral")
    ks_s192 = KSSolver(n=192, L=22.0, dt=0.05, convection="spectral", linear="spectral")
    ks_fine = KSSolver(n=128, L=22.0, dt=0.025, convection="spectral", linear="spectral")
    uks = ks_cal[:8]
    yk128 = ks_s128.step(uks)
    yk192 = restrict_1d(ks_s192.step(prolong_1d(uks, 192)), 128)
    ykfine = ks_fine.step(ks_fine.step(uks))
    conv_rows.append(dict(system="ks", comparison="N128_vs_N192_one_step",
                          metric="relative_diff", value=relerr(yk192, yk128)))
    conv_rows.append(dict(system="ks", comparison="dt_vs_dt_half_one_step",
                          metric="relative_diff", value=relerr(ykfine, yk128)))
    # KS 100-step stats convergence
    a = uks.copy(); b = prolong_1d(uks, 192)
    tr128, tr192 = [], []
    for _ in range(100):
        a = ks_s128.step(a); b = ks_s192.step(b)
        tr128.append(a.copy()); tr192.append(restrict_1d(b, 128))
    tr128 = np.array(tr128); tr192 = np.array(tr192)
    fk128 = one_d_fields(tr128, 22.0, 0.0, "ks")
    fk192 = one_d_fields(tr192, 22.0, 0.0, "ks")
    conv_rows.append(dict(system="ks", comparison="N128_vs_N192_100step_E",
                          metric="rel_diff_mean_E",
                          value=float(abs(fk128["E"].mean() - fk192["E"].mean()) /
                                      (abs(fk192["E"].mean()) + 1e-30))))
    conv_rows.append(dict(system="ks", comparison="N128_vs_N192_100step_diss",
                          metric="rel_diff_mean_diss",
                          value=float(abs(fk128["diss"].mean() - fk192["diss"].mean()) /
                                      (abs(fk192["diss"].mean()) + 1e-30))))

    # NS: N=32 vs N=48 one-step (embed low modes), structure factor
    w32 = cal2[:4]
    def prolong_2d(w, n_out):
        B, n_in, _ = w.shape
        Wh = np.fft.fft2(w, axes=(-2, -1))
        out = np.zeros((B, n_out, n_out), dtype=complex)
        # place low-frequency modes in standard fft ordering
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
    ns48 = NavierStokes2D(n=48, nu=0.02, dt_step=0.05, sub=10,
                          kind="spectral", drag=0.2)
    ns32_fine = NavierStokes2D(n=32, nu=0.02, dt_step=0.025, sub=5,
                               kind="spectral", drag=0.2)
    yn32 = ns_spec.step(w32)
    yn48 = restrict_2d(ns48.step(prolong_2d(w32, 48)), 32)
    yn32fine = ns32_fine.step(ns32_fine.step(w32))
    conv_rows.append(dict(system="ns2d", comparison="N32_vs_N48_one_step",
                          metric="relative_diff", value=relerr(yn48, yn32)))
    conv_rows.append(dict(system="ns2d", comparison="dt_vs_dt_half_one_step",
                          metric="relative_diff", value=relerr(yn32fine, yn32)))

    save_rows("diagnostics_stats", rows)
    save_rows("diagnostics_timeseries", ts_clean)
    save_rows("diagnostics_flux", flux_rows)
    save_rows("diagnostics_perturbation", pert_rows)
    save_rows("reference_convergence", conv_rows)
    print(f"diagnostics took {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
