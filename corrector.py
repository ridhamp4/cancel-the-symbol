"""Scheme-agnostic Fourier-symbol corrector.

Idea (extension of arXiv:2610.09255, which only *measures* provenance):
any one-step operator -- a cheap finite-difference solver, or a neural
surrogate trained on an unknown solver -- has an empirical Fourier symbol
G_meas(k) obtainable by black-box probing (one forward pass per mode).
If the *exact* symbol G_exact(k) of the underlying PDE is known
(analytically, from the physics -- not from the scheme), the provenance
error can be cancelled, mode by mode, with a regularised inverse filter

    C(k) = conj(G_meas) * G_exact / (|G_meas|^2 + lam)      (Wiener form)
    u_corr = IFFT[ C(k) * FFT[op(u)] ]

No scheme identification is needed: the probe sees whatever operator is
actually deployed.  Cost of correction = one FFT pair per step, vs. the
operator itself.  lam and a gain cap keep modes where G_meas ~ 0
(upwind Nyquist, surrogate spectral bias) from being blown up.

For nonlinear PDEs G_meas is the diagonal (same-mode) Jacobian response
averaged over base states sampled from the deployed operator's own
distribution (frozen-coefficient / von Neumann viewpoint), and
G_exact is the linearised exact symbol (diffusion + advection by the
mean state).  The corrector then removes the *linear* (dissipative /
dispersive) part of the provenance error; mode-coupling error is left
to the base operator and is measured, not assumed away.
"""
import numpy as np


def probe_symbol(op, n, eps=1e-2, base_states=None):
    """Empirical diagonal Fourier symbol of a batched operator op.

    op: (B, n) -> (B, n).  base_states: optional states to linearise
    around (nonlinear case); averaged.  Returns rfft-indexed G[k].
    Note: for an affine operator op(0)!=0 the subtraction removes it.
    """
    x = np.arange(n)
    if base_states is None:
        base_states = [np.zeros(n)]
    acc = np.zeros(n // 2 + 1, dtype=complex)
    for u0 in base_states:
        u0 = np.asarray(u0, dtype=float)
        out0 = op(u0[None, :])[0]
        for k in range(1, n // 2):
            probe = u0 + eps * np.cos(2 * np.pi * k * x / n)
            out = op(probe[None, :])[0] - out0
            acc[k] += np.fft.rfft(out)[k] / (eps * n / 2)
    G = acc / len(base_states)
    G[0] = 1.0
    if n % 2 == 0:
        G[n // 2] = 1.0
    return G


def probe_symbols_per_base(op, n, base_states, eps=1e-2):
    """(B, K) array: diagonal symbol of op linearised around each base state."""
    x = np.arange(n)
    out = np.zeros((len(base_states), n // 2 + 1), dtype=complex)
    for bi, u0 in enumerate(base_states):
        u0 = np.asarray(u0, dtype=float)
        out0 = op(u0[None, :])[0]
        for k in range(1, n // 2):
            probe = u0 + eps * np.cos(2 * np.pi * k * x / n)
            o = op(probe[None, :])[0] - out0
            out[bi, k] = np.fft.rfft(o)[k] / (eps * n / 2)
        out[bi, 0] = 1.0
        if n % 2 == 0:
            out[bi, n // 2] = 1.0
    return out


def ensemble_wiener(G_meas, G_tgt, lam_rel=1e-3, cap=8.0, smooth=1,
                    gate_rel=1e-2, coh_power=2):
    """Least-squares diagonal correction over an ensemble of base states.

    G_meas, G_tgt: (B, K) per-base diagonal symbols (same bases, same probes).
    Per mode C = sum_b conj(Gm_b) Gt_b / (sum_b |Gm_b|^2 + lam).
    This (unlike ratio-of-averages) is correct when each base state's
    response carries a different phase.

    Gating: C is shrunk toward 1 by w(k) = coh(k)^p * den_t/(den_t+gate),
    where coh is the ensemble coherence between measured and target
    responses.  Modes that are diffusion-dead in the target, or whose
    response is base-state-incoherent (off-diagonal physics), get w~0
    and are left alone rather than amplified."""
    Gm = np.asarray(G_meas); Gt = np.asarray(G_tgt)
    num = np.sum(np.conj(Gm) * Gt, axis=0)
    den_m = np.sum(np.abs(Gm) ** 2, axis=0)
    den_t = np.sum(np.abs(Gt) ** 2, axis=0)
    lam = lam_rel * den_t  # per-mode shrinkage toward C=1 (never toward 0)
    C = (num + lam) / (den_m + lam)
    if smooth > 1:
        C = _smooth_polar(C, smooth)
    coh = np.abs(num) / np.sqrt(np.maximum(den_m * den_t, 1e-300))
    coh = np.clip(coh, 0.0, 1.0)
    gate = gate_rel * max(np.max(den_t), 1e-30)
    w = (coh ** coh_power) * (den_t / (den_t + gate))
    C = 1.0 + w * (C - 1.0)
    mag = np.abs(C)
    C = np.where(mag > cap, C * (cap / np.maximum(mag, 1e-30)), C)
    C[0] = 1.0
    return C


def _smooth_polar(C, window=5):
    pad = window // 2
    logmag = np.log(np.abs(C) + 1e-30)
    phase = np.unwrap(np.angle(C))
    ker = np.ones(window) / window
    lm = np.convolve(np.pad(logmag, pad, mode="edge"), ker, mode="valid")[: len(C)]
    ph = np.convolve(np.pad(phase, pad, mode="edge"), ker, mode="valid")[: len(C)]
    out = np.exp(lm + 1j * ph)
    out[0] = C[0]
    return out


def smooth_complex(C, window=5):
    """Circular moving-average smoothing of a correction spectrum (k>=0)."""
    if window <= 1:
        return C
    pad = window // 2
    Cp = np.pad(C, pad, mode="edge")
    kernel = np.ones(window) / window
    real = np.convolve(Cp.real, kernel, mode="valid")
    imag = np.convolve(Cp.imag, kernel, mode="valid")
    out = real + 1j * imag
    out[0] = C[0]
    return out[: len(C)]


def wiener_correction(G_meas, G_exact, lam_rel=1e-3, cap=8.0, smooth=1):
    """Regularised inverse-symbol correction C(k), rfft indexing."""
    lam = lam_rel * np.abs(G_exact) ** 2  # per-mode shrinkage toward C=1
    C = (np.conj(G_meas) * G_exact + lam) / (np.abs(G_meas) ** 2 + lam)
    if smooth > 1:
        C = _smooth_polar(C, smooth)
    mag = np.abs(C)
    over = mag > cap
    C = np.where(over, C * (cap / np.maximum(mag, 1e-30)), C)
    C[0] = 1.0
    return C


def transfer_correction(op, ref, states, lam_rel=1e-3, cap=3.0, coh_min=0.5,
                        gain_only=False, smooth=1, phase_only=False,
                        ridge=True, gate=True, use_cap=True,
                        energy_rel=1e-12, return_components=False):
    """Distribution-regression (statistical transfer function) corrector.

    Fits, per Fourier mode, the complex LS multiplier mapping op's output
    spectrum to ref's output spectrum over *real* states:
        C(k) = (sum conj(Yop)Yref + lam) / (sum |Yop|^2 + lam),
    lam per-mode (lam_rel * sum|Yref|^2) shrinking toward C=1, further
    shrunk by per-mode coherence coh(k) between the two outputs.

    Dead-mode convention: a mode is active only if its calibration energy is
    at least ``energy_rel`` times the largest modal energy.  If the operator
    is inactive the mode is left at C=1 (missing content cannot be restored);
    if only the reference is inactive, C=0 (suppress spurious operator
    content); if both are inactive, C=1.  This also defines all zero-denominator
    cases so coherence never divides by zero.
    """
    Yo = np.fft.rfft(op(states), axis=-1)
    Yr = np.fft.rfft(ref(states), axis=-1)
    num = np.sum(np.conj(Yo) * Yr, axis=0)
    den_o = np.sum(np.abs(Yo) ** 2, axis=0)
    den_r = np.sum(np.abs(Yr) ** 2, axis=0)
    e_floor = max(1e-30, energy_rel * max(float(den_o.max()), float(den_r.max())))
    active_o = den_o >= e_floor
    active_r = den_r >= e_floor
    lam = lam_rel * den_r if ridge else np.zeros_like(den_r)
    C_ls = (num + lam) / (den_o + lam + 1e-300)
    coh = np.abs(num) / np.sqrt(np.maximum(den_o * den_r, 1e-300))
    coh = np.where(active_o & active_r, coh, 0.0)
    if gate:
        w = np.clip((coh - coh_min) / max(1.0 - coh_min, 1e-9), 0, 1)
    else:
        w = np.ones_like(coh)
    C = 1.0 + w * (C_ls - 1.0)
    if smooth > 1:
        C = _smooth_polar(C, smooth)
    if gain_only:
        C = np.abs(C) + 0j
    elif phase_only:
        mag = np.abs(C)
        C = np.where(mag > 1e-30, C / np.maximum(mag, 1e-30), 1.0 + 0j)
    if use_cap:
        mag = np.abs(C)
        C = np.where(mag > cap, C * cap / np.maximum(mag, 1e-30), C)
    C[0] = 1.0
    if len(C) > 1:
        N = 2 * (len(C) - 1)
        if N % 2 == 0:
            C[-1] = np.real(C[-1])
    if gate:
        C = np.where(active_o, C, 1.0 + 0j)
        C = np.where(active_o & ~active_r, 0.0 + 0j, C)
        C[0] = 1.0
    if return_components:
        return C, coh, dict(num=num, den_o=den_o, den_r=den_r, w=w,
                            active_o=active_o, active_r=active_r, C_ls=C_ls)
    return C, coh


def transfer_correction_2d(op, ref, states, lam_rel=1e-3, cap=3.0, coh_min=0.5,
                           ridge=True, gate=True, use_cap=True,
                           energy_rel=1e-12, return_components=False):
    """2D version: states (B,Nx,Ny), rfft2 over last two axes.

    Same dead-mode convention as the 1D fit: negligible-energy modes are left
    at 1 unless the operator carries energy where the reference has none, in
    which case they are damped to 0.
    """
    Yo = np.fft.rfft2(op(states), axes=(-2, -1))
    Yr = np.fft.rfft2(ref(states), axes=(-2, -1))
    num = np.sum(np.conj(Yo) * Yr, axis=0)
    den_o = np.sum(np.abs(Yo) ** 2, axis=0)
    den_r = np.sum(np.abs(Yr) ** 2, axis=0)
    e_floor = max(1e-30, energy_rel * max(float(den_o.max()), float(den_r.max())))
    active_o = den_o >= e_floor
    active_r = den_r >= e_floor
    lam = lam_rel * den_r if ridge else np.zeros_like(den_r)
    C_ls = (num + lam) / (den_o + lam + 1e-300)
    coh = np.abs(num) / np.sqrt(np.maximum(den_o * den_r, 1e-300))
    coh = np.where(active_o & active_r, coh, 0.0)
    if gate:
        w = np.clip((coh - coh_min) / max(1.0 - coh_min, 1e-9), 0, 1)
    else:
        w = np.ones_like(coh)
    C = 1.0 + w * (C_ls - 1.0)
    if use_cap:
        mag = np.abs(C)
        C = np.where(mag > cap, C * cap / np.maximum(mag, 1e-30), C)
    C[0, 0] = 1.0
    if gate:
        C = np.where(active_o, C, 1.0 + 0j)
        C = np.where(active_o & ~active_r, 0.0 + 0j, C)
        C[0, 0] = 1.0
    if return_components:
        return C, coh, dict(num=num, den_o=den_o, den_r=den_r, w=w,
                            active_o=active_o, active_r=active_r, C_ls=C_ls)
    return C, coh


def log_multiplier(C, dt, mag_floor=1e-8):
    """Continuous-branch A(k) = log C(k) / dt for RHS correction.

    Modes with |C| below ``mag_floor`` are left at the identity (no log of
    zero); the phase is unwrapped across k to avoid branch jumps, and the
    zero/Nyquist modes are kept real so the physical RHS stays real.
    """
    C = np.array(C, dtype=complex, copy=True)
    mag = np.abs(C)
    dead = mag < mag_floor
    C[dead] = 1.0 + 0j
    C[0] = 1.0
    # All grids in this work have even N, so the last rfft entry is the
    # Nyquist mode: its multiplier and log-multiplier must be real so the
    # corrected physical field stays real (conjugate symmetry is automatic
    # for the retained half-spectrum through irfft).
    C[-1] = complex(np.real(C[-1]), 0.0)
    phase = np.unwrap(np.angle(C))
    logmag = np.log(np.maximum(np.abs(C), mag_floor))
    A = (logmag + 1j * phase) / dt
    A[0] = 0.0
    A[-1] = complex(np.real(A[-1]), 0.0)
    return A


def apply_correction_2d(op, C):
    def corrected(u):
        y = op(u)
        Y = np.fft.rfft2(y, axes=(-2, -1))
        return np.fft.irfft2(Y * C, s=y.shape[-2:], axes=(-2, -1))
    return corrected


def apply_correction(op, C):
    """Wrap operator op with Fourier-domain correction spectrum C."""
    def corrected(u):
        y = op(u)
        Y = np.fft.rfft(y, axis=-1)
        return np.fft.irfft(Y * C, n=y.shape[-1], axis=-1)
    return corrected


def exact_symbol(k_idx, n, L, dt_step, c=0.0, nu=0.0):
    """Exact symbol of u_t + c u_x = nu u_xx over one operator step."""
    kphys = 2 * np.pi * np.asarray(k_idx, dtype=float) / L
    return np.exp((-nu * kphys**2 - 1j * c * kphys) * dt_step)


def transfer_correction_increment(op, ref, states, lam_rel=1e-3, cap=3.0,
                                  coh_min=0.5, ridge=True, gate=True,
                                  use_cap=True, energy_rel=1e-12,
                                  return_components=False):
    """Increment-domain transfer correction (1D, rfft axis=-1).

    Fits C_delta mapping F[op(u)-u] to F[ref(u)-u], and deploys
    ``u + IFFT(C_delta * FFT(op(u)-u))``.  The existing state is never
    multiplied, which prevents repeated amplification of the state in long
    nonlinear rollouts.  Dead modes follow the same convention as
    :func:`transfer_correction`: operator-inactive modes stay at C=1,
    operator-active/reference-inactive modes are set to 0, and both-inactive
    modes stay at 1.
    """
    Do = np.fft.rfft(op(states) - states, axis=-1)
    Dr = np.fft.rfft(ref(states) - states, axis=-1)
    num = np.sum(np.conj(Do) * Dr, axis=0)
    den_o = np.sum(np.abs(Do) ** 2, axis=0)
    den_r = np.sum(np.abs(Dr) ** 2, axis=0)
    e_floor = max(1e-30, energy_rel * max(float(den_o.max()), float(den_r.max())))
    active_o = den_o >= e_floor
    active_r = den_r >= e_floor
    lam = lam_rel * den_r if ridge else np.zeros_like(den_r)
    C_ls = (num + lam) / (den_o + lam + 1e-300)
    coh = np.abs(num) / np.sqrt(np.maximum(den_o * den_r, 1e-300))
    coh = np.where(active_o & active_r, coh, 0.0)
    if gate:
        w = np.clip((coh - coh_min) / max(1.0 - coh_min, 1e-9), 0, 1)
    else:
        w = np.ones_like(coh)
    C = 1.0 + w * (C_ls - 1.0)
    if use_cap:
        mag = np.abs(C)
        C = np.where(mag > cap, C * cap / np.maximum(mag, 1e-30), C)
    C = np.where(active_o, C, 1.0 + 0j)
    C = np.where(active_o & ~active_r, 0.0 + 0j, C)
    C[0] = 1.0
    if len(C) > 1:
        N = 2 * (len(C) - 1)
        if N % 2 == 0:
            C[-1] = np.real(C[-1]) + 0j
    if return_components:
        return C, coh, dict(num=num, den_o=den_o, den_r=den_r, w=w,
                            active_o=active_o, active_r=active_r, C_ls=C_ls)
    return C, coh


def transfer_correction_increment_2d(op, ref, states, lam_rel=1e-3, cap=3.0,
                                     coh_min=0.5, ridge=True, gate=True,
                                     use_cap=True, energy_rel=1e-12,
                                     return_components=False):
    """2D increment-domain transfer correction (rfft2 over last two axes)."""
    Do = np.fft.rfft2(op(states) - states, axes=(-2, -1))
    Dr = np.fft.rfft2(ref(states) - states, axes=(-2, -1))
    num = np.sum(np.conj(Do) * Dr, axis=0)
    den_o = np.sum(np.abs(Do) ** 2, axis=0)
    den_r = np.sum(np.abs(Dr) ** 2, axis=0)
    e_floor = max(1e-30, energy_rel * max(float(den_o.max()), float(den_r.max())))
    active_o = den_o >= e_floor
    active_r = den_r >= e_floor
    lam = lam_rel * den_r if ridge else np.zeros_like(den_r)
    C_ls = (num + lam) / (den_o + lam + 1e-300)
    coh = np.abs(num) / np.sqrt(np.maximum(den_o * den_r, 1e-300))
    coh = np.where(active_o & active_r, coh, 0.0)
    if gate:
        w = np.clip((coh - coh_min) / max(1.0 - coh_min, 1e-9), 0, 1)
    else:
        w = np.ones_like(coh)
    C = 1.0 + w * (C_ls - 1.0)
    if use_cap:
        mag = np.abs(C)
        C = np.where(mag > cap, C * cap / np.maximum(mag, 1e-30), C)
    C = np.where(active_o, C, 1.0 + 0j)
    C = np.where(active_o & ~active_r, 0.0 + 0j, C)
    C[0, 0] = 1.0
    if return_components:
        return C, coh, dict(num=num, den_o=den_o, den_r=den_r, w=w,
                            active_o=active_o, active_r=active_r, C_ls=C_ls)
    return C, coh


def apply_increment_correction(op, C):
    """Wrap op with an increment-domain multiplier C (1D, last axis)."""
    def corrected(u):
        y = op(u)
        D = np.fft.rfft(y - u, axis=-1)
        return u + np.fft.irfft(D * C, n=y.shape[-1], axis=-1)
    return corrected


def apply_increment_correction_2d(op, C):
    """Wrap op with an increment-domain multiplier C (2D)."""
    def corrected(u):
        y = op(u)
        D = np.fft.rfft2(y - u, axes=(-2, -1))
        return u + np.fft.irfft2(D * C, s=y.shape[-2:], axes=(-2, -1))
    return corrected


def two_component_correction_2d(op, ref, states, lam_rel=1e-2, cap=3.0,
                                anchor=None, energy_rel=1e-12,
                                feature_scaling=False, orthogonalize=False,
                                return_components=False):
    """Two-component 2D correction: Yc = Yo + A*U + B*(Yo-U).

    Fits residual ``T = Yr - Yo - B0*(Yo - U)`` on features ``U = F[u]``
    and ``D = F[op(u)-u]`` with a joint ridge.  If ``anchor`` is a complex
    array (typically ``C_delta - 1`` from the increment-domain fit), it is
    used as the prior ``B0`` on the increment term.  The raw design conflates
    scale imbalance (``||D|| << ||U||`` near identity) with collinearity
    between ``U`` and ``D``.  ``feature_scaling`` normalises each column to
    unit batch norm; ``orthogonalize`` additionally Gram--Schmidt
    orthogonalises the normalised increment feature against the normalised
    state feature.  Results are mapped back to the same (A, B) deployment.
    """
    U = np.fft.rfft2(states, axes=(-2, -1))
    Yo = np.fft.rfft2(op(states), axes=(-2, -1))
    Yr = np.fft.rfft2(ref(states), axes=(-2, -1))
    D = Yo - U
    B0 = np.zeros(U.shape[1:], dtype=complex) if anchor is None else np.asarray(anchor)
    T = Yr - Yo - B0 * D
    den_u = np.sum(np.abs(U) ** 2, axis=0)
    den_d = np.sum(np.abs(D) ** 2, axis=0)
    cross = np.sum(np.conj(U) * D, axis=0)
    e_floor = max(1e-30, energy_rel * max(float(den_u.max()), float(den_d.max())))
    active = (den_u + den_d) >= e_floor
    raw_lam = lam_rel * (den_u + den_d) + 1e-300
    a11r, a22r = den_u + raw_lam, den_d + raw_lam
    detr = a11r * a22r - np.abs(cross) ** 2
    discr = np.sqrt(np.maximum((a11r - a22r) ** 2 + 4 * np.abs(cross) ** 2, 0))
    cond_raw = np.where(detr > 1e-30,
                        (a11r + a22r + discr) / np.maximum(a11r + a22r - discr, 1e-300),
                        np.inf)
    su = np.sqrt(np.maximum(den_u, 0.0))
    sd = np.sqrt(np.maximum(den_d, 0.0))
    safe_u = den_u > e_floor * 1e-12
    safe_d = den_d > e_floor * 1e-12
    if not (feature_scaling or orthogonalize):
        rhs_u = np.sum(np.conj(U) * T, axis=0)
        rhs_d = np.sum(np.conj(D) * T, axis=0)
        safe = np.abs(detr) > 1e-30
        dets = np.where(safe, detr, 1.0)
        A = (rhs_u * a22r - cross * rhs_d) / dets
        dB = (a11r * rhs_d - np.conj(cross) * rhs_u) / dets
        cond = cond_raw
        bad = (~active) | (~safe)
    else:
        u1 = np.where(su > 0, U / np.maximum(su, 1e-300), 0.0 + 0j)
        d1 = np.where(sd > 0, D / np.maximum(sd, 1e-300), 0.0 + 0j)
        c = np.sum(np.conj(u1) * d1, axis=0)
        # scale-free collinearity condition number after column normalisation
        cond_scaled = (1.0 + lam_rel + np.abs(c)) / np.maximum(1.0 + lam_rel - np.abs(c), 1e-300)
        if orthogonalize:
            d2 = d1 - c[None, :, :] * u1
            nd2 = np.sqrt(np.maximum(np.sum(np.abs(d2) ** 2, axis=0), 0.0))
            d2 = np.where(nd2[None, :, :] > 1e-12,
                          d2 / np.maximum(nd2[None, :, :], 1e-300), 0.0 + 0j)
            # Normalise u1 again in case den_u is zero for a mode.
            nd1 = np.sqrt(np.maximum(np.sum(np.abs(u1) ** 2, axis=0), 0.0))
            rhs1 = np.sum(np.conj(u1) * T, axis=0)
            rhs2 = np.sum(np.conj(d2) * T, axis=0)
            a1 = rhs1 / (np.maximum(nd1 ** 2, 0.0) + lam_rel + 1e-300)
            a2 = rhs2 / (np.maximum(nd2 ** 2, 0.0) + lam_rel + 1e-300)
            inv_su = np.where(su > 0, 1.0 / np.maximum(su, 1e-300), 0.0)
            inv_sd = np.where(sd > 0, 1.0 / np.maximum(sd, 1e-300), 0.0)
            inv_n2 = np.where(nd2 > 0, 1.0 / np.maximum(nd2, 1e-300), 0.0)
            A = a1 * inv_su - a2 * c * inv_su * inv_n2
            dB = a2 * inv_sd * inv_n2
            cond = np.where(active & (nd2 > 1e-12), 1.0, np.nan)
        else:
            rhs_u = np.sum(np.conj(u1) * T, axis=0)
            rhs_d = np.sum(np.conj(d1) * T, axis=0)
            a11 = 1.0 + lam_rel
            a22 = 1.0 + lam_rel
            det = a11 * a22 - np.abs(c) ** 2
            safe = np.abs(det) > 1e-30
            dets = np.where(safe, det, 1.0)
            a1 = (rhs_u * a22 - c * rhs_d) / dets
            a2 = (a11 * rhs_d - np.conj(c) * rhs_u) / dets
            A = np.where(su > 0, a1 / np.maximum(su, 1e-300), 0.0)
            dB = np.where(sd > 0, a2 / np.maximum(sd, 1e-300), 0.0)
            cond = cond_scaled
            bad = (~active) | (~safe)
        if orthogonalize:
            bad = (~active) | (~safe_u) | (~safe_d)
    A = np.where(bad, 0.0 + 0j, A)
    dB = np.where(bad, 0.0 + 0j, dB)
    B = B0 + dB
    if cap:
        magA = np.abs(A)
        A = np.where(magA > cap, A * cap / np.maximum(magA, 1e-30), A)
        magB = np.abs(B)
        B = np.where(magB > cap, B * cap / np.maximum(magB, 1e-30), B)
    A[0, 0] = 0.0
    B[0, 0] = 0.0
    info = dict(den_u=den_u, den_d=den_d, cross=cross, active=active, cond=cond,
                cond_raw=cond_raw, cond_scaled=(1.0 + lam_rel + np.abs(cross) /
                np.maximum(np.sqrt(np.maximum(den_u * den_d, 1e-300)), 1e-300)) /
                np.maximum(1.0 + lam_rel - np.abs(cross) /
                np.maximum(np.sqrt(np.maximum(den_u * den_d, 1e-300)), 1e-300), 1e-300))
    if return_components:
        return A, B, info
    return A, B


def apply_two_component_correction_2d(op, A, B):
    """Deploy Yc = Yo + A*U + B*(Yo-U) on a 2D operator."""
    def corrected(u):
        U = np.fft.rfft2(u, axes=(-2, -1))
        y = op(u)
        Yo = np.fft.rfft2(y, axes=(-2, -1))
        Yc = Yo + A * U + B * (Yo - U)
        return np.fft.irfft2(Yc, s=y.shape[-2:], axes=(-2, -1))
    return corrected


def two_component_correction(op, ref, states, lam_rel=1e-2, cap=3.0,
                             anchor=None, energy_rel=1e-12,
                             feature_scaling=False, orthogonalize=False,
                             return_components=False):
    """Two-component 1D correction: Yc = Yo + A*U + B*(Yo-U).

    Fits residual ``T = Yr - Yo - B0*(Yo - U)`` on features ``U = F[u]``
    and ``D = F[op(u)-u]``.  With ``feature_scaling=True`` each feature
    column is normalised before the ridge solve, removing scale imbalance
    between the O(1) state and the O(T) increment.  With
    ``orthogonalize=True`` the normalised increment feature is additionally
    Gram--Schmidt orthogonalised against the normalised state feature,
    removing collinearity; results are mapped back to the (A, B) basis.
    """
    U = np.fft.rfft(states, axis=-1)
    Yo = np.fft.rfft(op(states), axis=-1)
    Yr = np.fft.rfft(ref(states), axis=-1)
    D = Yo - U
    B0 = np.zeros(U.shape[1:], dtype=complex) if anchor is None else np.asarray(anchor)
    T = Yr - Yo - B0 * D
    den_u = np.sum(np.abs(U) ** 2, axis=0)
    den_d = np.sum(np.abs(D) ** 2, axis=0)
    su = np.sqrt(np.maximum(den_u, 0.0))
    sd = np.sqrt(np.maximum(den_d, 0.0))
    e_floor = max(1e-30, energy_rel * max(float(den_u.max()), float(den_d.max())))
    active = (den_u + den_d) >= e_floor
    safe_u = den_u > e_floor * 1e-12
    safe_d = den_d > e_floor * 1e-12
    if not (feature_scaling or orthogonalize):
        cross = np.sum(np.conj(U) * D, axis=0)
        rhs_u = np.sum(np.conj(U) * T, axis=0)
        rhs_d = np.sum(np.conj(D) * T, axis=0)
        joint = lam_rel * (den_u + den_d) + 1e-300
        a11 = den_u + joint
        a22 = den_d + joint
        det = a11 * a22 - np.abs(cross) ** 2
        safe = np.abs(det) > 1e-30
        dets = np.where(safe, det, 1.0)
        A = (rhs_u * a22 - cross * rhs_d) / dets
        dB = (a11 * rhs_d - np.conj(cross) * rhs_u) / dets
        inactive = (~active) | (~safe)
        A = np.where(inactive, 0.0 + 0j, A)
        dB = np.where(inactive, 0.0 + 0j, dB)
        cond = np.where(safe, (a11 + a22 + np.sqrt(np.maximum((a11 - a22) ** 2 + 4 * np.abs(cross) ** 2, 0))) /
                        np.maximum(a11 + a22 - np.sqrt(np.maximum((a11 - a22) ** 2 + 4 * np.abs(cross) ** 2, 0)), 1e-300), np.inf)
    else:
        # Normalised feature columns: unit batch norm.
        u1 = np.where(su > 0, U / np.maximum(su, 1e-300), 0.0 + 0j)
        d1 = np.where(sd > 0, D / np.maximum(sd, 1e-300), 0.0 + 0j)
        if orthogonalize:
            c = np.sum(np.conj(u1) * d1, axis=0)
            d2 = d1 - c[None, :] * u1
            nd2 = np.sqrt(np.maximum(np.sum(np.abs(d2) ** 2, axis=0), 0.0))
            d2 = np.where(nd2[None, :] > 1e-12, d2 / np.maximum(nd2[None, :], 1e-300), 0.0 + 0j)
            # Orthogonal unit columns (up to numerical rounding).
            den1 = np.sum(np.abs(u1) ** 2, axis=0)
            den2 = np.sum(np.abs(d2) ** 2, axis=0)
            rhs1 = np.sum(np.conj(u1) * T, axis=0)
            rhs2 = np.sum(np.conj(d2) * T, axis=0)
            a1 = rhs1 / (den1 + lam_rel + 1e-300)
            a2 = rhs2 / (den2 + lam_rel + 1e-300)
            inv_su = np.where(su > 0, 1.0 / np.maximum(su, 1e-300), 0.0)
            inv_sd = np.where(sd > 0, 1.0 / np.maximum(sd, 1e-300), 0.0)
            inv_nd2 = np.where(nd2 > 0, 1.0 / np.maximum(nd2, 1e-300), 0.0)
            A = a1 * inv_su - a2 * c * inv_su * inv_nd2
            dB = a2 * inv_sd * inv_nd2
            # Scaled/orthogonalised design is diagonal by construction.
            cond = np.ones_like(den_u)
        else:
            c = np.sum(np.conj(u1) * d1, axis=0)
            rhs_u = np.sum(np.conj(u1) * T, axis=0)
            rhs_d = np.sum(np.conj(d1) * T, axis=0)
            a11 = 1.0 + lam_rel
            a22 = 1.0 + lam_rel
            det = a11 * a22 - np.abs(c) ** 2
            safe = np.abs(det) > 1e-30
            dets = np.where(safe, det, 1.0)
            a1 = (rhs_u * a22 - c * rhs_d) / dets
            a2 = (a11 * rhs_d - np.conj(c) * rhs_u) / dets
            A = np.where(su > 0, a1 / np.maximum(su, 1e-300), 0.0)
            dB = np.where(sd > 0, a2 / np.maximum(sd, 1e-300), 0.0)
            disc = np.sqrt(np.maximum((a11 - a22) ** 2 + 4 * np.abs(c) ** 2, 0))
            cond = np.where(safe, (a11 + a22 + disc) / np.maximum(a11 + a22 - disc, 1e-300), np.inf)
        bad = (~active) | (~safe_u) | (~safe_d)
        A = np.where(bad, 0.0 + 0j, A)
        dB = np.where(bad, 0.0 + 0j, dB)
    B = B0 + dB
    if cap:
        magA = np.abs(A)
        A = np.where(magA > cap, A * cap / np.maximum(magA, 1e-30), A)
        magB = np.abs(B)
        B = np.where(magB > cap, B * cap / np.maximum(magB, 1e-30), B)
    A[0] = 0.0
    B[0] = 0.0
    info = dict(den_u=den_u, den_d=den_d, active=active, cond=cond)
    if return_components:
        return A, B, info
    return A, B


def apply_two_component_correction(op, A, B):
    """Deploy Yc = Yo + A*U + B*(Yo-U) on a 1D operator."""
    def corrected(u):
        U = np.fft.rfft(u, axis=-1)
        y = op(u)
        Yo = np.fft.rfft(y, axis=-1)
        Yc = Yo + A * U + B * (Yo - U)
        return np.fft.irfft(Yc, n=y.shape[-1], axis=-1)
    return corrected
