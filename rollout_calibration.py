"""Rollout-aware refinement of the diagonal Fourier corrector.

Initializes C from the closed-form transfer fit and refines only the
per-mode complex multipliers on short reference trajectories.
"""
import copy
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)


def torch_apply_C(u, c):
    """u: (B,N) real tensor; c: complex (K,) tensor -> corrected (B,N)."""
    U = torch.fft.rfft(u, dim=-1)
    return torch.fft.irfft(U * c, n=u.shape[-1], dim=-1)


class TorchBurgers:
    """Differentiable replica of solvers.BurgersSolver for FD schemes."""
    def __init__(self, n=128, nu=0.04, m_sub=15, dt=1.5e-3, convection="upwind",
                 forcing=None, dtype=torch.float64):
        self.n, self.nu, self.m_sub, self.dt = n, nu, m_sub, dt
        self.conv = convection
        self.dtype = dtype
        self.dx = 2 * np.pi / n
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        if forcing is None:
            f = 0.3 * (np.sin(x) + np.sin(2 * x + 1) + 0.5 * np.sin(3 * x + 2))
        else:
            f = forcing
        self.f = torch.tensor(f, dtype=dtype)
        phi = 2 * np.pi * torch.arange(n // 2 + 1, dtype=dtype) / n
        self.diff = -nu * (2 - 2 * torch.cos(phi)) / self.dx ** 2

    def rhs(self, u):
        if self.conv == "upwind":
            F = 0.5 * u ** 2
            Fr = torch.where(u > 0, F, torch.roll(F, -1, -1))
            Fl = torch.where(torch.roll(u, 1, -1) > 0, torch.roll(F, 1, -1), F)
            conv = -(Fr - Fl) / self.dx
            diff = self.nu * (torch.roll(u, -1, -1) - 2 * u + torch.roll(u, 1, -1)) / self.dx ** 2
        else:
            F = 0.5 * u ** 2
            conv = -(torch.roll(F, -1, -1) - torch.roll(F, 1, -1)) / (2 * self.dx)
            diff = self.nu * (torch.roll(u, -1, -1) - 2 * u + torch.roll(u, 1, -1)) / self.dx ** 2
        return conv + diff + self.f

    def step(self, u):
        v = u
        for _ in range(self.m_sub):
            k1 = self.rhs(v)
            k2 = self.rhs(v + 0.5 * self.dt * k1)
            k3 = self.rhs(v + 0.5 * self.dt * k2)
            k4 = self.rhs(v + self.dt * k3)
            v = v + self.dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return v


class SurrogateStep(nn.Module):
    """Fixed surrogate, returns one macro-step."""
    def __init__(self, net, n=128):
        super().__init__()
        self.net = net
        for p in self.net.parameters():
            p.requires_grad_(False)

    def forward(self, u):
        return self.net(u[:, None, :])[:, 0, :]


def C_from_params(re, im, base=None):
    c = torch.complex(re, im)
    # real zero mode; Nyquist real for even-length rfft
    c = torch.cat([torch.ones(1, dtype=c.dtype), c[1:]])
    c = torch.cat([c[:-1], torch.real(c[-1:]).to(c.dtype)])
    return c


def optimize_rollout_C(step_fn, ic, targets, C0, H=20, iters=120, lr=5e-3,
                       lam_anchor=1e-2, lam_one=0.1, lam_cap=1e-1, cap=3.0,
                       verbose=False, dtype=torch.float32):
    """Refine C(k) on H-step trajectories.

    step_fn: torch (B,N)->(B,N) uncorrected operator
    ic: (S,N) float64 tensor of calibration initial states
    targets: (S,H,N) float64 tensor of reference states 1..H
    C0: (K,) complex numpy initial multiplier
    """
    ic = ic.to(dtype)
    targets = targets.to(dtype)
    cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
    S, N = ic.shape
    K = N // 2 + 1
    c0 = torch.tensor(C0, dtype=cdt)
    # free parameters are log-magnitude and phase residual around C0? Direct
    # complex residual is simplest and keeps conjugate structure automatic.
    d_re = torch.zeros(K, dtype=dtype, requires_grad=True)
    d_im = torch.zeros(K, dtype=dtype, requires_grad=True)
    opt = torch.optim.Adam([d_re, d_im], lr=lr)
    scale_t = targets.pow(2).mean(dim=-1).clamp_min(1e-12)  # (S,H)
    for it in range(iters):
        c = C_from_params((c0.real + d_re).to(dtype),
                          (c0.imag + d_im).to(dtype))
        u = ic
        loss = 0.0
        for t in range(H):
            y = step_fn(u)
            u = torch_apply_C(y, c)
            err2 = (u - targets[:, t, :]).pow(2).mean(dim=-1) / scale_t[:, t]
            loss = loss + err2.mean()
        loss = loss / H
        if lam_one > 0:
            y1 = torch_apply_C(step_fn(ic), c)
            loss = loss + lam_one * ((y1 - targets[:, 0, :]).pow(2).mean()
                                     / targets[:, 0, :].pow(2).mean())
        if lam_anchor > 0:
            loss = loss + lam_anchor * (d_re.pow(2) + d_im.pow(2)).mean()
        mag = torch.sqrt(c.real.pow(2) + c.imag.pow(2))
        loss = loss + lam_cap * torch.relu(mag - cap).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose and (it % 20 == 0 or it == iters - 1):
            print(f"  it {it:3d} loss {loss.item():.4e}", flush=True)
    with torch.no_grad():
        c = C_from_params((c0.real + d_re).to(dtype),
                          (c0.imag + d_im).to(dtype))
        c[0] = 1.0
        # enforce cap
        mag = torch.abs(c)
        c = torch.where(mag > cap, c * cap / mag.clamp_min(1e-30), c)
    return c.detach().numpy()


def make_reference_targets(ref_op, init_states, H):
    out = []
    for s in range(init_states.shape[0]):
        u = init_states[s:s + 1].copy()
        traj = []
        for _ in range(H):
            u = ref_op(u)
            traj.append(u[0].copy())
        out.append(np.array(traj))
    return torch.tensor(np.array(out), dtype=torch.float64)


if __name__ == "__main__":
    # quick prototype on one surrogate cell
    from solvers import BurgersSolver
    from suite import get_net, surrogate_calib_states, rollout_eval, relerr
    from models import op_of
    from corrector import transfer_correction, apply_correction
    n, nu = 128, 0.04
    spec = BurgersSolver(n=n, nu=nu, convection="spectral")
    band = (16, 40)
    held_ics = [(np.sin(spec.x + 7 + s) + 0.5 * np.sin(2 * spec.x + 3 + s))[None, :]
                for s in range(4)]
    held_ics = np.concatenate(held_ics)
    held = np.concatenate([spec.rollout(held_ics[s:s + 1], 120, warmup=800)[:, 0, :][::20]
                           for s in range(4)])[:32]
    yref = spec.step(held)
    ic_state = np.concatenate([spec.rollout(held_ics[s:s + 1], 1, warmup=800)[-1]
                               for s in range(4)])
    cal = surrogate_calib_states(op_of(get_net("cnn", "upwind", 0)), spec.step,
                                 ic_state[:1], "ref", 50)
    # use 8 initial states from calibration trajectory? collect another trajectory segment
    cal_ic = cal[::6][:8].copy()
    H = 20
    targets = make_reference_targets(spec.step, cal_ic, H)
    for kind in ["cnn", "fno"]:
        net = get_net(kind, "upwind", 0)
        op = op_of(net)
        C0, _ = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0)
        corr0 = apply_correction(op, C0)
        r0 = rollout_eval(corr0, spec.step, ic_state, 200, band)
        print(kind, "C0", relerr(corr0(held), yref), r0)
        step = SurrogateStep(copy.deepcopy(net).float())
        for lam_anchor in [1e-2, 1e-1, 1.0]:
            C = optimize_rollout_C(step, torch.tensor(cal_ic, dtype=torch.float32),
                                   targets, C0, H=H, iters=80, lr=5e-3,
                                   lam_anchor=lam_anchor, lam_one=0.1, verbose=False,
                                   dtype=torch.float32)
            corr = apply_correction(op, C)
            r = rollout_eval(corr, spec.step, ic_state, 200, band)
            print(kind, "lam", lam_anchor, "1step", relerr(corr(held), yref),
                  "roll", r["roll"], "ls", r["logspec"])


def optimize_rollout_C_bounded(step_fn, ic, targets, C0, H=20, iters=120,
                               lr=2e-2, lam_anchor=0.05, lam_one=0.5,
                               scale_mag=0.7, scale_phase=0.25, cap=3.0,
                               lam_spec=0.0, spec_lo=4, spec_hi=None,
                               kmax_opt=None, phase_only=False,
                               mode_mask=None,
                               verbose=False, dtype=torch.float32):
    """Multiplicative, bounded refinement around the closed-form C0.

    C = C0 * exp(scale_mag*tanh(p_re) + i*scale_phase*tanh(p_im)).
    This preserves dead modes (C0=0), caps movement, and keeps conjugate
    symmetry by construction.
    """
    ic = ic.to(dtype); targets = targets.to(dtype)
    cdt = torch.complex64 if dtype == torch.float32 else torch.complex128
    S, N = ic.shape; K = N // 2 + 1
    c0 = torch.tensor(C0, dtype=cdt)
    p_re = torch.zeros(K, dtype=dtype, requires_grad=True)
    p_im = torch.zeros(K, dtype=dtype, requires_grad=True)
    # Nyquist phase fixed so the real signal stays real; optional mode mask
    mask_im = torch.ones(K, dtype=dtype); mask_im[-1] = 0.0; mask_im[0] = 0.0
    mask_opt = torch.ones(K, dtype=dtype); mask_opt[0] = 0.0
    if kmax_opt is not None:
        mask_opt[kmax_opt + 1:] = 0.0
    if mode_mask is not None:
        mask_opt = mask_opt * torch.tensor(mode_mask, dtype=dtype)
    opt = torch.optim.Adam([p_re, p_im], lr=lr)
    scale_t = targets.pow(2).mean(dim=-1).clamp_min(1e-12)

    def make_c():
        dmag = (0.0 if phase_only else 1.0) * scale_mag * torch.tanh(p_re) * mask_opt
        dph = scale_phase * torch.tanh(p_im) * mask_im.to(dtype) * mask_opt
        c = c0 * torch.exp(torch.complex(dmag, dph))
        c = torch.cat([torch.ones(1, dtype=cdt), c[1:]])
        c = torch.cat([c[:-1], torch.real(c[-1:]).to(cdt)])
        mag = torch.abs(c)
        c = torch.where(mag > cap, c * cap / mag.clamp_min(1e-30), c)
        return c

    for it in range(iters):
        c = make_c()
        u = ic
        loss = 0.0
        for t in range(H):
            y = step_fn(u)
            u = torch_apply_C(y, c)
            loss = loss + ((u - targets[:, t, :]).pow(2).mean(dim=-1) / scale_t[:, t]).mean()
            if lam_spec > 0:
                Uc = torch.fft.rfft(u, dim=-1)
                Ur = torch.fft.rfft(targets[:, t, :], dim=-1)
                lo = spec_lo
                hi = spec_hi if spec_hi is not None else Uc.shape[-1]
                ls = (torch.log(torch.abs(Uc[:, lo:hi]) + 1e-8)
                      - torch.log(torch.abs(Ur[:, lo:hi]) + 1e-8)).abs().mean()
                loss = loss + lam_spec * ls
        loss = loss / H
        if lam_one > 0:
            y1 = torch_apply_C(step_fn(ic), c)
            loss = loss + lam_one * ((y1 - targets[:, 0, :]).pow(2).mean()
                                     / targets[:, 0, :].pow(2).mean())
        if lam_anchor > 0:
            loss = loss + lam_anchor * (p_re.pow(2) + p_im.pow(2)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (it % 20 == 0 or it == iters - 1):
            print(f"  it {it:3d} loss {loss.item():.4e}", flush=True)
    with torch.no_grad():
        c = make_c()
    return c.detach().numpy()
