"""Diagnostic + distribution-regression transfer corrector.

1) Finite-amplitude response vs Jacobian-diagonal probe, per mode.
2) Statistical transfer corrector: per-mode complex LS fit
   C(k) = sum conj(Yop_k) Yref_k / (sum |Yop_k|^2 + lam)
   over *real* state pairs (op output vs reference output), gated by
   per-mode correlation. Scheme-blind; no probing of Jacobians.
"""
import numpy as np
import torch
from corrector import apply_correction
from solvers import BurgersSolver
from surrogate_experiment import CNN, torch_op, collect, relerr, rollout_stats

N, M_SUB, NU = 128, 15, 0.04
spec = BurgersSolver(n=N, nu=NU, m_sub=M_SUB, convection="spectral")
upw = BurgersSolver(n=N, nu=NU, m_sub=M_SUB, convection="upwind")
net = CNN(); net.load_state_dict(torch.load("net_spectral.pt"))
surr = torch_op(net)
net_u = CNN(); net_u.load_state_dict(torch.load("net_upwind.pt"))
surr_u = torch_op(net_u)

x = np.arange(N)
print("finite-amplitude single-mode response |G| (zero base), ratio surr/spec, upw/spec:")
for k in (5, 10, 20):
    mode = np.cos(2 * np.pi * k * x / N)[None, :]
    row = []
    for A in (0.01, 0.1, 0.5, 1.0):
        def resp(op):
            o = op(A * mode)[0] - op(np.zeros((1, N)))[0]
            return abs(np.fft.rfft(o)[k]) / (A * N / 2)
        row.append(f"A={A}: {resp(surr)/resp(spec.step):.3f}/{resp(upw.step)/resp(spec.step):.3f}")
    print(f"  k={k}: " + "  ".join(row))

# held-out spectral states
u0 = (np.sin(spec.x + 7) + 0.5 * np.sin(2 * spec.x + 3))[None, :]
traj = spec.rollout(u0, 300, warmup=1000)[:, 0, :]
held = traj[::15][:16]
y_ref = spec.step(held)


def transfer_correction(op, ref, states, lam_rel=1e-3, cap=3.0, coh_min=0.5):
    Yo = np.fft.rfft(op(states), axis=-1)
    Yr = np.fft.rfft(ref(states), axis=-1)
    num = np.sum(np.conj(Yo) * Yr, axis=0)
    den_o = np.sum(np.abs(Yo) ** 2, axis=0)
    den_r = np.sum(np.abs(Yr) ** 2, axis=0)
    lam = lam_rel * den_r  # per-mode: shrink toward C=1, not toward 0
    C = (num + lam) / (den_o + lam)
    coh = np.abs(num) / np.sqrt(np.maximum(den_o * den_r, 1e-300))
    # shrink to 1 where correlation low; cap gain
    w = np.clip((coh - coh_min) / max(1 - coh_min, 1e-9), 0, 1)
    C = 1 + w * (C - 1)
    mag = np.abs(C)
    C = np.where(mag > cap, C * cap / np.maximum(mag, 1e-30), C)
    C[0] = 1.0
    return C, coh


# calibration states: spectral attractor states (disjoint from held)
cal = traj[100:300:4][:50]
print("\ntransfer corrector (fit on 50 spectral states, eval on held):")
for name, op in [("spectral-trained CNN", surr), ("upwind-trained CNN", surr_u), ("upwind FD", upw.step)]:
    y_op = op(held)
    r0, s0, _ = rollout_stats(op, held[:4], spec.step)
    print(f"  {name}: BASE 1step {relerr(y_op, y_ref):.3e} rollout200 {r0:.3e} logspec {s0:.3f}")
    for lam, cap in [(1e-3, 3.0), (1e-2, 2.0), (1e-4, 5.0)]:
        C, coh = transfer_correction(op, spec.step, cal, lam_rel=lam, cap=cap)
        corr = apply_correction(op, C)
        r, s, fin = rollout_stats(corr, held[:4], spec.step)
        print(f"    lam={lam:g} cap={cap:g}: 1step {relerr(corr(held), y_ref):.3e} rollout200 {r:.3e}"
              f" logspec {s:.3f} finite={fin} max|C|={np.max(np.abs(C)):.2f}"
              f" coh@5,10,20={[round(float(coh[k]),2) for k in (5,10,20)]} |C|@5,10,20={[round(float(abs(C[k])),2) for k in (5,10,20)]}")
