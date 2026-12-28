"""Resolved-band versus near-dead-band spectra for the KS neural surrogate."""
import os, sys
import numpy as np
import torch
torch.set_num_threads(1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solvers import KSSolver
from suite import logspec_err, relerr, save_rows
from review_scope import get_ks_net
from surrogate_experiment import torch_op
from corrector import transfer_correction, apply_correction

spec = KSSolver(convection="spectral", linear="spectral")
ics = []
for i in range(4):
    u0 = (np.cos(spec.x + 0.5 * i) + 0.3 * np.sin(2 * spec.x + 0.9 * i))[None, :]
    ics.append(spec.rollout(u0, 1, warmup=400)[-1])
ic_state = np.concatenate(ics)
u = ics[0].copy()
cal = []
for i in range(200):
    u = spec.step(u)
    if i % 4 == 0:
        cal.append(u[0].copy())
cal = np.array(cal)
op = torch_op(get_ks_net(0))
C, _ = transfer_correction(op, spec.step, cal, lam_rel=1e-3, cap=3.0)
rows = []
for name, o in [("none", op), ("transfer_ref", apply_correction(op, C))]:
    uc, ur = ic_state.copy(), ic_state.copy()
    for _ in range(200):
        uc, ur = o(uc), spec.step(ur)
    Ec = np.mean(np.abs(np.fft.rfft(uc, axis=-1)) ** 2, axis=0)
    Er = np.mean(np.abs(np.fft.rfft(ur, axis=-1)) ** 2, axis=0)
    for lo, hi in [(1, 8), (4, 16), (4, 32), (16, 32)]:
        rows.append(dict(method=name, band=f"[{lo},{hi})",
                         logspec=logspec_err(uc, ur, (lo, hi)),
                         rel_err=relerr(uc, ur),
                         op_energy=float(Ec[lo:hi].sum()),
                         ref_energy=float(Er[lo:hi].sum())))
save_rows("review_ks_bands", rows)
for r in rows:
    print(r)
