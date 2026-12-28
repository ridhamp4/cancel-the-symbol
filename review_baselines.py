"""Post-hoc adaptation baselines for the reviewer revision.

All adapters use the same 50 reference calibration pairs as the Fourier
corrector and are evaluated on the same held states and rollouts.
"""
import copy
import numpy as np
import torch
import torch.nn as nn


def _freeze_except(net, keep):
    for name, p in net.named_parameters():
        p.requires_grad_(name in keep or any(name.startswith(k) for k in keep))


class LoRAConv1d(nn.Module):
    """Low-rank additive update to an existing Conv1d layer."""
    def __init__(self, base, rank=2, seed=0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        in_ch, out_ch = base.in_channels, base.out_channels
        k = base.kernel_size[0]
        self.A = nn.Parameter(torch.randn(rank, in_ch, k, generator=g) * 0.02)
        self.B = nn.Parameter(torch.zeros(out_ch, rank, 1))

    def forward(self, x):
        y = self.base(x)
        pad = self.base.padding
        pad = pad[0] if isinstance(pad, tuple) else pad
        xp = torch.nn.functional.pad(x, (pad, pad), mode="circular") if pad > 0 else x
        delta = torch.nn.functional.conv1d(
            xp, weight=torch.einsum("or,rik->oik", self.B[:, :, 0], self.A),
            bias=None, padding=0)
        return y + delta


def add_lora(net, kind, rank=2, seed=0):
    """Attach a rank-r LoRA update to the final projection layer."""
    if kind == "cnn":
        net.head = LoRAConv1d(net.head, rank=rank, seed=seed)
    else:
        net.proj2 = LoRAConv1d(net.proj2, rank=rank, seed=seed)
    return net


def _train_pairs(net, X, Y, epochs=200, lr=1e-3, seed=0, weight_decay=0.0,
                 only_params=None):
    torch.manual_seed(seed)
    params = [p for p in net.parameters() if p.requires_grad] if only_params is None else only_params
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    Xt = torch.tensor(X[:, None, :], dtype=torch.float32)
    Yt = torch.tensor(Y[:, None, :], dtype=torch.float32)
    for _ in range(epochs):
        pred = net(Xt)
        loss = torch.mean((pred - Yt) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net


def finetune_full(net, X, Y, epochs=200, lr=1e-3, seed=0):
    n2 = copy.deepcopy(net)
    return _train_pairs(n2, X, Y, epochs=epochs, lr=lr, seed=seed)


def finetune_last(net, kind, X, Y, epochs=300, lr=5e-3, seed=0):
    n2 = copy.deepcopy(net)
    for p in n2.parameters():
        p.requires_grad_(False)
    if kind == "cnn":
        for p in n2.head.parameters():
            p.requires_grad_(True)
        params = list(n2.head.parameters())
    else:
        for p in n2.proj2.parameters():
            p.requires_grad_(True)
        params = list(n2.proj2.parameters())
    return _train_pairs(n2, X, Y, epochs=epochs, lr=lr, seed=seed, only_params=params)


def train_lora(net, kind, X, Y, rank=2, epochs=300, lr=5e-3, seed=0):
    n2 = copy.deepcopy(net)
    for p in n2.parameters():
        p.requires_grad_(False)
    n2 = add_lora(n2, kind, rank=rank, seed=seed)
    params = [p for p in n2.parameters() if p.requires_grad]
    return _train_pairs(n2, X, Y, epochs=epochs, lr=lr, seed=seed, only_params=params)


class ConvAdapter1d(nn.Module):
    """Tiny residual convolutional post-hoc adapter (~89 parameters)."""
    def __init__(self, width=8, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.c1 = nn.Conv1d(1, width, 5, padding=2, padding_mode="circular")
        self.c2 = nn.Conv1d(width, 1, 5, padding=2, padding_mode="circular")
        self.act = nn.GELU()

    def forward(self, u):  # u: (B,1,N)
        return u + self.c2(self.act(self.c1(u)))


def train_conv_adapter(Xop, Yref, width=8, epochs=300, lr=1e-2, seed=0,
                       weight_decay=1e-4):
    """Fit a small residual adapter mapping deployed outputs to reference ones."""
    torch.manual_seed(seed)
    ad = ConvAdapter1d(width=width, seed=seed)
    opt = torch.optim.Adam(ad.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    X = torch.tensor(Xop[:, None, :], dtype=torch.float32)
    Y = torch.tensor(Yref[:, None, :], dtype=torch.float32)
    for _ in range(epochs):
        pred = ad(X)
        loss = torch.mean((pred - Y) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return ad


def adapter_op(adapter, base_op):
    def op(u):
        with torch.no_grad():
            x = torch.tensor(np.asarray(u)[:, None, :], dtype=torch.float32)
            y = torch.tensor(np.asarray(base_op(u))[:, None, :], dtype=torch.float32)
            out = adapter(y)[:, 0, :].numpy().astype(float)
        return out
    return op


def additive_fourier(op, ref, states, lam_rel=1e-3, cap=3.0, coh_min=0.5):
    """Additive Fourier residual baseline: y + IFFT[D(k) FFT[y]]."""
    Yo = np.fft.rfft(op(states), axis=-1)
    Yr = np.fft.rfft(ref(states), axis=-1)
    res = Yr - Yo
    num = np.sum(np.conj(Yo) * res, axis=0)
    den_o = np.sum(np.abs(Yo) ** 2, axis=0)
    den_r = np.sum(np.abs(Yr) ** 2, axis=0)
    lam = lam_rel * den_r
    D = num / (den_o + lam)  # ridge toward 0 residual
    num_t = np.sum(np.conj(Yo) * Yr, axis=0)
    coh = np.abs(num_t) / np.sqrt(np.maximum(den_o * den_r, 1e-300))
    e_floor = max(1e-30, 1e-12 * max(float(den_o.max()), float(den_r.max())))
    active = (den_o >= e_floor) & (den_r >= e_floor)
    w = np.clip((coh - coh_min) / max(1 - coh_min, 1e-9), 0, 1) * active
    D = w * D
    # cap the additive update by the multiplicative gain cap
    mag = np.abs(D)
    D = np.where(mag > cap - 1.0, D * (cap - 1.0) / np.maximum(mag, 1e-30), D)
    D[0] = 0.0
    def corrected(u):
        y = op(u)
        Y = np.fft.rfft(y, axis=-1)
        return np.fft.irfft(Y + D * Y, n=y.shape[-1], axis=-1)
    return corrected


def dealias_op(op, n, frac=1.0 / 3.0):
    """Classical 2/3-rule spectral dealiasing/smoothing filter on the output."""
    k = np.arange(n // 2 + 1)
    mask = (k <= int(n * frac)).astype(float)
    def corrected(u):
        y = op(u)
        Y = np.fft.rfft(y, axis=-1)
        return np.fft.irfft(Y * mask, n=n, axis=-1)
    return corrected
