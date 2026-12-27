"""Surrogate architectures: CNN (from surrogate_experiment) and 1D FNO."""
import numpy as np
import torch
import torch.nn as nn
from surrogate_experiment import CNN, torch_op


class FNO1d(nn.Module):
    def __init__(self, width=24, modes=32, layers=4, n=128):
        super().__init__()
        self.width, self.modes, self.n = width, modes, n
        self.lift = nn.Conv1d(1, width, 1)
        self.W = nn.ParameterList([
            nn.Parameter(torch.randn(width, width, modes, dtype=torch.complex64) * 0.02)
            for _ in range(layers)])
        self.bypass = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(layers)])
        self.proj1 = nn.Conv1d(width, 64, 1)
        self.proj2 = nn.Conv1d(64, 1, 1)

    def forward(self, u):  # (B,1,N)
        h = self.lift(u)
        for W, bp in zip(self.W, self.bypass):
            hf = torch.fft.rfft(h, dim=-1)
            out = torch.zeros_like(hf)
            m = self.modes
            # (B, W, M) x (W_in, W_out, M) -> (B, W_out, M)
            out[..., :m] = torch.einsum("bim,iom->bom", hf[..., :m], W)
            h = torch.fft.irfft(out, n=self.n, dim=-1)
            h = torch.nn.functional.gelu(h + bp(h))
        return u + self.proj2(torch.nn.functional.gelu(self.proj1(h)))


def make_model(kind):
    return CNN() if kind == "cnn" else FNO1d()


def train_model(kind, X, Y, epochs=60, seed=0, lr=1e-3, noise=0.03):
    torch.manual_seed(seed)
    net = make_model(kind)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xt = torch.tensor(X[:, None, :], dtype=torch.float32)
    Yt = torch.tensor(Y[:, None, :], dtype=torch.float32)
    n = len(Xt); sd = float(X.std())
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            xb, yb = Xt[idx], Yt[idx]
            if noise:
                xb = xb + noise * sd * torch.randn_like(xb)
            loss = torch.mean((net(xb) - yb) ** 2)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net


def finetune(net, X, Y, epochs=30, lr=1e-4, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt = torch.tensor(X[:, None, :], dtype=torch.float32)
    Yt = torch.tensor(Y[:, None, :], dtype=torch.float32)
    for ep in range(epochs):
        loss = torch.mean((net(Xt) - Yt) ** 2)
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def op_of(net):
    return torch_op(net)
