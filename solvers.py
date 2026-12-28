"""Batched periodic 1D solvers. All operators: (B, N) -> (B, N), one macro-step."""
import numpy as np


# ---------------- linear advection  u_t + c u_x = 0 ----------------

def advection_symbol_upwind(n, sigma):
    phi = 2 * np.pi * np.arange(n // 2 + 1) / n
    return 1 - 2 * sigma * np.sin(phi / 2) ** 2 - 1j * sigma * np.sin(phi)


def advection_symbol_cn(n, sigma):
    phi = 2 * np.pi * np.arange(n // 2 + 1) / n
    a = sigma * np.sin(phi)
    return (1 - 1j * a / 2) / (1 + 1j * a / 2)


def advection_symbol_laxwendroff(n, sigma):
    phi = 2 * np.pi * np.arange(n // 2 + 1) / n
    return 1 - 2 * sigma**2 * np.sin(phi / 2) ** 2 - 1j * sigma * np.sin(phi)


def multiplier_op(G):
    n2 = len(G)
    n = 2 * (n2 - 1)
    def op(u):
        return np.fft.irfft(np.fft.rfft(u, axis=-1) * G, n=n, axis=-1)
    return op


def upwind_op(n, sigma):
    return multiplier_op(advection_symbol_upwind(n, sigma))


def cn_op(n, sigma):
    return multiplier_op(advection_symbol_cn(n, sigma))


def lw_op(n, sigma):
    return multiplier_op(advection_symbol_laxwendroff(n, sigma))


def exact_advection_op(n, L, c, dt_step):
    k = np.arange(n // 2 + 1)
    G = np.exp(-1j * c * (2 * np.pi * k / L) * dt_step)
    return multiplier_op(G)


# ---------------- Kuramoto-Sivashinsky (ETDRK4, Kassam-Trefethen) ----------------

def _etdrk4_coeffs(L, dt):
    """ETDRK4 coefficients via contour integral (Kassam & Trefethen 2005)."""
    E = np.exp(dt * L); E2 = np.exp(dt * L / 2)
    M = 32
    r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
    LR = dt * L[:, None] + r[None, :]
    Q = dt * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
    f1 = dt * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=1))
    f2 = dt * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3, axis=1))
    f3 = dt * np.real(np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=1))
    return E, E2, Q, f1, f2, f3


class KSSolver:
    """u_t + u u_x + u_xx + u_xxxx = 0 on [0,L), ETDRK4.
    linear='spectral': exact symbols; 'fd': FD symbols for u_xx/u_xxxx and
    centered/upwind FD for u u_x (same macro-step, same ETDRK4)."""
    def __init__(self, n=128, L=22.0, dt=0.05, convection="spectral", linear="spectral"):
        self.n, self.L, self.dt, self.conv = n, L, dt, convection
        self.dx = L / n
        k = 2 * np.pi * np.arange(n // 2 + 1) / L
        self.k = k
        self.mask = np.ones(n // 2 + 1, dtype=bool); self.mask[n // 3 + 1:] = False
        if linear == "spectral":
            self.Lop = k**2 - k**4
        else:
            phi = 2 * np.pi * np.arange(n // 2 + 1) / n
            d2 = (2 - 2 * np.cos(phi)) / self.dx**2          # -u_xx symbol (positive)
            d4 = d2**2                                        # u_xxxx symbol approx via (d2)^2
            self.Lop = d2 - d4
        self.coeffs = _etdrk4_coeffs(self.Lop, dt)
        self.x = np.linspace(0, L, n, endpoint=False)

    def _nonlinear_hat(self, vhat):
        n = self.n
        if self.conv == "spectral":
            vh = vhat * self.mask
            u = np.fft.irfft(vh, n=n, axis=-1)
            ux = np.fft.irfft(1j * self.k * vh, n=n, axis=-1)
            return -np.fft.rfft(u * ux, axis=-1) * self.mask
        u = np.fft.irfft(vhat, n=n, axis=-1)
        if self.conv == "upwind":
            F = 0.5 * u**2
            Fr = np.where(u > 0, F, np.roll(F, -1, axis=-1))
            Fl = np.where(np.roll(u, 1, axis=-1) > 0, np.roll(F, 1, axis=-1), F)
            conv = -(Fr - Fl) / self.dx
        else:
            ux = (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) / (2 * self.dx)
            conv = -u * ux
        return np.fft.rfft(conv, axis=-1)

    def step(self, u):
        E, E2, Q, f1, f2, f3 = self.coeffs
        v = np.fft.rfft(u, axis=-1)
        Nv = self._nonlinear_hat(v)
        a = E2 * v + Q * Nv
        Na = self._nonlinear_hat(a)
        b = E2 * v + Q * Na
        Nb = self._nonlinear_hat(b)
        c_ = E2 * a + Q * (2 * Nb - Nv)
        Nc = self._nonlinear_hat(c_)
        v = E * v + f1 * Nv + 2 * f2 * (Na + Nb) + f3 * Nc
        return np.fft.irfft(v, n=self.n, axis=-1)

    def rollout(self, u0, n_steps, warmup=0):
        u = np.array(u0, dtype=float)
        for _ in range(warmup):
            u = self.step(u)
        traj = []
        for _ in range(n_steps):
            u = self.step(u); traj.append(u.copy())
        return np.array(traj)


# ---------------- forced Burgers  u_t + u u_x = nu u_xx + f ----------------

def _dealias_mask(n):
    m = np.zeros(n // 2 + 1, dtype=bool)
    m[: n // 3 + 1] = True
    return m


class BurgersSolver:
    """Method-of-lines RK4. convection in {'upwind','centered','spectral'}.
    Diffusion: spectral multiplier for 'spectral', 3-point FD otherwise
    (mirrors the paper: solvers differ in the convection operator)."""
    def __init__(self, n=128, L=2 * np.pi, nu=0.04, dt=1.5e-3, m_sub=15,
                 convection="upwind", forcing=None):
        self.n, self.L, self.nu, self.dt, self.m = n, L, nu, dt, m_sub
        self.conv = convection
        self.dx = L / n
        self.k = 2 * np.pi * np.fft.rfftfreq(n, d=1.0 / n) / L * L  # mode index *1 (L=2pi -> kphys=mode)
        self.kphys = 2 * np.pi * np.arange(n // 2 + 1) / L
        self.mask = _dealias_mask(n)
        x = np.linspace(0, L, n, endpoint=False)
        self.x = x
        self.f = (0.3 * (np.sin(x) + np.sin(2 * x + 1) + 0.5 * np.sin(3 * x + 2))
                  if forcing is None else forcing)
        if convection == "spectral":
            self.diff_mult = -nu * self.kphys**2
        else:
            phi = 2 * np.pi * np.arange(n // 2 + 1) / n
            self.diff_mult = (-nu * (2 - 2 * np.cos(phi)) / self.dx**2)

    def rhs(self, u):
        if self.conv == "spectral":
            uh = np.fft.rfft(u, axis=-1) * self.mask
            ux = np.fft.irfft(1j * self.kphys * uh, n=self.n, axis=-1)
            prod = np.fft.rfft(u * ux, axis=-1) * self.mask
            conv = -np.fft.irfft(prod, n=self.n, axis=-1)
            diff = np.fft.irfft(self.diff_mult * np.fft.rfft(u, axis=-1), n=self.n, axis=-1)
        elif self.conv == "upwind":
            # upwind flux form derivative: (F_{i+1/2}-F_{i-1/2})/dx, F=u^2/2 upwinded
            F = 0.5 * u**2
            F_right = np.where(u > 0, F, np.roll(F, -1, axis=-1))  # F_{i+1/2}
            F_left = np.where(np.roll(u, 1, axis=-1) > 0, np.roll(F, 1, axis=-1), F)
            conv = -(F_right - F_left) / self.dx
            diff = self.nu * (np.roll(u, -1, axis=-1) - 2 * u + np.roll(u, 1, axis=-1)) / self.dx**2
        else:  # centered flux form
            F = 0.5 * u**2
            conv = -(np.roll(F, -1, axis=-1) - np.roll(F, 1, axis=-1)) / (2 * self.dx)
            diff = self.nu * (np.roll(u, -1, axis=-1) - 2 * u + np.roll(u, 1, axis=-1)) / self.dx**2
        return conv + diff + self.f

    def step(self, u):
        u = np.array(u, dtype=float)
        for _ in range(self.m):
            k1 = self.rhs(u); k2 = self.rhs(u + 0.5 * self.dt * k1)
            k3 = self.rhs(u + 0.5 * self.dt * k2); k4 = self.rhs(u + self.dt * k3)
            u = u + self.dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return u

    def rollout(self, u0, n_steps, warmup=0):
        u = np.array(u0, dtype=float)
        for _ in range(warmup):
            u = self.step(u)
        traj = []
        for _ in range(n_steps):
            u = self.step(u)
            traj.append(u.copy())
        return np.array(traj)


# ---------------- 2D advection-diffusion (linear) ----------------

class AdvDiff2D:
    """u_t + cx u_x + cy u_y = nu lap(u) on [0,2pi)^2, one macro-step dt_step.
    kind='spectral': exact multiplier. kind='upwind'/'centered': explicit
    FD (RK4 substeps, dt chosen stable in constructor by caller)."""
    def __init__(self, n=64, nu=0.02, cx=1.0, cy=0.5, dt_step=0.02, kind="spectral", sub=20):
        self.n, self.nu, self.cx, self.cy = n, nu, cx, cy
        self.dt_step, self.kind, self.sub = dt_step, kind, sub
        self.dx = 2 * np.pi / n
        k = np.fft.fftfreq(n, d=1.0 / n)  # integer modes
        self.KX, self.KY = np.meshgrid(k, k, indexing="ij")
        self.G_exact = np.exp((-nu * (self.KX**2 + self.KY**2)
                                - 1j * (cx * self.KX + cy * self.KY)) * dt_step)

    def step(self, u):
        if self.kind == "spectral":
            Uh = np.fft.fft2(u, axes=(-2, -1))
            return np.real(np.fft.ifft2(Uh * self.G_exact, axes=(-2, -1)))
        dt = self.dt_step / self.sub
        def rhs(v):
            if self.kind == "upwind":
                dx_ = (v - np.roll(v, 1, axis=-2)) / self.dx if self.cx > 0 else (np.roll(v, -1, axis=-2) - v) / self.dx
                dy_ = (v - np.roll(v, 1, axis=-1)) / self.dx if self.cy > 0 else (np.roll(v, -1, axis=-1) - v) / self.dx
            else:
                dx_ = (np.roll(v, -1, axis=-2) - np.roll(v, 1, axis=-2)) / (2 * self.dx)
                dy_ = (np.roll(v, -1, axis=-1) - np.roll(v, 1, axis=-1)) / (2 * self.dx)
            lap = (np.roll(v, 1, -2) + np.roll(v, -1, -2) + np.roll(v, 1, -1) + np.roll(v, -1, -1) - 4 * v) / self.dx**2
            return -self.cx * dx_ - self.cy * dy_ + self.nu * lap
        v = np.array(u, dtype=float)
        for _ in range(self.sub):
            k1 = rhs(v); k2 = rhs(v + 0.5 * dt * k1); k3 = rhs(v + 0.5 * dt * k2); k4 = rhs(v + dt * k3)
            v = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return v


# ---------------- 2D forced Navier-Stokes (vorticity) ----------------

class NavierStokes2D:
    """2D forced incompressible Navier-Stokes in vorticity form
        w_t + u . grad w = nu lap(w) + f,   u = (-psi_y, psi_x),
        -lap(psi) = w
    on [0,2pi)^2.  kind='spectral' is dealiased pseudo-spectral RK4;
    kind='upwind'/'centered' uses finite-difference advection/diffusion
    with the same macro-step and RK4 substeps (spectral Poisson inversion).
    """
    def __init__(self, n=32, nu=0.01, dt_step=0.05, sub=20, kind="spectral",
                 forcing_amp=0.3, drag=0.0):
        self.n, self.nu, self.dt_step, self.sub, self.kind = n, nu, dt_step, sub, kind
        self.drag = drag
        self.dx = 2 * np.pi / n
        k = np.fft.fftfreq(n, d=1.0 / n)
        self.KX, self.KY = np.meshgrid(k, k, indexing="ij")
        self.K2 = self.KX ** 2 + self.KY ** 2
        self.K2_safe = np.where(self.K2 == 0, 1.0, self.K2)
        self.mask = ((np.abs(self.KX) <= n // 3) & (np.abs(self.KY) <= n // 3))
        self.mask = self.mask.astype(float)
        x = np.linspace(0, 2 * np.pi, n, endpoint=False)
        X, Y = np.meshgrid(x, x, indexing="ij")
        # low-mode zero-mean vorticity forcing
        self.f = forcing_amp * (np.sin(X) + np.sin(2 * Y) + 0.5 * np.cos(X + Y))
        self.f_hat = np.fft.fft2(self.f)

    def _vel_hat(self, Wh):
        # -laplacian(psi) = w  =>  psi_hat = -w_hat / |k|^2
        psi = -Wh / self.K2_safe
        psi_hat = np.where(self.K2 > 0, psi, 0.0)
        uh = -1j * self.KY * psi_hat
        vh = 1j * self.KX * psi_hat
        return uh, vh

    def rhs(self, w):
        Wh = np.fft.fft2(np.real(w), axes=(-2, -1))
        uh, vh = self._vel_hat(Wh)
        if self.kind == "spectral":
            Wh_m = Wh * self.mask
            uh, vh = self._vel_hat(Wh_m)
            u = np.real(np.fft.ifft2(uh, axes=(-2, -1)))
            v = np.real(np.fft.ifft2(vh, axes=(-2, -1)))
            wx = np.real(np.fft.ifft2(1j * self.KX * Wh_m, axes=(-2, -1)))
            wy = np.real(np.fft.ifft2(1j * self.KY * Wh_m, axes=(-2, -1)))
            adv_hat = np.fft.fft2(u * wx + v * wy, axes=(-2, -1)) * self.mask
            conv = np.real(np.fft.ifft2(adv_hat, axes=(-2, -1)))
            diff = np.real(np.fft.ifft2(-(self.nu * self.K2 + self.drag) * Wh_m, axes=(-2, -1)))
            return -conv + diff + self.f
        u = np.real(np.fft.ifft2(uh, axes=(-2, -1)))
        v = np.real(np.fft.ifft2(vh, axes=(-2, -1)))
        if self.kind == "upwind":
            wx = np.where(u > 0, (w - np.roll(w, 1, -2)) / self.dx,
                          (np.roll(w, -1, -2) - w) / self.dx)
            wy = np.where(v > 0, (w - np.roll(w, 1, -1)) / self.dx,
                          (np.roll(w, -1, -1) - w) / self.dx)
        else:
            wx = (np.roll(w, -1, -2) - np.roll(w, 1, -2)) / (2 * self.dx)
            wy = (np.roll(w, -1, -1) - np.roll(w, 1, -1)) / (2 * self.dx)
        conv = u * wx + v * wy
        lap = (np.roll(w, 1, -2) + np.roll(w, -1, -2) +
               np.roll(w, 1, -1) + np.roll(w, -1, -1) - 4 * w) / self.dx ** 2
        return -conv + self.nu * lap - self.drag * w + self.f

    def step(self, w):
        dt = self.dt_step / self.sub
        v = np.array(w, dtype=float)
        for _ in range(self.sub):
            k1 = self.rhs(v); k2 = self.rhs(v + 0.5 * dt * k1)
            k3 = self.rhs(v + 0.5 * dt * k2); k4 = self.rhs(v + dt * k3)
            v = v + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return v

    def rollout(self, w0, n_steps, warmup=0):
        w = np.array(w0, dtype=float)
        for _ in range(warmup):
            w = self.step(w)
        traj = []
        for _ in range(n_steps):
            w = self.step(w); traj.append(w.copy())
        return np.array(traj)
