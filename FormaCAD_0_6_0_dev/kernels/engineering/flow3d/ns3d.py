"""Transient 3-D incompressible Navier-Stokes on a staggered (MAC) grid, second order in space and time.

    du/dt + div(u u) = -grad p + nu lap u + f,   div u = 0

Discretisation (Harlow and Welch, Phys. Fluids 8 (1965) 2182; Kim and Moin, JCP 59 (1985) 308):
  * staggered velocities (u on x-faces, v on y-faces, w on z-faces), pressure at cell centres;
  * convection in divergence form with central interpolation (second order, kinetic-energy conserving on uniform
    grids); diffusion by the 7-point Laplacian;
  * time: second-order Adams-Bashforth for convection and diffusion, then projection
        lap(phi) = div(u*) / dt,  u = u* - dt grad(phi)
    solved exactly (periodic directions by FFT, wall directions by the cosine transform), so the discrete
    divergence is zero to round-off;
  * boundaries: x periodic; y and z each periodic or no-slip walls (walls lie on cell faces; tangential ghosts are
    reflected, normal velocities on the walls are zero), which gives channel and rectangular-duct flows;
  * a uniform body force f_x (the mean pressure gradient) drives periodic duct / channel flow.

Stability: dt <= cfl * min(h / |u|_max) and the explicit viscous limit; run() checks both every step and raises
ConvergenceError on a non-finite field instead of returning it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dctn, idctn

from kernels.engineering.flow_core.errors import ConvergenceError, InputDataError


class NS3DError(InputDataError):
    """Bad grid, boundary or run settings for the 3-D solver."""


@dataclass
class NS3D:
    n: tuple[int, int, int]
    L: tuple[float, float, float]
    nu: float
    walls: tuple[bool, bool] = (False, False)  # (y walls, z walls); x is always periodic
    fx: float = 0.0
    t: float = 0.0
    u: np.ndarray = field(init=False, repr=False)
    v: np.ndarray = field(init=False, repr=False)
    w: np.ndarray = field(init=False, repr=False)
    _prev: tuple | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if min(self.n) < 4 or min(self.L) <= 0 or self.nu <= 0:
            raise NS3DError("need >= 4 cells per direction, positive lengths and viscosity")
        self.h = tuple(Li / ni for Li, ni in zip(self.L, self.n))
        nx, ny, nz = self.n
        self.u = np.zeros((nx, ny, nz))
        self.v = np.zeros((nx, ny, nz))  # v[:, j] is the face below cell j; with y walls v[:, 0] = 0 (wall)
        self.w = np.zeros((nx, ny, nz))
        self._prev = None

    # ------------------------------------------------------------------------------------------------ shifts
    def _sh(self, a: np.ndarray, d: int, s: int, kind: str) -> np.ndarray:
        """a shifted by s cells along axis d: returns a[i + s]; wall directions use ghosts by `kind`
        ('t' tangential: reflect (no-slip), 'n' normal face component: zero beyond the wall, 'c' cell scalar: copy)."""
        if d == 0 or not self.walls[d - 1]:
            return np.roll(a, -s, axis=d)
        out = np.roll(a, -s, axis=d)
        n = a.shape[d]
        idx = [slice(None)] * 3
        if s > 0:
            idx[d] = slice(n - s, n)
            edge = [slice(None)] * 3
            edge[d] = slice(n - 1, n)
            if kind == "t":
                out[tuple(idx)] = -a[tuple(edge)]
            elif kind == "n":
                out[tuple(idx)] = 0.0  # face beyond the top wall = the wall face itself (zero)
            else:
                out[tuple(idx)] = a[tuple(edge)]
        else:
            idx[d] = slice(0, -s)
            edge = [slice(None)] * 3
            edge[d] = slice(0, 1)
            if kind == "t":
                out[tuple(idx)] = -a[tuple(edge)]
            elif kind == "n":
                out[tuple(idx)] = 0.0
            else:
                out[tuple(idx)] = a[tuple(edge)]
        return out

    def _kinds(self, comp: int) -> list[str]:
        """Shift kind of velocity component `comp` along each axis."""
        return ["n" if d == comp else "t" for d in range(3)]

    # ------------------------------------------------------------------------------------------------ operators
    def _lap(self, a: np.ndarray, comp: int) -> np.ndarray:
        k = self._kinds(comp)
        return sum((self._sh(a, d, 1, k[d]) - 2 * a + self._sh(a, d, -1, k[d])) / self.h[d] ** 2 for d in range(3))

    def _conv(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        U = (self.u, self.v, self.w)
        out = []
        for c in range(3):
            a = U[c]
            kc = self._kinds(c)
            total = np.zeros_like(a)
            for d in range(3):
                if d == c:  # normal flux at cell centres: ((a_i + a_{i+1})/2)^2, difference back to the face
                    ctr = 0.5 * (a + self._sh(a, d, 1, kc[d]))
                    F = ctr * ctr
                    total += (F - self._sh(F, d, -1, "c")) / self.h[d]
                else:  # cross flux on edges between faces: (a interpolated along d) * (U_d interpolated along c)
                    b = U[d]
                    kb = self._kinds(d)
                    a_e = 0.5 * (self._sh(a, d, -1, kc[d]) + a)  # edge below along d
                    b_e = 0.5 * (self._sh(b, c, -1, kb[c]) + b)  # b at the same edge, from the two cells along c
                    F = a_e * b_e
                    total += (self._sh(F, d, 1, "n" if self.walls_dir(d) else "c") - F) / self.h[d]
            out.append(total)
        return tuple(out)  # type: ignore[return-value]

    def walls_dir(self, d: int) -> bool:
        return d > 0 and self.walls[d - 1]

    def _div(self, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
        return sum((self._sh(a, d, 1, "n") - a) / self.h[d] for d, a in enumerate((u, v, w)))

    def _poisson(self, rhs: np.ndarray) -> np.ndarray:
        """Solve lap(phi) = rhs: FFT in periodic axes, DCT-II (Neumann) in wall axes."""
        phat = np.fft.fft(rhs, axis=0)
        for d in (1, 2):
            phat = dctn(phat, type=2, axes=[d], norm="ortho") if self.walls_dir(d) else np.fft.fft(phat, axis=d)
        eig = np.zeros(self.n)
        for d in range(3):
            n = self.n[d]
            kk = np.arange(n)
            lam = (2 * np.cos(np.pi * kk / n) - 2) if self.walls_dir(d) else (2 * np.cos(2 * np.pi * kk / n) - 2)
            shape = [1, 1, 1]
            shape[d] = n
            eig = eig + lam.reshape(shape) / self.h[d] ** 2
        eig[0, 0, 0] = 1.0
        phat = phat / eig
        phat[0, 0, 0] = 0.0
        for d in (2, 1):
            phat = idctn(phat, type=2, axes=[d], norm="ortho") if self.walls_dir(d) else np.fft.ifft(phat, axis=d)
        return np.real(np.fft.ifft(phat, axis=0))

    # ------------------------------------------------------------------------------------------------ stepping
    def rhs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        C = self._conv()
        return (-C[0] + self.nu * self._lap(self.u, 0) + self.fx, -C[1] + self.nu * self._lap(self.v, 1),
                -C[2] + self.nu * self._lap(self.w, 2))  # fmt: skip

    def _wall_zero(self) -> None:
        if self.walls[0]:
            self.v[:, 0, :] = 0.0
        if self.walls[1]:
            self.w[:, :, 0] = 0.0

    def step(self, dt: float) -> None:
        R = self.rhs()
        if self._prev is None:  # first step: forward Euler start-up
            us = [a + dt * r for a, r in zip((self.u, self.v, self.w), R)]
        else:
            us = [a + dt * (1.5 * r - 0.5 * q) for a, r, q in zip((self.u, self.v, self.w), R, self._prev)]
        self._prev = R
        self.u, self.v, self.w = us
        self._wall_zero()
        phi = self._poisson(self._div(self.u, self.v, self.w) / dt)
        for d, name in enumerate(("u", "v", "w")):
            grad = (phi - self._sh(phi, d, -1, "c")) / self.h[d]
            setattr(self, name, getattr(self, name) - dt * grad)
        self._wall_zero()
        self.t += dt

    def stable_dt(self, cfl: float = 0.5) -> float:
        umax = max(float(np.max(np.abs(a))) for a in (self.u, self.v, self.w))
        conv = min(self.h) / umax if umax > 0 else np.inf
        visc = min(self.h) ** 2 / (6 * self.nu)
        return float(min(cfl * conv, 0.4 * visc))

    def run(self, t_end: float, dt: float | None = None, cfl: float = 0.5, max_steps: int = 2_000_000) -> int:
        if t_end <= self.t:
            raise NS3DError("t_end must be after the current time")
        steps = 0
        while self.t < t_end - 1e-14:
            h = min(dt or self.stable_dt(cfl), t_end - self.t)
            if dt is not None and dt > self.stable_dt(1.0) * 1.0001:
                raise NS3DError("time step above the stability limit", context={"dt": dt, "limit": self.stable_dt(1.0)})
            self.step(h)
            steps += 1
            if steps > max_steps:
                raise ConvergenceError("step budget exceeded", context={"t": self.t})
            if not (np.isfinite(self.u).all() and np.isfinite(self.v).all() and np.isfinite(self.w).all()):
                raise ConvergenceError("non-finite velocity", context={"t": self.t, "steps": steps})
        return steps

    def divergence_max(self) -> float:
        return float(np.max(np.abs(self._div(self.u, self.v, self.w))))

    def coords(self, comp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Grid coordinates of velocity component comp (face positions along comp, centres elsewhere)."""
        ax = []
        for d in range(3):
            n, hh = self.n[d], self.h[d]
            ax.append(np.arange(n) * hh if d == comp else (np.arange(n) + 0.5) * hh)
        return np.meshgrid(*ax, indexing="ij")
