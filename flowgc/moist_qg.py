"""
2D Coupled Moist Quasi-Geostrophic (Moist-QG) PDE Solver and Dataset Generator.

Generates physically consistent barotropic-moisture turbulent fields on a doubly-periodic
[0, 2*pi)^2 domain using GPU-accelerated pseudo-spectral RK4 with 2/3 Orszag dealiasing.
Produces realistic flow-dependent background forecast errors (x_true - x_b) and a
200-member ground-truth flow-dependent ensemble covariance reference.
"""

import math
from typing import Dict, Tuple

import torch


class MoistQGSolver:
    """Pseudo-spectral RK4 solver for 2D coupled vorticity-moisture dynamics."""

    def __init__(
        self,
        n: int = 64,
        dt: float = 0.01,
        beta: float = 1.5,
        r_drag: float = 0.05,
        nu_hyper: float = 5.0e-5,
        kappa_q: float = 5.0e-3,
        alpha_lh: float = 0.08,
        q0: float = 1.0,
        gamma_t: float = 0.65,
        psi_scale: float = 0.6,
        tau_c: float = 0.25,
        tau_e: float = 2.0,
        device: str = "cuda",
    ):
        self.n = n
        self.dt = dt
        self.beta = beta
        self.r_drag = r_drag
        self.nu_hyper = nu_hyper
        self.kappa_q = kappa_q
        self.alpha_lh = alpha_lh
        self.q0 = q0
        self.gamma_t = gamma_t
        self.psi_scale = psi_scale
        self.tau_c = tau_c
        self.tau_e = tau_e
        self.device = torch.device(device)

        # Grid and wavenumbers on [0, 2*pi)^2
        coords = torch.linspace(0.0, 2.0 * math.pi, n + 1, device=self.device)[:-1]
        self.yy, self.xx = torch.meshgrid(coords, coords, indexing="ij")

        k1d = torch.fft.fftfreq(n, d=1.0 / n, device=self.device)
        ky, kx = torch.meshgrid(k1d, k1d, indexing="ij")
        if n%2:
            raise ValueError("An even FFT grid is required")
        kx,ky=kx[:,:n//2+1],ky[:,:n//2+1]
        self.kx = kx
        self.ky = ky
        self.k2 = kx**2 + ky**2
        self.k4 = self.k2**2

        self.inv_k2 = torch.zeros_like(self.k2)
        nonzero = self.k2 > 0
        self.inv_k2[nonzero] = 1.0 / self.k2[nonzero]

        # 2/3 Orszag dealiasing mask
        k_cut = n // 3
        self.dealias = ((kx.abs() <= k_cut) & (ky.abs() <= k_cut)).to(torch.float32)

        # Stationary zonal jet vorticity forcing and meridional equilibrium humidity
        self.f_jet = 1.5 * torch.cos(4.0 * self.yy)
        self.q_eq = 0.55 + 0.65 * (torch.sin(self.yy) ** 2)

    def zeta_to_psi(self, zeta: torch.Tensor) -> torch.Tensor:
        zeta_hat = torch.fft.rfft2(zeta)
        psi_hat = -zeta_hat * self.inv_k2
        return torch.fft.irfft2(psi_hat).real

    def psi_to_zeta(self, psi: torch.Tensor) -> torch.Tensor:
        psi_hat = torch.fft.rfft2(psi)
        zeta_hat = -psi_hat * self.k2
        return torch.fft.irfft2(zeta_hat).real

    def _spectral_grad(self, field_hat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        df_dx = torch.fft.irfft2(1j * self.kx * field_hat).real
        df_dy = torch.fft.irfft2(1j * self.ky * field_hat).real
        return df_dx, df_dy

    def q_sat(self, psi: torch.Tensor) -> torch.Tensor:
        # Cyclonic low-pressure anomalies (negative psi) cool and lower saturation humidity
        arg = torch.clamp(psi / self.psi_scale, min=-2.0, max=2.0)
        return self.q0 * torch.exp(self.gamma_t * arg)

    def rhs(self, zeta: torch.Tensor, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zeta_hat = torch.fft.rfft2(zeta) * self.dealias
        psi_hat = -zeta_hat * self.inv_k2
        psi = torch.fft.irfft2(psi_hat).real

        dpsi_dx, dpsi_dy = self._spectral_grad(psi_hat)
        dzeta_dx, dzeta_dy = self._spectral_grad(zeta_hat)

        u = -dpsi_dy
        v = dpsi_dx

        # Advection of vorticity
        adv_zeta = u * dzeta_dx + v * dzeta_dy
        adv_zeta_hat = torch.fft.rfft2(adv_zeta) * self.dealias
        adv_zeta = torch.fft.irfft2(adv_zeta_hat).real

        # Moisture condensation sink & latent heating vorticity feedback
        q_pos = torch.clamp(q, min=0.0)
        cond = torch.relu(q_pos - self.q_sat(psi)) / self.tau_c
        cond_hat = torch.fft.rfft2(cond) * self.dealias
        lap_cond = torch.fft.irfft2(-self.k2 * cond_hat).real

        # Linear damping + hyperviscosity in spectral space
        diss_zeta = torch.fft.irfft2((-self.r_drag - self.nu_hyper * self.k4) * zeta_hat).real

        dzeta_dt = -adv_zeta - self.beta * dpsi_dx + self.alpha_lh * lap_cond + diss_zeta + self.f_jet

        # Moisture advection, evaporation source, condensation sink, and diffusion
        q_hat = torch.fft.rfft2(q_pos) * self.dealias
        dq_dx, dq_dy = self._spectral_grad(q_hat)
        adv_q = u * dq_dx + v * dq_dy
        adv_q_hat = torch.fft.rfft2(adv_q) * self.dealias
        adv_q = torch.fft.irfft2(adv_q_hat).real

        diff_q = torch.fft.irfft2(-self.kappa_q * self.k2 * q_hat).real
        evap = torch.relu(self.q_eq - q_pos) / self.tau_e

        dq_dt = -adv_q + evap - cond + diff_q
        return dzeta_dt, dq_dt

    @torch.no_grad()
    def step_rk4(self, zeta: torch.Tensor, q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dt = self.dt
        k1z, k1q = self.rhs(zeta, q)
        k2z, k2q = self.rhs(zeta + 0.5 * dt * k1z, torch.clamp(q + 0.5 * dt * k1q, min=0.0))
        k3z, k3q = self.rhs(zeta + 0.5 * dt * k2z, torch.clamp(q + 0.5 * dt * k2q, min=0.0))
        k4z, k4q = self.rhs(zeta + dt * k3z, torch.clamp(q + dt * k3q, min=0.0))

        zeta_next = zeta + (dt / 6.0) * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        q_next = torch.clamp(q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q), min=0.0)

        # Dealias vorticity to keep high-k energy clean
        zeta_next = torch.fft.irfft2(torch.fft.rfft2(zeta_next) * self.dealias).real
        return zeta_next, q_next

    @torch.no_grad()
    def integrate(self, zeta: torch.Tensor, q: torch.Tensor, n_steps: int) -> Tuple[torch.Tensor, torch.Tensor]:
        for _ in range(n_steps):
            zeta, q = self.step_rk4(zeta, q)
        return zeta, q

    @torch.no_grad()
    def sample_smooth_noise(
        self,
        batch_size: int,
        corr_k: float = 4.0,
        amplitude: float = 1.0,
    ) -> torch.Tensor:
        """Generate doubly-periodic isotropic Gaussian random fields with spectral decay."""
        white = torch.randn(batch_size, self.n, self.n, device=self.device)
        white_hat = torch.fft.rfft2(white)
        filt = torch.exp(-0.5 * self.k2 / (corr_k**2)) * self.dealias
        filt[0, 0] = 0.0
        field = torch.fft.irfft2(white_hat * filt).real
        std = field.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return amplitude * field / std

    @torch.no_grad()
    def random_initial_state(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        zeta0 = self.sample_smooth_noise(batch_size, corr_k=3.5, amplitude=2.5)
        q0 = torch.clamp(
            self.q_eq.unsqueeze(0) + self.sample_smooth_noise(batch_size, corr_k=3.0, amplitude=0.25),
            min=0.05,
        )
        return zeta0, q0
