"""Standalone tests for TF32=0, Gaspari-Cohn, Theorem 3.1 invariants, and equivariance."""
from __future__ import annotations

import pathlib
import tomllib
import unittest

import torch
import torch.nn.functional as F

import flowgc

from flowgc.geometry import Globe, N
from flowgc.kernels import gaspari_cohn, torus_chordal_1d, torus_chordal_kernel
from flowgc.models.flowgc_13l import FlowGCNetLoc3D13L, FULL as FULL_13L, LV as LV_13L
from flowgc.models.flowgc_2d import FlowGCNetLoc, localization_tables, pair_localization
from flowgc.models.flowgc_3d import FlowGCNetLoc3Dv2, FLOW
from flowgc.runtime import bootstrap
from flowgc.solvers import audit, solve


class TestTheorem31(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev = bootstrap(2026, "cpu")
        lat = torch.arange(-87.1875, 90.0, 5.625, device=cls.dev)
        lon = torch.arange(0.0, 360.0, 5.625, device=cls.dev)
        cls.globe3 = Globe(lat, lon, torch.tensor([500.0, 700.0, 850.0], device=cls.dev))
        levels13 = torch.tensor(
            [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
            device=cls.dev, dtype=torch.float32,
        )
        cls.globe13 = Globe(lat, lon, levels13, lv=LV_13L)

    def test_tf32_disabled(self) -> None:
        bootstrap(2026, "cpu")
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)
        self.assertEqual(torch.get_float32_matmul_precision(), "highest")

    def test_gaspari_cohn_boundaries(self) -> None:
        d = torch.tensor([0.0, 250.0, 1000.0, 1500.0, 2000.0, 2000.001, 5000.0], dtype=torch.float64)
        vals = gaspari_cohn(d, 1000.0)
        self.assertEqual(vals.dtype, torch.float32)
        self.assertAlmostEqual(vals[0].item(), 1.0, places=7)
        self.assertEqual(vals[4].item(), 0.0)
        self.assertEqual(vals[6].item(), 0.0)
        self.assertTrue(torch.all(vals[:-1] >= vals[1:]).item())

    def test_3d_3level_theorem31(self) -> None:
        g = torch.Generator(device=self.dev).manual_seed(1763)
        dim = 15 * N
        nodes = torch.randperm(dim, generator=g, device=self.dev)[:256]
        u = F.normalize(torch.randn(dim, 32, generator=g, device=self.dev), dim=1).view(dim, 4, 8)
        lam = self.globe3.pair(u, nodes, nodes)
        ay = torch.randn(8, 256, generator=g, device=self.dev)
        ay = ay - ay.mean(0, keepdim=True)
        stats = audit(lam, ay)
        self.assertGreaterEqual(stats["lambda_min"], -1e-6)
        self.assertGreaterEqual(stats["schur_min"], -1e-6)
        self.assertLess(stats["diag_error"], 1e-6)
        self.assertLess(stats["symmetry_error"], 1e-6)
        far = self.globe3.dh[nodes[:, None] % N, nodes % N] > 7200.0
        self.assertEqual(lam[far].abs().max().item(), 0.0)
        _, info = solve(lam, ay, torch.randn(256, 1, generator=g, device=self.dev))
        self.assertEqual(info.item(), 0)

    def test_3d_13level_anchor_and_theorem31(self) -> None:
        g = torch.Generator(device=self.dev).manual_seed(2026)
        model = FlowGCNetLoc3D13L(FULL_13L).to(self.dev).eval()
        with torch.no_grad():
            u = model(torch.randn(1, 21, 13, 32, 64, generator=g, device=self.dev)).view(-1, 4, 8)
        idx = torch.arange(5, device=self.dev) * (13 * N) + 123
        h0 = self.globe13.hh[:, idx[:, None] % N, idx % N]
        v0 = self.globe13.vv[:, (idx[:, None] // N) % 13, (idx // N) % 13]
        lam0 = (torch.bmm(u[idx].transpose(0, 1), u[idx].permute(1, 2, 0)) * h0 * v0).sum(0)
        self.assertLess((lam0.diag() - 1.0).abs().max().item(), 1e-6)
        off = lam0[~torch.eye(5, dtype=torch.bool, device=self.dev)]
        self.assertLess((off - 0.25).abs().max().item(), 1e-6)

        nodes = torch.randperm(u.size(0), generator=g, device=self.dev)[:192]
        h = self.globe13.hh[:, nodes[:, None] % N, nodes % N]
        v = self.globe13.vv[:, (nodes[:, None] // N) % 13, (nodes // N) % 13]
        lam = (torch.bmm(u[nodes].transpose(0, 1), u[nodes].permute(1, 2, 0)) * h * v).sum(0)
        ay = torch.randn(8, 192, generator=g, device=self.dev)
        ay = ay - ay.mean(0, keepdim=True)
        stats = audit(lam, ay)
        self.assertGreaterEqual(stats["lambda_min"], -1e-6)
        self.assertGreaterEqual(stats["schur_min"], -1e-6)
        self.assertLess(stats["diag_error"], 1e-6)

    def test_equivariance_2d_and_3d(self) -> None:
        g = torch.Generator(device=self.dev).manual_seed(99)
        m2 = FlowGCNetLoc().to(self.dev).eval()
        xb = torch.randn(1, 2, 64, 64, generator=g, device=self.dev)
        ens = torch.randn(1, 8, 2, 64, 64, generator=g, device=self.dev)
        with torch.no_grad():
            u1 = m2(xb, ens)
            u2 = m2(xb.roll((7, -11), (-2, -1)), ens.roll((7, -11), (-2, -1)))
        self.assertLess((u1.roll((7, -11), (-2, -1)) - u2).abs().max().item(), 1e-5)

        localization_tables(self.dev)
        d = torch.randint(0, 8192, (128,), generator=g, device=self.dev)
        lam2 = pair_localization(u1, d, d)
        ay2 = torch.randn(8, 128, generator=g, device=self.dev)
        ay2 = ay2 - ay2.mean(0, keepdim=True)
        self.assertGreaterEqual(audit(lam2, ay2)["lambda_min"], -1e-6)

        m3 = FlowGCNetLoc3Dv2(FLOW).to(self.dev).eval()
        with torch.no_grad():
            for p in m3.parameters():
                if p.ndim >= 2:
                    p.add_(0.02 * torch.randn(p.shape, generator=g, device=self.dev))
            x3 = torch.randn(1, 37, 32, 64, generator=g, device=self.dev)
            o1 = m3.net(x3)
            o2 = m3.net(x3.roll(13, dims=-1))
        self.assertLess((o1.roll(13, dims=-1) - o2).abs().max().item(), 1e-5)

    def test_torus_chordal_unconditional_psd(self) -> None:
        grid = 64
        yy, xx = torch.meshgrid(
            torch.arange(grid, device=self.dev, dtype=torch.float64),
            torch.arange(grid, device=self.dev, dtype=torch.float64),
            indexing="ij",
        )
        dy_ch = (grid / torch.pi) * torch.sin(torch.pi * yy / grid).abs()
        dx_ch = (grid / torch.pi) * torch.sin(torch.pi * xx / grid).abs()

        def gc_fp64(d: torch.Tensor, r: float) -> torch.Tensor:
            x = d / r
            a, b = x.clamp_max(1.0), x.clamp(1.0, 2.0)
            near = 1 + a * a * (-5 / 3 + a * (5 / 8 + a * (0.5 - 0.25 * a)))
            far = 4 + b * (-5 + b * (5 / 3 + b * (5 / 8 + b * (-0.5 + b / 12)))) - 2 / (3 * b)
            return torch.where(x <= 1.0, near, torch.where(x < 2.0, far, 0.0))

        for radius in (4.0, 8.0, 14.0, 22.0):
            # Exact FP64 FFT spectrum (gaspari_cohn returns FP32 by API contract)
            kc = gc_fp64(dy_ch, radius) * gc_fp64(dx_ch, radius)
            min_eig = torch.fft.fft2(kc).real.min().item()
            self.assertGreater(min_eig, 0.0, f"Non-positive FP64 FFT eigenvalue at L={radius}: {min_eig}")
            # Verify FP32 gaspari_cohn matches exact FP64 within single-precision tolerance
            kc_f32 = (gaspari_cohn(dy_ch, radius) * gaspari_cohn(dx_ch, radius)).double()
            self.assertLess((kc - kc_f32).abs().max().item(), 1e-6)

        g = torch.Generator(device=self.dev).manual_seed(917)
        nodes = torch.randint(0, 2 * grid * grid, (128,), generator=g, device=self.dev)
        sp = nodes % (grid * grid)
        u = F.normalize(torch.randn(128, 32, generator=g, device=self.dev), dim=1).view(128, 4, 8)
        lam = torch.zeros((128, 128), device=self.dev, dtype=torch.float32)
        for s, radius in enumerate((4.0, 8.0, 14.0, 22.0)):
            k = torus_chordal_kernel(grid, radius, device=self.dev)
            lam = lam + (u[:, s] @ u[:, s].T) * k[sp[:, None], sp[None, :]]
        ay = torch.randn(8, 128, generator=g, device=self.dev)
        ay = ay - ay.mean(0, keepdim=True)
        stats = audit(lam, ay)
        self.assertGreaterEqual(stats["lambda_min"], -1e-6)
        self.assertGreaterEqual(stats["schur_min"], -1e-6)
        self.assertLess(stats["diag_error"], 1e-6)
        self.assertEqual(torus_chordal_1d(grid, self.dev).shape, (grid, grid))

    def test_2d_default_localization_tables_chordal_psd(self) -> None:
        _, k_default = localization_tables(self.dev)
        _, k_wrapped = localization_tables(self.dev, kernel="wrapped")
        self.assertEqual(k_default.shape, (4, 64, 64))
        d1 = torus_chordal_1d(64, device=self.dev)[0]

        def gc_fp64(d: torch.Tensor, r: float) -> torch.Tensor:
            x = d / r
            a, b = x.clamp_max(1.0), x.clamp(1.0, 2.0)
            near = 1 + a * a * (-5 / 3 + a * (5 / 8 + a * (0.5 - 0.25 * a)))
            far = 4 + b * (-5 + b * (5 / 3 + b * (5 / 8 + b * (-0.5 + b / 12)))) - 2 / (3 * b)
            return torch.where(x <= 1.0, near, torch.where(x < 2.0, far, 0.0))

        for s, radius in enumerate((4.0, 8.0, 14.0, 22.0)):
            k1_64 = gc_fp64(d1, radius)
            kc_64 = k1_64[:, None] * k1_64[None, :]
            self.assertGreater(torch.fft.fft2(kc_64).real.min().item(), 0.0)
            self.assertLess((k_default[s].double() - kc_64).abs().max().item(), 1e-6)
            # FP32 quantization roundoff across 4,096 FFT entries stays tiny (~2e-6),
            # unlike wrapped Euclidean which turns strongly indefinite (-1.37 at L=22).
            self.assertGreater(torch.fft.fft2(k_default[s].double()).real.min().item(), -5e-6)
        # Wrapped Euclidean turns strongly indefinite at L=22 while chordal stays PSD.
        wrapped_l22 = torch.fft.fft2(k_wrapped[3].double()).real.min().item()
        self.assertLess(wrapped_l22, -1.0)
        # Verify Toeplitz template matches explicit torus_chordal_kernel on a sampled block.
        k_explicit = torus_chordal_kernel(64, 8.0, device=self.dev)
        idx = torch.tensor([0, 7, 63, 64, 127, 2000, 4095], device=self.dev)
        ya, xa = idx // 64, idx % 64
        tpl = k_default[1][(ya[:, None] - ya[None, :]) % 64, (xa[:, None] - xa[None, :]) % 64]
        self.assertLess((tpl - k_explicit[idx[:, None], idx[None, :]]).abs().max().item(), 1e-6)

    def test_proposition32_nonseparability_cross_ratio(self) -> None:
        # 2-level, 3-site cross-ratio witness from Proposition 3.2 (r_s = 2 suffices).
        # Sites i, j_W, j_E all within support; levels l1 != l2 within vertical support.
        u_base = torch.tensor([1.0, 0.0], dtype=torch.float64)
        u_orth = torch.tensor([0.0, 1.0], dtype=torch.float64)
        rho_h_w = float(gaspari_cohn(torch.tensor(300.0), 900.0))
        rho_h_e = float(gaspari_cohn(torch.tensor(300.0), 900.0))
        rho_v_11 = float(gaspari_cohn(torch.tensor(0.0), 0.5))
        rho_v_12 = float(gaspari_cohn(torch.tensor(0.2), 0.5))

        lam_l1_w = float(u_base @ u_base) * rho_h_w * rho_v_11
        lam_l1_e = float(u_base @ u_base) * rho_h_e * rho_v_11
        lam_l2_w = float(u_base @ u_base) * rho_h_w * rho_v_12
        lam_l2_e = float(u_base @ u_orth) * rho_h_e * rho_v_12

        lhs = lam_l1_w * lam_l2_e
        rhs = lam_l1_e * lam_l2_w
        self.assertEqual(lhs, 0.0)
        self.assertGreater(rhs, 0.0)
        self.assertNotAlmostEqual(lhs, rhs, places=6)

    def test_version_sync_and_top_level_exports(self) -> None:
        pyproject_path = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        self.assertEqual(flowgc.__version__, data["project"]["version"])
        self.assertTrue(hasattr(flowgc, "torus_chordal_1d"))
        self.assertTrue(hasattr(flowgc, "torus_chordal_kernel"))
        self.assertIn("torus_chordal_1d", flowgc.__all__)
        self.assertIn("torus_chordal_kernel", flowgc.__all__)


if __name__ == "__main__":
    unittest.main()
