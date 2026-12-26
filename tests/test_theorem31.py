"""Standalone tests for TF32=0, Gaspari-Cohn, Theorem 3.1 invariants, and equivariance."""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from flowgc.geometry import Globe, N
from flowgc.kernels import gaspari_cohn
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


if __name__ == "__main__":
    unittest.main()
