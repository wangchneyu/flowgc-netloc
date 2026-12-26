"""Standalone numerical parity tests for matrix-free solvers against dense references."""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from flowgc.geometry import Globe, N, Network
from flowgc.moist_qg import MoistQGSolver
from flowgc.obs.nonlinear import NLNetwork, operators
from flowgc.runtime import bootstrap
from flowgc.solvers import fast_flowgc_update, solve


class TestSolvers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev = bootstrap(2026, "cpu")
        cls.lat = torch.arange(-87.1875, 90.0, 5.625, device=cls.dev)
        cls.lon = torch.arange(0.0, 360.0, 5.625, device=cls.dev)
        cls.levels3 = torch.tensor([500.0, 700.0, 850.0], device=cls.dev)
        cls.globe3 = Globe(cls.lat, cls.lon, cls.levels3)

    def test_fast_flowgc_update_matches_dense_reference(self) -> None:
        g = torch.Generator(device=self.dev).manual_seed(123)
        sites = torch.randperm(N, generator=g, device=self.dev)[:8].sort().values
        ch = torch.arange(15, device=self.dev)
        idx = (ch[:, None] * N + sites).flatten()
        raw = F.normalize(torch.randn(15 * N, 32, generator=g, device=self.dev), dim=1)
        A = torch.randn(6, 15 * N, generator=g, device=self.dev)
        A = A - A.mean(0, keepdim=True)
        rhs = torch.randn(len(idx), 2, generator=g, device=self.dev)
        probe = torch.randn(15 * N, 2, generator=g, device=self.dev)

        # Independent dense solve on a subset of state rows
        u_d = raw.clone().requires_grad_(True)
        u3_d = u_d.view(15 * N, 4, 8)
        lam_oo = self.globe3.pair(u3_d, idx, idx)
        ao = A[:, idx]
        S = lam_oo * (ao.T @ ao / (len(A) - 1))
        S.diagonal().add_(0.09)
        w = torch.linalg.solve(S, rhs)
        rows = torch.arange(0, 15 * N, 64, device=self.dev)
        lam_go = self.globe3.pair(u3_d, rows, idx)
        ref_rows = (lam_go * (A[:, rows].T @ ao / (len(A) - 1))) @ w

        u_f = raw.clone().requires_grad_(True)
        out_f, info = fast_flowgc_update(self.globe3, u_f.view(15 * N, 4, 8), A, ch, sites, rhs, tile=1024)
        self.assertEqual(info.item(), 0)
        self.assertLess((out_f[rows] - ref_rows).abs().max().item(), 3e-6)

        (out_f[rows] * probe[rows]).sum().backward()
        (ref_rows * probe[rows]).sum().backward()
        self.assertLess((u_f.grad - u_d.grad).abs().max().item(), 1e-5)

    def test_13l_partial_obs_lam_and_flow_delta(self) -> None:
        levels13 = torch.tensor(
            [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000],
            device=self.dev, dtype=torch.float32,
        )
        g13 = Globe(self.lat, self.lon, levels13, lv=(0.25, 0.55, 1.10, 2.20))
        gen = torch.Generator(device=self.dev).manual_seed(456)
        sites = torch.randperm(N, generator=gen, device=self.dev)[:4].sort().values
        ch = torch.tensor([v * 13 + l for v in range(5) for l in range(10)], device=self.dev)
        idx = (ch[:, None] * N + sites).flatten()
        net = Network(g13, 1, [(ch, sites)])
        o = F.normalize(torch.randn(net.M, 32, generator=gen, device=self.dev), dim=1)
        lam = net.obs_lam(o)
        self.assertLess((lam.diag() - 1.0).abs().max().item(), 1e-6)
        self.assertLess((lam - lam.T).abs().max().item(), 1e-6)

        u = F.normalize(torch.randn(5 * 13 * N, 32, generator=gen, device=self.dev), dim=1)
        a = torch.randn(4, 5 * 13 * N, generator=gen, device=self.dev)
        a = a - a.mean(0, keepdim=True)
        ao = a[:, idx]
        w, info = solve(lam, ao, torch.randn(net.M, 2, generator=gen, device=self.dev))
        self.assertEqual(info.item(), 0)
        delta = net.flow_delta(u, o, a, ao, w, tile=1024)
        self.assertEqual(delta.shape, (5 * 13 * N,))
        self.assertTrue(torch.isfinite(delta).all().item())

    def test_nonlinear_gather_first_and_moist_qg(self) -> None:
        g = self.globe3
        g.weights = torch.tensor([[0.55, 0.35, 0.10], [0.10, 0.35, 0.55]], device=self.dev)[:, :, None]
        g.beta = torch.tensor([0.30, 0.50], device=self.dev)[:, None, None]
        g.peff = torch.tensor([600.0, 800.0], device=self.dev, dtype=torch.float64).log()
        g.qref = torch.tensor([[0.004], [0.006], [0.008]], device=self.dev)
        g.sigma = torch.ones(23, device=self.dev)
        nl_net = NLNetwork(g, 3, torch.arange(160), torch.arange(200, 440))
        x = torch.randn(5, 3, 32, 64, device=self.dev).abs() * 0.01 + 0.001
        ref = operators(x, g.weights, g.beta, g.qref)[..., nl_net.types, nl_net.loc] / nl_net.scale
        self.assertLess((nl_net.observe(x) - ref).abs().max().item(), 1e-6)

        solver = MoistQGSolver(device=self.dev)
        zeta = torch.randn(1, 64, 64, device=self.dev) * 0.05
        q = torch.rand(1, 64, 64, device=self.dev) * 0.1
        zn, qn = solver.integrate(zeta, q, 4)
        self.assertTrue(torch.isfinite(zn).all().item())
        self.assertTrue(torch.isfinite(qn).all().item())


if __name__ == "__main__":
    unittest.main()
