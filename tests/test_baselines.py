"""Standalone tests for baselines, RTPS guard, sensitivity gates, atomic IO, and CLI help."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from flowgc.geometry import Globe, N
from flowgc.io_utils import atomic_save_json, atomic_save_torch
from flowgc.models.baselines import ALPHA_INF_GRID, DiffParamGC3D, apply_rtps, repair_cross, repair_obs
from flowgc.models.generative import SphericalUNet, infer_diffda_ddim
from flowgc.runners.sensitivity_gates import compute_gates
from flowgc.runtime import ROOT, bootstrap


class TestBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dev = bootstrap(2026, "cpu")
        lat = torch.arange(-87.1875, 90.0, 5.625, device=cls.dev)
        lon = torch.arange(0.0, 360.0, 5.625, device=cls.dev)
        cls.globe = Globe(lat, lon, torch.tensor([500.0, 700.0, 850.0], device=cls.dev))

    def test_diff_param_gc_symmetry_breaking(self) -> None:
        model = DiffParamGC3D().to(self.dev)
        lh0, lv0 = model.radii()
        self.assertGreater(lh0.std().item(), 100.0)
        self.assertGreater(lv0.std().item(), 0.1)
        g = torch.Generator(device=self.dev).manual_seed(11)
        sites = torch.randperm(N, generator=g, device=self.dev)[:8].sort().values
        ch = torch.arange(15, device=self.dev)
        net = type("NetView", (), {"ch": ch, "sites": sites, "idx": (ch[:, None] * N + sites).flatten()})()
        A = torch.randn(6, 15 * N, generator=g, device=self.dev)
        A = A - A.mean(0, keepdim=True)
        out, info = model.update(self.globe, A, net, torch.randn(len(net.idx), 1, generator=g, device=self.dev))
        self.assertEqual(info.item(), 0)
        out.square().mean().backward()
        self.assertGreater(model.radii()[0].std().item(), 1.0)
        self.assertGreater(model.log_lh.grad.abs().sum().item(), 0.0)

    def test_rtps_zero_spread_guard(self) -> None:
        self.assertGreater(max(ALPHA_INF_GRID), 1.15)
        g = torch.Generator(device=self.dev).manual_seed(22)
        prior = torch.randn(8, 2, 16, 16, generator=g, device=self.dev)
        post = prior * 0.5 + 0.3
        post[:, :, 0, 0] = post[:, :, 0, 0].mean(0, keepdim=True)
        out = apply_rtps(prior, post, alpha_rtps=0.6)
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertLess((out.mean(0) - post.mean(0)).abs().max().item(), 1e-6)

    def test_fp64_psd_projection(self) -> None:
        g = torch.Generator(device=self.dev).manual_seed(33)
        raw = torch.randn(48, 48, generator=g, device=self.dev)
        indef = 0.5 * (raw + raw.T)
        indef.diagonal().fill_(1.0)
        for mode in ("shift", "nystrom", "obs_only_renorm"):
            lam, vp, c = repair_obs(indef, mode=mode)
            lam_d = lam.double()
            self.assertGreaterEqual(torch.linalg.eigvalsh(0.5 * (lam_d + lam_d.T))[0].item(), -1e-6)
            if mode in ("shift", "obs_only_renorm"):
                self.assertLess((lam_d.diagonal() - 1.0).abs().max().item(), 1e-6)
            if mode == "nystrom":
                self.assertTrue(torch.isfinite(repair_cross(torch.randn(16, 48, generator=g), torch.arange(16), torch.arange(48), vp, c)).all().item())

    def test_spherical_unet_factored_parity(self) -> None:
        model = SphericalUNet(77, 15, use_time=True).to(self.dev).eval()
        with torch.no_grad():
            model.out_conv.weight.fill_(0.01)
        g = torch.Generator(device=self.dev).manual_seed(44)
        x = torch.randn(2, 15, 32, 64, generator=g, device=self.dev)
        cond = torch.randn(2, 62, 32, 64, generator=g, device=self.dev)
        t = torch.tensor([0.3, 0.8], device=self.dev)
        with torch.no_grad():
            ref = model(torch.cat([x, cond], dim=1), t)
            fast = model(x, t, static=model.static_condition(cond))
        self.assertLess((fast - ref).abs().max().item(), 1e-5)
        self.assertEqual(infer_diffda_ddim(model, cond, n_steps=2, gen=torch.Generator().manual_seed(5)).shape, (2, 15, 32, 64))

    def test_gates_atomic_io_and_scripts_help(self) -> None:
        weight_names = ["default_ref", "cov_0.00", "cov_0.05", "cov_0.50", "spread_0.00", "spread_0.20", "tv_0.00", "tv_0.10", "scales_1", "gamma0_1.00"]
        fake = {
            n: {
                "config": {"name": n, "S": 1 if n == "scales_1" else 4},
                "rel_da_skill_gain_pct": 0.6 if n == "scales_1" else 30.0,
                "psd_audit": {"psd_violation_pct": 0.0, "diag_error_max": 1e-7},
                "tables": {"A": {"IGRA_Real_Network": {"K8": {"combined_norm_rmse": 0.887 if n == "scales_1" else (0.875 if n == "gamma0_1.00" else 0.860), "cholesky_fail_pct": 0.0}}}},
            }
            for n in weight_names
        }
        gates = compute_gates(fake)
        self.assertTrue(gates["SENS-2"]["pass"])
        self.assertTrue(gates["SENS-3"]["pass"])

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            atomic_save_json({"ok": True}, tp / "a.json")
            self.assertTrue(json.loads((tp / "a.json").read_text(encoding="utf-8"))["ok"])
            atomic_save_torch({"v": torch.ones(2)}, tp / "a.pt")
            self.assertEqual(torch.load(tp / "a.pt", weights_only=True)["v"].sum().item(), 2.0)

        env = {"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
        for script in sorted((ROOT / "scripts").glob("*.py")):
            proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, env={**__import__("os").environ, **env})
            self.assertEqual(proc.returncode, 0, f"{script.name}: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
