"""Standalone tests for the pluggable `FlowGCLocalizer` API."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from flowgc import FlowGCLocalizer, Globe, PRESETS, audit, gaspari_cohn, solve


class TestAPI(unittest.TestCase):
    def test_exports(self) -> None:
        self.assertTrue(all(p in PRESETS for p in ("2d", "3d_5p625", "3d_1p5", "3d_13l")))
        self.assertIsNotNone(Globe)
        self.assertIsNotNone(gaspari_cohn)
        self.assertIsNotNone(solve)
        self.assertIsNotNone(audit)

    def test_presets_assimilate_audit_and_grad(self) -> None:
        g = torch.Generator().manual_seed(2026)

        # 2D Moist-QG
        loc2d = FlowGCLocalizer(preset="2d", device="cpu").eval()
        xb2 = torch.randn(2, 64, 64, generator=g)
        ens2 = xb2.unsqueeze(0) + 0.1 * torch.randn(8, 2, 64, 64, generator=g)
        mask2 = torch.zeros_like(xb2)
        mask2[:, ::16, ::16] = 1.0
        obs2 = xb2 + 0.05 * torch.randn(2, 64, 64, generator=g)
        xa2, dx2, d2 = loc2d.assimilate(xb2, ens2, obs2, obs_mask=mask2, return_diagnostics=True)
        self.assertEqual(xa2.shape, xb2.shape)
        self.assertTrue(torch.allclose(xa2 - xb2, dx2))
        self.assertEqual(d2["cholesky_info"], 0)
        self.assertGreaterEqual(d2["lambda_min"], -1e-6)
        self.assertGreaterEqual(d2["schur_min"], -1e-6)
        self.assertLess(d2["diag_error"], 1e-6)

        # 3D 5.625 deg + checkpoint save/reload + backward pass
        loc3 = FlowGCLocalizer(preset="3d_5p625", device="cpu").eval()
        xb3 = torch.randn(5, 3, 32, 64, generator=g)
        ens3 = xb3.unsqueeze(0) + 0.1 * torch.randn(6, 5, 3, 32, 64, generator=g)
        sites3 = torch.arange(0, 12, dtype=torch.long)
        obs3 = torch.randn(15 * len(sites3), generator=g)
        xa3, dx3, d3 = loc3.assimilate(xb3, ens3, obs3, obs_sites=sites3, return_diagnostics=True)
        self.assertEqual(xa3.shape, xb3.shape)
        self.assertEqual(d3["cholesky_info"], 0)
        self.assertGreaterEqual(d3["lambda_min"], -1e-6)
        self.assertGreaterEqual(d3["schur_min"], -1e-6)
        self.assertLess(d3["diag_error"], 1e-6)
        self.assertGreaterEqual(loc3.audit_psd(xb3, ens3, obs_sites=sites3)["lambda_min"], -1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.pt"
            torch.save({"model": loc3.model.state_dict()}, ckpt)
            reloaded = FlowGCLocalizer.from_pretrained("3d_5p625", checkpoint=ckpt, device="cpu")
            xa3_r, _ = reloaded.assimilate(xb3, ens3, obs3, obs_sites=sites3)
            self.assertLess((xa3_r - xa3).abs().max().item(), 1e-6)

        loc3.train()
        out3 = loc3(xb3, ens3, obs3, obs_sites=sites3)
        out3.square().mean().backward()
        self.assertIsNotNone(loc3.model.alpha_res.grad)
        self.assertTrue(torch.isfinite(loc3.model.alpha_res.grad).item())

        # 3D 13-level
        loc13 = FlowGCLocalizer(preset="3d_13l", device="cpu").eval()
        xb13 = torch.randn(5, 13, 32, 64, generator=g)
        ens13 = xb13.unsqueeze(0) + 0.1 * torch.randn(4, 5, 13, 32, 64, generator=g)
        sites13 = torch.arange(0, 4, dtype=torch.long)
        ch13 = torch.arange(0, 65, dtype=torch.long)
        obs13 = torch.randn(len(ch13) * len(sites13), generator=g)
        xa13, _, d13 = loc13.assimilate(xb13, ens13, obs13, obs_sites=sites13, obs_channels=ch13, return_diagnostics=True)
        self.assertEqual(xa13.shape, xb13.shape)
        self.assertEqual(d13["cholesky_info"], 0)
        self.assertGreaterEqual(d13["lambda_min"], -1e-6)
        self.assertLess(d13["diag_error"], 1e-6)

        # 3D 1.5 deg high-res
        loc_hi = FlowGCLocalizer(preset="3d_1p5", device="cpu").eval()
        xb_hi = torch.randn(5, 3, 121, 240, generator=g)
        ens_hi = xb_hi.unsqueeze(0) + 0.1 * torch.randn(4, 5, 3, 121, 240, generator=g)
        sites_hi = torch.arange(0, 3, dtype=torch.long)
        obs_hi = torch.randn(15 * len(sites_hi), generator=g)
        xa_hi, _, d_hi = loc_hi.assimilate(xb_hi, ens_hi, obs_hi, obs_sites=sites_hi, return_diagnostics=True)
        self.assertEqual(xa_hi.shape, xb_hi.shape)
        self.assertEqual(d_hi["cholesky_info"], 0)
        self.assertGreaterEqual(d_hi["lambda_min"], -1e-6)
        self.assertLess(d_hi["diag_error"], 1e-6)


if __name__ == "__main__":
    unittest.main()
