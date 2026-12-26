"""Drop-in pluggable PyTorch API for FlowGC-NetLoc ensemble data assimilation."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from .features import dynamics, dynamics13, dynamics_hires, features13, features_hires, features_v2
from .geometry import Globe, Network
from .highres import GlobeHiRes, FlowGCNetLoc3DHiRes, Network as HiResNetwork
from .models.flowgc_13l import FULL as FULL_13L, FlowGCNetLoc3D13L, LEVELS as LEVELS_13L, LV as LV_13L
from .models.flowgc_2d import FlowGCNetLocV2, enkf_update, localization_tables, pair_localization
from .models.flowgc_3d import FLOW, FlowGCNetLoc3Dv2
from .runtime import ROOT, bootstrap
from .solvers import audit, fast_flowgc_update, flow_obs, solve

PRESETS: dict[str, dict[str, Any]] = {
    "2d": {
        "kind": "2d",
        "shape": (2, 64, 64),
    },
    "3d_5p625": {
        "kind": "3d",
        "n_levels": 3,
        "lat_lon": (32, 64),
        "levels_hpa": [500.0, 700.0, 850.0],
    },
    "3d_1p5": {
        "kind": "3d_hires",
        "n_levels": 3,
        "lat_lon": (121, 240),
        "levels_hpa": [500.0, 700.0, 850.0],
    },
    "3d_13l": {
        "kind": "3d_13l",
        "n_levels": 13,
        "lat_lon": (32, 64),
        "levels_hpa": [float(p) for p in LEVELS_13L],
    },
}


def _extract_state_dict(raw: Any) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict):
        for key in ("state_dict", "model", "weights", "ema"):
            if key in raw and isinstance(raw[key], dict):
                return raw[key]
    return raw


def _enforce_fp32_precision() -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class FlowGCLocalizer(nn.Module):
    """Drop-in PyTorch localizer guaranteeing exact PSD, unit diagonal, and compact support.

    Supports four presets:
      - ``"2d"``: 64x64 periodic Moist-QG (``(2, 64, 64)``)
      - ``"3d_5p625"``: 5.625 deg global 3-level atmosphere (``(5, 3, 32, 64)``)
      - ``"3d_1p5"``: 1.5 deg global 3-level atmosphere (``(5, 3, 121, 240)``, ``D=435,600``)
      - ``"3d_13l"``: 5.625 deg global 13-level atmosphere (``(5, 13, 32, 64)``, ``D=133,120``)
    """

    def __init__(
        self,
        preset: str = "3d_5p625",
        lat: torch.Tensor | None = None,
        lon: torch.Tensor | None = None,
        levels_hpa: torch.Tensor | list[float] | None = None,
        stats: dict[str, torch.Tensor] | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {tuple(PRESETS)}")
        _enforce_fp32_precision()
        self.preset = preset
        self.spec = PRESETS[preset]
        self.dev = torch.device(device)
        self.stats = {k: v.to(self.dev).float() for k, v in stats.items()} if stats is not None else None
        self.globe: Globe | GlobeHiRes | None = None

        kind = self.spec["kind"]
        if kind == "2d":
            self.model: nn.Module = FlowGCNetLocV2().to(self.dev)
            localization_tables(self.dev)
        elif kind == "3d":
            lat_t = torch.arange(-87.1875, 90.0, 5.625, device=self.dev) if lat is None else lat.to(self.dev)
            lon_t = torch.arange(0.0, 360.0, 5.625, device=self.dev) if lon is None else lon.to(self.dev)
            lev_t = torch.tensor(self.spec["levels_hpa"] if levels_hpa is None else levels_hpa, device=self.dev, dtype=torch.float32)
            self.globe = Globe(lat_t, lon_t, lev_t)
            self.model = FlowGCNetLoc3Dv2(FLOW).to(self.dev)
        elif kind == "3d_hires":
            lat_t = torch.linspace(-90.0, 90.0, 121, device=self.dev) if lat is None else lat.to(self.dev)
            lon_t = torch.arange(0.0, 360.0, 1.5, device=self.dev) if lon is None else lon.to(self.dev)
            lev_t = torch.tensor(self.spec["levels_hpa"] if levels_hpa is None else levels_hpa, device=self.dev, dtype=torch.float32)
            self.globe = GlobeHiRes(lat_t, lon_t, lev_t)
            self.model = FlowGCNetLoc3DHiRes(FLOW).to(self.dev)
        elif kind == "3d_13l":
            lat_t = torch.arange(-87.1875, 90.0, 5.625, device=self.dev) if lat is None else lat.to(self.dev)
            lon_t = torch.arange(0.0, 360.0, 5.625, device=self.dev) if lon is None else lon.to(self.dev)
            lev_t = torch.tensor(self.spec["levels_hpa"] if levels_hpa is None else levels_hpa, device=self.dev, dtype=torch.float32)
            self.globe = Globe(lat_t, lon_t, lev_t, lv=LV_13L)
            self.model = FlowGCNetLoc3D13L(FULL_13L).to(self.dev)
        else:
            raise ValueError(f"Unsupported preset kind: {kind!r}")

    @classmethod
    def from_pretrained(
        cls,
        preset: str = "3d_5p625",
        checkpoint: str | Path | None = None,
        stats: dict[str, torch.Tensor] | None = None,
        device: str | torch.device = "cpu",
    ) -> "FlowGCLocalizer":
        """Instantiate a preset and load pretrained weights with ``strict=True``."""
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {tuple(PRESETS)}")
        if checkpoint is None:
            raise ValueError("Please provide `checkpoint` path to a trained FlowGC-NetLoc .pt file.")
        dev = bootstrap(2026, device)
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        obj = cls(preset=preset, stats=stats, device=dev)
        raw = torch.load(ckpt_path, map_location=dev, weights_only=False)
        obj.model.load_state_dict(_extract_state_dict(raw), strict=True)
        obj.eval()
        return obj

    def _default_stats(self, xb: torch.Tensor, ensemble: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute zero-config finite standardization statistics from `(xb, ensemble)`."""
        assert self.globe is not None
        xb_b = xb.unsqueeze(0)
        kind = self.spec["kind"]
        if kind == "3d_13l":
            mean = ensemble.mean(dim=(0, 3, 4), keepdim=True)[0]
            std = ensemble.std(dim=(0, 3, 4), unbiased=False, keepdim=True)[0].clamp_min(1e-6)
            err_std = std.clone()
            dyn = dynamics13(xb_b, self.globe)[0]
            d_mean = dyn.mean(dim=(2, 3), keepdim=True)
            d_std = dyn.std(dim=(2, 3), unbiased=False, keepdim=True).clamp_min(1e-6)
            return dict(mean=mean, std=std, err_std=err_std, dyn_mean=d_mean, dyn_std=d_std)
        mean = ensemble.mean(dim=(0, 3, 4), keepdim=True)
        std = ensemble.std(dim=(0, 3, 4), unbiased=False, keepdim=True).clamp_min(1e-6)
        err_std = std[0].clone()
        dyn_fn = dynamics_hires if kind == "3d_hires" else dynamics
        dyn = dyn_fn(xb_b, self.globe)
        d_mean = dyn.mean(dim=(0, 2, 3), keepdim=True)
        d_std = dyn.std(dim=(0, 2, 3), unbiased=False, keepdim=True).clamp_min(1e-6)
        return dict(mean=mean, std=std, err_std=err_std, dyn_mean=d_mean, dyn_std=d_std)

    def _resolve_stats(
        self,
        xb: torch.Tensor,
        ensemble: torch.Tensor,
        stats: dict[str, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor]:
        if stats is not None:
            return {k: v.to(xb.device).float() for k, v in stats.items()}
        if self.stats is not None:
            return {k: v.to(xb.device).float() for k, v in self.stats.items()}
        return self._default_stats(xb, ensemble)

    def _prep_3d(
        self,
        xb: torch.Tensor,
        ensemble: torch.Tensor,
        obs_sites: torch.Tensor | None,
        obs_channels: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if xb.ndim != 4:
            raise ValueError(f"Expected 3D xb shape (5, L, H, W), got {tuple(xb.shape)}")
        if ensemble.ndim != 5:
            raise ValueError(f"Expected 3D ensemble shape (K, 5, L, H, W), got {tuple(ensemble.shape)}")
        n_vars, n_lev, h, w = xb.shape
        n_grid = h * w
        if obs_sites is None:
            obs_sites = torch.arange(min(16, n_grid), device=xb.device, dtype=torch.long)
        else:
            obs_sites = obs_sites.to(device=xb.device, dtype=torch.long)
        if obs_channels is None:
            obs_channels = torch.arange(n_vars * n_lev, device=xb.device, dtype=torch.long)
        else:
            obs_channels = obs_channels.to(device=xb.device, dtype=torch.long)
        idx = (obs_channels[:, None] * n_grid + obs_sites).flatten()
        return xb, ensemble, obs_sites, obs_channels, idx

    def embed(
        self,
        xb: torch.Tensor,
        ensemble: torch.Tensor,
        stats: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compute unit-norm multi-scale localization embeddings."""
        _enforce_fp32_precision()
        kind = self.spec["kind"]
        if kind == "2d":
            xb_b = xb.unsqueeze(0) if xb.ndim == 3 else xb
            ens_b = ensemble.unsqueeze(0) if ensemble.ndim == 4 else ensemble
            return self.model(xb_b, ens_b)
        assert self.globe is not None
        st = self._resolve_stats(xb, ensemble, stats)
        if kind == "3d":
            feat = features_v2(xb.unsqueeze(0), ensemble.unsqueeze(0), self.globe, st)
            return self.model.embed(feat)
        if kind == "3d_hires":
            feat = features_hires(xb.unsqueeze(0), ensemble.unsqueeze(0), self.globe, st)
            return self.model(feat)
        feat = features13(xb, ensemble, self.globe, st, no_shear=False)
        return self.model(feat)

    def assimilate(
        self,
        xb: torch.Tensor,
        ensemble: torch.Tensor,
        obs_values: torch.Tensor,
        obs_sites: torch.Tensor | None = None,
        obs_channels: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
        obs_std: torch.Tensor | None = None,
        r_var: float = 0.09,
        stats: dict[str, torch.Tensor] | None = None,
        tile: int = 2048,
        return_diagnostics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Run exact matrix-free FlowGC analysis update returning ``(x_analysis, delta_x)``."""
        _enforce_fp32_precision()
        kind = self.spec["kind"]

        if kind == "2d":
            xb_b = xb.unsqueeze(0) if xb.ndim == 3 else xb
            ens_b = ensemble.unsqueeze(0) if ensemble.ndim == 4 else ensemble
            y_b = obs_values.unsqueeze(0) if obs_values.ndim == 3 else obs_values
            if obs_mask is None:
                mask_b = torch.zeros_like(y_b)
                mask_b[:, :, ::8, ::8] = 1.0
            else:
                mask_b = obs_mask.unsqueeze(0) if obs_mask.ndim == 3 else obs_mask
            if obs_std is None:
                obs_std_t = ens_b[0].std(0, unbiased=False).mean((-2, -1)).clamp_min(1e-3) * 0.15
            else:
                obs_std_t = obs_std.to(xb_b.device).float().view(2)
            u = self.embed(xb_b, ens_b, stats=stats)
            x_ab, diag = enkf_update(xb_b, ens_b, y_b, mask_b, obs_std_t, "FlowGC", u=u, return_diag=return_diagnostics)
            x_a = x_ab.squeeze(0) if xb.ndim == 3 else x_ab
            delta_x = x_a - xb
            if return_diagnostics:
                out_d: dict[str, Any] = {"cholesky_info": 0, **{k: float(v.item()) for k, v in diag.items()}}
                idx = torch.where(mask_b[0].reshape(-1) > 0.5)[0]
                if idx.numel() > 0:
                    lam = pair_localization(u, idx, idx)
                    out_d["diag_error"] = float((lam.double().diagonal() - 1.0).abs().max().item())
                    out_d["symmetry_error"] = float((lam.double() - lam.double().T).abs().max().item())
                return x_a, delta_x, out_d
            return x_a, delta_x

        assert self.globe is not None
        xb, ensemble, sites, ch, idx = self._prep_3d(xb, ensemble, obs_sites, obs_channels)
        st = self._resolve_stats(xb, ensemble, stats)
        scale = st["err_std"].reshape(xb.shape[0], xb.shape[1], 1, 1).clamp_min(1e-6)
        anomalies = ((ensemble - ensemble.mean(0, keepdim=True)) / scale).flatten(1)
        xb_flat = xb.flatten()
        scale_obs = scale.expand_as(xb).flatten()[idx]
        innovation = (obs_values.to(xb.device).float().flatten() - xb_flat[idx]) / scale_obs
        if innovation.numel() != idx.numel():
            raise ValueError(f"Expected {idx.numel()} obs values for ({len(ch)} ch x {len(sites)} sites), got {innovation.numel()}")

        u = self.embed(xb, ensemble, stats=st)
        record: list[torch.Tensor] | None = [] if return_diagnostics else None

        if kind == "3d":
            delta_norm, info = fast_flowgc_update(
                self.globe, u, anomalies, ch, sites, innovation, r_var=r_var, record=record, tile=tile
            )
        elif kind == "3d_hires":
            net = HiResNetwork(self.globe, sites, scene=0)
            # Slice channels explicitly so custom obs_channels subsets work cleanly
            net.ch = ch
            net.idx = idx
            if record is not None:
                _, _, lam = flow_obs(self.globe, u, ch, sites, net=net)
                record.append(lam)
            delta_norm, info = fast_flowgc_update(
                self.globe, u, anomalies, ch, sites, innovation, r_var=r_var, net=net, tile=tile
            )
        else:  # 3d_13l
            net = Network(self.globe, scene=0, groups=[(ch, sites)])
            u_obs = u[idx]
            lam = net.obs_lam(u_obs)
            if record is not None:
                record.append(lam)
            ao = anomalies[:, idx]
            w, info = solve(lam, ao, innovation[:, None], r_var=r_var)
            delta_norm = net.flow_delta(u, u_obs, anomalies, ao, w, tile=tile)

        delta_x = delta_norm.view_as(xb) * scale
        x_a = xb + delta_x
        if return_diagnostics:
            diag: dict[str, Any] = {"cholesky_info": int(info.item())}
            if record:
                diag.update(audit(record[0].detach(), anomalies[:, idx].detach()))
            return x_a, delta_x, diag
        return x_a, delta_x

    def forward(
        self,
        xb: torch.Tensor,
        ensemble: torch.Tensor,
        obs_values: torch.Tensor,
        obs_sites: torch.Tensor | None = None,
        obs_channels: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
        obs_std: torch.Tensor | None = None,
        r_var: float = 0.09,
        stats: dict[str, torch.Tensor] | None = None,
        tile: int = 2048,
    ) -> torch.Tensor:
        """Differentiable forward pass returning the analysis state ``x_analysis``."""
        x_a, _ = self.assimilate(
            xb, ensemble, obs_values,
            obs_sites=obs_sites, obs_channels=obs_channels,
            obs_mask=obs_mask, obs_std=obs_std,
            r_var=r_var, stats=stats, tile=tile,
            return_diagnostics=False,
        )
        return x_a

    @torch.no_grad()
    def audit_psd(
        self,
        xb: torch.Tensor,
        ensemble: torch.Tensor,
        obs_sites: torch.Tensor | None = None,
        obs_channels: torch.Tensor | None = None,
        obs_mask: torch.Tensor | None = None,
        stats: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, float]:
        """Run exact FP64 Theorem 3.1 audit on the observation-space localization matrix."""
        _enforce_fp32_precision()
        kind = self.spec["kind"]
        if kind == "2d":
            xb_2d = xb.squeeze(0) if xb.ndim == 4 else xb
            ens_2d = ensemble.squeeze(0) if ensemble.ndim == 5 else ensemble
            if obs_mask is None:
                obs_mask = torch.zeros_like(xb_2d)
                obs_mask[:, ::8, ::8] = 1.0
            idx = torch.where(obs_mask.reshape(-1) > 0.5)[0]
            u = self.embed(xb_2d, ens_2d, stats=stats)
            lam = pair_localization(u, idx, idx)
            an = ens_2d.reshape(len(ens_2d), -1)
            an = an - an.mean(0, keepdim=True)
            return audit(lam, an[:, idx])

        assert self.globe is not None
        xb, ensemble, sites, ch, idx = self._prep_3d(xb, ensemble, obs_sites, obs_channels)
        st = self._resolve_stats(xb, ensemble, stats)
        scale = st["err_std"].reshape(xb.shape[0], xb.shape[1], 1, 1).clamp_min(1e-6)
        anomalies = ((ensemble - ensemble.mean(0, keepdim=True)) / scale).flatten(1)
        u = self.embed(xb, ensemble, stats=st)
        if kind == "3d":
            _, _, lam = flow_obs(self.globe, u, ch, sites)
        elif kind == "3d_hires":
            net = HiResNetwork(self.globe, sites, scene=0)
            net.ch = ch
            net.idx = idx
            _, _, lam = flow_obs(self.globe, u, ch, sites, net=net)
        else:
            net = Network(self.globe, scene=0, groups=[(ch, sites)])
            lam = net.obs_lam(u[idx])
        return audit(lam, anomalies[:, idx])
