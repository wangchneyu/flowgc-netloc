"""Quickstart: pluggable 3D global FlowGC-NetLoc assimilation on synthetic data."""
from __future__ import annotations

import torch
from flowgc import FlowGCLocalizer


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    localizer = FlowGCLocalizer(preset="3d_5p625", device=device).eval()

    g = torch.Generator(device=device).manual_seed(0)
    xb = torch.randn(5, 3, 32, 64, generator=g, device=device)
    ens = xb.unsqueeze(0) + 0.1 * torch.randn(8, 5, 3, 32, 64, generator=g, device=device)
    obs_sites = torch.arange(0, 64, device=device)
    obs_values = xb.flatten()[
        (torch.arange(15, device=device)[:, None] * 2048 + obs_sites).flatten()
    ] + 0.05 * torch.randn(15 * len(obs_sites), generator=g, device=device)

    with torch.no_grad():
        x_a, delta_x, diag = localizer.assimilate(
            xb, ens, obs_values, obs_sites=obs_sites, return_diagnostics=True
        )
    print(f"device={device} | x_a shape={tuple(x_a.shape)} | |delta_x|={delta_x.abs().mean().item():.4e}")
    print("diagnostics:", diag)


if __name__ == "__main__":
    main()
