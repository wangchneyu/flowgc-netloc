"""Quickstart: pluggable 2D periodic Moist-QG FlowGC-NetLoc assimilation."""
from __future__ import annotations

import torch
from flowgc import FlowGCLocalizer


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    localizer = FlowGCLocalizer(preset="2d", device=device).eval()

    g = torch.Generator(device=device).manual_seed(0)
    xb = torch.randn(2, 64, 64, generator=g, device=device)
    ens = xb.unsqueeze(0) + 0.1 * torch.randn(8, 2, 64, 64, generator=g, device=device)
    obs_mask = torch.zeros_like(xb)
    obs_mask[:, ::16, ::16] = 1.0
    obs_values = xb + 0.05 * torch.randn(2, 64, 64, generator=g, device=device)

    with torch.no_grad():
        x_a, delta_x, diag = localizer.assimilate(
            xb, ens, obs_values, obs_mask=obs_mask, return_diagnostics=True
        )
    print(f"device={device} | x_a shape={tuple(x_a.shape)} | |delta_x|={delta_x.abs().mean().item():.4e}")
    print("diagnostics:", diag)


if __name__ == "__main__":
    main()
