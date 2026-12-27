"""Portable CLI for post-hoc 3D dynamical balance & ensemble probabilistic calibration diagnostics.

Reproduces Appendix J (Tables 20-21) with zero retraining and TF32 disabled:
  - FP64 centered 2nd-order spherical geostrophic, hydrostatic/hypsometric, thermal-wind,
    and divergence/vorticity diagnostics over extratropical DA-Active grid cells (25<=|lat|<=75 deg).
  - Protocol B (K=8) paired perturbed-observation EnKF CRPS, Fair-CRPS (fCRPS), Spread,
    and finite-ensemble-adjusted SSR_adj (raw alpha=0 and validation-tuned RTPS).

All paths are resolved via --root / --out; no local paths are hardcoded.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

VARS = ("Z", "T", "u", "v", "q")
LEVELS = (500, 700, 850)
R_E = 6_371_000.0
OMEGA = 7.2921159e-5
R_D = 287.058
RTPS_ALPHAS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class BalanceOperators:
    """Centered 2nd-order spherical FP64 balance operators on ascending regular lat-lon."""

    def __init__(self, lat_deg: torch.Tensor, lon_deg: torch.Tensor, active_mask: torch.Tensor, device: torch.device | None = None):
        dev = device if device is not None else lat_deg.device
        lat_d = lat_deg.double().cpu()
        lon_d = lon_deg.double().cpu()
        assert torch.all(lat_d[1:] > lat_d[:-1]), "lat must be strictly ascending"
        dlat_arr = lat_d[1:] - lat_d[:-1]
        dlon_arr = lon_d[1:] - lon_d[:-1]
        assert torch.allclose(dlat_arr, dlat_arr[0].expand_as(dlat_arr), atol=1e-6), "non-uniform lat"
        assert torch.allclose(dlon_arr, dlon_arr[0].expand_as(dlon_arr), atol=1e-6), "non-uniform lon"

        self.device = dev
        self.lat_deg = lat_d.to(dev)
        self.dphi = float(torch.deg2rad(dlat_arr[0]).item())
        self.dlam = float(torch.deg2rad(dlon_arr[0]).item())
        phi = torch.deg2rad(self.lat_deg)
        phi_in = phi[1:-1, None]
        self.cos_in = phi_in.cos()
        self.f_in = 2.0 * OMEGA * phi_in.sin()
        self.inv_f_in = torch.where(self.f_in.abs() > 1e-12, 1.0 / self.f_in, torch.zeros_like(self.f_in))
        self.ln_700_500 = math.log(700.0 / 500.0)
        self.ln_850_700 = math.log(850.0 / 700.0)

        lat_in_abs = self.lat_deg[1:-1].abs()[:, None]
        extra = (lat_in_abs >= 25.0) & (lat_in_abs <= 75.0)
        extra_2d = extra.expand(len(lat_d) - 2, len(lon_d))
        act_in = active_mask.to(dev)[1:-1, :]
        extra_act = extra_2d & act_in

        w_base = self.cos_in.expand_as(extra_2d)
        self.masks = {
            "extratropics": (extra_2d, w_base * extra_2d.double()),
            "extratropics_active": (extra_act, w_base * extra_act.double()),
        }
        for name, (m, w) in self.masks.items():
            assert int(m.sum().item()) > 0 and float(w.sum().item()) > 0.0, name

    def _d_dlam(self, field: torch.Tensor) -> torch.Tensor:
        f_in = field[..., 1:-1, :]
        return (f_in.roll(-1, dims=-1) - f_in.roll(1, dims=-1)) / (2.0 * self.dlam)

    def _d_dphi(self, field: torch.Tensor) -> torch.Tensor:
        return (field[..., 2:, :] - field[..., :-2, :]) / (2.0 * self.dphi)

    @staticmethod
    def _wrms(x: torch.Tensor, w: torch.Tensor) -> float:
        return float((x.square() * w).sum() / w.sum()) ** 0.5

    @staticmethod
    def _wvec_corr(u1: torch.Tensor, v1: torch.Tensor, u2: torch.Tensor, v2: torch.Tensor, w: torch.Tensor) -> float:
        num = ((u1 * u2 + v1 * v2) * w).sum()
        d1 = ((u1.square() + v1.square()) * w).sum()
        d2 = ((u2.square() + v2.square()) * w).sum()
        return float((num / (d1.sqrt() * d2.sqrt() + 1e-30)).item())

    @staticmethod
    def _wcorr(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> float:
        num = ((a * b) * w).sum()
        da = (a.square() * w).sum().sqrt()
        db = (b.square() * w).sum().sqrt()
        return float((num / (da * db + 1e-30)).item())

    def compute(self, state_5_3_hw: torch.Tensor) -> dict:
        x = state_5_3_hw.double()
        z, t, u, v = x[0], x[1], x[2], x[3]
        ug = -(self.inv_f_in / R_E) * self._d_dphi(z)
        vg = (self.inv_f_in / (R_E * self.cos_in)) * self._d_dlam(z)
        u_in, v_in = u[:, 1:-1, :], v[:, 1:-1, :]

        dz_500_850 = z[0] - z[2]
        phi_hypso = R_D * (
            0.5 * (t[0] + t[1]) * self.ln_700_500
            + 0.5 * (t[1] + t[2]) * self.ln_850_700
        )
        dz_in = dz_500_850[1:-1, :]
        hypso_in = phi_hypso[1:-1, :]

        du_sh = u_in[0] - u_in[2]
        dv_sh = v_in[0] - v_in[2]
        uth = -(self.inv_f_in / R_E) * self._d_dphi(phi_hypso)
        vth = (self.inv_f_in / (R_E * self.cos_in)) * self._d_dlam(phi_hypso)

        cos_full = torch.deg2rad(self.lat_deg).cos()[:, None]
        div = (self._d_dlam(u) + self._d_dphi(v * cos_full)) / (R_E * self.cos_in)
        vort = (self._d_dlam(v) - self._d_dphi(u * cos_full)) / (R_E * self.cos_in)

        out = {}
        for rname, (_, w) in self.masks.items():
            ws = w.sum()
            gbr_lv, rel_gbr_lv, gcorr_lv = [], [], []
            gbr_sq_sum = wind_sq_sum = div_sq_sum = vort_sq_sum = 0.0
            for li in range(3):
                du_g = u_in[li] - ug[li]
                dv_g = v_in[li] - vg[li]
                g_sq = float(((du_g.square() + dv_g.square()) * w).sum().item() / ws.item())
                u_sq = float(((u_in[li].square() + v_in[li].square()) * w).sum().item() / ws.item())
                gbr_sq_sum += g_sq
                wind_sq_sum += u_sq
                gbr_lv.append(math.sqrt(g_sq))
                rel_gbr_lv.append(math.sqrt(g_sq) / (math.sqrt(u_sq) + 1e-12))
                gcorr_lv.append(self._wvec_corr(u_in[li], v_in[li], ug[li], vg[li], w))
                div_sq_sum += float((div[li].square() * w).sum().item() / ws.item())
                vort_sq_sum += float((vort[li].square() * w).sum().item() / ws.item())

            gbr_3l = math.sqrt(gbr_sq_sum / 3.0)
            wind_3l = math.sqrt(wind_sq_sum / 3.0)
            div_3l = math.sqrt(div_sq_sum / 3.0)
            vort_3l = math.sqrt(vort_sq_sum / 3.0)

            hyd_res = self._wrms(dz_in - hypso_in, w)
            dz_rms = self._wrms(dz_in, w)
            hypso_corr = self._wcorr(dz_in, hypso_in, w)

            tw_err_sq = (du_sh - uth).square() + (dv_sh - vth).square()
            sh_sq = du_sh.square() + dv_sh.square()
            twbr = math.sqrt(float((tw_err_sq * w).sum().item() / ws.item()))
            sh_rms = math.sqrt(float((sh_sq * w).sum().item() / ws.item()))
            tw_corr = self._wvec_corr(du_sh, dv_sh, uth, vth, w)

            out[rname] = {
                "gbr_500": gbr_lv[0],
                "gbr_700": gbr_lv[1],
                "gbr_850": gbr_lv[2],
                "gbr_3l": gbr_3l,
                "rel_gbr_500": rel_gbr_lv[0],
                "rel_gbr_3l": gbr_3l / (wind_3l + 1e-12),
                "geo_corr_500": gcorr_lv[0],
                "geo_corr_700": gcorr_lv[1],
                "geo_corr_850": gcorr_lv[2],
                "wind_rms_3l": wind_3l,
                "hyd_res": hyd_res,
                "rel_hyd_res": hyd_res / (dz_rms + 1e-12),
                "hypso_corr": hypso_corr,
                "twbr": twbr,
                "rel_twbr": twbr / (sh_rms + 1e-12),
                "tw_corr": tw_corr,
                "shear_rms": sh_rms,
                "div_rms_3l": div_3l,
                "vort_rms_3l": vort_3l,
                "div_vort_ratio": div_3l / (vort_3l + 1e-12),
            }
        return out


def exact_crps_fields(ens_norm: torch.Tensor, target_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pointwise (CRPS, Fair-CRPS) via exact sorted ensemble formula."""
    k = ens_norm.shape[0]
    x = ens_norm.double()
    y = target_norm.double()
    term1 = (x - y.unsqueeze(0)).abs().mean(dim=0)
    xs, _ = torch.sort(x, dim=0)
    idx = torch.arange(k, device=x.device, dtype=torch.float64)
    coeff = (2.0 * idx - float(k) + 1.0).view(k, *([1] * (x.ndim - 1)))
    pair_half = (coeff * xs).sum(dim=0)
    return term1 - pair_half / float(k * k), term1 - pair_half / float(k * (k - 1))


def self_test_crps(device: torch.device) -> None:
    g = torch.Generator(device=device).manual_seed(123)
    x = torch.randn(8, 37, generator=g, device=device, dtype=torch.float64)
    y = torch.randn(37, generator=g, device=device, dtype=torch.float64)
    c_fast, fc_fast = exact_crps_fields(x, y)
    t1 = (x - y[None]).abs().mean(0)
    pw = (x[:, None, :] - x[None, :, :]).abs().sum((0, 1))
    err = max((c_fast - (t1 - pw / (2.0 * 64))).abs().max().item(), (fc_fast - (t1 - pw / (2.0 * 56))).abs().max().item())
    assert err < 1e-12, f"CRPS self-test error: {err}"
    print(f"[CRPS self-test PASS] max_err={err:.2e}", flush=True)


def apply_rtps(xa_ens_norm: torch.Tensor, xb_ens_norm: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha == 0.0:
        return xa_ens_norm
    xm = xa_ens_norm.mean(dim=0, keepdim=True)
    sa = xa_ens_norm.std(dim=0, unbiased=True, keepdim=True)
    sb = xb_ens_norm.std(dim=0, unbiased=True, keepdim=True)
    factor = ((1.0 - alpha) * sa + alpha * sb) / (sa + 1e-8)
    return xm + factor * (xa_ens_norm - xm)


def paired_stats(diffs: list[float]) -> dict:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    return {"mean_diff": mean, "std_diff": std, "cohen_dz": float(mean / (std + 1e-15)), "wins": int((arr > 0.0).sum()), "n": n}


class BalanceAccumulator:
    def __init__(self) -> None:
        self.rows: dict[str, list[dict]] = {"extratropics": [], "extratropics_active": []}

    def add(self, res: dict) -> None:
        for rname in self.rows:
            self.rows[rname].append(res[rname])

    def summarize(self) -> dict:
        out = {}
        for rname, lst in self.rows.items():
            if not lst:
                out[rname] = {"n_days": 0}
                continue
            summary = {"n_days": len(lst)}
            for k in lst[0].keys():
                summary[k] = float(np.mean([row[k] for row in lst], dtype=np.float64))
            out[rname] = summary
        return out


class ProbAccumulator:
    def __init__(self, k_mem: int, area_hw: torch.Tensor, active_hw: torch.Tensor) -> None:
        self.k_mem = k_mem
        self.adj = math.sqrt((k_mem + 1.0) / float(k_mem))
        w_g = area_hw.double()
        w_a = w_g * active_hw.double()
        self.w_g = w_g / w_g.sum()
        self.w_a = w_a / w_a.sum()
        self.n_total = 0
        self.n_finite = 0
        self.daily = {
            r: {"mse": [], "var": [], "crps": [], "fcrps": [], "vars_mse": [], "vars_var": [], "vars_crps": [], "vars_fcrps": []}
            for r in ("global", "active")
        }

    def add(self, xa_ens_norm: torch.Tensor, truth_norm: torch.Tensor) -> bool:
        self.n_total += 1
        if not torch.isfinite(xa_ens_norm).all():
            return False
        self.n_finite += 1
        mean_err_sq = (xa_ens_norm.mean(dim=0) - truth_norm).double().square()
        var_field = xa_ens_norm.double().var(dim=0, unbiased=True)
        crps_f, fcrps_f = exact_crps_fields(xa_ens_norm, truth_norm)
        for rname, w in (("global", self.w_g), ("active", self.w_a)):
            d = self.daily[rname]
            vm = (mean_err_sq * w).sum(dim=(-2, -1)).mean(dim=1)
            vv = (var_field * w).sum(dim=(-2, -1)).mean(dim=1)
            vc = (crps_f * w).sum(dim=(-2, -1)).mean(dim=1)
            vfc = (fcrps_f * w).sum(dim=(-2, -1)).mean(dim=1)
            d["mse"].append(float(vm.mean().item()))
            d["var"].append(float(vv.mean().item()))
            d["crps"].append(float(vc.mean().item()))
            d["fcrps"].append(float(vfc.mean().item()))
            d["vars_mse"].append(vm.tolist())
            d["vars_var"].append(vv.tolist())
            d["vars_crps"].append(vc.tolist())
            d["vars_fcrps"].append(vfc.tolist())
        return True

    def summarize(self) -> dict:
        out = {"k_members": self.k_mem, "n_total": self.n_total, "n_finite": self.n_finite}
        for rname in ("global", "active"):
            d = self.daily[rname]
            if self.n_finite == 0:
                out[rname] = {"n_finite": 0}
                continue
            rmse = math.sqrt(float(np.mean(d["mse"])))
            spread = math.sqrt(float(np.mean(d["var"])))
            ssr_raw = spread / (rmse + 1e-15)
            vm = np.sqrt(np.mean(d["vars_mse"], axis=0))
            vv = np.sqrt(np.mean(d["vars_var"], axis=0))
            vc = np.mean(d["vars_crps"], axis=0)
            vfc = np.mean(d["vars_fcrps"], axis=0)
            out[rname] = {
                "mean_nrmse": rmse,
                "spread": spread,
                "ssr_raw": ssr_raw,
                "ssr_adj": self.adj * ssr_raw,
                "crps": float(np.mean(d["crps"])),
                "fcrps": float(np.mean(d["fcrps"])),
                "per_var": {
                    vn: {
                        "mean_nrmse": float(vm[vi]),
                        "spread": float(vv[vi]),
                        "ssr_raw": float(vv[vi] / (vm[vi] + 1e-15)),
                        "ssr_adj": float(self.adj * vv[vi] / (vm[vi] + 1e-15)),
                        "crps": float(vc[vi]),
                        "fcrps": float(vfc[vi]),
                    }
                    for vi, vn in enumerate(VARS)
                },
            }
        return out


def make_paired_obs_perturbations(
    k_mem: int,
    m_obs: int,
    seed: int,
    std: float = 0.30,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Centered perturbations with exact zero sample mean and unbiased variance == std^2."""
    g = torch.Generator(device=device).manual_seed(seed)
    eps = std * torch.randn(k_mem, m_obs, generator=g, device=device)
    eps = eps - eps.mean(dim=0, keepdim=True)
    return eps * math.sqrt(float(k_mem) / float(k_mem - 1))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Post-hoc 3D dynamical balance and ensemble probabilistic calibration diagnostics.")
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing phase2_real_atm/, phase2b_highres_240x121/, baselines_modern/.")
    p.add_argument("--out", type=Path, default=None, help="Output JSON path (default: <root>/outputs/balance_prob_3d/balance_prob_3d_metrics.json).")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    p.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    p.add_argument("--only", choices=("all", "5p625", "1p5"), default="all", help="Which resolution(s) to evaluate.")
    return p.parse_args()


@torch.no_grad()
def run_5p625(root: Path, device: torch.device, seed: int) -> dict:
    t_start = time.perf_counter()
    p2a = str(root / "phase2_real_atm")
    bm = str(root / "baselines_modern")
    sys.path.insert(0, p2a)
    sys.path.insert(1, bm)

    import flowgc_3d_v2_models as m5
    import run_3090_heavy_baselines as hb
    from run_phase2a_benchmark import Network as Net5, anomalies as anom5, innovation as innov5

    data_path = root / "phase2_real_atm" / "outputs" / "wb2_ifs_ens_64x32_72h.pt"
    d = torch.load(data_path, map_location="cpu", mmap=True, weights_only=True)
    lat, lon, levels = (d[k].to(device) for k in ("lat", "lon", "levels_hpa"))
    globe = m5.Globe(lat, lon, levels)
    scale = d["err_std"].to(device)
    area_hw = globe.area[:, None].expand(32, 64)

    pool = d["igra_mask"].flatten().nonzero().flatten()
    sites = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))[:160]].sort().values.to(device)
    net = Net5(sites, 0)
    active_hw = globe.active_mask(net.sites)
    bal_op = BalanceOperators(lat, lon, active_hw, device=device)

    gc_val = json.loads((root / "phase2_real_atm" / "outputs" / "72h_v2_gc_validation.json").read_text(encoding="utf-8"))
    gc_best_params = tuple(min(gc_val["search"]["8"], key=lambda r: r["validation"])["params"])
    gc_fac = m5.gc_factors(globe, net.ch, net.sites, gc_best_params)

    ck_flow = torch.load(root / "phase2_real_atm" / "outputs" / "72h_v2_FlowGC_NetLoc_3D.pt", map_location=device, weights_only=True)
    ck_ml = torch.load(root / "phase2_real_atm" / "outputs" / "72h_v2_Unconstrained_ML_3D.pt", map_location=device, weights_only=True)
    stats = {k: v.to(device) for k, v in ck_flow["stats"].items()}
    model_flow = m5.FlowGCNetLoc3Dv2(m5.FLOW).to(device)
    model_flow.load_state_dict(ck_flow["model"])
    model_flow.eval()
    model_ml = m5.FlowGCNetLoc3Dv2(m5.ML).to(device)
    model_ml.load_state_dict(ck_ml["model"])
    model_ml.eval()

    _, area_hb, geo_hb = hb.build_grid_geometry(lat, lon)
    sites_hb = hb.station_order(d, device)[:160].sort().values
    model_inc = hb.SphericalUNet(c_in=62, c_out=15, base=64, use_time=False).to(device)
    ck_inc = torch.load(root / "baselines_modern" / "outputs" / "3090_inc_resume.pt", map_location=device, weights_only=True)
    model_inc.load_state_dict(ck_inc["best_model"])
    model_inc.eval()
    model_fda = hb.SphericalUNet(c_in=15 + 62, c_out=15, base=64, use_time=True).to(device)
    ck_fda = torch.load(root / "baselines_modern" / "outputs" / "3090_flowda_resume.pt", map_location=device, weights_only=True)
    model_fda.load_state_dict(ck_fda["best_model"])
    model_fda.eval()

    sanity = bal_op.compute(d["era5_test"][0].to(device).float())["extratropics"]
    assert sanity["geo_corr_500"] > 0.85 and sanity["hypso_corr"] > 0.99 and sanity["tw_corr"] > 0.85, sanity

    def case(split: str, i: int):
        e = d["ens_" + split][i].to(device).float()
        ref = d["era5_" + split][i].to(device).float()
        g = torch.Generator(device=device).manual_seed((50000 if split == "val" else 80000) + i)
        obs = (ref + 0.30 * scale * torch.randn(ref.shape, generator=g, device=device)).flatten()[net.idx]
        return e, ref, obs

    def solve_enkf(kind: str, xb: torch.Tensor, e8: torch.Tensor, rhs: torch.Tensor):
        a = anom5(e8, scale)
        if kind == "Raw_EnKF":
            ao = a[:, net.idx]
            s = (ao.T @ ao) / (len(e8) - 1)
            s.diagonal().add_(0.09)
            w = torch.linalg.solve(s, rhs.reshape(len(net.idx), -1))
            out = (a.T @ (ao @ w)) / (len(e8) - 1)
            return out[:, 0] if rhs.ndim == 1 else out
        if kind == "GC_3D_CrossTuned":
            return m5.fast_gc_update(globe, a, net.ch, net.sites, rhs, gc_best_params, factors=gc_fac)[0]
        if kind == "FlowGC_3D":
            u = model_flow.embed(m5.features(xb[None], e8[None], globe, stats))
            return m5.fast_flowgc_update(globe, u, a, net.ch, net.sites, rhs)[0]
        if kind == "Unconstrained_ML_3D":
            u = model_ml.embed(m5.features(xb[None], e8[None], globe, stats))
            return m5.ml_update(globe, u, a, net.ch, net.sites, rhs)[0]
        raise ValueError(kind)

    rtps_val = {m: {str(al): ProbAccumulator(8, area_hw, active_hw) for al in RTPS_ALPHAS} for m in ("GC_3D_CrossTuned", "FlowGC_3D")}
    for i in range(len(d["era5_val"])):
        ens, ref, obs = case("val", i)
        e8 = ens[:8]
        xb = e8.mean(0)
        xb_ens_norm = (e8 - xb) / scale
        truth_norm = (ref - xb) / scale
        a = anom5(e8, scale)
        obs_norm = innov5(xb, obs, net, scale)
        eps = make_paired_obs_perturbations(8, len(net.idx), 60000 + i, 0.30, device=device)
        rhs_ens = (obs_norm[None] + eps - a[:, net.idx]).T
        for mname in ("GC_3D_CrossTuned", "FlowGC_3D"):
            delta_ens = solve_enkf(mname, xb, e8, rhs_ens)
            xa_ens_norm = xb_ens_norm + delta_ens.T.view(8, 5, 3, 32, 64)
            for al in RTPS_ALPHAS:
                rtps_val[mname][str(al)].add(apply_rtps(xa_ens_norm, xb_ens_norm, al), truth_norm)

    rtps_selected = {
        mname: {
            "best_fcrps_alpha": float(min(RTPS_ALPHAS, key=lambda al: rtps_val[mname][str(al)].summarize()["global"]["fcrps"])),
            "closest_ssr_adj_alpha": float(min(RTPS_ALPHAS, key=lambda al: abs(rtps_val[mname][str(al)].summarize()["global"]["ssr_adj"] - 1.0))),
        }
        for mname in ("GC_3D_CrossTuned", "FlowGC_3D")
    }

    bal_methods_A = ("ERA5_Truth", "Ideal_Increment", "IFS_NoDA", "Raw_EnKF", "GC_3D_CrossTuned", "FlowGC_3D", "Unconstrained_ML_3D", "NeuralIncDA_UNet")
    bal_methods_B = bal_methods_A + ("FlowDA_CFM10_n16",)
    bal_A_inc = {m: BalanceAccumulator() for m in bal_methods_A}
    bal_A_sta = {m: BalanceAccumulator() for m in bal_methods_A}
    bal_B_inc = {m: BalanceAccumulator() for m in bal_methods_B}
    bal_B_sta = {m: BalanceAccumulator() for m in bal_methods_B}
    prob_raw = {m: ProbAccumulator(16 if m == "FlowDA_CFM10_n16" else 8, area_hw, active_hw)
                for m in ("IFS_NoDA", "Raw_EnKF", "GC_3D_CrossTuned", "FlowGC_3D", "Unconstrained_ML_3D", "FlowDA_CFM10_n16")}
    prob_rtps_fcrps = {m: ProbAccumulator(8, area_hw, active_hw) for m in ("GC_3D_CrossTuned", "FlowGC_3D")}
    prob_rtps_ssr = {m: ProbAccumulator(8, area_hw, active_hw) for m in ("GC_3D_CrossTuned", "FlowGC_3D")}

    n_test = len(d["era5_test"])
    for i in range(n_test):
        ens, ref, obs = case("test", i)
        e8 = ens[:8]
        xb_A = ens.mean(0)
        bal_A_sta["ERA5_Truth"].add(bal_op.compute(ref))
        bal_A_inc["Ideal_Increment"].add(bal_op.compute(ref - xb_A))
        bal_A_sta["IFS_NoDA"].add(bal_op.compute(xb_A))
        bal_A_inc["IFS_NoDA"].add(bal_op.compute(torch.zeros_like(xb_A)))
        rhs_A = innov5(xb_A, obs, net, scale)
        for mname in ("Raw_EnKF", "GC_3D_CrossTuned", "FlowGC_3D", "Unconstrained_ML_3D"):
            dx = solve_enkf(mname, xb_A, e8, rhs_A).view(5, 3, 32, 64) * scale
            if torch.isfinite(dx).all():
                bal_A_inc[mname].add(bal_op.compute(dx))
                bal_A_sta[mname].add(bal_op.compute(xb_A + dx))
        cond_A, _, _, _ = hb.case_inputs(d, "test", i, "A", 0, sites_hb, area_hb, geo_hb, device)
        dx_inc_A = hb.infer_neural_inc(model_inc, cond_A)[0].view(5, 3, 32, 64) * scale
        bal_A_inc["NeuralIncDA_UNet"].add(bal_op.compute(dx_inc_A))
        bal_A_sta["NeuralIncDA_UNet"].add(bal_op.compute(xb_A + dx_inc_A))

        xb_B = e8.mean(0)
        xb_ens_norm = (e8 - xb_B) / scale
        truth_norm = (ref - xb_B) / scale
        bal_B_sta["ERA5_Truth"].add(bal_op.compute(ref))
        bal_B_inc["Ideal_Increment"].add(bal_op.compute(ref - xb_B))
        bal_B_sta["IFS_NoDA"].add(bal_op.compute(xb_B))
        bal_B_inc["IFS_NoDA"].add(bal_op.compute(torch.zeros_like(xb_B)))
        prob_raw["IFS_NoDA"].add(xb_ens_norm, truth_norm)

        a = anom5(e8, scale)
        rhs_B_det = innov5(xb_B, obs, net, scale)
        eps = make_paired_obs_perturbations(8, len(net.idx), 90000 + i, 0.30, device=device)
        rhs_joint = torch.cat([rhs_B_det[:, None], (rhs_B_det[None] + eps - a[:, net.idx]).T], dim=1)
        for mname in ("Raw_EnKF", "GC_3D_CrossTuned", "FlowGC_3D", "Unconstrained_ML_3D"):
            delta_all = solve_enkf(mname, xb_B, e8, rhs_joint)
            dx_det = delta_all[:, 0].view(5, 3, 32, 64) * scale
            xa_ens_norm = xb_ens_norm + delta_all[:, 1:].T.view(8, 5, 3, 32, 64)
            if torch.isfinite(dx_det).all():
                bal_B_inc[mname].add(bal_op.compute(dx_det))
                bal_B_sta[mname].add(bal_op.compute(xb_B + dx_det))
            prob_raw[mname].add(xa_ens_norm, truth_norm)
            if mname in prob_rtps_fcrps and torch.isfinite(xa_ens_norm).all():
                prob_rtps_fcrps[mname].add(apply_rtps(xa_ens_norm, xb_ens_norm, rtps_selected[mname]["best_fcrps_alpha"]), truth_norm)
                prob_rtps_ssr[mname].add(apply_rtps(xa_ens_norm, xb_ens_norm, rtps_selected[mname]["closest_ssr_adj_alpha"]), truth_norm)

        cond_B, _, _, _ = hb.case_inputs(d, "test", i, "B", 0, sites_hb, area_hb, geo_hb, device)
        dx_inc_B = hb.infer_neural_inc(model_inc, cond_B)[0].view(5, 3, 32, 64) * scale
        bal_B_inc["NeuralIncDA_UNet"].add(bal_op.compute(dx_inc_B))
        bal_B_sta["NeuralIncDA_UNet"].add(bal_op.compute(xb_B + dx_inc_B))

        gen_fda = torch.Generator(device=device).manual_seed(95000 + i)
        draws_fda = hb.infer_flowda_cfm(model_fda, cond_B.expand(16, -1, -1, -1), n_steps=10, gen=gen_fda).view(16, 5, 3, 32, 64)
        dx_fda = draws_fda.mean(0) * scale
        bal_B_inc["FlowDA_CFM10_n16"].add(bal_op.compute(dx_fda))
        bal_B_sta["FlowDA_CFM10_n16"].add(bal_op.compute(xb_B + dx_fda))
        prob_raw["FlowDA_CFM10_n16"].add(draws_fda, truth_norm)

    for p in (p2a, bm):
        if p in sys.path:
            sys.path.remove(p)

    return {
        "grid": "32x64 (5.625 deg)",
        "n_test_days": n_test,
        "gc_best_k8_params": list(gc_best_params),
        "physics_sanity_era5_day0": sanity,
        "balance_protocol_A_increment": {m: acc.summarize() for m, acc in bal_A_inc.items()},
        "balance_protocol_A_state": {m: acc.summarize() for m, acc in bal_A_sta.items()},
        "balance_protocol_B_increment": {m: acc.summarize() for m, acc in bal_B_inc.items()},
        "balance_protocol_B_state": {m: acc.summarize() for m, acc in bal_B_sta.items()},
        "prob_protocol_B_raw": {m: acc.summarize() for m, acc in prob_raw.items()},
        "rtps_selected": rtps_selected,
        "prob_protocol_B_rtps_best_fcrps": {m: acc.summarize() for m, acc in prob_rtps_fcrps.items()},
        "prob_protocol_B_rtps_closest_ssr": {m: acc.summarize() for m, acc in prob_rtps_ssr.items()},
        "elapsed_seconds": time.perf_counter() - t_start,
    }


@torch.no_grad()
def run_1p5(root: Path, device: torch.device, seed: int) -> dict:
    t_start = time.perf_counter()
    p2b = str(root / "phase2b_highres_240x121")
    sys.path.insert(0, p2b)

    import flowgc_3d_highres_models as mh
    from prepare_wb2_240x121_data import CACHE, SPLITS

    meta = torch.load(CACHE / "meta.pt", map_location="cpu", weights_only=True)
    lat, lon, levels = (meta[k].to(device) for k in ("lat", "lon", "levels_hpa"))
    globe = mh.GlobeHiRes(lat, lon, levels)
    scale = meta["err_std"].to(device)
    area_hw = globe.area[:, None].expand(mh.H, mh.W)

    data = {
        f"{name}_{split}": np.load(CACHE / f"{name}_{split}.npy", mmap_mode="r")
        for split, _, _, _, _, _, _ in SPLITS if split in ("val", "test")
        for name in ("ens", "era5")
    }
    pool = meta["igra_mask"].flatten().nonzero().flatten()
    sites = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(seed))[:240]].sort().values.to(device)
    dh = globe.distances(sites)
    hh = globe.horizontal_factors(sites, dh)
    net = mh.Network(globe, sites, 0, hh)
    active_hw = (dh <= 1200.0).any(1).view(mh.H, mh.W)
    bal_op = BalanceOperators(lat, lon, active_hw, device=device)

    gc_val = json.loads((root / "phase2b_highres_240x121" / "outputs" / "gc_validation.json").read_text(encoding="utf-8"))
    gc_best_params = tuple(min(gc_val["search"]["8"], key=lambda r: r["validation"])["params"])
    gc_fac = mh.gc_factors(globe, net, gc_best_params)

    ck_flow = torch.load(root / "phase2b_highres_240x121" / "outputs" / "FlowGC_NetLoc_3D.pt", map_location=device, weights_only=True)
    ck_ml = torch.load(root / "phase2b_highres_240x121" / "outputs" / "Unconstrained_ML_3D.pt", map_location=device, weights_only=True)
    stats = {k: v.to(device) for k, v in ck_flow["stats"].items()}
    model_flow = mh.FlowGCNetLoc3DHiRes(mh.FLOW).to(device)
    model_flow.load_state_dict(ck_flow["model"])
    model_flow.eval()
    model_ml = mh.FlowGCNetLoc3DHiRes(mh.ML).to(device)
    model_ml.load_state_dict(ck_ml["model"])
    model_ml.eval()

    sanity = bal_op.compute(torch.from_numpy(np.array(data["era5_test"][0], copy=True)).to(device))["extratropics"]
    assert sanity["geo_corr_500"] > 0.85 and sanity["hypso_corr"] > 0.99 and sanity["tw_corr"] > 0.85, sanity

    def case(split: str, i: int):
        e = torch.from_numpy(np.array(data["ens_" + split][i], copy=True)).to(device)
        t = torch.from_numpy(np.array(data["era5_" + split][i], copy=True)).to(device)
        gen = torch.Generator(device=device).manual_seed((50000 if split == "val" else 80000) + i)
        obs = (t + 0.30 * scale * torch.randn(t.shape, generator=gen, device=device)).flatten()[net.idx]
        return e, t, obs

    def anom(e):
        return ((e - e.mean(0)) / scale).reshape(len(e), mh.DIM)

    def innov(xb, obs):
        return (obs - xb.flatten()[net.idx]) / scale.view(15)[net.idx // mh.N]

    def solve_enkf(kind: str, xb: torch.Tensor, e8: torch.Tensor, rhs: torch.Tensor):
        a = anom(e8)
        if kind == "Raw_EnKF":
            ao = a[:, net.idx]
            s = (ao.T @ ao) / (len(e8) - 1)
            s.diagonal().add_(0.09)
            out = (a.T @ (ao @ torch.linalg.solve(s, rhs.reshape(len(net.idx), -1)))) / (len(e8) - 1)
            return out[:, 0] if rhs.ndim == 1 else out
        if kind == "GC_3D_CrossTuned":
            return mh.fast_gc_update(a, net, rhs, gc_fac)[0]
        if kind == "FlowGC_HiRes":
            u = model_flow(mh.features(xb[None], e8[None], globe, stats))
            return mh.fast_flowgc_update(globe, u, a, net, rhs)[0]
        if kind == "Unconstrained_ML_3D":
            u = model_ml(mh.features(xb[None], e8[None], globe, stats))
            return mh.ml_update(globe, u, a, net, rhs)[0]
        raise ValueError(kind)

    rtps_val = {m: {str(al): ProbAccumulator(8, area_hw, active_hw) for al in RTPS_ALPHAS} for m in ("GC_3D_CrossTuned", "FlowGC_HiRes")}
    for i in range(len(data["era5_val"])):
        ens, ref, obs = case("val", i)
        e8 = ens[:8]
        xb = e8.mean(0)
        xb_ens_norm = (e8 - xb) / scale
        truth_norm = (ref - xb) / scale
        a = anom(e8)
        eps = make_paired_obs_perturbations(8, len(net.idx), 60000 + i, 0.30, device=device)
        rhs_ens = (innov(xb, obs)[None] + eps - a[:, net.idx]).T
        for mname in ("GC_3D_CrossTuned", "FlowGC_HiRes"):
            delta_ens = solve_enkf(mname, xb, e8, rhs_ens)
            xa_ens_norm = xb_ens_norm + delta_ens.T.view(8, 5, 3, mh.H, mh.W)
            for al in RTPS_ALPHAS:
                rtps_val[mname][str(al)].add(apply_rtps(xa_ens_norm, xb_ens_norm, al), truth_norm)

    rtps_selected = {
        mname: {
            "best_fcrps_alpha": float(min(RTPS_ALPHAS, key=lambda al: rtps_val[mname][str(al)].summarize()["global"]["fcrps"])),
            "closest_ssr_adj_alpha": float(min(RTPS_ALPHAS, key=lambda al: abs(rtps_val[mname][str(al)].summarize()["global"]["ssr_adj"] - 1.0))),
        }
        for mname in ("GC_3D_CrossTuned", "FlowGC_HiRes")
    }

    bal_methods = ("ERA5_Truth", "Ideal_Increment", "IFS_NoDA", "Raw_EnKF", "GC_3D_CrossTuned", "FlowGC_HiRes", "Unconstrained_ML_3D")
    bal_A_inc = {m: BalanceAccumulator() for m in bal_methods}
    bal_A_sta = {m: BalanceAccumulator() for m in bal_methods}
    bal_B_inc = {m: BalanceAccumulator() for m in bal_methods}
    bal_B_sta = {m: BalanceAccumulator() for m in bal_methods}
    prob_raw = {m: ProbAccumulator(8, area_hw, active_hw)
                for m in ("IFS_NoDA", "Raw_EnKF", "GC_3D_CrossTuned", "FlowGC_HiRes", "Unconstrained_ML_3D")}
    prob_rtps_fcrps = {m: ProbAccumulator(8, area_hw, active_hw) for m in ("GC_3D_CrossTuned", "FlowGC_HiRes")}
    prob_rtps_ssr = {m: ProbAccumulator(8, area_hw, active_hw) for m in ("GC_3D_CrossTuned", "FlowGC_HiRes")}

    n_test = len(data["era5_test"])
    for i in range(n_test):
        ens, ref, obs = case("test", i)
        e8 = ens[:8]
        xb_A = ens.mean(0)
        bal_A_sta["ERA5_Truth"].add(bal_op.compute(ref))
        bal_A_inc["Ideal_Increment"].add(bal_op.compute(ref - xb_A))
        bal_A_sta["IFS_NoDA"].add(bal_op.compute(xb_A))
        bal_A_inc["IFS_NoDA"].add(bal_op.compute(torch.zeros_like(xb_A)))
        rhs_A = innov(xb_A, obs)
        for mname in ("Raw_EnKF", "GC_3D_CrossTuned", "FlowGC_HiRes", "Unconstrained_ML_3D"):
            dx = solve_enkf(mname, xb_A, e8, rhs_A).view(5, 3, mh.H, mh.W) * scale
            if torch.isfinite(dx).all():
                bal_A_inc[mname].add(bal_op.compute(dx))
                bal_A_sta[mname].add(bal_op.compute(xb_A + dx))

        xb_B = e8.mean(0)
        xb_ens_norm = (e8 - xb_B) / scale
        truth_norm = (ref - xb_B) / scale
        bal_B_sta["ERA5_Truth"].add(bal_op.compute(ref))
        bal_B_inc["Ideal_Increment"].add(bal_op.compute(ref - xb_B))
        bal_B_sta["IFS_NoDA"].add(bal_op.compute(xb_B))
        bal_B_inc["IFS_NoDA"].add(bal_op.compute(torch.zeros_like(xb_B)))
        prob_raw["IFS_NoDA"].add(xb_ens_norm, truth_norm)

        a = anom(e8)
        rhs_B_det = innov(xb_B, obs)
        eps = make_paired_obs_perturbations(8, len(net.idx), 90000 + i, 0.30, device=device)
        rhs_joint = torch.cat([rhs_B_det[:, None], (rhs_B_det[None] + eps - a[:, net.idx]).T], dim=1)
        for mname in ("Raw_EnKF", "GC_3D_CrossTuned", "FlowGC_HiRes", "Unconstrained_ML_3D"):
            delta_all = solve_enkf(mname, xb_B, e8, rhs_joint)
            dx_det = delta_all[:, 0].view(5, 3, mh.H, mh.W) * scale
            xa_ens_norm = xb_ens_norm + delta_all[:, 1:].T.view(8, 5, 3, mh.H, mh.W)
            if torch.isfinite(dx_det).all():
                bal_B_inc[mname].add(bal_op.compute(dx_det))
                bal_B_sta[mname].add(bal_op.compute(xb_B + dx_det))
            prob_raw[mname].add(xa_ens_norm, truth_norm)
            if mname in prob_rtps_fcrps and torch.isfinite(xa_ens_norm).all():
                prob_rtps_fcrps[mname].add(apply_rtps(xa_ens_norm, xb_ens_norm, rtps_selected[mname]["best_fcrps_alpha"]), truth_norm)
                prob_rtps_ssr[mname].add(apply_rtps(xa_ens_norm, xb_ens_norm, rtps_selected[mname]["closest_ssr_adj_alpha"]), truth_norm)

    if p2b in sys.path:
        sys.path.remove(p2b)

    return {
        "grid": "121x240 (1.5 deg)",
        "n_test_days": n_test,
        "gc_best_k8_params": list(gc_best_params),
        "physics_sanity_era5_day0": sanity,
        "balance_protocol_A_increment": {m: acc.summarize() for m, acc in bal_A_inc.items()},
        "balance_protocol_A_state": {m: acc.summarize() for m, acc in bal_A_sta.items()},
        "balance_protocol_B_increment": {m: acc.summarize() for m, acc in bal_B_inc.items()},
        "balance_protocol_B_state": {m: acc.summarize() for m, acc in bal_B_sta.items()},
        "prob_protocol_B_raw": {m: acc.summarize() for m, acc in prob_raw.items()},
        "rtps_selected": rtps_selected,
        "prob_protocol_B_rtps_best_fcrps": {m: acc.summarize() for m, acc in prob_rtps_fcrps.items()},
        "prob_protocol_B_rtps_closest_ssr": {m: acc.summarize() for m, acc in prob_rtps_ssr.items()},
        "elapsed_seconds": time.perf_counter() - t_start,
    }


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    root = args.root.resolve()
    out_json = (args.out if args.out is not None else root / "outputs" / "balance_prob_3d" / "balance_prob_3d_metrics.json").resolve()
    device = torch.device(args.device)
    self_test_crps(device)

    payload: dict = {"tf32": False, "device": str(device)}
    if args.only in ("all", "5p625"):
        payload["ifs_5p625"] = run_5p625(root, device, args.seed)
    if args.only in ("all", "1p5"):
        payload["ifs_1p5"] = run_1p5(root, device, args.seed)
    save_json(payload, out_json)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
