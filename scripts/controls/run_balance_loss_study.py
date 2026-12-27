"""Portable CLI for controlled 5.625 deg physics-balance soft-constraint Pareto study.

Reproduces Appendix J (Table 22) by fine-tuning 4 controlled variants from a trained
FlowGC-3D checkpoint (zero-weight control, target-matched Sobolev balance loss, direct
increment penalty, and hybrid) with identical seeds, data/mask/noise stream, and TF32=0.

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
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_3d_balance_and_prob_diag import (  # noqa: E402
    OMEGA,
    R_D,
    R_E,
    RTPS_ALPHAS,
    BalanceAccumulator,
    BalanceOperators,
    ProbAccumulator,
    apply_rtps,
    make_paired_obs_perturbations,
    paired_stats,
    save_json,
)

VARIANTS = {
    "ctrl_w0": {"w_hyd_inc": 0.0, "w_geo_inc": 0.00, "w_hyd_match": 0.0, "w_geo_match": 0.00},
    "bal_match": {"w_hyd_inc": 0.0, "w_geo_inc": 0.00, "w_hyd_match": 1.5, "w_geo_match": 0.15},
    "bal_inc_mild": {"w_hyd_inc": 1.5, "w_geo_inc": 0.30, "w_hyd_match": 0.0, "w_geo_match": 0.00},
    "bal_hybrid": {"w_hyd_inc": 2.0, "w_geo_inc": 0.00, "w_hyd_match": 1.0, "w_geo_match": 0.25},
}


class DiffBalanceLoss:
    """Differentiable FP64 extratropical hydrostatic & geostrophic balance loss."""

    def __init__(self, lat_deg: torch.Tensor, lon_deg: torch.Tensor, scale: torch.Tensor):
        lat_d = lat_deg.double()
        lon_d = lon_deg.double()
        n_lat, n_lon = len(lat_d), len(lon_d)
        phi = torch.deg2rad(lat_d)
        self.dphi = float((phi[1] - phi[0]).item())
        self.dlam = float(torch.deg2rad(lon_d[1] - lon_d[0]).item())
        phi_in = phi[1:-1, None]
        self.cos_in = phi_in.cos()
        f_in = 2.0 * OMEGA * phi_in.sin()
        self.inv_f_in = torch.where(f_in.abs() > 1e-12, 1.0 / f_in, torch.zeros_like(f_in))
        extra = ((lat_d[1:-1].abs() >= 25.0) & (lat_d[1:-1].abs() <= 75.0))[:, None].expand(n_lat - 2, n_lon)
        w = self.cos_in.expand(n_lat - 2, n_lon) * extra.double()
        self.w = w / w.sum()
        self.ln1 = math.log(700.0 / 500.0)
        self.ln2 = math.log(850.0 / 700.0)
        self.sig_dz = float(math.sqrt(scale[0, 0].item() ** 2 + scale[0, 2].item() ** 2))
        self.sig_uv = float(math.sqrt((scale[2, :].square() + scale[3, :].square()).mean().item()))

    def hyd_term(self, x_phys: torch.Tensor) -> torch.Tensor:
        x = x_phys.double()
        z, t = x[0], x[1]
        hypso = R_D * (0.5 * (t[0] + t[1]) * self.ln1 + 0.5 * (t[1] + t[2]) * self.ln2)
        h_res = (z[0] - z[2] - hypso)[1:-1, :]
        return ((h_res / self.sig_dz).square() * self.w).sum().float()

    def geo_term(self, x_phys: torch.Tensor) -> torch.Tensor:
        x = x_phys.double()
        z, u, v = x[0], x[2], x[3]
        dphi_dlat = (z[:, 2:, :] - z[:, :-2, :]) / (2.0 * self.dphi)
        dphi_dlon = (z[:, 1:-1, :].roll(-1, -1) - z[:, 1:-1, :].roll(1, -1)) / (2.0 * self.dlam)
        ug = -(self.inv_f_in / R_E) * dphi_dlat
        vg = (self.inv_f_in / (R_E * self.cos_in)) * dphi_dlon
        g_sq = (u[:, 1:-1, :] - ug).square() + (v[:, 1:-1, :] - vg).square()
        return ((g_sq / (self.sig_uv ** 2)).mean(dim=0) * self.w).sum().float()

    def combined(self, dx_phys: torch.Tensor, dx_true_phys: torch.Tensor, weights: dict) -> torch.Tensor:
        loss = dx_phys.new_tensor(0.0)
        if weights["w_hyd_inc"] > 0.0:
            loss = loss + weights["w_hyd_inc"] * self.hyd_term(dx_phys)
        if weights["w_geo_inc"] > 0.0:
            loss = loss + weights["w_geo_inc"] * self.geo_term(dx_phys)
        if weights["w_hyd_match"] > 0.0 or weights["w_geo_match"] > 0.0:
            err_phys = dx_phys - dx_true_phys
            if weights["w_hyd_match"] > 0.0:
                loss = loss + weights["w_hyd_match"] * self.hyd_term(err_phys)
            if weights["w_geo_match"] > 0.0:
                loss = loss + weights["w_geo_match"] * self.geo_term(err_phys)
        return loss


def save_pt(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Controlled 5.625 deg physics-balance soft-constraint Pareto study.")
    p.add_argument("--root", type=Path, default=Path.cwd(), help="Workspace root containing phase2_real_atm/.")
    p.add_argument("--out", type=Path, default=None, help="Output directory (default: <root>/outputs/balance_loss_3d).")
    p.add_argument("--epochs", type=int, default=10, help="Fine-tuning epochs per variant (default: 10).")
    p.add_argument("--lr", type=float, default=3e-4, help="Initial AdamW learning rate (default: 3e-4).")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda).")
    p.add_argument("--seed", type=int, default=2026, help="Random seed (default: 2026).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    root = args.root.resolve()
    out_dir = (args.out if args.out is not None else root / "outputs" / "balance_loss_3d").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "balance_loss_5p625_metrics.json"
    device = torch.device(args.device)

    sys.path.insert(0, str(root / "phase2_real_atm"))
    import flowgc_3d_v2_models as m5
    from run_phase2a_benchmark import KS, SCENES, Network as Net5, anomalies as anom5, innovation as innov5

    data_path = root / "phase2_real_atm" / "outputs" / "wb2_ifs_ens_64x32_72h.pt"
    ckpt_path = root / "phase2_real_atm" / "outputs" / "72h_v2_FlowGC_NetLoc_3D.pt"
    gc_path = root / "phase2_real_atm" / "outputs" / "72h_v2_gc_validation.json"

    d = torch.load(data_path, map_location="cpu", mmap=True, weights_only=True)
    ck_ref = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    gc_val = json.loads(gc_path.read_text(encoding="utf-8"))
    gc_best_params = tuple(min(gc_val["search"]["8"], key=lambda r: r["validation"])["params"])

    lat, lon, levels = (d[k].to(device) for k in ("lat", "lon", "levels_hpa"))
    globe = m5.Globe(lat, lon, levels)
    stats = {k: v.to(device) for k, v in ck_ref["stats"].items()}
    scale = d["err_std"].to(device)
    area = globe.area[:, None]
    area_hw = area.expand(32, 64)
    aw_d = area_hw.double() / area_hw.double().sum()

    pool = d["igra_mask"].flatten().nonzero().flatten()
    sites = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(args.seed))[:160]].sort().values.to(device)
    pool_dev = pool.to(device)
    nets = [Net5(sites, s) for s in range(3)]
    net0 = nets[0]
    active_hw = globe.active_mask(net0.sites)
    aw_active_d = area_hw.double() * active_hw.double()
    aw_active_d = aw_active_d / aw_active_d.sum()

    bal_op = BalanceOperators(lat, lon, active_hw, device=device)
    bal_loss_fn = DiffBalanceLoss(lat, lon, scale)

    def embed(model, xb, ens_k):
        return model.embed(m5.features(xb[None], ens_k[None], globe, stats))

    def case(split: str, i: int, net: Net5):
        e = d["ens_" + split][i].to(device).float()
        ref = d["era5_" + split][i].to(device).float()
        g = torch.Generator(device=device).manual_seed((50000 if split == "val" else 80000) + i)
        obs = (ref + 0.30 * scale * torch.randn(ref.shape, generator=g, device=device)).flatten()[net.idx]
        return e, ref, obs

    def loss_sample(model, i: int, net: Net5, g: torch.Generator, k: int, fixed: bool, weights: dict):
        ens = d["ens_train"][i].to(device).float()
        truth = d["era5_train"][i].to(device).float()
        e = ens[torch.randperm(24, device=device, generator=g)[:k]]
        xb = ens.mean(0) if fixed else e.mean(0)
        u = embed(model, xb, e)
        a = anom5(e, scale)
        target = ((truth - xb) / scale).flatten()
        obs = target[net.idx] + 0.30 * torch.randn(len(net.idx), device=device, generator=g)
        noise = 0.30 * torch.randn(k, len(net.idx), device=device, generator=g)
        noise -= noise.mean(0, keepdim=True)
        rhs = (obs + noise - a[:, net.idx]).T
        delta, info = m5.fast_flowgc_update(globe, u, a, net.ch, net.sites, rhs)
        xa = a + delta.T
        mean = xa.mean(0)
        post = ((mean - target).reshape(15, 32, 64).square() * area).mean()
        spread = ((xa - mean).reshape(k, 15, 32, 64).square() * area).mean().sqrt()
        rmse = post.sqrt()
        spread_loss = 0.15 * F.relu(0.85 * rmse - spread).square() + 0.03 * (spread - rmse).square()
        idx = torch.randperm(m5.DIM, device=device, generator=g)[:256]
        small, full = a[:, idx], anom5(ens, scale)[:, idx]
        cov = (globe.pair(u, idx, idx, False) * (small.T @ small / (k - 1)) - full.T @ full / 23).square().mean()
        grid = u.reshape(15, 32, 64, 32)
        tv = (grid - grid.roll(1, 2)).square().mean() + (grid[:, 1:] - grid[:, :-1]).square().mean()
        base_loss = post + 0.15 * cov + 0.05 * spread_loss + 0.01 * tv
        bal_l = bal_loss_fn.combined(mean.view(5, 3, 32, 64) * scale, truth - xb, weights) if any(v > 0.0 for v in weights.values()) else base_loss.new_tensor(0.0)
        return base_loss + bal_l, info

    @torch.no_grad()
    def validate(model, weights: dict) -> dict:
        model.eval()
        scores_mse, bal_vals = [], []
        for i in range(len(d["era5_val"])):
            ens, ref, obs = case("val", i, net0)
            e8 = ens[:8]
            a = anom5(e8, scale)
            for xb in (ens.mean(0), e8.mean(0)):
                u = embed(model, xb, e8)
                dx_n, info = m5.fast_flowgc_update(globe, u, a, net0.ch, net0.sites, innov5(xb, obs, net0, scale))
                assert info.item() == 0
                dx_phys = dx_n.view(5, 3, 32, 64) * scale
                scores_mse.append((((xb + dx_phys - ref) / scale).square() * area).mean())
                if any(v > 0.0 for v in weights.values()):
                    bal_vals.append(bal_loss_fn.combined(dx_phys, ref - xb, weights))
        mse_ab = torch.stack(scores_mse).view(-1, 2).mean(0)
        va, vb = mse_ab.sqrt().tolist()
        val_bal = float(torch.stack(bal_vals).mean().item()) if bal_vals else 0.0
        return {"A": va, "B": vb, "val_nrmse": 0.5 * (va + vb), "val_bal": val_bal, "val_total": 0.5 * float(mse_ab.sum().item()) + val_bal}

    @torch.no_grad()
    def eval_state(label: str, state_dict: dict) -> dict:
        model = m5.FlowGCNetLoc3Dv2(m5.FLOW).to(device)
        model.load_state_dict(state_dict)
        model.eval()
        rtps_val = {str(al): ProbAccumulator(8, area_hw, active_hw) for al in RTPS_ALPHAS}
        for i in range(len(d["era5_val"])):
            ens, ref, obs = case("val", i, net0)
            e8 = ens[:8]
            xb = e8.mean(0)
            xb_ens_norm = (e8 - xb) / scale
            truth_norm = (ref - xb) / scale
            a = anom5(e8, scale)
            eps = make_paired_obs_perturbations(8, len(net0.idx), 60000 + i, 0.30, device=device)
            u = embed(model, xb, e8)
            delta_ens, info = m5.fast_flowgc_update(globe, u, a, net0.ch, net0.sites, (innov5(xb, obs, net0, scale)[None] + eps - a[:, net0.idx]).T)
            assert info.item() == 0
            xa_ens_norm = xb_ens_norm + delta_ens.T.view(8, 5, 3, 32, 64)
            for al in RTPS_ALPHAS:
                rtps_val[str(al)].add(apply_rtps(xa_ens_norm, xb_ens_norm, al), truth_norm)
        best_al = float(min(RTPS_ALPHAS, key=lambda al: rtps_val[str(al)].summarize()["global"]["fcrps"]))

        nrmse = {}
        bal_B_inc = BalanceAccumulator()
        prob_rtps = ProbAccumulator(8, area_hw, active_hw)
        chol_fail = psd_viol = 0
        for si, (sname, net) in enumerate(zip(SCENES, nets)):
            ga, gb = [], []
            for i in range(len(d["era5_test"])):
                ens, ref, obs = case("test", i, net)
                e8 = ens[:8]
                a = anom5(e8, scale)
                xb_A = ens.mean(0)
                rec = [] if si == 0 else None
                dx_A, iA = m5.fast_flowgc_update(globe, embed(model, xb_A, e8), a, net.ch, net.sites, innov5(xb_A, obs, net, scale), record=rec)
                chol_fail += int(iA.item() > 0)
                if si == 0:
                    ev = m5.eigenvalues(rec.pop(), (e8 - e8.mean(0)).view(8, m5.DIM)[:, net.idx])
                    psd_viol += int(min(ev["lambda_min"], ev["schur_min"]) < -1e-6)
                ga.append(float((((xb_A + dx_A.view(5, 3, 32, 64) * scale - ref) / scale).double().square() * aw_d).sum().item() / 15.0))
                xb_B = e8.mean(0)
                rhs_B = innov5(xb_B, obs, net, scale)
                if si == 0:
                    xb_ens_norm = (e8 - xb_B) / scale
                    eps = make_paired_obs_perturbations(8, len(net.idx), 90000 + i, 0.30, device=device)
                    rhs_joint = torch.cat([rhs_B[:, None], (rhs_B[None] + eps - a[:, net.idx]).T], dim=1)
                    d_all, iB = m5.fast_flowgc_update(globe, embed(model, xb_B, e8), a, net.ch, net.sites, rhs_joint)
                    dx_B = d_all[:, 0].view(5, 3, 32, 64) * scale
                    bal_B_inc.add(bal_op.compute(dx_B))
                    prob_rtps.add(apply_rtps(xb_ens_norm + d_all[:, 1:].T.view(8, 5, 3, 32, 64), xb_ens_norm, best_al), (ref - xb_B) / scale)
                else:
                    dx_n, iB = m5.fast_flowgc_update(globe, embed(model, xb_B, e8), a, net.ch, net.sites, rhs_B)
                    dx_B = dx_n.view(5, 3, 32, 64) * scale
                chol_fail += int(iB.item() > 0)
                gb.append(float((((xb_B + dx_B - ref) / scale).double().square() * aw_d).sum().item() / 15.0))
            nrmse[sname] = {"A_global": math.sqrt(float(np.mean(ga))), "B_global": math.sqrt(float(np.mean(gb)))}
        assert chol_fail == 0 and psd_viol == 0, (label, chol_fail, psd_viol)
        return {
            "label": label,
            "nrmse": nrmse,
            "balance_B_increment": bal_B_inc.summarize()["extratropics_active"],
            "rtps_alpha": best_al,
            "rtps_global": prob_rtps.summarize()["global"],
            "psd_fail": psd_viol,
            "cholesky_fail": chol_fail,
        }

    results = {"epochs": args.epochs, "lr": args.lr, "seed": args.seed, "gc_best_k8_params": list(gc_best_params), "evaluations": {}, "training": {}}
    results["evaluations"]["ref_sealed"] = eval_state("ref_sealed", ck_ref["model"])
    n_train = len(d["ens_train"])
    for vname, weights in VARIANTS.items():
        torch.manual_seed(args.seed)
        model = m5.FlowGCNetLoc3Dv2(m5.FLOW).to(device)
        model.load_state_dict(ck_ref["model"])
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
        best_n = (float("inf"), 0)
        best_t = (float("inf"), 0)
        history = []
        for ep in range(args.epochs):
            t0 = time.perf_counter()
            g = torch.Generator(device=device).manual_seed(args.seed + 100 + ep)
            rng = np.random.default_rng(args.seed + 100 + ep)
            model.train()
            opt.zero_grad(set_to_none=True)
            for step, i in enumerate(rng.permutation(n_train)):
                m = int(rng.integers(120, 181))
                sites_s = m5.sample_sites(pool_dev, globe.area, m, rng.random() < 0.5, g)
                net_s = Net5(sites_s, int(rng.choice(3, p=[0.5, 0.25, 0.25])))
                k = int(rng.choice(KS[:4], p=[0.20, 0.45, 0.20, 0.15]))
                loss, info = loss_sample(model, int(i), net_s, g, k, rng.random() < 0.5, weights)
                assert info.item() == 0
                (loss / min(8, n_train - step // 8 * 8)).backward()
                if (step + 1) % 8 == 0 or step == n_train - 1:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step()
            vr = validate(model, weights)
            vr.update(epoch=ep + 1, seconds=time.perf_counter() - t0)
            history.append(vr)
            if vr["val_nrmse"] < best_n[0]:
                best_n = (vr["val_nrmse"], ep + 1)
                save_pt({"model": model.state_dict(), "epoch": ep + 1, "val": vr}, out_dir / f"{vname}_best_val_nrmse.pt")
            if vr["val_total"] < best_t[0]:
                best_t = (vr["val_total"], ep + 1)
                save_pt({"model": model.state_dict(), "epoch": ep + 1, "val": vr}, out_dir / f"{vname}_best_val_total.pt")
        results["training"][vname] = {"weights": weights, "best_val_nrmse": best_n, "best_val_total": best_t, "history": history}
        results["evaluations"][f"{vname}_best_val_nrmse"] = eval_state(f"{vname}_best_val_nrmse", torch.load(out_dir / f"{vname}_best_val_nrmse.pt", map_location="cpu", weights_only=True)["model"])
        if best_t[1] != best_n[1]:
            results["evaluations"][f"{vname}_best_val_total"] = eval_state(f"{vname}_best_val_total", torch.load(out_dir / f"{vname}_best_val_total.pt", map_location="cpu", weights_only=True)["model"])
        save_json(results, out_json)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
