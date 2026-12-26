from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import torch
D=DEVICE=torch.device("cpu")
SEED=2026
ROOT=Path(".")
OUT=Path("outputs_v2")
SRC=P2=P2_DIR=CACHE=CACHE72=OUT_JSON=ROOT
TAG=None
REPORT=REG=None
import torch
from torch import nn
from torch.nn import functional as F
from .data import SCENES,KS,GC,PLAIN,RAW,N,DIM,save,Network,anomalies,innovation,check,STATION_HASH,VARS,preload,stats3,dense_solve,gc_columns,covariance
from ..models.flowgc_3d import FlexFlowGC3D,sample_sites
from ..features import dynamics,features_v2 as features
from ..geometry import Globe
from ..solvers import solve,flow_obs,fast_flowgc_update as flex_flowgc_update,eigenvalues,tiled_delta
from ..io_utils import signature,code_hash,atomic_save_json,sha256_file
from .sensitivity_gates import compute_gates
DEFAULT_EPOCHS = 20
SCALE_SPECS = {
    1: ((900.0,), (0.35,), (1.0,)),
    2: ((900.0, 1800.0), (0.30, 0.70), (0.80, 0.50)),
    4: ((450.0, 900.0, 1800.0, 3600.0), (0.15, 0.30, 0.70, 1.50), (0.25, 0.80, 0.50, 0.15)),
}

# 1 default anchor + 14 OAT perturbations = 15 controlled configurations
CONFIGS = [
    dict(name="default_ref", axis="default", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=4, gamma_0=0.25),
    # 1. Covariance alignment weight
    dict(name="cov_0.00", axis="lambda_cov", lambda_cov=0.00, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=4, gamma_0=0.25),
    dict(name="cov_0.05", axis="lambda_cov", lambda_cov=0.05, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=4, gamma_0=0.25),
    dict(name="cov_0.50", axis="lambda_cov", lambda_cov=0.50, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=4, gamma_0=0.25),
    # 2. Spread calibration weight
    dict(name="spread_0.00", axis="lambda_spread", lambda_cov=0.15, lambda_spread=0.00, lambda_tv=0.01, r_s=8, S=4, gamma_0=0.25),
    dict(name="spread_0.20", axis="lambda_spread", lambda_cov=0.15, lambda_spread=0.20, lambda_tv=0.01, r_s=8, S=4, gamma_0=0.25),
    # 3. Spatial smoothness TV weight
    dict(name="tv_0.00", axis="lambda_tv", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.00, r_s=8, S=4, gamma_0=0.25),
    dict(name="tv_0.10", axis="lambda_tv", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.10, r_s=8, S=4, gamma_0=0.25),
    # 4. Per-scale embedding rank
    dict(name="rank_4", axis="r_s", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.01, r_s=4, S=4, gamma_0=0.25),
    dict(name="rank_16", axis="r_s", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.01, r_s=16, S=4, gamma_0=0.25),
    # 5. Number of multi-scale bases
    dict(name="scales_1", axis="S", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=1, gamma_0=0.25),
    dict(name="scales_2", axis="S", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=2, gamma_0=0.25),
    # 6. Epoch-0 semi-orthogonal cross-variable anchor
    dict(name="gamma0_0.00", axis="gamma_0", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=4, gamma_0=0.00),
    dict(name="gamma0_0.50", axis="gamma_0", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=4, gamma_0=0.50),
    dict(name="gamma0_1.00", axis="gamma_0", lambda_cov=0.15, lambda_spread=0.05, lambda_tv=0.01, r_s=8, S=4, gamma_0=1.00),
]

class FlexGlobe(Globe):
    def __init__(self, lat, lon, levels, lh, lv):
        super().__init__(lat,lon,levels,lv,lh)
        self.S=len(lh)

    def active_mask(self, sites):
        return (self.dh[:, sites] <= 1500.0).any(1).view(32, 64)

    def pair_flex(self, u: torch.Tensor, i: torch.Tensor, j: torch.Tensor, S: int) -> torch.Tensor:
        # u: (DIM, S, r_s)
        vi, li, si = i // (3 * N), (i // N) % 3, i % N
        vj, lj, sj = j // (3 * N), (j // N) % 3, j % N
        hh = self.GC_H[:, si[:, None], sj]  # (S, |i|, |j|)
        vv = self.GC_V[:, li[:, None], lj]
        # (S, |i|, r_s) @ (S, r_s, |j|)
        ui = u[i].transpose(0, 1)
        uj = u[j].transpose(0, 1)
        gram = torch.bmm(ui, uj.transpose(1, 2))
        return (gram * hh * vv).sum(0)


def load_data():
    d = torch.load(CACHE72, map_location="cpu", weights_only=True)
    assert d["lead_hours"] == 72 and d["igra"]["sha256"] == STATION_HASH
    check(d)
    preload(d,D)
    base_globe = FlexGlobe(*(d[k].to(D) for k in ("lat", "lon", "levels_hpa")), *SCALE_SPECS[4][:2])
    stats = {k: d[k].to(D) for k in ("mean", "std", "err_std")}
    stats.update(stats3(d['ens_train'],base_globe,D,dynamics,OUT/'dyn_stats.pt',TAG))
    pool_cpu = d["igra_mask"].flatten().nonzero().flatten()
    assert len(pool_cpu) == 526
    sites = pool_cpu[torch.randperm(len(pool_cpu), generator=torch.Generator().manual_seed(SEED))[:160]].sort().values.to(D)
    nets = [Network(sites, s) for s in range(3)]
    active = base_globe.active_mask(sites)
    return d, stats, pool_cpu.to(D), nets, active


def make_case(d, split, i, net, scale):
    e = d["ens_" + split][i].to(D).float()
    ref = d["era5_" + split][i].to(D)
    g = torch.Generator(device=D).manual_seed((50000 if split == "val" else 80000) + i)
    noise = torch.randn(ref.shape, generator=g, device=D)
    obs = (ref + 0.3 * scale * noise).flatten()[net.idx]
    return e, ref, obs


def zonal_highk_ratio(pred_std: torch.Tensor, truth_std: torch.Tensor, k_min: int = 16) -> float:
    fp = torch.fft.rfft(pred_std, dim=-1)
    ft = torch.fft.rfft(truth_std, dim=-1)
    ep = fp[..., k_min:].abs().square().mean().item()
    et = ft[..., k_min:].abs().square().mean().item()
    return float(ep / max(et, 1e-12))


def run_one_config(cfg: dict, d, stats, pool, nets, active, *, epochs: int, n_train: int, n_val: int, n_test: int):
    lh, lv, ws = SCALE_SPECS[cfg["S"]]
    globe = FlexGlobe(*(d[k].to(D) for k in ("lat", "lon", "levels_hpa")), lh, lv)
    scale, area = stats["err_std"], globe.area[:, None]
    mean, std = stats["mean"], stats["std"]
    area_d = area.double()
    area_act_d = (area_d * active.double()) / (area_d * active.double()).mean()

    torch.manual_seed(SEED)
    model = FlexFlowGC3D(cfg["S"], cfg["r_s"], cfg["gamma_0"], ws).to(D)
    n_params = sum(p.numel() for p in model.parameters())

    # Epoch-0 exact unit-diagonal assertion
    with torch.no_grad():
        x0 = torch.randn(1, 37, 32, 64, device=D)
        u0 = model.embed(x0)
        idx0 = torch.arange(15, device=D) * N + 123
        lam0 = globe.pair_flex(u0, idx0, idx0, cfg["S"])
        diag_err0 = (lam0.diag() - 1.0).abs().max().item()
        assert diag_err0 < 1e-5, f"{cfg['name']} Epoch-0 unit-diag failed: {diag_err0}"

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val, best_epoch, best_state = 1e9, 0, None
    history = []

    print(f"\n=== [{cfg['name']}] params={n_params:,} S={cfg['S']} r_s={cfg['r_s']} g0={cfg['gamma_0']} "
          f"cov={cfg['lambda_cov']} sp={cfg['lambda_spread']} tv={cfg['lambda_tv']} ep={epochs} ===", flush=True)

    for epoch in range(epochs):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        g = torch.Generator(device=D).manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        model.train()
        opt.zero_grad(set_to_none=True)
        perm = rng.permutation(len(d["ens_train"]))[:n_train]
        checks=[]
        totals, posts, covs, spreads, tvs, chol_fails = [], [], [], [], [], 0

        for step, i in enumerate(perm):
            m = int(rng.integers(120, 181))
            sites = sample_sites(pool, globe.area, m, rng.random() < 0.5, g)
            net = Network(sites, int(rng.choice(3, p=[0.5, 0.25, 0.25])))
            k = int(rng.choice((5, 8, 10, 15), p=[0.20, 0.45, 0.20, 0.15]))
            ens = d["ens_train"][i].to(D).float()
            truth = d["era5_train"][i].to(D)
            ek = ens[torch.randperm(24, device=D, generator=g)[:k]]
            xb = ens.mean(0) if rng.random() < 0.5 else ek.mean(0)
            u = model.embed(features(xb[None], ek[None], globe, stats))
            a = anomalies(ek, scale)
            target = ((truth - xb) / scale).flatten()
            obs = target[net.idx] + 0.3 * torch.randn(len(net.idx), device=D, generator=g)
            noise = 0.3 * torch.randn(k, len(net.idx), device=D, generator=g)
            noise -= noise.mean(0, keepdim=True)
            idx = torch.randperm(DIM, device=D, generator=g)[:256]
            ids,q,lam=flow_obs(globe,u,net.ch,net.sites)
            ao=a[:,ids]
            w,info=solve(lam,ao,torch.cat([obs[:,None],(noise-ao).T],1),defer=True)
            checks.append(info)
            S,R=cfg['S'],cfg['r_s']
            weighted=(q[...,None]*(ao.T*w[:,:1])[None,:,None,:]).reshape(S,len(net.ch),-1)
            compact=weighted.new_zeros(S,3,weighted.size(-1)).index_add_(1,net.ch%3,weighted)
            hv=torch.bmm(globe.GC_V,compact).view(S,3,len(net.sites),-1)
            block=(globe.GC_H[:,:,net.sites],hv.transpose(1,2).reshape(S,len(net.sites),-1))
            delta=tiled_delta(u,a,[block],3)[:,0]
            post=((delta-target).reshape(15,32,64).square()*area).mean()
            small=a[:,idx]
            full=ens.flatten(1)[:,idx]
            full=(full-full.mean(0))/scale.flatten()[idx//N]
            cross=globe.pair_flex(u,idx,ids,S)*(small.T@ao/(k-1))
            xa=small+(cross@w[:,1:]).T
            spread=((xa-xa.mean(0)).square()*globe.area[idx%N//64]).mean().sqrt()
            rmse=post.sqrt()
            spread_loss=.15*F.relu(.85*rmse-spread).square()+.03*(spread-rmse).square()
            gram = globe.pair_flex(u, idx, idx, cfg["S"])
            cov = (gram * (small.T @ small / (k - 1)) - full.T @ full / 23.0).square().mean()
            grid = u.reshape(15, 32, 64, model.d_emb)
            tv = (grid - grid.roll(1, 2)).square().mean() + (grid[:, 1:] - grid[:, :-1]).square().mean()
            loss = post + cfg["lambda_cov"] * cov + cfg["lambda_spread"] * spread_loss + cfg["lambda_tv"] * tv
            denom = min(8, len(perm) - (step // 8) * 8)
            (loss / denom).backward()
            totals.append(loss.detach())
            posts.append(post.detach())
            covs.append(cov.detach())
            spreads.append(spread_loss.detach())
            tvs.append(tv.detach())
            if (step + 1) % 8 == 0 or step == len(perm) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)

        chol_fails=int(torch.stack(checks).count_nonzero())
        if chol_fails: raise ArithmeticError("Training Cholesky failure")
        lr_cur = opt.param_groups[0]["lr"]
        sched.step()
        model.eval()
        sc = []
        with torch.no_grad():
            for i in range(n_val):
                ens, ref, y = make_case(d, "val", i, nets[0], scale)
                ek = ens[:8]
                a = anomalies(ek, scale)
                for xb in (ens.mean(0), ek.mean(0)):
                    u = model.embed(features(xb[None], ek[None], globe, stats))
                    delta, _ = flex_flowgc_update(globe, u, a, nets[0].ch, nets[0].sites, innovation(xb, y, nets[0], scale))
                    pred = xb + delta.view_as(xb) * scale
                    sc.append((((pred - ref) / scale).square() * area).mean().item())
        va, vb = math.sqrt(np.mean(sc[0::2])), math.sqrt(np.mean(sc[1::2]))
        vm = 0.5 * (va + vb)
        if vm < best_val:
            best_val, best_epoch = vm, epoch + 1
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
        row = dict(
            epoch=epoch + 1,
            loss_total=float(torch.stack(totals).mean()),
            loss_post=float(torch.stack(posts).mean()),
            loss_cov=float(torch.stack(covs).mean()),
            loss_spread=float(torch.stack(spreads).mean()),
            loss_tv=float(torch.stack(tvs).mean()),
            val_A=va,
            val_B=vb,
            val_mean=vm,
            train_cholesky_failures=chol_fails,
            lr=lr_cur,
            peak_bytes=int(torch.cuda.max_memory_allocated()),
            seconds=time.perf_counter() - t0,
        )
        history.append(row)
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            print(f"  ep={epoch+1:2d}/{epochs} tot={row['loss_total']:.4f} post={row['loss_post']:.4f} "
                  f"val={vm:.5f} (best={best_val:.5f}@{best_epoch}) sec={row['seconds']:.1f}", flush=True)

    model.load_state_dict({kk: vv.to(D) for kk, vv in best_state.items()})
    model.eval()

    # Evaluation across 3 scenes x Proto A/B x K in (8, 25) + pure CUDA timing + separate FP64 PSD audit
    tables = {"A": {}, "B": {}}
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        for k in (8, 25):
            for s_idx, s_name in enumerate(SCENES):
                net = nets[s_idx]
                for proto in ("A", "B"):
                    if s_idx == 0 and k == 8 and proto == "A":
                        for _ in range(5):
                            e0, _, y0 = make_case(d, "test", 0, net, scale)
                            ek0 = e0[:8]
                            xb0 = e0.mean(0)
                            u0 = model.embed(features(xb0[None], ek0[None], globe, stats))
                            flex_flowgc_update(globe, u0, anomalies(ek0, scale), net.ch, net.sites, innovation(xb0, y0, net, scale))
                        torch.cuda.synchronize()
                    gm, am, ms_list, ssr_list, hk_list, chol_fails = [], [], [], [], [], 0
                    for i in range(n_test):
                        ens, ref, y = make_case(d, "test", i, net, scale)
                        ek = ens[:k]
                        xb = ens.mean(0) if proto == "A" else ek.mean(0)
                        a = anomalies(ek, scale)
                        if s_idx == 0 and k == 8 and proto == "A":
                            g_ssr = torch.Generator(device=D).manual_seed(99000 + i)
                            p_noise = 0.3 * torch.randn(k, len(net.idx), device=D, generator=g_ssr)
                            p_noise -= p_noise.mean(0, keepdim=True)
                            obs_norm = innovation(xb, y, net, scale)
                            rhs_ens = (obs_norm[None] + p_noise - a[:, net.idx]).T
                            ev0.record()
                            u = model.embed(features(xb[None], ek[None], globe, stats))
                            delta, info = flex_flowgc_update(globe, u, a, net.ch, net.sites, innovation(xb, y, net, scale))
                            ev1.record()
                            ev1.synchronize()
                            ms_list.append(ev0.elapsed_time(ev1))
                            # Separate SSR diagnostic with perturbed observations
                            d_ens, _ = flex_flowgc_update(globe, u, a, net.ch, net.sites, rhs_ens)
                            xa = a + d_ens.T
                            m_xa = xa.mean(0)
                            post_rmse = ((m_xa - ((ref - xb) / scale).flatten()).reshape(15, 32, 64).square() * area).mean().sqrt().item()
                            post_sp = ((xa - m_xa).reshape(k, 15, 32, 64).square() * area).mean().sqrt().item()
                            ssr_list.append(post_sp / max(post_rmse, 1e-8))
                            pred = xb + delta.view_as(xb) * scale
                            hk_list.append(zonal_highk_ratio((pred - mean) / std, (ref - mean) / std, k_min=16))
                        else:
                            u = model.embed(features(xb[None], ek[None], globe, stats))
                            delta, info = flex_flowgc_update(globe, u, a, net.ch, net.sites, innovation(xb, y, net, scale))
                            pred = xb + delta.view_as(xb) * scale
                        if info.item() != 0:
                            chol_fails += 1
                        sq = ((pred - ref) / scale).double().square()
                        gm.append((sq * area_d).mean().item())
                        am.append((sq * area_act_d).mean().item())
                    rec = dict(
                        combined_norm_rmse=float(np.sqrt(np.mean(gm))),
                        da_active_norm_rmse=float(np.sqrt(np.mean(am))),
                        cholesky_fail_pct=float(100.0 * chol_fails / n_test),
                    )
                    if ms_list:
                        rec["per_sample_ms"] = float(np.mean(ms_list))
                        rec["posterior_ssr"] = float(np.mean(ssr_list))
                        rec["highk_analysis_ratio_k16"] = float(np.mean(hk_list))
                    tables[proto].setdefault(s_name, {})[f"K{k}"] = rec

    # Separate 182-day FP64 eigvalsh PSD audit (K=8, Proto A, IGRA_Real_Network)
    diags = []
    net0 = nets[0]
    with torch.no_grad():
        for i in range(n_test):
            ens, _, y = make_case(d, "test", i, net0, scale)
            ek = ens[:8]
            xb = ens.mean(0)
            u = model.embed(features(xb[None], ek[None], globe, stats))
            a = anomalies(ek, scale)
            rec = []
            flex_flowgc_update(globe, u, a, net0.ch, net0.sites, innovation(xb, y, net0, scale), record=rec)
            diags.append(eigenvalues(rec[0], a[:, net0.idx]))
    psd_audit = dict(
        lambda_min_min=float(min(x["lambda_min"] for x in diags)),
        schur_min_min=float(min(x["schur_min"] for x in diags)),
        diag_error_max=float(max(x["diag_error"] for x in diags)),
        psd_violation_pct=float(100.0 * sum(1 for x in diags if min(x["lambda_min"], x["schur_min"]) < -1e-6) / len(diags)),
        n_days=len(diags),
    )

    p2a = json.loads((P2_DIR / "outputs" / "phase2a_v2_metrics.json").read_text(encoding="utf-8"))
    gc_ref = p2a["tables"]["A"]["IGRA_Real_Network"]["GC_3D_Separable_CrossTuned_K8"]["combined_norm_rmse"]
    noda_ref = p2a["tables"]["A"]["IGRA_Real_Network"]["IFS_NoDA_K8"]["combined_norm_rmse"]
    g8 = tables["A"]["IGRA_Real_Network"]["K8"]["combined_norm_rmse"]
    rel_gain = 100.0 * (gc_ref - g8) / (noda_ref - gc_ref)

    out = dict(
        config=cfg,
        params=n_params,
        best_epoch=best_epoch,
        best_val=best_val,
        rel_da_skill_gain_pct=rel_gain,
        psd_audit=psd_audit,
        tables=tables,
        history=history,
    )
    print(f"  -> [{cfg['name']}] K=8 ProtoA G={g8:.4f} (Gain={rel_gain:+.2f}%) "
          f"SSR={tables['A']['IGRA_Real_Network']['K8']['posterior_ssr']:.3f} "
          f"ms={tables['A']['IGRA_Real_Network']['K8']['per_sample_ms']:.2f} "
          f"PSD_fail={psd_audit['psd_violation_pct']:.1f}%", flush=True)
    return out



def run(args):
    global CACHE72,D,SEED,P2_DIR,OUT,TAG
    D,SEED,OUT=args.device,args.seed,args.out
    P2_DIR=args.data/'phase2_real_atm'
    CACHE72=P2_DIR/'outputs'/'wb2_ifs_ens_64x32_72h.pt'
    chosen=[c for c in CONFIGS if args.only is None or c["name"] in args.only]
    if not chosen or (args.only and len(set(args.only))!=len(chosen)):
        raise ValueError("Unknown or empty --only")
    cache=sha256_file(CACHE72)
    TAG=signature(cache,SEED,DEFAULT_EPOCHS,CONFIGS,code_hash())
    path=OUT/'phase3c_sensitivity_metrics.json'
    result=dict(tag=TAG,configs={},seed=SEED,cache_sha256=cache,gate_version='v2 S=4')
    if path.exists():
        result=json.loads(path.read_bytes())
        if result.get('tag')!=TAG or result.get('cache_sha256')!=cache:
            raise ValueError("Incompatible cache or v2 configuration")
    d,stats,pool,nets,active=load_data()
    for cfg in chosen:
        if cfg['name'] in result['configs']:
            continue
        result['configs'][cfg['name']]=run_one_config(cfg,d,stats,pool,nets,active,
            epochs=DEFAULT_EPOCHS,n_train=364,n_val=89,n_test=182)
        if len(result['configs'])==len(CONFIGS):
            result['gates']=compute_gates(result['configs'])
        atomic_save_json(result,path)
    if len(result['configs'])==len(CONFIGS):
        from ..plotting import sensitivity
        sensitivity(result,OUT/'sensitivity.png',args.style)
