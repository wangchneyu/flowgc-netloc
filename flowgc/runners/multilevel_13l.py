from pathlib import Path
import torch
D=DEVICE=torch.device("cpu")
SEED=2026
ROOT=Path(".")
OUT=Path("outputs_v2")
SRC=P2=P2_DIR=CACHE=CACHE72=OUT_JSON=ROOT
TAG=None
REPORT=REG=None
from .benchmark import itertools,json,math,torch,np,Path,Benchmark,N,KS,REAL,SHA,Geometry,digest,load,gas,check,preload,signature,code_hash,cached_dynamics,solve,SEED,D,OUT
from ..models.flowgc_13l import LEVELS,LV,FULL,SHARED,NOSHEAR,UNCON,SCENES,VerticalNetwork,FlowGCNetLoc3D13L
from ..io_utils import ReadOnlyMemmap
from ..features import dynamics13,features13
class Experiment(Benchmark):
    L = 13
    levels = LEVELS
    train_kinds = (FULL, SHARED, NOSHEAR, UNCON)
    train_scenes, probs = [0, 1, 2], [0.50, 0.25, 0.25]
    flow, ml, gc, base, raw = FULL, UNCON, 'GC_13L_CrossTuned', 'NeuralGCM_NoDA', 'Raw_EnKF_13L'
    methods = {base: KS, raw: [8], gc: KS, flow: KS[:-1], SHARED: [8], NOSHEAR: [8], ml: [8]}
    candidates, references = (flow,), (gc, SHARED, NOSHEAR, ml)
    audit_kinds = (flow, SHARED, NOSHEAR, ml)
    scenes = SCENES
    grid = list(itertools.product((600, 900, 1200, 1600, 2200, 3000),
                                  (0.30, 0.55, 0.90, 1.40, 2.20),
                                  (0.25, 0.50, 0.75, 1.00)))
    report_name = 'phase3_13L_metrics.json'
    script = Path(__file__)
    epochs, tv_weight = 40, 0.01
    model = FlowGCNetLoc3D13L

    def __init__(self, smoke):
        def _ReadOnlyMemmap(key,shape):
            return ReadOnlyMemmap(CACHE/(key+'.npy'),shape,pin=D.type=='cuda')
        meta_path = CACHE / 'meta.pt'
        assert meta_path.exists(), f'Missing {meta_path}; finish prepare_ngcm_13L_data.py first.'
        meta = load(meta_path)
        assert meta['station_hash'] == SHA
        assert meta['levels_hpa'].tolist() == LEVELS
        self.tag = digest(meta_path)
        self.data = {
            'ens_train': _ReadOnlyMemmap('ens_train', (418, 24, 5, 13, 32, 64)),
            'era5_train': _ReadOnlyMemmap('era5_train', (418, 5, 13, 32, 64)),
            'ens_val': _ReadOnlyMemmap('ens_val', (56, 50, 5, 13, 32, 64)),
            'era5_val': _ReadOnlyMemmap('era5_val', (56, 5, 13, 32, 64)),
            'ens_test': _ReadOnlyMemmap('ens_test', (89, 50, 5, 13, 32, 64)),
            'era5_test': _ReadOnlyMemmap('era5_test', (89, 5, 13, 32, 64)),
        }
        self.stats = {k: meta[k].to(D).float() for k in ('mean', 'std', 'err_std')}
        self.g = g = Geometry(meta['lat'].to(D), meta['lon'].to(D), meta['levels_hpa'].to(D), LV)

        # Compute exact float64 mean/std for 7 dynamic/shear features strictly from train split.
        def compute():
            n_tr = len(self.data['ens_train'])
            s1 = torch.zeros(7, 13, device=D, dtype=torch.float64)
            s2 = torch.zeros(7, 13, device=D, dtype=torch.float64)
            n_elem = 0
            with torch.no_grad():
                for start in range(0, n_tr, 8):
                    stop = min(start + 8, n_tr)
                    xb_batch = torch.from_numpy(np.stack([self.data["ens_train"].arr[i].copy() for i in range(start,stop)])).to(D).float().mean(1)
                    dyn = dynamics13(xb_batch, g).double()
                    assert torch.isfinite(dyn).all()
                    s1 += dyn.sum(dim=(0, 3, 4))
                    s2 += dyn.square().sum(dim=(0, 3, 4))
                    n_elem += dyn.shape[0] * dyn.shape[3] * dyn.shape[4]
            dmean = s1 / n_elem
            dvar = (s2 / n_elem - dmean.square()).clamp_min(1e-24)
            dstd = dvar.sqrt()
            assert torch.isfinite(dmean).all() and torch.isfinite(dstd).all() and (dstd > 0).all()
            self.stats['dyn_mean'] = dmean.float().view(7, 13, 1, 1)
            self.stats['dyn_std'] = dstd.float().view(7, 13, 1, 1)
    
            return {k:self.stats[k] for k in ('dyn_mean','dyn_std')}
        cached=cached_dynamics(OUT/'dyn_stats.pt',signature(self.tag,code_hash()),compute)
        self.stats.update({k:v.to(D) for k,v in cached.items()})

        pool = meta['igra_mask'].flatten().nonzero().flatten()
        assert len(pool) == 526
        s = pool[torch.randperm(len(pool), generator=torch.Generator().manual_seed(SEED))[:48]].sort().values
        self.pool, self.sites = pool.to(D), s.to(D)
        self.nets = [VerticalNetwork(g, i, self.sites, self.stats['err_std']) for i in (0, 1, 2)]

        self.metadata = dict(
            meta_sha256=digest(meta_path),
            station_sha256=SHA,
            sources=meta['sources'],
            variables=meta['variables'],
            layers=LEVELS,
            level_indices=meta['level_indices'],
            lead_hours=meta['lead_hours'],
            dates={k: meta[k] for k in ('init_train', 'valid_train', 'init_val', 'valid_val', 'init_test', 'valid_test')},
            err_std=meta['err_std'].squeeze().tolist(),
            obs_std=meta['obs_std'].squeeze().tolist(),
            training='50% Full_13L / 25% UpperToBL / 25% LowerToJet; full-grid post + 0.15 cov + 0.05 spread + 0.01 TV; val K8 mean over protocols and 3 scenes',
            gc='Same GC_13L_CrossTuned parameters tuned on Full_13L_IGRA val shared across 3 scenes per K',
            nonsep_3L_ref_pct=0.042,
        )
        self.start(smoke)
        print('3B inputs verified', self.count, self.report['obs_counts'], 'state_dim=', self.report['state_dim'], flush=True)

    def sample(self, scene, gen):
        s = self.pool[torch.randperm(len(self.pool), device=D, generator=gen)[:48]]
        return VerticalNetwork(self.g, scene, s, self.stats['err_std'])

    def embed(self, kind, xb, e, net):
        u = self.models[kind](features13(xb, e, self.g, self.stats, no_shear=(kind == NOSHEAR)))
        return u, u[net.all_ids]

    def gates(self):
        comps = self.report['comparisons']
        # 13L-2: >=5x amplification over 3L (+0.042%) on BL or Jet in Proto A, with Wilcoxon p < 1e-8.
        nonsep_checks = {}
        ref_pct = 0.042
        threshold_pct = 5.0 * ref_pct
        for p in ('A', 'B'):
            for scene, field in ((SCENES[1], 'BL'), (SCENES[2], 'Jet'), (SCENES[0], REAL)):
                r = comps[p][scene][f'{FULL} vs {SHARED}'][field]
                nonsep_checks[f'{p} {scene} {field}'] = dict(
                    relative_pct=r['relative_pct'],
                    amp_vs_3L=r['relative_pct'] / ref_pct,
                    wilcoxon_p=r['wilcoxon_p'],
                    bootstrap_ci95=r['bootstrap_ci95'],
                    wins=r['wins'],
                    passes=(r['relative_pct'] >= threshold_pct and r['wilcoxon_p'] < 1e-8),
                )
        g2_pass = bool(nonsep_checks[f'A {SCENES[1]} BL']['passes'] or nonsep_checks[f'A {SCENES[2]} Jet']['passes'])

        # 13L-3: K=8 beats GC across all 3 scenes (Proto A & B), Full_13L skill gain >= 25%, Proto A K=25 beats GC K=50.
        k8_wins = {
            f'{p} {s}': comps[p][s][f'{FULL} vs {self.gc}'][REAL]['relative_pct']
            for p in ('A', 'B') for s in self.scenes
        }
        full_skill_gain = self.report['tables']['A'][SCENES[0]][self.key(self.flow, 8)]['relative_da_skill_gain_pct']
        k25_vs_gc50 = comps['A'][SCENES[0]]['K25 vs GC50']['relative_pct']
        g3_pass = bool(
            all(v > 0 for v in k8_wins.values())
            and full_skill_gain is not None and full_skill_gain >= 25.0
            and k25_vs_gc50 > 0
        )
        return {
            '13L-1': self.gate_safety(),
            '13L-2': {
                'pass': g2_pass,
                'threshold_pct': threshold_pct,
                'ref_3L_850_pct': ref_pct,
                'checks': nonsep_checks,
            },
            '13L-3': {
                'pass': g3_pass,
                'k8_vs_gc_pct': k8_wins,
                'full_13L_skill_gain_pct': full_skill_gain,
                'protoA_k25_vs_gc50_pct': k25_vs_gc50,
            },
            '13L-4': self.timing(),
        }

    @torch.no_grad()
    def figures(self):
        import matplotlib.pyplot as plt
        rows = self.report['tables']
        g = self.g
        NAVY, TEAL, AMBER, CRIMSON, SLATE = '#1F4E79', '#1B7837', '#D9822B', '#B2182B', '#5B6770'

        # Fig 1: Deep baroclinic tilt cross-section (1000 -> 50 hPa) under a single Z_850 pulse.
        lat_deg = g.lat.rad2deg().cpu().numpy()
        lon_deg = g.lon.rad2deg().cpu().numpy()
        mid_mask = (np.abs(lat_deg) >= 25.0) & (np.abs(lat_deg) <= 65.0)
        mid_rows = torch.tensor(np.flatnonzero(mid_mask), device=D)
        z850_clim = self.stats['mean'][0, 10]
        best_day, best_lat, best_lon, best_anom = 0, int(mid_rows[0]), 0, math.inf
        for i in range(self.count['test']):
            e_i, _ = self.data_at('test', i)
            anom = e_i.mean(0)[0, 10] - z850_clim
            sub = anom[mid_rows]
            val = float(sub.min().item())
            if val < best_anom:
                flat_idx = int(sub.argmin().item())
                best_anom = val
                best_day = i
                best_lat = int(mid_rows[flat_idx // 64].item())
                best_lon = flat_idx % 64
        site_id = best_lat * 64 + best_lon
        e_c, _ = self.data_at('test', best_day)
        xb_c = e_c.mean(0)
        a_c, _ = self.anomalies(e_c[:8], self.nets[0])
        j_id = 10 * N + site_id  # Z at 850 hPa (var 0, level idx 10)
        ay_j = a_c[:, j_id]
        denom = float(ay_j.square().sum().item() / 7.0 + 0.09)

        # Build longitude slice (±6 cells = ±33.75 deg) across all 13 levels for Z.
        lon_offsets = np.arange(-6, 7)
        lon_idxs = (best_lon + lon_offsets) % 64
        lon_t = torch.tensor(lon_idxs, device=D)
        lvl_t = torch.arange(13, device=D)
        z_ids = (lvl_t[:, None] * N + best_lat * 64 + lon_t[None, :]).flatten()
        gain_raw = (1.5 * (a_c[:, z_ids].T @ ay_j / 7.0) / denom)  # (13 * 13,)

        h_gc, v_gc, _ = self.report['best_gc'][SCENES[0]]['8']
        dh_row = g.dh[z_ids % N, site_id]
        dv_row = (g.p[z_ids // N % 13] - g.p[10]).abs()
        loc_gc = (gas(dh_row, h_gc) * gas(dv_row, v_gc)).view(13, len(lon_offsets))

        sections = [('NGCM-ENS $Z_{850}$ Cyclone', None), ('GC-13L (upright)', (gain_raw.view(13, -1) * loc_gc).cpu().numpy())]
        for kind, lbl in ((SHARED, 'w/o 3D NonSep.'), (FULL, 'Full FlowGC-13L')):
            u_emb, _ = self.embed(kind, xb_c, e_c[:8], self.nets[0])
            o_emb = u_emb[j_id:j_id + 1]
            prod = (u_emb[z_ids].view(-1, 4, 8) * o_emb.view(1, 4, 8)).sum(-1)
            loc_f = (prod * g.hh[:, z_ids % N, site_id].T * g.vv[:, z_ids // N % 13, 10].T).sum(-1)
            sections.append((lbl, (gain_raw * loc_f).view(13, -1).cpu().numpy()))

        fig, axs = plt.subplots(1, 4, figsize=(14.6, 4.1), layout='constrained')
        z_anom_map = ((xb_c[0, 10] - z850_clim) / self.stats['err_std'][0, 10]).cpu().numpy()
        im0 = axs[0].contourf(lon_deg, lat_deg, z_anom_map, levels=16, cmap='RdBu_r')
        axs[0].scatter([lon_deg[best_lon]], [lat_deg[best_lat]], color='black', marker='*', s=95, zorder=6)
        axs[0].set(title=f'{sections[0][0]}\n(test day {best_day}, {lat_deg[best_lat]:.1f}°,{lon_deg[best_lon]:.1f}°)',
                   xlabel='Longitude (°)', ylabel='Latitude (°)')
        fig.colorbar(im0, ax=axs[0], shrink=0.82, label='Norm. $Z_{850}$ anom.')

        vmax = max(np.abs(sec[1]).max() for sec in sections[1:])
        rel_lon = lon_offsets * (360.0 / 64.0)
        for ax, (title, fld) in zip(axs[1:], sections[1:]):
            im = ax.contourf(rel_lon, self.levels, fld, levels=np.linspace(-vmax, vmax, 21), cmap='RdBu_r')
            ax.invert_yaxis()
            # Track longitudinal peak/trough axis per level for tilt visualization.
            axis_lon = rel_lon[np.argmax(np.abs(fld), axis=1)]
            ax.plot(axis_lon, self.levels, color='black', lw=1.4, ls='--', marker='o', ms=2.8, label='Peak axis')
            ax.axvline(0.0, color=SLATE, lw=0.8, ls=':')
            ax.set(title=title, xlabel='Δ Longitude (°)', yticks=[50, 100, 200, 300, 500, 700, 850, 1000])
            ax.legend(loc='upper right', fontsize=6.5)
        axs[1].set_ylabel('Pressure (hPa)')
        fig.colorbar(im, ax=axs[1:], shrink=0.82, label='Single-obs $Z$ increment / RMSE')
        fig.suptitle('Phase 3B Deep Baroclinic Tilt (1000→50 hPa) Under Single $Z_{850}$ Pulse (K=8, Proto A)', fontweight='bold')
        self.finish(fig, 'fig_p3_13L_1_deep_baroclinic_tilt')

        # Fig 2: Per-level 3D NonSeparable & VerticalShear ablation + 3L vs 13L amplification bars.
        fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.3), layout='constrained', width_ratios=[1.1, 1.1, 1.0])
        for ax, scene, stitle in zip(axs[:2], (SCENES[1], SCENES[2]), ('UpperToBL Extrap. (Proto A)', 'LowerToJet Extrap. (Proto A)')):
            full_r = rows['A'][scene][self.key(FULL, 8)]
            sh_r = rows['A'][scene][self.key(SHARED, 8)]
            ns_r = rows['A'][scene][self.key(NOSHEAR, 8)]
            d_nonsep = [100.0 * (1.0 - full_r[str(p)] / sh_r[str(p)]) for p in self.levels]
            d_shear = [100.0 * (1.0 - full_r[str(p)] / ns_r[str(p)]) for p in self.levels]
            ax.plot(d_nonsep, self.levels, 'o-', color=NAVY, lw=1.9, label='Gain vs w/o 3D NonSep.')
            ax.plot(d_shear, self.levels, 's--', color=AMBER, lw=1.6, label='Gain vs w/o Vert. Shear')
            ax.axvline(0.0, color=SLATE, lw=0.8, ls=':')
            ax.invert_yaxis()
            if scene == SCENES[1]:
                ax.axhspan(1000, 850, color=TEAL, alpha=0.10, label='BL target (1000–850)')
            else:
                ax.axhspan(300, 150, color=CRIMSON, alpha=0.10, label='Jet target (300–150)')
            ax.set(title=stitle, xlabel='NRMSE Reduction (%)', ylabel='Pressure (hPa)',
                   yticks=[50, 100, 200, 300, 500, 700, 850, 1000])
            ax.grid(True, linestyle='--', alpha=0.35)
            ax.legend(fontsize=6.5, loc='best')

        comps = self.report['comparisons']
        bars = [
            ('3L 850 hPa\n(Phase 2B)', 0.042, SLATE, None),
            ('13L Full\nGlobal', comps['A'][SCENES[0]][f'{FULL} vs {SHARED}'][REAL]['relative_pct'], TEAL,
             comps['A'][SCENES[0]][f'{FULL} vs {SHARED}'][REAL]['wilcoxon_p']),
            ('13L UpperToBL\nBL (1000–850)', comps['A'][SCENES[1]][f'{FULL} vs {SHARED}']['BL']['relative_pct'], NAVY,
             comps['A'][SCENES[1]][f'{FULL} vs {SHARED}']['BL']['wilcoxon_p']),
            ('13L LowerToJet\nJet (300–150)', comps['A'][SCENES[2]][f'{FULL} vs {SHARED}']['Jet']['relative_pct'], CRIMSON,
             comps['A'][SCENES[2]][f'{FULL} vs {SHARED}']['Jet']['wilcoxon_p']),
        ]
        xs = np.arange(len(bars))
        vals = [b[1] for b in bars]
        axs[2].bar(xs, vals, color=[b[2] for b in bars], width=0.62, edgecolor='white')
        axs[2].axhline(5 * 0.042, color=AMBER, ls='--', lw=1.2, label='5× threshold (0.21%)')
        for x, (_, v, _, pv) in zip(xs, bars):
            txt = f'{v:+.3f}%' + (f'\np={pv:.1e}' if pv is not None else '')
            axs[2].text(x, v + (0.015 if v >= 0 else -0.025), txt, ha='center', va='bottom' if v >= 0 else 'top', fontsize=6.4)
        axs[2].set(xticks=xs, xticklabels=[b[0] for b in bars], ylabel='NRMSE Gain vs w/o NonSep. (%)',
                   title='3D NonSeparable Amplification')
        axs[2].grid(axis='y', linestyle='--', alpha=0.35)
        axs[2].legend(fontsize=6.5, loc='upper left')
        fig.suptitle('Phase 3B Vertical Non-Separability & Baroclinic Shear Ablations (K=8, 89 Blind-Test Days)', fontweight='bold')
        self.finish(fig, 'fig_p3_13L_2_nonsep_ablation_vs_3L')

        # Fig 3: NeuralGCM-ENS K=8..50 scaling and 89-day FP64 eigenvalue audit.
        fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.2), layout='constrained')
        for p, ls in (('A', '-'), ('B', '--')):
            gc_y = [rows[p][SCENES[0]][self.key(self.gc, k)][REAL] for k in KS]
            fg_y = [rows[p][SCENES[0]][self.key(self.flow, k)][REAL] for k in KS[:-1]]
            axs[0].plot(KS, gc_y, marker='s', ls=ls, color=SLATE, label=f'GC-13L (Proto {p})')
            axs[0].plot(KS[:-1], fg_y, marker='o', ls=ls, color=NAVY, lw=2.0, label=f'FlowGC-13L (Proto {p})')
        axs[0].set(xticks=list(KS), xlabel='Ensemble Size K', ylabel='Global NRMSE (Full_13L_IGRA)',
                   title='NeuralGCM-ENS Ensemble-Size Scaling')
        axs[0].grid(True, linestyle='--', alpha=0.35)
        axs[0].legend(fontsize=7.2)

        for m, lbl, col in ((self.flow, 'Full FlowGC-13L', NAVY),
                            (SHARED, 'w/o 3D NonSep.', TEAL),
                            (self.ml, 'Unconstrained ML', CRIMSON)):
            audit = rows['A'][SCENES[0]][self.key(m, 8)]['diagnostics']
            axs[1].plot([r['lambda_min'] for r in audit], color=col, lw=1.2, label=lbl)
        axs[1].axhline(0.0, color='black', lw=0.8, ls=':')
        axs[1].set(yscale='symlog', xlabel='Blind-Test Day (2020-10 to 2020-12)', ylabel='FP64 $\\lambda_{\\min}(\\Lambda_{oo})$',
                   title='89-Day 3,120×3,120 Eigenvalue Audit (Proto A, K=8)')
        axs[1].grid(True, linestyle='--', alpha=0.35)
        axs[1].legend(fontsize=7.2)
        fig.suptitle('Phase 3B Cross-Model Scaling & PSD Guarantee on NeuralGCM-ENS (D=133,120, M=3,120)', fontweight='bold')
        self.finish(fig, 'fig_p3_13L_3_scaling_and_psd')

        # Fig 4: Loss and validation curves.
        self.plot_loss('fig_p3_13L_4_loss_curves')
