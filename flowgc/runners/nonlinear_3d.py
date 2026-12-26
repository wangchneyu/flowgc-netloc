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
from ..obs.nonlinear import NLNetwork,LV,SCENES,FLOW_NL,UNCON,PLUGIN,operators,unit,wind_anchor
from ..models.flowgc_nl import Nonlinear
from ..models.flowgc_3d import FLOW
from ..features import dynamics, features_v2 as features
class Experiment(Benchmark):
    L = 3
    levels = [500,700,850]
    train_kinds = (FLOW_NL,UNCON)
    train_scenes,probs = [0,1,2,3],[.25]*4
    flow,ml,gc,base,raw = FLOW_NL,UNCON,'GC_3D_CrossTuned_NL','IFS_NoDA','Raw_NL_EnKF'
    methods = {base:KS,raw:[8],gc:KS,flow:KS[:-1],ml:[8],PLUGIN:KS[:-1]}
    candidates,references = (flow,PLUGIN),(gc,ml)
    audit_kinds = (flow,PLUGIN,ml)
    scenes = SCENES
    grid = list(itertools.product((600,800,1000,1300,1600,2200),(.20,.35,.60,1.),(.25,.5,.75,1.)))
    report_name = 'phase3_nonlinear_metrics.json'
    script = Path(__file__)
    epochs,tv_weight = 60,0.
    model = Nonlinear

    def __init__(self,smoke):
        src = P2/'outputs'
        old = json.loads((src/'phase2a_v2_metrics.json').read_text())
        self.tag = digest(CACHE72)
        assert self.tag==old['cache_sha256'] and digest(src/'igra2-station-list.txt')==SHA
        self.data = d = torch.load(CACHE72,map_location='cpu',weights_only=True,mmap=True)
        check(d)
        preload(d,D)
        self.stats = {k:d[k].to(D) for k in ('mean','std','err_std')}
        self.g = g = Geometry(d['lat'].to(D),d['lon'].to(D),d['levels_hpa'].to(D),LV)
        pool = d['igra_mask'].flatten().nonzero().flatten()
        assert len(pool)==526
        s = pool[torch.randperm(len(pool),generator=torch.Generator().manual_seed(SEED))[:160]].sort().values
        if SEED==2026: assert s.tolist()==old['sites']
        self.pool,self.sites = pool.to(D),s.to(D)
        self.sat = torch.multinomial(g.area.cpu().repeat_interleave(64),240,replacement=False,
                              generator=torch.Generator().manual_seed(2027)).sort().values.to(D)
        assert self.sat.unique().numel()==240 and self.sat.min()>=0 and self.sat.max()<N
        g.weights = torch.tensor([[.55,.35,.10],[.10,.35,.55]],device=D)[:,:,None]
        g.beta = torch.tensor([.30,.50],device=D)[:,None,None]
        g.peff = torch.tensor([600.,800.],device=D,dtype=torch.double).log()
        g.qref = d['era5_train'][:,4].double().mean((0,2,3)).float().to(D)[:,None]
        assert (g.qref>0).all()
        errors,dyn = [],[]
        for e,t in zip(d['ens_train'].split(8),d['era5_train'].split(8)):
            xb = e.to(D).mean(1)
            dyn.append(dynamics(xb,g))
            err = operators(t.to(D),g.weights,g.beta,g.qref)-operators(xb,g.weights,g.beta,g.qref)
            errors.append(err.double().square().mean(2))
        g.sigma = torch.cat(errors).mean(0).sqrt().float()
        assert torch.isfinite(g.sigma).all() and (g.sigma>0).all()
        dyn = torch.cat(dyn)
        self.stats.update(dyn_mean=dyn.mean((0,2,3),keepdim=True),dyn_std=dyn.std((0,2,3),keepdim=True))
        self.nets = [NLNetwork(g,i,self.sites,self.sat) for i in (1,2,3)]
        weights = src/'72h_v2_FlowGC_NetLoc_3D.pt'
        assert digest(weights)==old['training'][FLOW]['sha256']
        self.metadata = dict(cache_sha256=self.tag,station_sha256=SHA,zero_shot_sha256=digest(weights),
            satellite_sites=self.sat.tolist(),satellite_seed=2027,err_std=g.sigma.tolist(),obs_std=(.3*g.sigma).tolist(),
            q_ref=g.qref.flatten().tolist(),dates=old['dates'],layers=self.levels,
            ocean='Open central Pacific subset 45S to 25N, 185E to 225E, no external land mask',
            NL3_plugin='Zero-shot physical temperature-weighted anchor without learned residual',
            training='full-grid post + 0.15 covariance + 0.05 spread; covariance and spread on 256 sampled state nodes; TV diagnostic only',
            heads='grouped 1x1 for wind/logq, dense radiance; validation K8, mean over protocols and scenarios',
            gc='Distinct speed, logq and radiance types; gamma across types; common vertical GC at effective pressures')
        self.start(smoke)
        plugin = self.models[PLUGIN] = Nonlinear(PLUGIN).to(D)
        plugin.body.load_state_dict(load(weights)['model'])
        plugin.requires_grad_(False).eval()
        with torch.no_grad():
            e,t,y = self.case('val',0,self.nets[0])
            xb = e.mean(0)
            u,_ = self.embed(PLUGIN,xb,e[:8],self.nets[0])
            z = u.view(5,3,N,32)
            wind = wind_anchor(xb,z)
            calm = wind_anchor(torch.zeros_like(xb),z)
            assert (wind.norm(dim=-1)-1).abs().max()<1e-6
            assert (calm.norm(dim=-1)-1).abs().max()<1e-6
            torch.testing.assert_close(calm,unit(.5*(z[2]+z[3])))
            torch.testing.assert_close(u,plugin.body.embed(features(xb[None],e[None,:8],g,self.stats)).reshape(-1,32))
        print('3A inputs verified',self.count,self.report['obs_counts'],flush=True)

    def sample(self,scene,gen):
        s = self.pool[torch.randperm(len(self.pool),device=D,generator=gen)[:160]]
        sat = torch.multinomial(self.g.area.repeat_interleave(64),240,replacement=False,generator=gen)
        return NLNetwork(self.g,scene,s,sat)

    def embed(self,kind,xb,e,net):
        return self.models[kind](features(xb[None],e[None],self.g,self.stats),xb,net)

    def gates(self):
        win,zero,k25 = {},{},{}
        for p,t in self.report['comparisons'].items():
            for scene,c in t.items():
                for field in ([REAL,'wind'] if scene==SCENES[0] else [REAL]):
                    r = c[self.flow+' vs '+self.gc][field]
                    win[p+' '+scene+' '+field] = r['relative_pct']>0 and r['wilcoxon_p']<1e-10
                if scene==SCENES[0]:
                    zero[p] = c[PLUGIN+' vs '+self.gc][REAL]['relative_pct']>0
                if p=='A':
                    k25[scene] = c['K25 vs GC50']['relative_pct']
        return {'NL-1':self.gate_safety(),'NL-2':{'pass':all(win.values()) and all(zero.values()),
                'flow_tests':win,'zero_shot_global_NL1':zero},
                'NL-3':{'pass':min(k25.values())>0,'gain_pct':k25},'NL-4':self.timing()}

    @torch.no_grad()
    def figures(self):
        import matplotlib.pyplot as plt
        rows = self.report['tables']
        fig,axes = plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
        for ax,p in zip(axes,'AB'):
            for a,field in zip(ax,[REAL,ACTIVE,'wind']):
                cases = self.scenes if field!='wind' else self.scenes[:2]
                for color,model,label in zip(['#536d89','#eb9748','#008b80'],[self.gc,PLUGIN,self.flow],['GC','Zero-shot','FlowGC-NL']):
                    vals = [rows[p][s][self.key(model,8)][field] for s in cases]
                    a.plot(range(len(cases)),vals,'o-',label=label,color=color)
                a.set(xticks=range(len(cases)),xticklabels=['NL1','NL2','NL3'][:len(cases)],ylabel='NRMSE',
                      title=f'{p}   /   {field}')
                a.grid(axis='y',alpha=.2)
        axes[0,0].legend(fontsize=8)
        fig.suptitle('Nonlinear assimilation    /    K = 8')
        self.finish(fig,'fig_p3nl_1_scenarios_and_wind_recovery')
        net = self.nets[2]
        e,_,_ = self.case('test',0,net)
        xb = e.mean(0)
        # Isolate one radiance channel, normalized innovation +1.5.
        site = self.sat[:1]
        j = 960
        a,ay = self.anomalies(e[:8],net)
        ii = torch.arange(3,6,device=D)*N+site
        ids = torch.cat([ii,ii+9*N])
        col = a[:,ids].T@ay[:,j]/7
        gain = 1.5*col/(ay[:,j].square().sum()/7+.09)
        fig,axs = plt.subplots(1,3,figsize=(12,4.4),layout='constrained',width_ratios=[1,1,1.45])
        for kind,label,color in zip((self.gc,PLUGIN,self.flow),('GC','Zero-shot','FlowGC-NL'),('#536d89','#eb9748','#008b80')):
            if kind==self.gc:
                h,v,gamma = self.report['best_gc'][self.scenes[2]]['8']
                loc = gamma*gas((self.g.p[ids//N%3]-self.g.peff[0]).abs(),v)
            else:
                u,o = self.embed(kind,xb,e[:8],net)
                loc = net.cross(u,o,ids,False)[:,j]
            for ax,values,title in zip(axs,(gain*loc).view(2,3).tolist(),('Temperature','Specific humidity')):
                ax.plot(values,self.levels,'o-',color=color,label=label)
                ax.set(ylim=(875,475),yticks=self.levels,title=title,xlabel='Increment / training RMSE')
        axs[0].set_ylabel('Pressure (hPa)')
        axs[0].legend(fontsize=8)
        for m,label in [(self.flow,'FlowGC-NL'),(PLUGIN,'Zero-shot'),(self.ml,'ML')]:
            audit = rows['A'][self.scenes[2]][self.key(m,8)]['diagnostics']
            axs[2].plot([d['lambda_min'] for d in audit],label=label,lw=1)
        axs[2].set(yscale='symlog',xlabel='Blind test day',title='NL3   /   minimum eigenvalue')
        axs[2].legend(fontsize=8)
        fig.suptitle('Single radiance pulse at 600 hPa    /    protocol A, K = 8')
        self.finish(fig,'fig_p3nl_2_radiance_profile_and_psd')
        self.plot_loss('fig_p3nl_3_loss_curves')
