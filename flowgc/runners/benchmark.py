"""Common mechanics of the 32x64 Phase 3 benchmarks."""
import sys
sys.dont_write_bytecode = True
import itertools, json, time, hashlib, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.stats import wilcoxon
from torch.utils.checkpoint import checkpoint

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
N = 32*64
SEED = 2026
SHA = '5f1545af3777836609732f2eadda6ae9f92a20e5d1514c06c97f6465ca12cdcd'
LH = (450.,900.,1800.,3600.)
KS = (8,15,25,50)
REAL = 'global'
ACTIVE = 'active'
from ..io_utils import save,sha256_file as digest,code_hash,signature
from ..solvers import solve
from ..geometry import Geometry,pair
from ..metrics import compare
from ..kernels import gas
from .data import check,preload
from ..features import cached_dynamics
D=torch.device("cpu")
OUT=Path("outputs_v2")
def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


class Benchmark:
    def start(self,smoke):
        self.smoke = smoke
        self.out = OUT
        self.out.mkdir(exist_ok=True,parents=True)
        self.count = {key:(min(4,len(self.data['ens_'+key])) if smoke else len(self.data['ens_'+key]))
                      for key in ('train','val','test')}
        self.epochs = 2 if smoke else self.epochs
        self.models = {}
        self.val_cache={}
        self.out.mkdir(exist_ok=True,parents=True)
        self.scale = self.stats['err_std']
        self.area = self.g.area[:,None]
        self.active = (self.g.dh[:,self.sites]<=1500).any(1).view(32,64)
        self.regions = {'global':self.area, 'active':self.active*self.area}
        if self.L==3:
            lat,lon = self.g.lat.rad2deg()[:,None],self.g.lon.rad2deg()[None,:]
            # Open-ocean study domain independent of ERA5 and all forecast errors.
            self.regions['ocean'] = self.area*((lat>=-45)&(lat<=25)&(lon>=185)&(lon<=225))
        self.regions = {k:v/v.mean() for k,v in self.regions.items()}
        self.path = self.out/self.report_name
        self.tag = hashlib.sha256((self.tag+str(smoke)+str(self.epochs)+str(self.sites.tolist())+
                   code_hash()+str(SEED)).encode()).hexdigest()
        self.report = dict(tag=self.tag,smoke=smoke,seed=SEED,device=torch.cuda.get_device_name() if D.type=='cuda' else 'cpu',
             interpreter=sys.executable,tf32=False,metadata=self.metadata,
             sites=self.sites.tolist(),counts=self.count,obs_counts=[n.M for n in self.nets],
             state_dim=5*self.L*N,training={},tables={'A':{},'B':{}},
             metric='area-weighted NRMSE normalized per variable and level by training error',
             statistics='reference minus candidate daily NRMSE; two-sided Wilcoxon; 10000 paired percentile resamples, seed 2026',
             timing='CUDA events around full predict, 5 warmups, no eigensolver; NoDA has no analysis step')
        if self.path.exists():
            old = json.loads(self.path.read_text())
            assert old['tag']==self.tag,'Configuration changed. Preserve previous outputs separately.'
            self.report = old

    def data_at(self,split,i):
        return tuple(self.data[k+'_'+split][i].to(D).float() for k in ('ens','era5'))

    def case(self,split,i,net):
        e,t = self.data_at(split,i)
        gen = torch.Generator(device=D).manual_seed((50000 if split=='val' else 80000)+i)
        obs = net.observe(t)+.3*torch.randn(net.M,generator=gen,device=D)
        return e,t,obs

    def anomalies(self,e,net):
        y = net.observe(e)
        return ((e-e.mean(0))/self.scale).flatten(1),y-y.mean(0)

    def predict(self,kind,xb,e,obs,net,gc=None):
        a,ay = self.anomalies(e,net)
        rhs = (obs-net.observe(xb))[:,None]
        if kind==self.gc:
            lam,parts = gc
            w,info = solve(lam,ay,rhs,defer=True)
            delta = net.gc_delta(parts,a,ay,w)[:,0]
        elif kind==self.raw:
            w,info = solve(None,ay,rhs)
            delta = (a.T@(ay@w))[:,0]/(len(e)-1)
        else:
            ml = kind==self.ml
            u,o = self.embed(kind,xb,e,net)
            w,info = solve(net.obs_lam(o,ml),ay,rhs,ml,defer=True)
            delta = (net.ml_delta(u,o,a,ay,w,self.g.all) if ml else net.flow_delta(u,o,a,ay,w))
        return xb+delta.view_as(xb)*self.scale,info

    def loss(self,kind,i,k,fixed,net,gen):
        ens,t = self.data_at('train',i)
        e = ens[torch.randperm(len(ens),generator=gen,device=D)[:k]]
        xb = ens.mean(0) if fixed else e.mean(0)
        a,ay = self.anomalies(e,net)
        u,o = self.embed(kind,xb,e,net)
        ml = kind==self.ml
        rhs = net.observe(t)-net.observe(xb)+.3*torch.randn(net.M,device=D,generator=gen)
        noise = .3*torch.randn(k,net.M,device=D,generator=gen)
        b = torch.cat((rhs[:,None],(noise-noise.mean(0)-ay).T),1)
        w,info = solve(net.obs_lam(o,ml),ay,b,ml,defer=True)
        target = ((t-xb)/self.scale).flatten()
        if ml:
            # Phase 2B unbiased area-weighted 4096-row Monte-Carlo MSE for O(D*M) unconstrained ML.
            sub = torch.Generator(device=D).manual_seed(int(gen.initial_seed()) * 1000 + int(i))
            weights_flat = self.area.expand(32, 64).reshape(-1).repeat(5 * self.L)
            rows = torch.multinomial(weights_flat, 4096, replacement=True, generator=sub)
            z = net.ml_delta(u, o, a, ay, w[:, :1], rows)
            post = (z - target[rows]).square().mean()
        else:
            delta = net.flow_delta(u, o, a, ay, w[:, :1])
            post = ((delta - target).view(-1, 32, 64).square() * self.area).mean()
        # Estimate covariance and spread on the same 256 randomly selected state nodes.
        idx = torch.randperm(a.size(1),generator=gen,device=D)[:256]
        small = a[:,idx]
        full = ens.flatten(1)[:,idx]
        full = (full-full.mean(0))/self.scale.flatten()[idx//N]
        cov = (pair(self.g,u,idx,ml)*(small.T@small/(k-1))-full.T@full/(len(ens)-1)).square().mean()
        cross = net.cross(u,o,idx,ml)*(small.T@ay/(k-1))
        xa = small+(cross@w[:,1:]).T
        spread = ((xa-xa.mean(0)).square()*self.g.area[idx%N//64]).mean().sqrt()
        reg = .15*F.relu(.85*post.sqrt()-spread).square()+.03*(spread-post.sqrt()).square()
        grid = u.reshape(5*self.L,32,64,32)
        tv = (grid-grid.roll(1,2)).square().mean()+(grid[:,1:]-grid[:,:-1]).square().mean()
        total = post+.15*cov+.05*reg+self.tv_weight*tv
        return total,torch.stack((total,post,cov,reg,tv)).detach(),info

    @torch.no_grad()
    def val(self,kind):
        self.models[kind].eval()
        scores,checks = [],[]
        for net in self.nets:
            errors = []
            for i in range(self.count['val']):
                if i not in self.val_cache:
                    e,t=self.data_at('val',i)
                    self.val_cache[i]=(e[:8].clone(),e.mean(0),t)
                e,mean,t=self.val_cache[i]
                gen=torch.Generator(device=D).manual_seed(50000+i)
                y=net.observe(t)+.3*torch.randn(net.M,generator=gen,device=D)
                for xb in (mean,e.mean(0)):
                    pred,info = self.predict(kind,xb,e[:8],y,net)
                    checks.append(info)
                    errors.append((((pred-t)/self.scale).square()*self.area).mean())
            scores.append(torch.stack(errors).view(-1,2).mean(0).sqrt())
        if kind!=self.ml and torch.stack(checks).any():
            raise ArithmeticError("Validation Cholesky failure")
        return torch.stack(scores).mean(0).tolist()

    def train(self,kind):
        torch.manual_seed(SEED)
        model = self.models[kind] = self.model(kind).to(D)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,self.epochs)
        path = self.out/(kind.replace('/','_')+'.pt')
        best,best_epoch,best_model,history = math.inf,(0 if kind==self.ml else None),({k:v.detach().cpu().clone() for k,v in model.state_dict().items()} if kind==self.ml else None),[]
        if path.exists():
            r = load(path)
            assert r['tag']==self.tag and r['kind']==kind
            model.load_state_dict(r['model'])
            opt.load_state_dict(r['optimizer'])
            sched.load_state_dict(r['scheduler'])
            best,best_epoch,best_model,history = r['best_val'],r['best_epoch'],r['best_model'],r['history']
            torch.set_rng_state(r['rng']['cpu'])
            torch.cuda.set_rng_state(r['rng']['cuda'])
            assert r['epoch']==len(history)==sched.last_epoch
            del r
        n = self.count['train']
        for epoch in range(len(history),self.epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            gen = torch.Generator(device=D).manual_seed(SEED+epoch)
            rng = np.random.default_rng(SEED+epoch)
            comp,infos = [],[]
            finite = 0
            nonfinite_steps,skipped_batches = 0,0
            lr = opt.param_groups[0]['lr']
            for step,i in enumerate(rng.permutation(n)):
                scene = int(rng.choice(self.train_scenes,p=self.probs))
                if self.smoke:
                    scene = self.train_scenes[step%len(self.train_scenes)]
                net = self.sample(scene,gen)
                k = int(rng.choice([5,8,10,15],p=[.2,.45,.2,.15]))
                loss,terms,info = self.loss(kind,int(i),k,rng.random()<.5,net,gen)
                infos.append(info)
                if kind==self.ml and (not torch.isfinite(loss) or not torch.isfinite(terms).all()):
                    nonfinite_steps += 1
                else:
                    loss.backward()
                    finite += 1
                    comp.append(terms)
                del net,loss
                if (step+1)%8==0 or step+1==n:
                    if not finite:
                        skipped_batches += 1
                        continue
                    for par in model.parameters():
                        if par.grad is not None:
                            par.grad.div_(finite)
                    finite=0
                    if kind==self.ml:
                        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=False)
                        if torch.isfinite(gnorm):
                            opt.step()
                        else:
                            skipped_batches += 1
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                        opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step()
            failures = int((torch.stack(infos)>0).sum())
            assert kind==self.ml or failures==0
            va=vb=score=None
            if (epoch+1)%2==0 or epoch+1==self.epochs:
                va,vb = self.val(kind)
                score = .5*(va+vb)
                if kind==self.ml and not math.isfinite(score):
                    va = vb = score = None
                else:
                    assert math.isfinite(score)
                    if score<best:
                        best,best_epoch = score,epoch+1
                        best_model = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            comp_vals = torch.stack(comp).mean(0).tolist() if comp else [1e12]*5
            row = dict(zip(('loss_total','loss_post','loss_cov','loss_spread','loss_tv'),comp_vals))
            row.update(epoch=epoch+1,val_A=va,val_B=vb,val_mean=score,train_cholesky_failures=failures,
                       nonfinite_steps=nonfinite_steps,skipped_batches=skipped_batches,
                       lr=lr,peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-start)
            history.append(row)
            save(path,dict(tag=self.tag,kind=kind,epoch=epoch+1,model=model.state_dict(),best_model=best_model,
                           best_epoch=best_epoch,best_val=best,optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                           rng=dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),generator=gen.get_state(),
                                    numpy=rng.bit_generator.state,next_epoch_seed=SEED+epoch+1),history=history))
            self.report['training'][kind] = dict(history=history,best_epoch=best_epoch,best_val=best if best_epoch else None,
                                                 params=sum(p.numel() for p in model.parameters()))
            save(self.path,self.report)
            with (self.out/'history.jsonl').open('a',encoding='utf8') as fp:
                print(json.dumps(dict(kind=kind,**row),allow_nan=False),file=fp)
            print(kind,row,flush=True)
        model.load_state_dict(best_model)
        model.eval()
        self.report['training'][kind] = dict(history=history,best_epoch=best_epoch,best_val=best if best_epoch else None,
                        params=sum(p.numel() for p in model.parameters()),sha256=digest(path))
        torch.cuda.empty_cache()

    @torch.no_grad()
    def tune(self):
        path = self.out/'gc_search.json'
        search = json.loads(path.read_text()) if path.exists() else dict(tag=self.tag,rows={})
        assert search['tag']==self.tag
        best = {}
        for net,name in zip(self.nets,self.scenes):
            if self.L==13 and best:
                best[name] = best[self.scenes[0]]
                continue
            best[name] = {}
            for k in KS:
                grid = self.grid[:2] if self.smoke else self.grid
                rows = search['rows'].setdefault(name,{}).setdefault(str(k),[])
                assert [tuple(r['params']) for r in rows]==grid[:len(rows)]
                pending=grid[len(rows):]
                if pending:
                    scores=[]
                    checks=[]
                    for i in range(self.count['val']):
                        e,t,y=self.case('val',i,net)
                        a,ay=self.anomalies(e[:k],net)
                        xb=torch.stack((e.mean(0),e[:k].mean(0)))
                        rhs=(y-net.observe(xb)).T.contiguous()
                        err=((xb-t)/self.scale).flatten(1).T
                        day=[]
                        for param in pending:
                            lam,parts=net.gc(param)
                            w,info=solve(lam,ay,rhs,defer=True)
                            inc=net.gc_delta(parts,a,ay,w)
                            day.append(((inc+err).view(-1,32,64,2).square()*self.area[...,None]).mean((0,1,2)))
                            checks.append(info)
                        scores.append(torch.stack(day))
                    if torch.stack(checks).any():
                        raise ArithmeticError("GC tuning Cholesky failure")
                    for param,(va,vb) in zip(pending,torch.stack(scores).mean(0).sqrt().tolist()):
                        rows.append(dict(params=param,A=va,B=vb,validation=(va+vb)/2))
                    save(path,search)
                best[name][str(k)] = min(rows,key=lambda r:r['validation'])['params']
                print('GC selected',name,k,best[name][str(k)],flush=True)

        self.report['gc_validation'] = search['rows']
        self.report['best_gc'] = best
        save(self.path,self.report)
        return best


    @staticmethod
    def key(kind,k):
        return f'{kind}_K{k}'

    @torch.no_grad()
    def measure(self,kind,k,proto,net,params):
        gc = net.gc(params) if kind==self.gc else None
        times,infos,all_errors = [],[],[]
        for i in range(self.count['test']):
            e,t,y = self.case('test',i,net)
            xb = (e if proto=='A' else e[:k]).mean(0)
            if kind==self.base:
                pred = xb
            else:
                args = kind,xb,e[:k],y,net,gc
                if i==0:
                    for _ in range(5):
                        self.predict(*args)
                    torch.cuda.synchronize()
                start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                pred,info = self.predict(*args)
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
                infos.append(int(info.item()))
            if kind!=self.ml and infos and infos[-1]:
                raise ArithmeticError('Evaluation Cholesky failure')
            err = ((pred-t).double()/self.scale).square()
            all_errors.append(torch.stack([(err*w).mean((-2,-1)) for w in self.regions.values()]))
        x = torch.stack(all_errors)
        assert torch.isfinite(x).all()
        vals = {key:x[:,j].mean((1,2)) for j,key in enumerate(self.regions)}
        for j,key in enumerate(('z','T','u','v','q')):
            vals[key] = x[:,0,j].mean(1)
        vals['wind'] = x[:,0,2:4].mean((1,2))
        for j,p in enumerate(self.levels):
            vals[str(p)] = x[:,0,:,j].mean(1)
        if self.L==13:
            for name,sl in [('BL',slice(10,None)),('Jet',slice(2,6)),('Stratosphere',slice(0,2))]:
                vals[name] = x[:,0,:,sl].mean((1,2))
        else:
            vals['ocean_T'] = x[:,2,1].mean(1)
            vals['ocean_q'] = x[:,2,4].mean(1)
            vals['ocean_850'] = x[:,2,:,2].mean(1)
        daily = {key:v.sqrt().tolist() for key,v in vals.items()}
        row = {key:v.mean().sqrt().item() for key,v in vals.items()}
        row.update(daily=daily,per_sample_ms=times,da_ms=float(np.mean(times)) if times else None,
                   cholesky_info=infos,cholesky_fail_pct=100*sum(c>0 for c in infos)/len(infos) if infos else None)
        return row

    @torch.no_grad()
    def audit(self,kind,proto,net):
        diagnostics = []
        far = net.dist>7200
        for i in range(self.count['test']):
            e,_,_ = self.case('test',i,net)
            xb = (e if proto=='A' else e[:8]).mean(0)
            u,o = self.embed(kind,xb,e[:8],net)
            lam = net.obs_lam(o,kind==self.ml).double()
            y = net.observe(e[:8])
            ay = (y-y.mean(0)).double()
            for_audit = (lam,lam*(ay.T@ay/7))
            lo,schur = [torch.linalg.eigvalsh((m+m.T)*.5)[0].item() for m in for_audit]
            diagnostics.append(dict(symmetry_error=(lam-lam.T).abs().max().item(),lambda_min=lo,schur_min=schur,diag_error=(lam.diag()-1).abs().max().item(),
                                    far_max=lam.masked_fill(~far,0).abs().max().item()))
        return dict(diagnostics=diagnostics,
                    psd_violation_pct=100*sum(min(r['lambda_min'],r['schur_min']) < -1e-6 for r in diagnostics)/len(diagnostics),
                    max_symmetry_error=max(r['symmetry_error'] for r in diagnostics),min_lambda=min(r['lambda_min'] for r in diagnostics),min_schur=min(r['schur_min'] for r in diagnostics),
                    max_diag_error=max(r['diag_error'] for r in diagnostics),far_max=max(r['far_max'] for r in diagnostics))

    @torch.no_grad()
    def test_algebra(self):
        # Independent reference contraction over sampled rows, never materialize D x M.
        checks = {}
        for net,name in zip(self.nets,self.scenes):
            e,t,obs = self.case('val',0,net)
            xb = e.mean(0)
            a,ay = self.anomalies(e[:8],net)
            u,o = self.embed(self.flow,xb,e[:8],net)
            lam = net.obs_lam(o,False)
            assert (lam.diag()-1).abs().max()<1e-6
            rhs = (obs-net.observe(xb))[:,None]
            w,info = solve(lam,ay,rhs)
            sel = self.g.all[::113]
            ref = ((net.cross(u,o,sel,False)*(a[:,sel].T@ay/7))@w).flatten()
            err = (net.flow_delta(u,o,a,ay,w)[sel]-ref).abs().max().item()
            assert err<1e-5 and info.item()==0,(name,err,info)
            oo,parts = net.gc(self.grid[5])
            w,info = solve(oo,ay,rhs)

            cross = torch.cat([(v[sel//N,:,None]*h[sel%N,None,:]).flatten(1) for h,v in parts],1)
            ref = ((cross*(a[:,sel].T@ay/7))@w).flatten()
            gc_err = (net.gc_delta(parts,a,ay,w)[sel,0]-ref).abs().max().item()
            assert gc_err<1e-5 and info.item()==0,(name,gc_err)
            checks[name] = [err,gc_err]
        return checks

    def run(self):
        for kind in self.train_kinds:
            self.train(kind)
        self.val_cache.clear()
        self.report['contraction_checks'] = self.test_algebra()
        best = self.tune()
        tables = self.report['tables']
        for name,net in zip(self.scenes,self.nets):
            for proto,table in tables.items():
                rows = table.setdefault(name,{})
                for kind,ks in self.methods.items():
                    for k in ks:
                        key = self.key(kind,k)
                        if key not in rows:
                            row = self.measure(kind,k,proto,net,best[name][str(k)])
                            rows[key] = row
                            print('test',proto,name,key,row[REAL],row['da_ms'],flush=True)
                            save(self.path,self.report)
        for name,net in zip(self.scenes,self.nets):
            for proto,table in tables.items():
                rows = table[name]
                for kind in self.audit_kinds:
                    row = rows[self.key(kind,8)]
                    if 'diagnostics' not in row:
                        row.update(self.audit(kind,proto,net))
                        print('audit',proto,name,kind,row['psd_violation_pct'],flush=True)
                        save(self.path,self.report)
        self.report['comparisons'] = comparisons = {}
        for proto,table in tables.items():
            for scene,rows in table.items():
                dest = comparisons.setdefault(proto,{}).setdefault(scene,{})
                for kind in self.candidates:
                    for ref in self.references:
                        left,right = rows[self.key(kind,8)],rows[self.key(ref,8)]
                        dest[kind+' vs '+ref] = {f:compare(left,right,f) for f in left['daily']}
                dest['K25 vs GC50'] = compare(rows[self.key(self.flow,25)],rows[self.key(self.gc,50)],REAL)
                for k in KS[:-1]:
                    left,right,base = (rows[self.key(m,k)] for m in (self.flow,self.gc,self.base))
                    left['vs_gc_pct'] = 100*(1-left[REAL]/right[REAL])
                    left['relative_da_skill_gain_pct'] = 100*(right[REAL]-left[REAL])/(base[REAL]-right[REAL]) if base[REAL]!=right[REAL] else None
        self.report['gates'] = self.gates()
        save(self.path,self.report)
        for k,v in self.report['gates'].items():
            print(k,'PASS' if v['pass'] else 'FAIL',v,flush=True)
        self.figures()
        print('COMPLETE',self.path,flush=True)

    def gate_safety(self):
        rows = [self.report['tables'][p][s][self.key(m,8)] for p in 'AB' for s in self.scenes for m in self.candidates]
        ml = [self.report['tables'][p][s][self.key(self.ml,8)]['cholesky_fail_pct'] for p in 'AB' for s in self.scenes]
        return {'pass':all(r['psd_violation_pct']==r['cholesky_fail_pct']==r['far_max']==0 and r['max_diag_error']<1e-6 for r in rows)
                and (min(ml)==100 if self.L==13 else min(ml)>0),
                'ml_cholesky_fail_pct':ml,'max_psd_pct':max(r['psd_violation_pct'] for r in rows),
                'max_chol_pct':max(r['cholesky_fail_pct'] for r in rows),
                'max_diag_error':max(r['max_diag_error'] for r in rows),'max_far':max(r['far_max'] for r in rows)}

    def timing(self):
        values = {p+' '+s:t[s][self.key(self.flow,8)]['da_ms'] for p,t in self.report['tables'].items() for s in self.scenes}
        peak = max(v['peak_bytes'] for t in self.report['training'].values() for v in t['history'])
        selected = [v for k,v in values.items() if self.L==3 or self.scenes[0] in k]
        return {'pass':max(selected)<=(25 if self.L==3 else 45) and (self.L==3 or peak<=3*2**30),
                'cuda_ms':values,'peak_bytes':peak}

    def finish(self,fig,name):
        import matplotlib.pyplot as plt
        fig.savefig(self.out/(name+'.png'),dpi=300)
        plt.close(fig)

    def plot_loss(self,name):
        import matplotlib.pyplot as plt
        fig,axs = plt.subplots(2,3,figsize=(13,6.8),layout='constrained')
        for model,r in self.report['training'].items():
            hist = r['history']
            for ax,key,title in zip(axs.flat,['loss_total','loss_post','loss_cov','loss_spread','loss_tv','train_cholesky_failures'],
                                    ['Total and validation NRMSE','Analysis MSE','Covariance penalty','Spread penalty','Spatial TV (raw)','Cholesky failures']):
                line, = ax.plot([h['epoch'] for h in hist],[h[key] for h in hist],label=model)
                if key=='loss_total':
                    a = [h for h in hist if h['val_mean'] is not None]
                    ax.plot([h['epoch'] for h in a],[h['val_mean'] for h in a],color=line.get_color(),ls='--',marker='.',ms=3)
                if key!='train_cholesky_failures':
                    ax.set_yscale('symlog',linthresh=1e-8)
                ax.set(title=title,xlabel='Epoch')
        axs[1,2].legend(fontsize=7,loc='center right')
        fig.suptitle('Training diagnostics    /    dashed curves show validation scores')
        self.finish(fig,name)
