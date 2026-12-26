"""Stage A controlled regression, then Stage B 72h benchmark. V1 assets are read-only."""
import argparse
import hashlib
import itertools
import json
import math
import sys
import time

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
import torch.nn.functional as F

from .data import SCENES,KS,GC,PLAIN,RAW,N,DIM,save,Network,anomalies,innovation,check,STATION_HASH,VARS,preload,stats3,dense_solve,gc_columns,covariance
from ..features import dynamics,features_v2 as features
from ..geometry import Globe
from ..models.flowgc_3d import FLOW,ML,ABLATIONS,FlowGCNetLoc3Dv2,sample_sites
from ..solvers import fast_flowgc_update,fast_gc_update,ml_update,eigenvalues,gc_factors
from ..io_utils import signature,code_hash
SPLITS=[('train','2019-01-01','2021-01-01',24),('val','2021-01-01','2021-07-01',50),('test','2021-07-01','2022-07-01',50)]
def algebra_self_test_3d_v2(globe=None):
    solve=dense_solve
    assert not torch.backends.cuda.matmul.allow_tf32
    if globe is None:
        globe = Globe(torch.arange(-87.1875,90,5.625,device='cuda'),torch.arange(0,360,5.625,device='cuda'),
                      torch.tensor([500,700,850],device='cuda'))
    dev = globe.device
    g = torch.Generator(device=dev).manual_seed(1763)
    def rand(*size):
        return torch.randn(*size,generator=g,device=dev)
    nodes = torch.randperm(DIM,device=dev,generator=g)[:512]
    assert (nodes//N).unique().numel()==15
    raw = rand(DIM,32).requires_grad_()
    u = F.normalize(raw,dim=1).view(DIM,4,8)
    with torch.no_grad():
        lam = globe.pair(u,nodes,nodes)
        out = eigenvalues(lam,rand(8,512))
        far = globe.dh[nodes[:,None]%N,nodes%N]>7200
        out['far_max'] = lam[far].abs().max().item()
        assert min(out['lambda_min'],out['schur_min'])>=-1e-6 and out['diag_error']<1e-6 and out['far_max']==0,out
        initial = FlowGCNetLoc3Dv2(FLOW).to(dev).embed(rand(1,37,32,64))
        idx = torch.arange(15,device=dev)*N+123
        init = globe.pair(initial,idx,idx)
        cross = init[(idx[:,None]//N%3==idx//N%3)&(idx[:,None]!=idx)]
        assert (init.diag()-1).abs().max()<1e-6 and (cross-.25).abs().max()<1e-6
        out.update(same_var=init[0,0].item(),cross_var=cross[0].item())
    sites = torch.randperm(N,device=dev,generator=g)[:32]
    net = Network(sites,0)
    params = (1600.,.60,.5)
    A = rand(8,DIM)
    A -= A.mean(0)
    rhs = rand(len(net.idx),3)
    result,info = fast_flowgc_update(globe,u,A,net.ch,sites,rhs)
    assert info.item()==0
    with torch.no_grad():
        gc,gi = fast_gc_update(globe,A,net.ch,sites,rhs,params)
        assert gi.item()==0
        p = covariance(A,net)
        dense = solve(globe.columns(u,net.ch,sites)*p,net,rhs)
        dense_gc = solve(gc_columns(globe,net,params)*p,net,rhs)
        out.update(flow_max_error=(dense-result).abs().max().item(),gc_max_error=(dense_gc-gc).abs().max().item())
        assert max(out['flow_max_error'],out['gc_max_error'])<1e-5,out
    result.square().mean().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.abs().max()>0
    out['finite_gradient'] = True
    print('algebra_self_test_3d_v2 PASS',out,flush=True)
    return out



NODA = 'IFS_NoDA'
EPOCHS = 50
GRID = tuple(itertools.product((600,1000,1600,2200,3000,4200),(.20,.35,.60,1.,1.80),(.15,.25,.50,.75,1.)))

def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


class Experiment:
    def __init__(self,lead,*,retiming=False):
        assert lead in (24,72) and sys.flags.optimize==0
        print(sys.executable,torch.cuda.get_device_name(),lead,'h',flush=True)
        torch.set_num_threads(4)
        self.lead = lead
        self.prefix = '24h_v2_' if lead==24 else '72h_v2_'
        path = CACHE if lead==24 else CACHE72
        self.tag = digest(path)
        self.data = d = torch.load(path,map_location='cpu',mmap=True,weights_only=True)
        assert d['lead_hours']==lead and d['igra']['sha256']==STATION_HASH==digest(SRC/'igra2-station-list.txt')
        if lead==72:
            check(d)
        else:
            for split,start,end,k in SPLITS:
                init = np.arange(np.datetime64(start),np.datetime64(end),np.timedelta64(2,'D')).astype('datetime64[h]')
                assert d['init_'+split]==init.astype(str).tolist()
                assert d['valid_'+split]==(init+np.timedelta64(24,'h')).astype(str).tolist()
                assert d['ens_'+split].shape==(len(init),k,5,3,32,64)
        self.globe = globe = Globe(*(d[k].to(D) for k in ('lat','lon','levels_hpa')))
        self.algebra = None if retiming else algebra_self_test_3d_v2(globe)
        self.stats = {key:d[key].to(D) for key in ('mean','std','err_std')}
        self.stats.update(stats3(d['ens_train'],globe,D,dynamics,OUT/f'dyn_{lead}.pt',signature(self.tag,code_hash())))
        self.scale = self.stats['err_std']
        self.area = globe.area[:,None]
        pool = d['igra_mask'].flatten().nonzero().flatten()
        assert len(pool)==526
        self.pool = pool.to(D)
        m = 100 if lead==24 else 160
        sites = pool[torch.randperm(len(pool),generator=torch.Generator().manual_seed(SEED))[:m]].sort().values
        if lead==24:
            self.old = json.loads((SRC/'phase2a_metrics.json').read_text())
            assert self.old['cache_sha256']==self.tag
        self.cache_id=self.tag
        self.tag=signature(self.tag,SEED,code_hash())
        self.nets = [Network(sites.to(D),s) for s in range(1 if lead==24 else 3)]
        counts = [len(net.idx) for net in self.nets]
        assert counts==([1500] if lead==24 else [2400,1920,1600])
        self.active = globe.active_mask(self.nets[0].sites)
        self.models = {}
        self.training = {}
        print('obs',counts,'active',self.active.sum().item(),'obs_std',.3*self.scale.squeeze(),flush=True)
        torch.cuda.empty_cache()

    def file(self,name):
        return OUT/(self.prefix+name)

    def load(self,path,device='cpu'):
        obj = torch.load(path,weights_only=True,map_location=device)
        assert obj['tag']==self.tag
        return obj

    def case(self,split,i,net):
        e = self.data['ens_'+split][i].to(D).float()
        ref = self.data['era5_'+split][i].to(D)
        g = torch.Generator(device=D).manual_seed((50000 if split=='val' else 80000)+i)
        noise = torch.randn(ref.shape,generator=g,device=D)
        obs = (ref+.3*self.scale*noise).flatten()[net.idx]
        return e,ref,obs

    def embed(self,model,xb,e):
        x = features(xb[None],e[None],self.globe,self.stats) if model.kind!=ABLATIONS[0] else xb[None]
        return model.embed(x)

    def loss_sample(self,model,i,net,g,k,fixed):
        ens = self.data['ens_train'][i].to(D).float()
        truth = self.data['era5_train'][i].to(D)
        e = ens[torch.randperm(24,device=D,generator=g)[:k]]
        xb = ens.mean(0) if fixed else e.mean(0)
        u = self.embed(model,xb,e)
        a = anomalies(e,self.scale)
        target = ((truth-xb)/self.scale).flatten()
        obs = target[net.idx]+.3*torch.randn(len(net.idx),device=D,generator=g)
        noise = .3*torch.randn(k,len(net.idx),device=D,generator=g)
        noise -= noise.mean(0,keepdim=True)
        rhs = (obs+noise-a[:,net.idx]).T
        solver = ml_update if model.kind==ML else fast_flowgc_update
        delta,info = solver(self.globe,u,a,net.ch,net.sites,rhs)
        xa = a+delta.T
        mean = xa.mean(0)
        post = ((mean-target).reshape(15,32,64).square()*self.area).mean()
        spread = ((xa-mean).reshape(k,15,32,64).square()*self.area).mean().sqrt()
        rmse = post.sqrt()
        spread_loss = .15*F.relu(.85*rmse-spread).square()+.03*(spread-rmse).square()
        idx = torch.randperm(DIM,device=D,generator=g)[:256]
        small,full = a[:,idx],anomalies(ens,self.scale)[:,idx]
        gram = self.globe.pair(u,idx,idx,model.kind==ML)
        cov = (gram*(small.T@small/(k-1))-full.T@full/23).square().mean()
        grid = u.reshape(15,32,64,32)
        tv = (grid-grid.roll(1,2)).square().mean()+(grid[:,1:]-grid[:,:-1]).square().mean()
        return post+.15*cov+.05*spread_loss+.01*tv,info

    def predict(self,kind,xb,e,obs,net,params=None,record=None):
        a = anomalies(e,self.scale)
        rhs = innovation(xb,obs,net,self.scale)
        if kind==RAW:
            ao = a[:,net.idx]
            s = (ao.T@ao)/(len(e)-1)
            s.diagonal().add_(.09)
            w = torch.linalg.solve(s,rhs)
            delta,info = a.T@(ao@w)/(len(e)-1),None
        elif kind in (GC,PLAIN):
            delta,info = fast_gc_update(self.globe,a,net.ch,net.sites,rhs,params)
        else:
            u = self.embed(self.models[kind],xb,e)
            solver = ml_update if kind==ML else fast_flowgc_update
            delta,info = solver(self.globe,u,a,net.ch,net.sites,rhs,record=record)
        return xb+delta.view_as(xb)*self.scale,info

    @torch.no_grad()
    def validate(self,kind):
        self.models[kind].eval()
        net = self.nets[0]
        scores = []
        for i in range(len(self.data['era5_val'])):
            ens,t,y = self.case('val',i,net)
            for xb in (ens.mean(0),ens[:8].mean(0)):
                pred,_ = self.predict(kind,xb,ens[:8],y,net)
                scores.append((((pred-t)/self.scale).square()*self.area).mean())
        return torch.stack(scores).view(-1,2).mean(0).sqrt().tolist()

    def train(self,kind):
        torch.manual_seed(SEED)
        model = self.models[kind] = FlowGCNetLoc3Dv2(kind).to(D)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
        path,resume = self.file(kind+'.pt'),self.file(kind+'_progress.pt')
        history = []
        if resume.exists():
            state = self.load(resume)
            history = state['history']
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            sched.load_state_dict(state['sched'])
        n = len(self.data['ens_train'])
        for epoch in range(len(history),EPOCHS):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            g = torch.Generator(device=D).manual_seed(SEED+epoch)
            rng = np.random.default_rng(SEED+epoch)
            model.train()
            opt.zero_grad(set_to_none=True)
            values,infos = [],[]
            for step,i in enumerate(rng.permutation(n)):
                m = int(rng.integers(80,121) if self.lead==24 else rng.integers(120,181))
                sites = sample_sites(self.pool,self.globe.area,m,rng.random()<.5,g)
                net = Network(sites,int(rng.choice(3,p=[.5,.25,.25])))
                k = int(rng.choice(KS[:4],p=[.20,.45,.20,.15]))
                loss,info = self.loss_sample(model,i,net,g,k,rng.random()<.5)
                (loss/min(8,n-step//8*8)).backward()
                values.append(loss.detach())
                infos.append(info)
                if (step+1)%8==0 or step==n-1:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            sched.step()
            va,vb = self.validate(kind)
            score = (va+vb)/2
            peak = torch.cuda.max_memory_allocated()
            assert math.isfinite(score) and peak<6_000_000_000,(score,peak)
            if not history or score<min(row['validation'] for row in history):
                save(dict(tag=self.tag,model=model.state_dict(),kind=kind,epoch=epoch+1,validation=score,stats=self.stats),path)
            row = dict(epoch=epoch+1,train=torch.stack(values).mean().item(),validation=score,A=va,B=vb,
                       train_cholesky_failures=int((torch.stack(infos)>0).sum()),peak_bytes=peak,seconds=time.perf_counter()-t0)
            history.append(row)
            save(dict(tag=self.tag,history=history,model=model.state_dict(),opt=opt.state_dict(),sched=sched.state_dict()),resume)
            print(self.prefix,kind,row,flush=True)
        best = self.load(path)
        assert best['validation']==min(row['validation'] for row in history)
        model.load_state_dict(best['model'])
        model.eval()
        self.training[kind] = dict(epoch=best['epoch'],validation=best['validation'],history=history,
                                   params=sum(p.numel() for p in model.parameters()),sha256=digest(path))
        torch.cuda.empty_cache()

    def validation_pool(self,net,k):
        for i in range(len(self.data['era5_val'])):
            ens,truth,y = self.case('val',i,net)
            e = ens[:k]
            backgrounds = (ens.mean(0),e.mean(0))
            rhs = torch.stack([innovation(x,y,net,self.scale) for x in backgrounds],1)
            errs = torch.stack([((x-truth)/self.scale).flatten() for x in backgrounds],1)
            yield anomalies(e,self.scale),rhs,errs

    @torch.no_grad()
    def tune(self):
        net = self.nets[0]
        path = self.file('gc_validation.json')
        obj = json.loads(path.read_text()) if path.exists() else dict(tag=self.tag,search={})
        assert obj['tag']==self.tag and len(GRID)==150
        best = {}
        for k in KS:
            rows = obj['search'].setdefault(str(k),[])
            assert [tuple(row['params']) for row in rows]==list(GRID[:len(rows)])
            pool = list(self.validation_pool(net,k)) if len(rows)<150 else []
            for params in GRID[len(rows):]:
                start = time.perf_counter()
                factors = gc_factors(self.globe,net.ch,net.sites,params)
                scores = []
                for a,rhs,err in pool:
                    # The covariance does not depend on xb: solve A and B jointly.
                    delta,_ = fast_gc_update(self.globe,a,net.ch,net.sites,rhs,params,factors=factors)
                    scores.append(((delta+err).view(15,32,64,2).square()*self.area[...,None]).mean((0,1,2)))
                va,vb = torch.stack(scores).mean(0).sqrt().tolist()
                rows.append(dict(params=list(params),A=va,B=vb,validation=(va+vb)/2,seconds=time.perf_counter()-start))
                save(obj,path)
                if len(rows)%25==0:
                    print(self.prefix,'GC search',k,len(rows),'of 150',min(x['validation'] for x in rows),flush=True)
            del pool
            assert len(rows)==150
            best[k] = {name:min((r for r in rows if name==GC or r['params'][2]==1.),key=lambda r:r['validation'])['params']
                       for name in (GC,PLAIN)}
            print(self.prefix,'GC best',k,best[k],flush=True)
        torch.cuda.empty_cache()
        return best

    def summarize(self,errs,times,infos,diag):
        global_mse,active_mse = torch.stack(errs).double().mean(0)
        norm = global_mse/self.scale.view(5,3).double().square()
        active = active_mse/self.scale.view(5,3).double().square()
        daily = torch.stack(errs).double()/self.scale.view(5,3).double().square()
        assert torch.isfinite(daily).all()
        result = dict(combined_norm_rmse=norm.mean().sqrt().item(),da_active_norm_rmse=active.mean().sqrt().item(),
                      rmse=global_mse.sqrt().tolist(),variable_nrmse=norm.mean(1).sqrt().tolist(),
                      level_nrmse=norm.mean(0).sqrt().tolist(),daily_nrmse=daily[:,0].mean((1,2)).sqrt().tolist(),
                      daily_active_nrmse=daily[:,1].mean((1,2)).sqrt().tolist(),
                      da_ms=float(np.mean(times)) if times else None,per_sample_ms=times,
                      cholesky_info=infos,cholesky_fail_pct=100*sum(x>0 for x in infos)/len(infos) if infos else None,
                      diagnostics=diag)
        if diag:
            assert len(diag)==len(errs)
            for key in ('lambda_min','schur_min'):
                result[key+'_violation_pct'] = 100*sum(d[key]<-1e-6 for d in diag)/len(diag)
            result['psd_violation_pct'] = 100*sum(min(d['lambda_min'],d['schur_min'])<-1e-6 for d in diag)/len(diag)
        return result

    @torch.no_grad()
    def measure(self,net,table,kind,k,params,*,retiming=False):
        times,errs,infos,diag = [],[],[],[]
        active = self.area*self.active
        active = active/active.mean()
        check_psd = not retiming and self.lead==72 and kind in (FLOW,ML) and k==8
        for i in range(len(self.data['era5_test'])):
            ens,truth,obs = self.case('test',i,net)
            e = ens[:k]
            xb = (ens if table=='A' else e).mean(0)
            if kind==NODA:
                pred = xb
            else:
                args = kind,xb,e,obs,net,params
                if i==0:
                    for _ in range(5 if retiming else 3):
                        self.predict(*args)
                    torch.cuda.synchronize()
                rec = [] if check_psd else None
                a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                pred,info = self.predict(*args) if retiming else self.predict(*args,record=rec)
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b))
                if info is not None:
                    infos.append(info.item())
                if check_psd:
                    physical = (e-e.mean(0)).view(k,DIM)[:,net.idx]
                    diag.append(eigenvalues(rec.pop(),physical))
            error = (pred-truth).double().square()
            errs.append(torch.stack([(error*w).mean((-2,-1)) for w in (self.area,active)]))
        return self.summarize(errs,times,infos,diag)

    def evaluate(self,best):
        methods = [(NODA,k) for k in KS]+[(GC,k) for k in KS]+[(FLOW,k) for k in KS[:4]]
        if self.lead==72:
            methods += [(FLOW,25)]+[(name,8) for name in (RAW,PLAIN,ML,*ABLATIONS)]
        path = self.file('evaluation_progress.pt')
        config = dict(best=best,weights={kind:v['sha256'] for kind,v in self.training.items()})
        state = self.load(path) if path.exists() else dict(tag=self.tag,config=config,tables={'A':{},'B':{}})
        assert state['config']==config
        for scene,net in zip(SCENES,self.nets):
            for table in ('A','B'):
                rows = state['tables'][table].setdefault(scene,{})
                for kind,k in methods:
                    name = f'{kind}_K{k}'
                    if name not in rows:
                        row = self.measure(net,table,kind,k,best[k].get(kind))
                        rows[name] = row
                        save(state,path)
                        print(self.prefix,table,scene,name,row['combined_norm_rmse'],row['da_ms'],row['cholesky_fail_pct'],flush=True)
                assert len(rows)==len(methods)
                for kind,k in methods:
                    row = rows[f'{kind}_K{k}']
                    base,ref = rows[f'{NODA}_K{k}'],rows[f'{GC}_K{k}']
                    for field,key in [('combined_norm_rmse','global_skill'),('da_active_norm_rmse','active_skill')]:
                        x,y,z = base[field],ref[field],row[field]
                        row[key] = dict(absolute_drop=x-z,vs_noda_pct=100*(x-z)/x,vs_gc_pct=100*(y-z)/y,
                                        relative_da_skill_gain_pct=100*(y-z)/(x-y) if x!=y else None)
                save(state,path)
        return state['tables']


def regression(old,new):
    comparison = {}
    for t in ('A','B'):
        rows = comparison[t] = {}
        for key,row in new[t][SCENES[0]].items():
            if row['da_ms'] is None:
                continue
            prev = old['tables'][t][SCENES[0]][key]
            x,y = prev['combined_norm_rmse'],row['combined_norm_rmse']
            rows[key] = dict(v1=x,v2=y,rmse_drop_pct=100*(1-y/x),v1_ms=prev['da_ms'],v2_ms=row['da_ms'],
                             speedup=prev['da_ms']/row['da_ms'],time_drop_pct=100*(1-row['da_ms']/prev['da_ms']))
    return comparison


def gates(tables):
    main = tables['A'][SCENES[0]]
    f,ml = main[FLOW+'_K8'],main[ML+'_K8']
    assert len(f['per_sample_ms'])==len(f['diagnostics'])==len(f['cholesky_info'])==182
    lo = min(d['lambda_min'] for d in f['diagnostics'])
    schur = min(d['schur_min'] for d in f['diagnostics'])
    diag = max(d['diag_error'] for d in f['diagnostics'])
    metrics = {}
    for s in SCENES:
        rows = tables['A'][s]
        a,b = rows[FLOW+'_K8'],rows[GC+'_K8']
        gains = {name:100*(1-x/y) for name,x,y in zip(VARS,a['variable_nrmse'],b['variable_nrmse'])}
        metrics[s] = dict(global_gain_pct=a['global_skill']['vs_gc_pct'],active_gain_pct=a['active_skill']['vs_gc_pct'],
                          variable_gain_pct=gains,relative_da_skill_gain_pct=a['global_skill']['relative_da_skill_gain_pct'])
    relative = metrics[SCENES[0]]['relative_da_skill_gain_pct']
    wins = all(m['global_gain_pct']>0 and min(m['variable_gain_pct'].values())>0 for m in metrics.values())
    matches = {}
    for t in ('A','B'):
        rows = tables[t][SCENES[0]]
        matches[t] = {k:[j for j in KS if rows[f'{FLOW}_K{k}']['combined_norm_rmse']<=rows[f'{GC}_K{j}']['combined_norm_rmse']] for k in (10,15)}
    return {'P2-1':{'pass':min(lo,schur)>=-1e-6 and diag<1e-6 and f['cholesky_fail_pct']==0,
                    'min_lambda':lo,'min_schur':schur,'max_diag_error':diag,'n':182,
                    **{name:{key:r[key] for key in ('lambda_min_violation_pct','schur_min_violation_pct','psd_violation_pct','cholesky_fail_pct')} for name,r in [(FLOW,f),(ML,ml)]}},
            'P2-2':{'pass':wins and relative is not None and relative>=10,'scenarios':metrics,'relative_da_skill_gain_pct':relative},
            'P2-3':{'pass':any(j>=25 for js in matches['A'].values() for j in js),'matched_gc_k':matches},
            'P2-4':{'pass':f['da_ms']<=40.,'mean_cuda_ms':f['da_ms'],'n':182}}


@torch.no_grad()
def single_case(exp,params):
    data,globe = exp.data,exp.globe
    control = torch.cat([x.to(D).float().mean(1) for x in data['ens_test'].split(4)])
    z = control[:,0,2]
    low = torch.stack([z<z.roll((i,j),(-2,-1)) for i in (-1,0,1) for j in (-1,0,1) if i or j]).all(0)
    lat = data['lat'].to(D)
    low &= ((lat.abs()>=25)&(lat.abs()<=65))[:,None]
    dyn = dynamics(control,globe)
    vort = dyn[:,1]*lat.sign()[:,None]
    score = (vort*dyn[:,3]).masked_fill(~low,-torch.inf)
    day,y,cx = map(int,np.unravel_index(int(score.argmax()),score.shape))
    assert score[day,y,cx]>0 and 25<=abs(float(lat[y]))<=65
    x = (cx-1)%64
    site = y*64+x
    obs = torch.tensor([2*N+site],device=D)
    ens,xb = data['ens_test'][day].to(D).float(),control[day]
    u = exp.embed(exp.models[FLOW],xb,ens[:8])
    learned = globe.pair(u,globe.all,obs).flatten()
    h,v,gamma = params
    gc = gaspari(globe.dh[:,site],h)[globe.all%N]*gaspari(globe.dv[:,2],v)[globe.level]
    gc *= torch.where(globe.all//(3*N)==0,1.,gamma)
    profiles = {}
    for label,k,loc in [('IFS-ENS 50',50,None),('GC-1999 K8',8,gc),('FlowGC v2 K8',8,learned)]:
        a = anomalies(ens[:k],exp.scale)
        col = (a.T@a[:,obs]).flatten()/(k-1)
        inc = col/(col[obs]+.09)*1.5
        if loc is None:
            weight = col/(col[obs]*a.square().sum(0)/(k-1)).sqrt().clamp_min(1e-12)
        else:
            weight = loc
            inc *= loc
        profiles[label] = dict(delta=(inc.view_as(xb)*exp.scale)[0].tolist(),weight=weight.view_as(xb)[0].tolist())
    return dict(init=data['init_test'][day],valid=data['valid_test'][day],lat_i=y,lon_i=x,
                lat_deg=float(lat[y]),obs_lon_deg=float(data['lon'][x]),center_lon_deg=float(data['lon'][cx]),
                selection='maximum cyclonic vorticity x vertical shear at closed 8-neighbor Z850 lows, 25-65 deg abs latitude, IFS50 mean',
                score=float(score[day,y,cx]),vorticity=float(vort[day,y,cx]),shear=float(dyn[day,3,y,cx]),
                innovation_z850=1.5*exp.scale[0,2].item(),background=xb[0,2].tolist(),profiles=profiles)


def figures(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    def finish(fig,name):
        fig.savefig(OUT/('fig_p2_v2_'+name+'.png'),dpi=300)
        plt.close(fig)
    blue,red,green,purple,gold = '#17648a','#ba4830','#15836b','#785494','#ad7419'
    case = report['single_obs']
    lat = np.array(report['lat'])
    y,x = case['lat_i'],case['lon_i']
    ys = slice(y-4,y+5)
    offset = np.arange(-7,8)
    ids = (offset+x)%64
    deg = offset*5.625
    pressure = report['levels_hpa']
    fig,axes = plt.subplots(2,3,figsize=(12,6),layout='constrained')
    lim = max(np.abs(p['delta']).max() for p in case['profiles'].values())
    for j,(name,p) in enumerate(case['profiles'].items()):
        val = np.array(p['delta'])[:,:,ids]
        loc = np.array(p['weight'])[:,:,ids]
        for r,(coord,field,w) in enumerate(((lat[ys],val[2,ys],loc[2,ys]),(pressure,val[:,y],loc[:,y]))):
            ax = axes[r,j]
            im = ax.contourf(deg,coord,field,levels=np.linspace(-lim,lim,41),cmap='RdBu_r')
            ax.contour(deg,coord,w,levels=[.3,.6],colors='black',linewidths=.95)
            if r==0:
                ax.contour(deg,coord,np.array(case['background'])[ys][:,ids],colors='#53636a',linewidths=.6)
                ax.set_title(name)
                ax.scatter(0,lat[y],marker='x',color='black',s=28)
            else:
                ax.set(ylim=(850,500),yticks=pressure,xlabel='Longitude offset (degrees)')
    axes[0,0].set_ylabel('Latitude (degrees N)')
    axes[1,0].set_ylabel('Pressure (hPa)')
    fig.colorbar(im,ax=axes,label='Geopotential increment (m$^2$ s$^{-2}$)',shrink=.75)
    fig.suptitle(f"Z850 impulse | {case['valid']} UTC | {abs(lat[y]):.2f} {'N' if lat[y]>=0 else 'S'}, {case['obs_lon_deg']:.2f} E\nGray: background Z850. Black: 0.3 / 0.6 correlation (IFS) or localization (GC, FlowGC).",fontsize=11)
    finish(fig,'1_real_earth_3d_tilt_single_obs')
    main = report['tables']['A'][SCENES[0]]
    fig,axs = plt.subplots(1,2,figsize=(12,5))
    for ax,key,title in zip(axs,['lambda_min','schur_min'],['Localization','Localized sample covariance (physical units)']):
        for method,name,color in [(ML,'Unconstrained ML',red),(FLOW,'FlowGC v2',blue)]:
            row = main[method+'_K8']
            vals = [r[key] for r in row['diagnostics']]
            label = f"{name}: PSD violations {row['psd_violation_pct']:.2f}% | Cholesky failures {row['cholesky_fail_pct']:.2f}%"
            ax.scatter(np.arange(1,len(vals)+1),vals,c=color,s=9,label=label,alpha=.80)
        ax.axhline(0,c='k',ls='--',lw=.7)
        ax.axhline(-1e-6,c='#555555',ls=':',lw=1)
        ax.set_yscale('symlog',linthresh=1e-7 if key=='lambda_min' else 1e-11)
        ax.set(xlabel='Test date index',ylabel='Minimum eigenvalue',title=title)
        ax.margins(y=.08)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=1)
    fig.tight_layout(rect=(0,0,1,.87))
    finish(fig,'2_psd_and_cholesky_real_earth')
    fig,axs = plt.subplots(1,2,figsize=(13,5.6))
    for table,marker in [('A','o'),('B','^')]:
        rows = report['tables'][table][SCENES[0]]
        for method,ks,color,label in [(GC,KS,blue,'GC'),(FLOW,KS[:5],red,'FlowGC')]:
            for field,region,ls in [('combined_norm_rmse','global','-'),('da_active_norm_rmse','active','--')]:
                vals = [rows[f'{method}_K{k}'][field] for k in ks]
                axs[0].plot(ks,vals,marker=marker,ms=4,ls=ls,c=color,label=f'{label} {table} {region}')
    for v,l,label,c in [(0,0,'Z500',blue),(1,2,'T850',red),(2,0,'U500',green),(3,0,'V500',purple),(4,2,'Q850',gold)]:
        ref = main[GC+'_K50']['rmse'][v][l]
        axs[1].plot(KS[:5],[100*(main[f'{FLOW}_K{k}']['rmse'][v][l]/ref-1) for k in KS[:5]],marker='o',c=c,label=label)
    axs[1].axhline(0,c='k',ls=':',lw=.8)
    axs[0].set(ylabel='Area-weighted NRMSE',xticks=KS,title='A: fixed background     B: own ensemble mean')
    axs[1].set(ylabel='RMSE difference from GC K=50 (%)',xticks=KS[:5],title='FlowGC v2, table A')
    for ax,ncol in zip(axs,[4,5]):
        ax.set_xlabel('IFS ensemble members')
        ax.grid(alpha=.2)
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1.1),ncol=ncol,fontsize=8,columnspacing=.9,handlelength=1.6)
    fig.tight_layout()
    finish(fig,'3_ifs_50member_scaling')
    fig,axs = plt.subplots(1,2,figsize=(12,5),sharey=True)
    for table,ax in zip(('A','B'),axs):
        for j,(kind,label) in enumerate(zip((GC,*ABLATIONS,FLOW),('GC','Static','Shared levels','Shared variables','FlowGC v2'))):
            vals = [report['tables'][table][s][kind+'_K8']['global_skill']['vs_noda_pct'] for s in SCENES]
            ax.bar(np.arange(3)+(j-2)*.17,vals,width=.16,label=label,color=[blue,green,gold,purple,red][j])
        ax.set_xticks(range(3),['IGRA','No moisture','Upper air only'])
        ax.set_title('Table '+table+' | K=8')
    axs[0].set_ylabel('Global NRMSE reduction vs. IFS without DA (%)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=5)
    fig.tight_layout(rect=(0,0,1,.90))
    finish(fig,'4_scenarios_and_ablations')


def run(lead):
    start = time.perf_counter()
    if lead==72:
        assert REG.exists() and json.loads(REG.read_text())['lead_hours']==24
    exp = Experiment(lead)
    for kind in ((FLOW,) if lead==24 else (FLOW,ML,*ABLATIONS)):
        exp.train(kind)
    best = exp.tune()
    tables = exp.evaluate(best)
    d = exp.data
    result = dict(lead_hours=lead,interpreter=sys.executable,device=torch.cuda.get_device_name(),
                  tf32=torch.backends.cuda.matmul.allow_tf32,cache_sha256=exp.cache_id,seed=SEED,algebra=exp.algebra,
                  observations='IGRA station geometry, simulated ERA5 plus Gaussian noise, not measured soundings',
                  sites=exp.nets[0].sites.tolist(),observation_counts=[len(net.idx) for net in exp.nets],
                  active_mask=exp.active.tolist(),active_radius_km=1500,igra=d['igra'],variables=VARS,sources=d['sources'],
                  lat=d['lat'].tolist(),lon=d['lon'].tolist(),levels_hpa=d['levels_hpa'].tolist(),
                  dates={k:v for k,v in d.items() if k.startswith(('init_','valid_'))},
                  train_err_std=exp.scale.squeeze().tolist(),obs_std=(.30*exp.scale).squeeze().tolist(),
                  training=exp.training,gc_validation=best,gc_grid=exp.file('gc_validation.json').name,
                  selection='minimum validation mean of A and B NRMSE, full network',tables=tables,
                  training_seconds={k:sum(r['seconds'] for r in m['history']) for k,m in exp.training.items()},
                  invocation_seconds=time.perf_counter()-start)
    if lead==24:
        result['vs_v1'] = regression(exp.old,tables)
        save(result,REG)
        print('Stage A',result['vs_v1']['A'][FLOW+'_K8'],flush=True)
    else:
        result.update(gates=gates(tables),single_obs=single_case(exp,best[8][GC]))
        save(result,REPORT)
        for name,gate in result['gates'].items():
            print(name,'PASS' if gate['pass'] else 'FAIL',gate,flush=True)
        figures(result)
