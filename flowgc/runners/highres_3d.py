"""WB2 72h: validation-only selection, frozen test inference, then separate PSD audit."""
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

from ..highres import GlobeHiRes,Network,H,W,N,DIM,LH,LV,ML,FLOW,ABLATIONS,FlowGCNetLoc3DHiRes,features,dynamics,gaspari,fast_flowgc_update,fast_gc_update,gc_factors,ml_update,ml_pair,flow_obs,eigenvalues
from ..io_utils import signature,code_hash
from .data import save,SHA,VARS,stats3
SPLITS=[('train','2019-01-01','2020-12-28',5,146,24,'2020-12-29T00'),
        ('val','2021-01-01','2021-06-27',5,36,50,'2021-06-28T00'),
        ('test','2021-07-01','2022-06-28',4,91,50,'2022-06-29T00')]
def dates():
    out={}
    for key,start,end,step,n,_,last in SPLITS:
        init=np.arange(np.datetime64(start),np.datetime64(end),np.timedelta64(step,'D')).astype('datetime64[h]')
        out['init_'+key]=init
        out['valid_'+key]=init+np.timedelta64(72,'h')
    return out
SEED,EPOCHS = 2026,40
KS = (5,8,10,15,25,50)
GC,PLAIN = 'GC_3D_Separable_CrossTuned','GC_3D_Separable_Tuned'
RAW,NODA = 'Raw_EnKF','IFS_NoDA'
SCENES = ('IGRA_Real_Network','IGRA_NoMoisture_CrossVar','UpperAir_500_to_850_Tilt')
GRID = tuple(itertools.product((350,600,1000,1500,2200,3200),(.20,.35,.60,1.,1.8),(.15,.25,.50,.75,1.)))
REPORT = OUT/'phase2b_highres_metrics.json'
GLOBAL,ACTIVE,ASIA,LOW = 'combined_norm_rmse','da_active_norm_rmse','east_asia_norm_rmse','low_level_850_nrmse'
F8,G8,M8,NS8 = [m+'_K8' for m in (FLOW,GC,ML,ABLATIONS[1])]
@torch.no_grad()
def dense_error(globe,u,a,net,rhs,result,params=None):
    # Independent dense observation solve and tiled state-observation columns.
    j = net.idx
    ao = a[:,j]
    dh = globe.distances(net.sites)
    def columns(i):
        if params is None:
            lam = 0.
            for s in range(4):
                h = gaspari(dh[i%N],LH[s])
                v = gaspari(globe.dv,LV[s])[i[:,None]//N%3,net.ch%3]
                lam = lam+(u[i,s]@u[j,s].T)*(v[:,:,None]*h[:,None,:]).flatten(1)
        else:
            h,v,g = params
            horizontal = gaspari(dh[i%N],h)
            vertical = gaspari(globe.dv,v)[i[:,None]//N%3,net.ch%3]
            vertical *= torch.where(i[:,None]//(3*N)==net.ch//3,1.,g)
            lam = (vertical[:,:,None]*horizontal[:,None,:]).flatten(1)
        return lam*((a[:,i].T@ao)/(len(a)-1))
    s = columns(j)
    s.diagonal().add_(.09)
    w = torch.linalg.solve(s,rhs)
    return torch.stack([(columns(i)@w-result[i]).abs().max() for i in globe.all.split(N//2)]).max().item()


def algebra_self_test_highres():
    assert not sys.flags.optimize and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    dev = torch.device('cuda')
    globe = GlobeHiRes(torch.arange(-90,91,1.5,device=dev),torch.arange(0,360,1.5,device=dev),
                       torch.tensor([500,700,850],device=dev))
    g = torch.Generator(device=dev).manual_seed(1763)
    def rand(*shape):
        return torch.randn(*shape,device=dev,generator=g)
    nodes = torch.randperm(DIM,device=dev,generator=g)[:512]
    assert (nodes//N).unique().numel()==15
    raw = rand(DIM,32).requires_grad_()
    u = F.normalize(raw,dim=1).view(DIM,4,8)
    with torch.no_grad():
        lam = globe.pair(u,nodes,nodes)
        out = eigenvalues(lam,rand(8,512))
        xyz = globe.xyz[nodes%N]
        far = (xyz[:,None]-xyz).norm(dim=-1)*6371.>5600
        out['far_max'] = lam[far].abs().max().item()
        assert min(out['lambda_min'],out['schur_min'])>=-1e-6 and out['diag_error']<1e-6 and out['far_max']==0.,out
        ens = rand(1,8,5,3,H,W)
        x = features(ens.mean(1),ens,globe,dict(mean=0.,std=1.,dyn_mean=0.,dyn_std=1.))
        assert x.shape==(1,41,H,W) and torch.isfinite(x).all() and (x[:,32:40,[0,-1]]==0).all()
        model = FlowGCNetLoc3DHiRes().to(dev)
        initial = model(x)
        idx = torch.arange(15,device=dev)*N+1234
        corr = globe.pair(initial,idx,idx)
        cross = corr[(idx[:,None]//N%3==idx//N%3)&(idx[:,None]!=idx)]
        assert (corr.diag()-1).abs().max()<1e-6 and (cross-.25).abs().max()<1e-6
        out.update(same_var=corr[0,0].item(),cross_var=cross[0].item(),channels=x.shape[1],
                   params=sum(p.numel() for p in model.parameters()))
        del model,initial,x,ens
    sites = torch.randperm(N,device=dev,generator=g)[:32]
    net = Network(globe,sites,0)
    a = rand(8,DIM)
    a -= a.mean(0)
    rhs = rand(480,3)
    result,info = fast_flowgc_update(globe,u,a,net,rhs)
    params = (1000.,.60,.5)
    gc,gi = fast_gc_update(a,net,rhs,gc_factors(globe,net,params))
    assert info.item()==gi.item()==0
    out['flow_max_error'] = dense_error(globe,u,a,net,rhs,result)
    out['gc_max_error'] = dense_error(globe,u,a,net,rhs,gc,params)
    assert max(out['flow_max_error'],out['gc_max_error'])<1e-5,out
    result.square().mean().backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.abs().max()>0
    out['finite_gradient'] = True
    print('algebra_self_test_highres PASS',out,flush=True)
    return out


def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def anomalies(e,scale):
    return ((e-e.mean(0))/scale).reshape(len(e),DIM)


class _ReadOnlyMemmap:
    def __init__(self, arr):
        self.arr = arr

    def __len__(self):
        return self.arr.shape[0]

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.arr[i], copy=True))

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


class Experiment:
    def __init__(self):
        self.meta = m = torch.load(CACHE/'meta.pt',weights_only=True,map_location='cpu')
        assert m['variables']==VARS and m['igra']['sha256']==SHA and m['igra_mask'].sum()==965
        assert [m[k] for k in ('lead_hours','lead_index','td_chunk','td_offset')]==[72,12,1,4]
        assert torch.equal(m['obs_std'],.3*m['err_std'])
        for key,t in dates().items():
            assert m[key]==t.astype(str).tolist()
        self.data = {}
        for split,_,_,_,n,k,_ in SPLITS:
            done = np.load(CACHE/f'done_{split}.npy')
            assert done.shape==(n,5,2) and done.all()
            for name,shape in [('ens',(n,k,5,3,H,W)),('era5',(n,5,3,H,W))]:
                key = name+'_'+split
                a = np.load(CACHE/(key+'.npy'),mmap_mode='r')
                assert a.shape==shape and a.dtype==np.float32
                self.data[key] = _ReadOnlyMemmap(a)
        self.tag = digest(CACHE/'meta.pt')
        self.globe = g = GlobeHiRes(*(m[k].to(D) for k in ('lat','lon','levels_hpa')))
        assert torch.equal(g.area.cpu(),m['area_weights'])
        self.pool = pool = m['igra_mask'].flatten().nonzero().flatten()
        sites = pool[torch.randperm(len(pool),generator=torch.Generator().manual_seed(SEED))[:240]].sort().values.to(D)
        self.pool = pool.to(D)
        self.dh = g.distances(sites)
        hh = g.horizontal_factors(sites,self.dh)
        self.nets = [Network(g,sites,s,hh) for s in range(3)]
        assert [len(net.idx) for net in self.nets]==[3600,2880,2400] and not (self.nets[2].ch%3==2).any()
        lat,lon = m['lat'].to(D)[:,None],m['lon'].to(D)[None,:]
        self.active = (self.dh<=1200.).any(1).view(H,W)
        self.asia = (lat>=15)&(lat<=55)&(lon>=70)&(lon<=150)
        self.storm = self.asia & (lon>=90)
        self.area = g.area[:,None].expand(H,W)
        masks = torch.stack((torch.ones_like(self.asia),self.active,self.asia))*self.area
        self.regions = masks.double()/masks.double().sum((-2,-1),keepdim=True)
        self.stats = {k:m[k].to(D) for k in ('mean','std','err_std')}
        self.scale = self.stats['err_std']
        self.cache_id=self.tag
        self.tag=signature(self.tag,SEED,code_hash())
        self.stats.update(stats3(self.data['ens_train'],g,D,dynamics,OUT/'dyn_stats.pt',self.tag))
        assert (self.stats['dyn_std']>0).all()
        self.models,self.training = {},{}
        print('sites',len(sites),'active',self.active.sum().item(),'East Asia',self.asia.sum().item(),flush=True)

    def case(self,split,i,net):
        assert split in ('val','test')
        e = self.data['ens_'+split][i].to(D)
        t = self.data['era5_'+split][i].to(D)
        gen = torch.Generator(device=D).manual_seed((50000 if split=='val' else 80000)+i)
        y = (t+.30*self.scale*torch.randn(t.shape,generator=gen,device=D)).flatten()[net.idx]
        return e,t,y

    def embed(self,kind,xb,e):
        x = None if kind==ABLATIONS[0] else features(xb[None],e[None],self.globe,self.stats)
        return self.models[kind](x)

    def innovation(self,xb,obs,net):
        return (obs-xb.flatten()[net.idx])/self.scale.view(15)[net.idx//N]

    def predict(self,kind,xb,e,obs,net,factors=None):
        a = anomalies(e,self.scale)
        rhs = self.innovation(xb,obs,net)
        if kind==RAW:
            ao = a[:,net.idx]
            s = (ao.T@ao)/(len(e)-1)
            s.diagonal().add_(.09)
            delta,info = a.T@(ao@torch.linalg.solve(s,rhs))/(len(e)-1),None
        elif kind in (GC,PLAIN):
            delta,info = fast_gc_update(a,net,rhs,factors)
        else:
            u = self.embed(kind,xb,e)
            solver = ml_update if kind==ML else fast_flowgc_update
            delta,info = solver(self.globe,u,a,net,rhs)
        assert delta.shape==(DIM,)
        return xb+delta.view_as(xb)*self.scale,info

    def sample_net(self,rng,g):
        n = int(rng.integers(160,241))
        m = n if rng.random()<.5 else round(.7*n)
        sites = self.pool[torch.randperm(len(self.pool),device=D,generator=g)[:m]]
        if n>m:
            weights = self.area.flatten().clone()
            weights[sites] = 0
            sites = torch.cat((sites,torch.multinomial(weights,n-m,replacement=False,generator=g)))
        return Network(self.globe,sites,int(rng.choice(3,p=[.5,.25,.25])))

    def loss_sample(self,kind,i,net,k,fixed,g):
        ens = self.data['ens_train'][i].to(D)
        truth = self.data['era5_train'][i].to(D)
        e = ens[torch.randperm(24,device=D,generator=g)[:k]]
        xb = ens.mean(0) if fixed else e.mean(0)
        u = self.embed(kind,xb,e)
        a = anomalies(e,self.scale)
        target = ((truth-xb)/self.scale).flatten()
        obs = target[net.idx]+.3*torch.randn(len(net.idx),device=D,generator=g)
        noise = .3*torch.randn(k,len(net.idx),device=D,generator=g)
        noise -= noise.mean(0,keepdim=True)
        rhs = (obs+noise-a[:,net.idx]).T
        idx = torch.randperm(DIM,device=D,generator=g)[:256]
        if kind==ML:
            # Isolate ML-only random draws so masks, K and obs noise remain paired.
            sub = torch.Generator(device=D).manual_seed(g.initial_seed()*1000+int(i))
            rows = torch.multinomial(self.area.flatten().repeat(15),4096,replacement=False,generator=sub)
            delta,info = ml_update(self.globe,u,a,net,rhs,rows)
            xa,target = a[:,rows]+delta.T,target[rows]
            area = 1.
        else:
            delta,info = fast_flowgc_update(self.globe,u,a,net,rhs)
            xa = a+delta.T
            area = self.area.flatten().repeat(15)
        mean = xa.mean(0)
        post = ((mean-target).square()*area).mean()
        spread = ((xa-mean).square()*area).mean().sqrt()
        rmse = post.sqrt()
        spread_loss = .15*F.relu(.85*rmse-spread).square()+.03*(spread-rmse).square()
        small = a[:,idx]
        full = ens.view(24,DIM)[:,idx]
        full = (full-full.mean(0))/self.scale.view(15)[idx//N]
        lam = self.globe.pair(u,idx,idx,kind==ML)
        cov = (lam*(small.T@small/(k-1))-full.T@full/23).square().mean()
        grid = u.reshape(15,H,W,32)
        tv = (grid-grid.roll(1,2)).square().mean()+(grid[:,1:]-grid[:,:-1]).square().mean()
        return post+.15*cov+.05*spread_loss+.01*tv,info

    @torch.no_grad()
    def validate(self,kind):
        self.models[kind].eval()
        scores = []
        net = self.nets[0]
        for i in range(36):
            ens,t,y = self.case('val',i,net)
            for xb in (ens.mean(0),ens[:8].mean(0)):
                pred,_ = self.predict(kind,xb,ens[:8],y,net)
                scores.append((((pred-t)/self.scale).square()*self.area).mean())
        return torch.stack(scores).view(-1,2).mean(0).sqrt().tolist()

    def train(self,kind):
        torch.manual_seed(SEED)
        model = self.models[kind] = FlowGCNetLoc3DHiRes(kind).to(D)
        opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
        progress,path = OUT/(kind+'_progress.pt'),OUT/(kind+'.pt')
        history = []
        if progress.exists():
            state = torch.load(progress,map_location='cpu',weights_only=True)
            assert state['tag']==self.tag
            history = state['history']
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            scheduler.load_state_dict(state['schedule'])
        for epoch in range(len(history),EPOCHS):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            model.train()
            opt.zero_grad(set_to_none=True)
            g = torch.Generator(device=D).manual_seed(SEED+epoch)
            rng = np.random.default_rng(SEED+epoch)
            losses,infos = [],[]
            for step,i in enumerate(rng.permutation(146)):
                net = self.sample_net(rng,g)
                k = int(rng.choice(KS[:4],p=[.20,.45,.20,.15]))
                loss,info = self.loss_sample(kind,int(i),net,k,rng.random()<.5,g)
                (loss/min(8,146-step//8*8)).backward()
                losses.append(loss.detach())
                infos.append(info)
                del net,loss
                if (step+1)%8==0 or step==145:
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated()
            assert peak<4_000_000_000,(kind,epoch,peak)
            va,vb = self.validate(kind)
            score = (va+vb)/2
            assert math.isfinite(score) and torch.cuda.max_memory_allocated()<6_000_000_000
            scheduler.step()
            if not history or score<min(r['validation'] for r in history):
                save(dict(tag=self.tag,kind=kind,model=model.state_dict(),stats=self.stats,epoch=epoch+1,validation=score),path)
            row = dict(epoch=epoch+1,train=torch.stack(losses).mean().item(),validation=score,A=va,B=vb,
                       train_cholesky_failures=int((torch.stack(infos)>0).sum()),peak_bytes=peak,
                       epoch_peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.perf_counter()-start)
            history.append(row)
            save(dict(tag=self.tag,history=history,model=model.state_dict(),opt=opt.state_dict(),schedule=scheduler.state_dict()),progress)
            print(kind,row,flush=True)
        best = torch.load(path,map_location='cpu',weights_only=True)
        assert best['tag']==self.tag and best['validation']==min(r['validation'] for r in history)
        model.load_state_dict(best['model'])
        model.eval()
        self.training[kind] = dict(history=history,epoch=best['epoch'],validation=best['validation'],
                                  params=sum(p.numel() for p in model.parameters()),sha256=digest(path))
        torch.cuda.empty_cache()

    @torch.no_grad()
    def tune(self):
        net = self.nets[0]
        path = OUT/'gc_validation.json'
        obj = json.loads(path.read_bytes()) if path.exists() else dict(tag=self.tag,search={})
        assert obj['tag']==self.tag and len(GRID)==150
        best = {}
        for k in KS:
            rows = obj['search'].setdefault(str(k),[])
            assert [tuple(row['params']) for row in rows]==list(GRID[:len(rows)])
            pending=GRID[len(rows):]
            if pending:
                horizontal={h:gaspari(self.dh,h) for h in sorted(set(x[0] for x in pending))}
                scores=[]
                for i in range(36):
                    ens,t,y=self.case('val',i,net)
                    e=ens[:k]
                    a=anomalies(e,self.scale)
                    bg=(ens.mean(0),e.mean(0))
                    rhs=torch.stack([self.innovation(x,y,net) for x in bg],1)
                    err=torch.stack([((x-t)/self.scale).flatten() for x in bg],1)
                    day=[]
                    for params in pending:
                        factors=gc_factors(self.globe,net,params,horizontal[params[0]])
                        delta,info=fast_gc_update(a,net,rhs,factors)
                        day.append(((delta+err).view(15,H,W,2).square()*self.area[...,None]).mean((0,1,2)))
                    scores.append(torch.stack(day))
                for params,(va,vb) in zip(pending,torch.stack(scores).mean(0).sqrt().tolist()):
                    rows.append(dict(params=list(params),A=va,B=vb,validation=(va+vb)/2))
                save(obj,path)
            assert len(rows)==150
            best[k] = {name:min((r for r in rows if name==GC or r['params'][2]==1.),key=lambda r:r['validation'])['params']
                       for name in (GC,PLAIN)}
            print('GC best',k,best[k],flush=True)
        return best

    @torch.no_grad()
    def measure(self,net,table,kind,k,params):
        times,infos,errs = [],[],[]
        factors = gc_factors(self.globe,net,params,gaspari(self.dh,params[0])) if params else None
        torch.cuda.reset_peak_memory_stats()
        for i in range(91):
            ens,truth,obs = self.case('test',i,net)
            e = ens[:k]
            xb = (ens if table=='A' else e).mean(0)
            if kind==NODA:
                pred = xb
            else:
                args = kind,xb,e,obs,net,factors
                if i==0:
                    for _ in range(5):
                        self.predict(*args)
                    torch.cuda.synchronize()
                a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                pred,info = self.predict(*args)
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b))
                if info is not None:
                    infos.append(info.item())
            error = (pred-truth).double().square()
            errs.append((error[None]*self.regions[:,None,None]).sum((-2,-1)))
        daily = torch.stack(errs)
        assert torch.isfinite(daily).all()
        norm = daily/self.scale.view(5,3).double().square()
        regions = norm.mean((0,2,3)).sqrt().tolist()
        low = norm[:,0,:,2].mean().sqrt().item()
        if kind!=NODA:
            assert len(times)==91 and all(math.isfinite(t) and t>0 for t in times)
        if kind not in (RAW,NODA):
            assert len(infos)==91
        return dict(zip((GLOBAL,ACTIVE,ASIA,LOW),regions+[low]),
                    rmse=daily[:,0].mean(0).sqrt().tolist(),variable_nrmse=norm[:,0].mean((0,2)).sqrt().tolist(),
                    level_nrmse=norm[:,0].mean((0,1)).sqrt().tolist(),daily_nrmse=norm.mean((2,3)).sqrt().tolist(),
                    daily_850=norm[:,0,:,2].mean(1).sqrt().tolist(),per_sample_ms=times,
                    da_ms=float(np.mean(times)) if times else None,cholesky_info=infos,
                    cholesky_fail_pct=100*sum(code>0 for code in infos)/len(infos) if infos else None,
                    inference_peak_bytes=torch.cuda.max_memory_allocated())

    @torch.no_grad()
    def audit(self,net,table,kind):
        results = []
        for i in range(91):
            ens = self.data['ens_test'][i].to(D)
            e = ens[:8]
            xb = (ens if table=='A' else e).mean(0)
            u = self.embed(kind,xb,e)
            lam = ml_pair(self.globe,u,net,net.idx) if kind==ML else flow_obs(self.globe,u,net)[1]
            obs = (e-e.mean(0)).view(8,DIM)[:,net.idx]
            diag = eigenvalues(lam,obs)
            assert all(math.isfinite(x) for x in diag.values())
            results.append(diag)
            if (i+1)%20==0:
                print('PSD audit',table,kind,i+1,'/91',flush=True)
        return dict(diagnostics=results,
                    lambda_min_violation_pct=100*sum(d['lambda_min'] < -1e-6 for d in results)/91,
                    schur_min_violation_pct=100*sum(d['schur_min'] < -1e-6 for d in results)/91,
                    psd_violation_pct=100*sum(min(d['lambda_min'],d['schur_min']) < -1e-6 for d in results)/91)

    def evaluate(self,best):
        methods = [(NODA,k) for k in KS]+[(GC,k) for k in KS]+[(FLOW,k) for k in KS[:5]]
        methods += [(kind,8) for kind in (RAW,PLAIN,*ABLATIONS,ML)]
        path = OUT/'evaluation_progress.pt'
        config = dict(tag=self.tag,sites=self.nets[0].sites.tolist(),best=best,
                      weights={name:m['sha256'] for name,m in self.training.items()})
        state = torch.load(path,weights_only=True,map_location='cpu') if path.exists() else dict(config=config,tables={'A':{},'B':{}})
        assert state['config']==config
        tables = state['tables']
        for scene,net in zip(SCENES,self.nets):
            for table in ('A','B'):
                rows = tables[table].setdefault(scene,{})
                for kind,k in methods:
                    key = f'{kind}_K{k}'
                    if key not in rows:
                        row = self.measure(net,table,kind,k,best[k].get(kind))
                        rows[key] = row
                        save(state,path)
                        print(table,scene,key,row[GLOBAL],row[ASIA],row[LOW],row['da_ms'],row['cholesky_fail_pct'],flush=True)
                assert len(rows)==len(methods)
                for kind,k in methods:
                    row = rows[f'{kind}_K{k}']
                    base,ref = rows[f'{NODA}_K{k}'],rows[f'{GC}_K{k}']
                    row['skill'] = {}
                    for field in (GLOBAL,ACTIVE,ASIA,LOW):
                        b,g,f = base[field],ref[field],row[field]
                        row['skill'][field] = dict(vs_noda_pct=100*(b-f)/b,vs_gc_pct=100*(g-f)/g,
                            relative_da_skill_gain_pct=100*(g-f)/(b-g) if b!=g else None)
                save(state,path)
        # No eigenvalue work anywhere in the benchmark's timing pass.
        for scene,net in zip(SCENES,self.nets):
            for table in ('A','B'):
                for kind in (FLOW,ML):
                    row = tables[table][scene][kind+'_K8']
                    if 'diagnostics' not in row:
                        row.update(self.audit(net,table,kind))
                        save(state,path)
                        print('audit',table,scene,kind,row['psd_violation_pct'],flush=True)
        return tables


def gates(tables,training):
    main = tables['A'][SCENES[0]]
    f,ml = main[F8],main[M8]
    assert len(f['per_sample_ms'])==len(f['diagnostics'])==len(f['cholesky_info'])==len(ml['diagnostics'])==91
    d = f['diagnostics']
    lo,schur,diag = min(r['lambda_min'] for r in d),min(r['schur_min'] for r in d),max(r['diag_error'] for r in d)
    comparisons = {}
    wins = []
    for scene in SCENES:
        rows = tables['A'][scene]
        a,b = rows[F8],rows[G8]
        pairs = {key:[a[key],b[key]] for key in (GLOBAL,ACTIVE,ASIA)}
        pairs.update({name:[x,y] for name,x,y in zip(VARS,a['variable_nrmse'],b['variable_nrmse'])})
        assert len(pairs)==8
        comparisons[scene] = pairs
        wins.extend(x<y for x,y in pairs.values())
    third = tables['A'][SCENES[2]]
    ablation = {key:[third[F8][key],third[NS8][key]] for key in (LOW,GLOBAL)}
    relative = f['skill'][GLOBAL]['relative_da_skill_gain_pct']
    matches = {}
    for t in ('A','B'):
        rows = tables[t][SCENES[0]]
        matches[t] = {str(k):[j for j in KS if rows[f'{FLOW}_K{k}'][GLOBAL]<=rows[f'{GC}_K{j}'][GLOBAL]] for k in (10,15,25)}
    peak = max(r['peak_bytes'] for m in training.values() for r in m['history'])
    return {'P2B-1':{'pass':min(lo,schur)>=-1e-6 and diag<1e-6 and f['psd_violation_pct']==f['cholesky_fail_pct']==0,
                     'min_lambda':lo,'min_schur':schur,'max_diag_error':diag,'n':91,
                     **{name:{key:r[key] for key in ('lambda_min_violation_pct','schur_min_violation_pct','psd_violation_pct','cholesky_fail_pct')} for name,r in [(FLOW,f),(ML,ml)]}},
            'P2B-2':{'pass':all(wins) and relative is not None and relative>=15 and all(x<y for x,y in ablation.values()),
                     'flow_vs_gc':comparisons,'wins':sum(wins),'relative_da_skill_gain_pct':relative,'scene3_flow_vs_shared_levels':ablation},
            'P2B-3':{'pass':any(j>=25 for k in ('10','15') for j in matches['A'][k]),'matched_gc_k':matches,
                     'flow25_beats_gc50':main[FLOW+'_K25'][GLOBAL]<main[GC+'_K50'][GLOBAL]},
            'P2B-4':{'pass':f['da_ms']<=120 and peak<6_000_000_000,'mean_cuda_ms':f['da_ms'],'training_peak_bytes':peak,'n':91}}


@torch.no_grad()
def examples(exp,params):
    m,g = exp.meta,exp.globe
    lat,lon = m['lat'].to(D),m['lon'].to(D)
    scores,spreads = [],[]
    weights = exp.area*exp.storm
    for members in exp.data['ens_test']:
        e = members.to(D)
        xb = e.mean(0)
        z = xb[0,2]
        low = torch.stack([z<z.roll((i,j),(0,1)) for i in (-1,0,1) for j in (-1,0,1) if i or j]).all(0)
        low &= ((lat.abs()>=25)&(lat.abs()<=65))[:,None]
        dyn = dynamics(xb[None],g)[0]
        score = lat.sign()[:,None]*dyn[2]*torch.hypot(dyn[6],dyn[7])
        scores.append(score.masked_fill(~low,-torch.inf))
        spreads.append(((e[:,0,0].var(0)*weights).sum()/weights.sum()).sqrt())
    scores,spreads = torch.stack(scores),torch.stack(spreads)
    day,y,cx = map(int,np.unravel_index(scores.argmax().item(),scores.shape))
    storm_day = int(spreads.argmax())
    assert scores[day,y,cx]>0 and 25<=abs(lat[y].item())<=65
    x = (cx-1)%W
    ens = exp.data['ens_test'][day].to(D)
    xb = ens.mean(0)
    u = exp.embed(FLOW,xb,ens[:8])
    site = y*W+x
    obs = torch.tensor([2*N+site],device=D)
    xs = (torch.arange(-18,19,device=D)+x)%W
    ys = torch.arange(y-12,y+13,device=D)
    ids = (torch.arange(3,device=D)[:,None,None]*N+ys[None,:,None]*W+xs).flatten()
    h,v,_ = params
    gc = gaspari(g.distances(obs%N)[ids%N,0],h)*gaspari(g.dv[ids//N,2],v)
    learned = g.pair(u,ids,obs).flatten()
    profiles = {}
    for name,k,loc in [('IFS-ENS 50',50,None),('GC K8',8,gc),('FlowGC HiRes K8',8,learned)]:
        a = anomalies(ens[:k],exp.scale)
        col = (a[:,ids].T@a[:,obs]).flatten()/(k-1)
        var = a[:,obs].square().sum()/(k-1)
        inc = 1.5*col/(var+.09)
        if loc is None:
            loc = col/(var*a[:,ids].square().sum(0)/(k-1)).sqrt().clamp_min(1e-12)
        else:
            inc *= loc
        profiles[name] = dict(delta=(inc.view(3,len(ys),len(xs))*exp.scale[0]).tolist(),weight=loc.view(3,len(ys),len(xs)).tolist())
    single = dict(init=m['init_test'][day],valid=m['valid_test'][day],score=scores[day,y,cx].item(),
                  criterion='cyclonic vorticity 850 x shear at closed Z850 lows, IFS50 mean',
                  lat_deg=lat[y].item(),obs_lon_deg=lon[x].item(),center_lon_deg=lon[cx].item(),
                  lat=lat[ys].tolist(),offset=(torch.arange(-18,19)*1.5).tolist(),innovation_z850=1.5*exp.scale[0,2].item(),
                  background=xb[0,2][ys[:,None],xs].tolist(),profiles=profiles)
    net = exp.nets[0]
    ens,truth,obs = exp.case('test',storm_day,net)
    xb = ens.mean(0)
    factors = gc_factors(g,net,params,gaspari(exp.dh,params[0]))
    ys = exp.storm.any(1).nonzero().flatten()
    xs = exp.storm.any(0).nonzero().flatten()
    sites = net.sites[exp.storm.flatten()[net.sites]]
    storm = dict(init=m['init_test'][storm_day],valid=m['valid_test'][storm_day],index=storm_day,
                 criterion='area-weighted RMS IFS50 Z500 sample spread, 15-55N 90-150E',spreads=spreads.tolist(),
                 lat=lat[ys].tolist(),lon=lon[xs].tolist(),site_lat=lat[sites//W].tolist(),site_lon=lon[sites%W].tolist(),
                 background=xb[0,0][ys[:,None],xs].tolist(),errors={})
    for kind,label in [(NODA,'IFS without DA'),(GC,'GC K8'),(FLOW,'FlowGC HiRes K8')]:
        pred = xb if kind==NODA else exp.predict(kind,xb,ens[:8],obs,net,factors)[0]
        err = (pred[0,0]-truth[0,0]).abs()
        storm['errors'][label] = dict(abs_error=err[ys[:,None],xs].tolist(),
            map_rmse=((err.square()*weights).sum()/weights.sum()).sqrt().item(),
            east_asia_rmse=(err.double().square()*exp.regions[2]).sum().sqrt().item())
    return single,storm


def figures(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    blue,red,green,purple,gold = '#17648a','#b63725','#12836b','#725096','#ba8120'
    def finish(fig,name):
        fig.savefig(OUT/('fig_p2b_'+name+'.png'),dpi=300)
        plt.close(fig)
    case = report['single_obs']
    x,lat = case['offset'],case['lat']
    fig,axes = plt.subplots(2,3,figsize=(12.5,6.4),layout='constrained')
    limit = max(np.abs(p['delta']).max() for p in case['profiles'].values())
    for j,(name,p) in enumerate(case['profiles'].items()):
        val,w = np.array(p['delta']),np.array(p['weight'])
        for r,(y,field,loc) in enumerate(((lat,val[2],w[2]),([500,700,850],val[:,12],w[:,12]))):
            ax = axes[r,j]
            im = ax.contourf(x,y,field,levels=np.linspace(-limit,limit,41),cmap='RdBu_r')
            ax.contour(x,y,loc,levels=[.3,.6],colors='black',linewidths=1)
            if r==0:
                ax.contour(x,y,case['background'],colors='#53636a',linewidths=.6)
                ax.scatter(0,case['lat_deg'],marker='x',color='black',s=30)
                ax.set_title(name)
            else:
                ax.set(ylim=(850,500),yticks=y,xlabel='Longitude offset (degrees)')
    axes[0,0].set_ylabel('Latitude (degrees N)')
    axes[1,0].set_ylabel('Pressure (hPa)')
    fig.colorbar(im,ax=axes,label='Geopotential increment (m$^2$ s$^{-2}$)',shrink=.8)
    fig.suptitle(f"Z850 impulse | {case['valid']} UTC | {case['lat_deg']:.1f} deg N, {case['obs_lon_deg']:.1f} deg E\nGray: background Z850. Black: 0.3 / 0.6 correlation (IFS) or localization (GC, FlowGC).",fontsize=11)
    finish(fig,'1_highres_baroclinic_3d_tilt')
    storm = report['east_asia_case']
    fig,axes = plt.subplots(1,3,figsize=(13,4.3),layout='constrained',sharey=True)
    limit = max(np.max(p['abs_error']) for p in storm['errors'].values())
    for ax,(name,p) in zip(axes,storm['errors'].items()):
        im = ax.pcolormesh(storm['lon'],storm['lat'],p['abs_error'],cmap='magma_r',vmin=0,vmax=limit,shading='auto')
        ax.contour(storm['lon'],storm['lat'],storm['background'],colors='#425363',linewidths=.65)
        ax.scatter(storm['site_lon'],storm['site_lat'],marker='^',s=22,c='#14b5b1',edgecolors='black',linewidths=.5)
        ax.set(xlabel='Longitude (degrees E)',title=f"{name}\nEast Asia RMSE: {p['east_asia_rmse']:.1f}")
    axes[0].set_ylabel('Latitude (degrees N)')
    fig.colorbar(im,ax=axes,label='Absolute Z500 error (m$^2$ s$^{-2}$)',shrink=.8)
    fig.suptitle(f"Maximum IFS50 Z500 spread | {storm['valid']} UTC | Triangles: sampled IGRA sites\nMap: 90-150 E. RMSE: 70-150 E, 15-55 N.",fontsize=11)
    finish(fig,'2_east_asia_storm_analysis_gain')
    tables = report['tables']
    main = tables['A'][SCENES[0]]
    fig,axes = plt.subplots(1,3,figsize=(14.6,5.2),gridspec_kw={'width_ratios':[1,1,1.2]})
    for ax,t in zip(axes[:2],('A','B')):
        rows = tables[t][SCENES[0]]
        for kind,ks,color,label in [(GC,KS,blue,'GC'),(FLOW,KS[:5],red,'FlowGC')]:
            for field,region,ls,marker in [(GLOBAL,'global','-','o'),(ACTIVE,'active','--','s'),(ASIA,'East Asia',':','^')]:
                ax.plot(ks,[rows[f'{kind}_K{k}'][field] for k in ks],marker=marker,ms=4,ls=ls,c=color,label=f'{label} {region}')
        ax.grid(alpha=.2)
        ax.set(xlabel='Ensemble members',xticks=KS,title='Table A: fixed mean' if t=='A' else 'Table B: own mean')
    axes[0].set_ylabel('Area-weighted NRMSE')
    ax = axes[2]
    for key,label,col in [(F8,'FlowGC',red),(M8,'ML',blue)]:
        row = main[key]
        for field,marker in [('lambda_min','o'),('schur_min','x')]:
            ax.scatter(range(1,92),[r[field] for r in row['diagnostics']],marker=marker,s=10,color=col,alpha=.7)
    ax.set_yscale('symlog',linthresh=1e-10)
    ax.axhline(-1e-6,color='k',lw=.8,ls=':')
    ax.set(xlabel='Blind test day index',ylabel='Minimum eigenvalue',title='Table A, K8: circles = localization, crosses = Schur')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.04,1),ncol=3)
    for i,(key,label,col) in enumerate([(F8,'FlowGC',red),(M8,'ML',blue)]):
        row = main[key]
        fig.text(.68,.955-.045*i,f"{label}: PSD violations {row['psd_violation_pct']:.2f}% | Cholesky failures {row['cholesky_fail_pct']:.2f}%",color=col)
    fig.tight_layout(rect=(0,0,1,.87))
    finish(fig,'3_highres_ifs50_scaling_and_psd')
    fig,axes = plt.subplots(1,2,figsize=(14,5.4),sharey=True)
    fields = [(s,GLOBAL) for s in SCENES]+[(SCENES[0],ASIA),(SCENES[2],LOW)]
    for ax,t in zip(axes,('A','B')):
        for j,(kind,label,color) in enumerate(zip((GC,ABLATIONS[1],ABLATIONS[0],ABLATIONS[2],FLOW),
                ('GC','Shared levels','Static','Shared variables','FlowGC HiRes'),(blue,gold,green,purple,red))):
            vals = [tables[t][s][kind+'_K8']['skill'][field]['vs_noda_pct'] for s,field in fields]
            ax.bar(np.arange(5)+(j-2)*.17,vals,width=.16,label=label,color=color)
        ax.set_xticks(range(5),['Full IGRA','No moisture','Upper air','East Asia\nfull IGRA','850 hPa\nupper air'])
        ax.set_title('Table '+t+' | K8')
        ax.axhline(0,color='black',lw=.7)
    axes[0].set_ylabel('NRMSE reduction vs. IFS without DA (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=5)
    fig.tight_layout(rect=(0,0,1,.91))
    finish(fig,'4_highres_scenarios_and_3d_ablations')


def run():
    assert not sys.flags.optimize
    print(sys.executable,torch.cuda.get_device_name(),flush=True)
    torch.set_num_threads(4)
    algebra = algebra_self_test_highres()
    torch.cuda.empty_cache()
    exp = Experiment()
    for kind in (FLOW,ML,*ABLATIONS):
        exp.train(kind)
    best = exp.tune()
    tables = exp.evaluate(best)
    single,storm = examples(exp,best[8][GC])
    m = exp.meta
    report = dict(interpreter=sys.executable,device=torch.cuda.get_device_name(),tf32=torch.backends.cuda.matmul.allow_tf32,
                  algebra=algebra,seed=SEED,lead_hours=72,cache_metadata_sha256=exp.cache_id,variables=VARS,levels_hpa=[500,700,850],
                  dates={k:m[k] for k in dates()},sources=m['sources'],igra=m['igra'],sites=exp.nets[0].sites.tolist(),
                  observation_counts=[len(net.idx) for net in exp.nets],active_radius_km=1200,active_mask=exp.active.tolist(),
                  east_asia_box=[15,55,70,150],state_dim=DIM,train_err_std=exp.scale.squeeze().tolist(),
                  obs_std=m['obs_std'].squeeze().tolist(),training=exp.training,gc_validation=best,gc_search='gc_validation.json',
                  observations='IGRA station geometry; simulated observations from ERA5 plus independent Gaussian noise',
                  timing='5 warmups; CUDA events around predict only; cached station factors; separate post-timing FP64 audit',
                  daily_nrmse_order=[GLOBAL,ACTIVE,ASIA],tables=tables,gates=gates(tables,exp.training),
                  single_obs=single,east_asia_case=storm)
    save(report,REPORT)
    for name,gate in report['gates'].items():
        print(name,'PASS' if gate['pass'] else 'FAIL',gate,flush=True)
    figures(report)
