"""High-resolution spherical localization. No global pairwise distance table."""
import math
import sys

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
H,W = 121,240
N,DIM = H*W,15*H*W
LH = (250.,600.,1350.,2800.)
LV = (.15,.30,.70,1.50)
FLOW,ML = 'FlowGC_NetLoc_3D','Unconstrained_ML_3D'
ABLATIONS = ('w_o_FlowContext','w_o_3D_NonSeparable','w_o_CrossVarDecouple')

from .kernels import gaspari
from .features import dynamics_hires as dynamics,features_hires as features
from . import solvers
class GlobeHiRes:
    def __init__(self,lat,lon,levels):
        self.device = lat.device
        assert len(lat)==H and len(lon)==W and levels.tolist()==[500,700,850]
        self.lat,self.lon = lat.double().deg2rad(),lon.double().deg2rad()
        phi,lam = torch.meshgrid(self.lat,self.lon,indexing='ij')
        self.xyz = torch.stack((phi.cos()*lam.cos(),phi.cos()*lam.sin(),phi.sin()),-1).view(N,3)
        p = levels.double().log()
        self.dv = (p[:,None]-p).abs()
        self.GC_V = torch.stack([gaspari(self.dv,r) for r in LV])
        self.area = self.lat.cos().clamp_min(0)
        self.area[[0,-1]] = 0
        self.area = (self.area/self.area.mean()).float()

    @property
    def all(self):
        return torch.arange(DIM,device=self.device)

    def distances(self,sites):
        assert len(sites)<N
        return 6371.*torch.cdist(self.xyz,self.xyz[sites],compute_mode='donot_use_mm_for_euclid_dist')

    def horizontal_factors(self,sites,dh_s=None):
        dh_s = self.distances(sites) if dh_s is None else dh_s
        hh = torch.stack([gaspari(dh_s,r) for r in LH])
        return hh,hh[:,sites,:]

    def pair(self,u,i,j,ml=False):
        assert len(i)<N or len(j)<N
        d = 6371.*(self.xyz[i%N,None]-self.xyz[j%N]).norm(dim=-1)
        v = self.GC_V[:,i[:,None]//N%3,j//N%3]
        if ml:
            x,y = u.chunk(2,-1)
            val = (.5*(x[i]@y[j].T+y[i]@x[j].T)).tanh()*gaspari(d,LH[-1])*v[-1]
            return torch.where(i[:,None]==j,1.,val)
        return sum((u[i,s]@u[j,s].T)*gaspari(d,r)*v[s] for s,r in enumerate(LH))


class Network:
    def __init__(self,globe,sites,scene,factors=None):
        self.sites = sites
        self.ch = torch.tensor([j for j in range(15) if (scene!=1 or j<12) and (scene!=2 or j%3!=2)],device=sites.device)
        self.idx = (self.ch[:,None]*N+sites).flatten()
        self.hh,self.hh_oo = factors if factors is not None else globe.horizontal_factors(sites)


class SphereBlock(nn.Sequential):
    def __init__(self,cin,cout=96,dilation=1):
        super().__init__(nn.Conv2d(cin,cout,3,dilation=dilation),nn.GroupNorm(8,cout),nn.SiLU())
        self.pad = dilation

    def forward(self,x):
        d = self.pad
        return super().forward(F.pad(F.pad(x,(d,d,0,0),mode='circular'),(0,0,d,d),mode='replicate'))


class FlowGCNetLoc3DHiRes(nn.Module):
    def __init__(self,kind=FLOW):
        super().__init__()
        assert kind in (FLOW,ML,*ABLATIONS)
        self.kind = kind
        if kind!=ABLATIONS[0]:
            self.net = nn.Sequential(*(SphereBlock(c,dilation=d) for c,d in zip((41,96,96,96),(1,2,4,1))),nn.Conv2d(96,480,1))
        if kind!=ML:
            w = torch.tensor([.30,.80,.45,.15])
            anchor = torch.zeros(5,3,4,8)
            anchor[...,0] = .5*w
            for v in range(5):
                anchor[v,:,:,1+v] = math.sqrt(.75)*w
            self.anchor = nn.Parameter(anchor.view(1,15,32,1,1))
            if hasattr(self,'net'):
                self.alpha_res = nn.Parameter(torch.tensor(.2))
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        if self.kind==ABLATIONS[0]:
            raw = self.anchor.expand(1,-1,-1,H,W)
        else:
            res = self.net(x).view(1,15,32,H,W)
            if self.kind==ML:
                return res.permute(0,1,3,4,2).reshape(DIM,32)
            raw = self.anchor+self.alpha_res*res
        if self.kind in ABLATIONS[1:]:
            axis = 2 if self.kind==ABLATIONS[1] else 1
            raw = raw.view(1,5,3,32,H,W).mean(axis,keepdim=True).expand(-1,5,3,-1,-1,-1).flatten(1,2)
        return F.normalize(raw,dim=2).permute(0,1,3,4,2).reshape(DIM,4,8)


def solve(lam,ao,rhs,ml=False):
    return solvers.solve(lam,ao,rhs.reshape(len(ao[0]),-1),ml=ml)

def fast_flowgc_update(globe,u,A,net,rhs,*,defer=False):
    return solvers.fast_flowgc_update(globe,u,A,net.ch,net.sites,rhs,net=net,defer=defer)

def flow_obs(globe,u,net):
    return solvers.flow_obs(globe,u,net.ch,net.sites,net)[1:]

def gc_factors(globe,net,params,horizontal=None):
    h,v,gamma = params
    ch = net.ch
    cv = (1-gamma)*torch.eye(5,device=ch.device)+gamma*torch.ones(5,5,device=ch.device)
    full = torch.arange(15,device=ch.device)
    vertical = gaspari(globe.dv,v)[full[:,None]%3,ch%3]*cv[full[:,None]//3,ch//3]
    if horizontal is None:
        horizontal = gaspari(globe.distances(net.sites),h)
    lam = (vertical[ch][:,None,:,None]*horizontal[net.sites][None,:,None,:]).reshape(len(net.idx),-1)
    return lam,vertical,horizontal


def fast_gc_update(A,net,rhs,factors):
    lam,v,h = factors
    ao = A[:,net.idx]
    w,info = solve(lam,ao,rhs)
    k,r = len(A),w.size(1)
    q = (ao.T[:,:,None]*w[:,None,:]).reshape(len(net.ch),-1)
    qv = (v@q).view(15,len(net.sites),-1).transpose(0,1).reshape(len(net.sites),-1)
    qh = (h@qv).view(N,15,k,r).transpose(0,1).reshape(DIM,k,r)
    out = (qh*A.T[:,:,None]).sum(1)/(k-1)
    return (out[:,0] if rhs.ndim==1 else out),info


def ml_pair(globe,u,net,rows):
    # Exact cached horizontal/vertical factors for the Cartesian observation grid.
    x,y = u.chunk(2,-1)
    raw = (.5*(x[rows]@y[net.idx].T+y[rows]@x[net.idx].T)).tanh()
    vv = globe.GC_V[-1,rows[:,None]//N%3,net.ch%3]
    val = raw.view(len(rows),len(net.ch),-1)*vv[:,:,None]*net.hh[-1,rows%N,None,:]
    return torch.where(rows[:,None]==net.idx,1.,val.flatten(1))


def ml_update(globe,u,A,net,rhs,rows=None):
    ao = A[:,net.idx]
    w,info = solve(ml_pair(globe,u,net,net.idx),ao,rhs,ml=True)
    if rows is not None:
        assert torch.is_grad_enabled() and len(rows)==4096
    def tile(i):
        cross = ml_pair(globe,u,net,i)*((A[:,i].T@ao)/(len(A)-1))
        return cross@w
    out = tile(rows) if rows is not None else torch.cat([tile(i) for i in globe.all.split(N//2)])
    return (out[:,0] if rhs.ndim==1 else out),info


def eigenvalues(lam,obs):
    lam,obs = lam.double(),obs.double()
    def minimum(m):
        return torch.linalg.eigvalsh(.5*(m+m.T))[0].item()
    return dict(lambda_min=minimum(lam),schur_min=minimum(lam*((obs.T@obs)/(len(obs)-1))),
                diag_error=(lam.diag()-1).abs().max().item())


