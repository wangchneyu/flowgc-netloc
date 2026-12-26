import torch
from torch.autograd import Function

class _SolveSPD(Function):
    @staticmethod
    def forward(ctx, S, rhs, L):
        w = torch.cholesky_solve(rhs,L)
        ctx.save_for_backward(L,w)
        return w

    @staticmethod
    def backward(ctx, grad):
        L,w = ctx.saved_tensors
        db = torch.cholesky_solve(grad,L)
        ds = -db@w.T
        return .5*(ds+ds.T),db,None


SolveSPD=_SolveSPD

def solve(lam,ay,rhs,ml=False,r_var=.09,defer=False):
    S=ay.T@ay/(len(ay)-1)
    if lam is not None:
        S=S*lam
    S.diagonal().add_(r_var)
    L,info=torch.linalg.cholesky_ex(S.detach())
    if ml and info.item():
        return lu_fallback(S,rhs),info
    if not ml and not defer and info.item():
        raise ArithmeticError('Non-positive definite FlowGC/GC system')
    x=_SolveSPD.apply(S,rhs,L) if S.requires_grad else torch.cholesky_solve(rhs,L)
    return x,info

def lu_fallback(S,rhs):
    for jitter in (0.,1e-7,1e-6,1e-5,1e-4):
        a=S.clone()
        a.diagonal().add_(jitter)
        x,info=torch.linalg.solve_ex(a,rhs)
        if info.item()==0 and torch.isfinite(x).all():
            return x
    raise ArithmeticError("ML solve remained singular")

@torch.no_grad()
def audit(lam,ay):
    a=lam.double()
    y=ay.double()
    schur=a*(y.T@y/(len(y)-1))
    def minimum(x):
        return torch.linalg.eigvalsh((x+x.T)*.5)[0].item()
    return dict(lambda_min=minimum(a),schur_min=minimum(schur),
                symmetry_error=(a-a.T).abs().max().item(),
                diag_error=(a.diagonal()-1).abs().max().item())

from .kernels import gaspari
N=2048
DIM=15*N

def weights(lam,ao,rhs,r_var=.09,ml=False):
    return solve(lam,ao,rhs,ml,r_var)

def gram_block(q,t,h,v):
    """Accumulate Cartesian channels × sites without a scale stack of M² entries."""
    m,n=q.shape[1],t.shape[1]
    result=None
    for x,y,hh,vv in zip(q,t,h,v):
        z=(x@y.T).view(len(vv),len(hh),vv.size(1),hh.size(1))
        z=z*vv[:,None,:,None]*hh[None,:,None,:]
        result=z if result is None else result+z
    return result.view(m,n)

def aggregate(obs,y,w,h,v,levels=None):
    scales,L,c=v.shape
    k=len(y)
    q=obs[...,None]*(y.T[:,:,None]*w[:,None,:]).reshape(1,len(obs[0]),1,-1)
    q=q.reshape(scales,c,-1)
    # Only linear channels have a common pressure basis. Never fold GC variable weights.
    if levels is not None and c>L:
        if c%L==0 and levels is True:
            q=q.view(scales,-1,L,q.size(-1)).sum(1)
            v=v[:,:,:L]
    q=torch.bmm(v,q).view(scales,L,h.size(-1),-1)
    return h,q.transpose(1,2).reshape(scales,h.size(-1),-1)

def tiled_delta(u,a,blocks,L,tile=2048):
    k=len(a)
    scales,n,_=blocks[0][0].shape
    r=blocks[0][1].size(-1)//(L*k)
    rank=u.numel()//(5*L*n*scales)
    r//=rank
    U=u.reshape(5,L,n,scales*rank)
    X=a.T.reshape(5,L,n,k)
    chunks=[]
    for start in range(0,n,tile):
        sl=slice(start,start+tile)
        q=None
        for h,v in blocks:
            z=torch.bmm(h[:,sl],v)
            q=z if q is None else q+z
        size=q.size(1)
        q=q.reshape(scales,size,L,rank,k*r).permute(2,1,0,3,4).reshape(L*size,-1,k*r)
        ux=U[:,:,sl].reshape(5,-1,scales*rank).transpose(0,1)
        z=torch.bmm(ux,q).transpose(0,1).reshape(5,L,size,k,r)
        chunks.append((z*X[:,:,sl,:,None]).sum(3))
    return torch.cat(chunks,2).reshape(-1,r)/(k-1)

def flow_obs(globe,u,ch,sites,net=None):
    n=u.size(0)//15
    idx=(ch[:,None]*n+sites).flatten()
    q=u[idx].transpose(0,1).contiguous()
    h=net.hh_oo if net is not None else globe.GC_H[:,sites[:,None],sites]
    v=globe.GC_V[:,ch[:,None]%3,ch%3]
    return idx,q,gram_block(q,q,h,v)

def fast_flowgc_update(globe,u,A,ch,sites,rhs,r_var=.09,record=None,*,net=None,tile=2048,defer=False):
    idx,q,lam=flow_obs(globe,u,ch,sites,net)
    ao=A[:,idx]
    if record is not None:
        record.append(lam)
    w,info=solve(lam,ao,rhs.reshape(len(idx),-1),r_var=r_var,defer=defer)
    h=net.hh if net is not None else globe.GC_H[:,:,sites]
    def contract(b):
        values=q[...,None]*(ao.T[:,:,None]*b[:,None,:]).reshape(1,len(idx),1,-1)
        staged=values.reshape(len(q),len(ch),-1)
        compact=staged.new_zeros(len(q),3,staged.size(-1)).index_add_(1,ch%3,staged)
        z=torch.bmm(globe.GC_V,compact).view(len(q),3,len(sites),-1)
        parts=[(h,z.transpose(1,2).reshape(len(q),len(sites),-1))]
        return tiled_delta(u,A,parts,3,tile)
    out=torch.cat([contract(b) for b in w.split(max(1,32//len(A)),1)],1)
    return (out[:,0] if rhs.ndim==1 else out),info

def gc_factors(globe,ch,sites,params):
    h,v,gamma = params
    dev = ch.device
    cv = (1-gamma)*torch.eye(5,device=dev)+gamma*torch.ones(5,5,device=dev)
    full = torch.arange(15,device=dev)
    vertical = gaspari(globe.dv,v)[full[:,None]%3,ch%3]*cv[full[:,None]//3,ch//3]
    horizontal = gaspari(globe.dh[:,sites],h)
    lam = (vertical[ch][:,None,:,None]*horizontal[sites][None,:,None,:]).reshape(len(ch)*len(sites),-1)
    return lam,vertical,horizontal


def fast_gc_update(globe,A,ch,sites,rhs,params,r_var=.09,factors=None,record=None):
    lam,v,h = gc_factors(globe,ch,sites,params) if factors is None else factors
    idx = (ch[:,None]*N+sites).flatten()
    ao = A[:,idx]
    if record is not None:
        record.append(lam)
    w,info = weights(lam,ao,rhs.reshape(len(idx),-1),r_var)
    k,r = len(A),w.size(1)
    q = (ao.T[:,:,None]*w[:,None,:]).reshape(len(ch),-1)
    qv = (v@q).view(15,len(sites),-1).transpose(0,1).reshape(len(sites),-1)
    qh = (h@qv).view(N,15,k,r).transpose(0,1).reshape(DIM,k,r)
    out = (qh*A.T[:,:,None]).sum(1)/(k-1)
    return (out[:,0] if rhs.ndim==1 else out),info


def ml_update(globe,u,A,ch,sites,rhs,record=None):
    idx = (ch[:,None]*N+sites).flatten()
    ao = A[:,idx]
    lam = globe.pair(u,idx,idx,True)
    if record is not None:
        record.append(lam)
    w,info = weights(lam,ao,rhs.reshape(len(idx),-1),ml=True)
    # tanh of a bilinear form does not factor; use exact tiles, never D x M.
    def tile(rows):
        cross = globe.pair(u,rows,idx,True)*((A[:,rows].T@ao)/(len(A)-1))
        return cross@w
    out = torch.cat([tile(rows) for rows in globe.all.split(2*N)])
    return (out[:,0] if rhs.ndim==1 else out),info


def eigenvalues(lam,obs):
    lam,obs = lam.double(),obs.double()
    mat = torch.stack((lam,lam*((obs.T@obs)/(len(obs)-1))))
    mins = torch.linalg.eigvalsh(.5*(mat+mat.mT))[:,0]
    assert torch.isfinite(mins).all()
    return dict(lambda_min=mins[0].item(),schur_min=mins[1].item(),diag_error=(lam.diag()-1).abs().max().item())
