import math
import torch
from .io_utils import atomic_save_torch
W=240

def cached_dynamics(path,tag,compute):
    if path.exists():
        d=torch.load(path,map_location="cpu",weights_only=True)
        if d["tag"]==tag:
            return d["stats"]
    stats={k:v.cpu() for k,v in compute().items()}
    atomic_save_torch(dict(tag=tag,stats=stats),path)
    return stats

def physical_features(xb,ens,*,legacy=False):
    psi,q=xb[:,0],xb[:,1]
    n=psi.shape[-1]
    fft=torch.fft.fft2 if legacy else torch.fft.rfft2
    inv=torch.fft.ifft2 if legacy else torch.fft.irfft2
    ph,qh=fft(psi),fft(q)
    k=torch.fft.fftfreq(n,d=1/n,device=psi.device)
    ky,kx=torch.meshgrid(k,k[:ph.size(-1)],indexing='ij')
    zeta=inv(-(kx.square()+ky.square())*ph).real
    if not legacy:
        kx=kx.masked_fill(kx.abs()==n//2,0)
        ky=ky.masked_fill(ky.abs()==n//2,0)
    u,v=-inv(1j*ky*ph).real,inv(1j*kx*ph).real
    qx,qy=inv(1j*kx*qh).real,inv(1j*ky*qh).real
    qs = torch.exp(0.65 * torch.clamp(psi / 0.6, -2, 2))
    es = ens.std(dim=1, unbiased=False)
    return torch.stack((psi, q, u, v, zeta, qx, qy, q - qs, es[:, 0], es[:, 1]), 1)


def dynamics(xb, globe):
    phi = globe.lat.float()
    cos = phi.cos()[:,None]
    safe=cos.clamp_min(.025)
    dx = 6371000.*safe*(globe.lon[1]-globe.lon[0]).float()
    def east(x):
        return (x.roll(-1,-1)-x.roll(1,-1))/(2*dx)
    def north(x):
        return torch.gradient(x,spacing=(phi,),dim=(-2,),edge_order=2)[0]/6371000.
    u, v = xb[:,2], xb[:,3]
    vort = east(v)-north(u*cos)/safe
    t = xb[:,1,2]
    front = torch.hypot(east(t),north(t))
    shear = torch.hypot(u[:,0]-u[:,2],v[:,0]-v[:,2])
    return torch.stack((vort[:,0],vort[:,2],front,shear),1).masked_fill(cos.abs()<1e-4,0.)


def features(xb, ens, globe, stats):
    x = ((xb-stats['mean'])/stats['std']).flatten(1,2)
    s = ens.std(1,unbiased=False).flatten(1,2)
    relative = (s/((s*globe.area[:,None]).mean((-2,-1),keepdim=True)+1e-8)).clip(.01,100).log()
    phi = globe.lat.float()
    geo = torch.stack((phi.sin(),phi.cos()))[None,:,:,None].expand(len(xb),-1,-1,64)
    dyn = (dynamics(xb,globe)-stats['dyn_mean'])/stats['dyn_std'].clamp_min(1e-6)
    return torch.cat((x,relative,geo,dyn),1)


def features_v2(xb,ens,globe,stats):
    x = features(xb,ens,globe,stats)
    return torch.cat((x,torch.full_like(x[:,:1],1/math.sqrt(ens.shape[1]))),1)


def dynamics_hires(xb,globe):
    phi = globe.lat.float()
    cos = phi.cos()[:,None]
    poles = cos.abs()<1e-4
    safe = cos.clamp_min(.025)
    dx = 6371000.*safe*(globe.lon[1]-globe.lon[0]).float()
    def east(x):
        return ((x.roll(-1,-1)-x.roll(1,-1))/(2*dx)).masked_fill(poles,0.)
    def north(x):
        return torch.gradient(x,spacing=(phi,),dim=(-2,),edge_order=2)[0]/6371000.
    u,v,t = xb[:,2],xb[:,3],xb[:,1,2]
    vort = (east(v)-north(u*cos)/safe).masked_fill(poles,0.)
    tx,ty = east(t),north(t)
    extra = torch.stack((tx,ty,torch.hypot(tx,ty),u[:,0]-u[:,2],v[:,0]-v[:,2]),1)
    result = torch.cat((vort,extra),1).masked_fill(poles,0.)
    assert torch.isfinite(result).all()
    return result


def features_hires(xb,ens,globe,stats):
    x = ((xb-stats['mean'])/stats['std']).flatten(1,2)
    es = ens.std(1,unbiased=False).flatten(1,2)
    rel = (es/(es*globe.area[:,None]).mean((-2,-1),keepdim=True).clamp_min(1e-12)).clip(.01,100).log()
    phi = globe.lat.float()
    geo = torch.stack((phi.sin(),phi.cos()))[None,:,:,None].expand(len(xb),-1,-1,W)
    dyn = (dynamics_hires(xb,globe)-stats['dyn_mean'])/stats['dyn_std'].clamp_min(1e-6)
    dyn[:,:,[0,-1],:] = 0
    return torch.cat((x,rel,geo,dyn,torch.full_like(x[:,:1],1/math.sqrt(ens.size(1)))),1)



def dynamics13(x,g):
    z,t,u,v,_ = x.unbind(1)
    cos = g.lat.float().cos()[:,None]
    dx = 6371000.*cos*(g.lon[1]-g.lon[0]).float()
    def east(f):
        return (f.roll(-1,-1)-f.roll(1,-1))/(2*dx)
    def north(f):
        return torch.gradient(f,spacing=(g.lat.float(),),dim=(-2,),edge_order=2)[0]/6371000.
    def vertical(f):
        return torch.gradient(f,spacing=(g.p.float(),),dim=(1,),edge_order=1)[0]
    return torch.stack([east(v)-north(u*cos)/cos,torch.hypot(u,v),
                        torch.hypot(east(t),north(t)),torch.hypot(east(z),north(z)),
                        vertical(u),vertical(v),vertical(t)],1)


def features13(xb,e,g,stats,no_shear):
    x = (xb-stats['mean'])/stats['std']
    spread = e.std(0,unbiased=False)
    rel = spread/(spread*g.area[:,None]).mean((-2,-1),keepdim=True).clamp_min(1e-30)
    dyn = (dynamics13(xb[None],g)[0]-stats['dyn_mean'])/stats['dyn_std']
    if no_shear:
        dyn[4:7].zero_()
    phi = g.lat.float()
    geom = torch.stack([a.expand(13,32,64) for a in
                        [(g.p.float()-math.log(500))[:,None,None],phi.sin()[:,None],
                         phi.cos()[:,None],x.new_tensor(1/math.sqrt(len(e)))]])
    return torch.cat((x,rel.clamp(.01,100).log(),dyn,geom),0)[None]
