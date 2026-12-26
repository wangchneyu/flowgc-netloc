import torch
from .kernels import gas, gaspari, chordal
from .solvers import aggregate, tiled_delta, gram_block
N=2048
DIM=N*15
LH=(450.,900.,1800.,3600.)
LV=(.15,.30,.70,1.50)

class Globe:
    def __init__(self,lat,lon,levels,lv=LV,lh=LH,store_pairwise=True):
        self.lat,self.lon=lat.double().deg2rad(),lon.double().deg2rad()
        self.device=lat.device
        self.xyz=chordal(lat,lon)
        self.lh,self.lv=lh,lv
        self.p=levels.double().log()
        self.dv=(self.p[:,None]-self.p).abs()
        self.L=len(levels)
        self.n=len(self.xyz)
        self.area=self.lat.cos().float()
        self.area/=self.area.mean()
        self.ch=torch.arange(5*self.L,device=lat.device)
        self.all=torch.arange(5*self.L*self.n,device=lat.device)
        self.level=self.all//self.n%self.L
        self.vv=self.GC_V=torch.stack([gas(self.dv,v) for v in lv])
        if store_pairwise:
            self.dh=self.distances(slice(None))
            self.hh=self.GC_H=torch.stack([gas(self.dh,h) for h in lh])

    def distances(self,sites):
        return 6371.*torch.cdist(self.xyz,self.xyz[sites],compute_mode='donot_use_mm_for_euclid_dist')

    def active_mask(self,sites):
        return (self.distances(sites)<=1500.).any(1).view(len(self.lat),len(self.lon))

    def pair(self, u, i, j, ml=False):
        a, b = i%self.n, j%self.n
        if ml:
            x, y = u.chunk(2,-1)
            raw = .5*(x[i]@y[j].T+y[i]@x[j].T)
            val = raw.tanh()*self.GC_H[-1,a[:,None],b]*self.GC_V[-1,self.level[i,None],self.level[j]]
            return torch.where(i[:,None]==j,1.,val)
        result = 0.
        for s in range(4):
            factor = self.GC_H[s,a[:,None],b]*self.GC_V[s,self.level[i,None],self.level[j]]
            result = result + (u[i,s]@u[j,s].T)*factor
        return result

    def columns(self, u, channels, sites, ml=False):
        # Factor spatial and vertical lookup across colocated observations.
        idx = (channels[:,None]*N+sites).flatten()
        shape = (15,N,len(channels),len(sites))
        vv = self.GC_V[:,:,channels%self.L].repeat(1,5,1)[:,:,None,:,None]
        hh = self.GC_H[:,:,sites][:,None,:,None,:]
        if ml:
            x, y = u.chunk(2,-1)
            raw = (.5*(x@y[idx].T+y@x[idx].T)).tanh()
            result = (raw.view(shape)*hh[-1]*vv[-1]).view(DIM,-1)
            result[idx,torch.arange(len(idx),device=self.device)] = 1.
            return result
        result = 0.
        for s in range(4):
            gram = u[:,s] @ u[idx,s].T
            result = result + gram.view(shape)*hh[s]*vv[s]
        return result.view(DIM,-1)



Geometry=Globe

class Network:
    """List of Cartesian (channels, sites) groups, including radiance-only groups."""
    def __init__(self,g,scene,groups):
        self.g,self.scene,self.groups = g,scene,groups
        self.parts = [len(ch)*len(s) for ch,s in groups]
        self.M = sum(self.parts)
        self.loc = torch.cat([s.repeat(len(ch)) for ch,s in groups])
        self.types = torch.cat([ch.repeat_interleave(len(s)) for ch,s in groups])
        self.depth = torch.cat([p.repeat_interleave(len(s)) for p,s in self.pressures()])

        self._dist=None
        self._gc_h={}
        self._gc_v={}
        self.hoo_s={}
        self.voo_c={}
        coords=self.pressures()
        for i,(pi,si) in enumerate(coords):
            for j,(pj,sj) in enumerate(coords):
                self.hoo_s[i,j]=g.hh[:,si[:,None],sj]
                self.voo_c[i,j]=torch.stack([gas((pi[:,None]-pj).abs(),v) for v in g.lv])
        depths = torch.cat([p for p,_ in self.pressures()])
        ci = torch.cat([torch.arange(len(ch),device=s.device).repeat_interleave(len(s))+sum(len(h) for h,_ in groups[:i])
                        for i,(ch,s) in enumerate(groups)])
        self.ci,self.depths = ci,depths
        self.factors = []
        for (ch,s),(p,_) in zip(groups,self.pressures()):
            v = torch.stack([gas((g.p[:,None]-p).abs(),r) for r in g.lv])
            self.factors.append((g.hh[:,:,s],v))
        self.all_ids = torch.cat([(ch[:,None]*N+s).flatten() for ch,s in groups])

    def pressures(self):
        return [(self.g.p[ch%self.g.L],s) for ch,s in self.groups]


    @property
    def dist(self):
        if self._dist is None:
            self._dist=self.g.dh[self.loc[:,None],self.loc]
        return self._dist

    def gc(self,param):
        h,v,gamma=param
        g=self.g
        if h not in self._gc_h:
            self._gc_h[h]=[gas(g.dh[:,s],h) for _,s in self.groups]
        if v not in self._gc_v:
            self._gc_v[v]=[gas((g.p[g.ch%g.L,None]-p).abs(),v) for p,s in self.pressures()]
        parts=[]
        blocks=[]
        for (ch,s),hh,vv in zip(self.groups,self._gc_h[h],self._gc_v[v]):
            parts.append((hh,vv*torch.where(g.ch[:,None]//g.L==ch//g.L,1.,gamma)))
        if len(parts)==1 and self.g.L==13:
            hh,vv=parts[0]
            ch,s=self.groups[0]
            oo=(vv[ch][:,None,:,None]*hh[s][None,:,None,:]).reshape(self.M,self.M)
        else:
            label=self.types//g.L
            if getattr(self,'radius',None)!=h:
                self.radius=h
                self.gc_h=gas(self.dist,h)
            levels=gas((self.depths[:,None]-self.depths).abs(),v)
            oo=self.gc_h*levels[self.ci[:,None],self.ci]*torch.where(label[:,None]==label,1.,gamma)
        return oo,parts

    def obs_lam(self,o,ml=False):
        def block(i,j,x,y):
            h,v=self.hoo_s[i,j],self.voo_c[i,j]
            if ml:
                a,b=x.chunk(2,-1)
                c,d=y.chunk(2,-1)
                z=(.5*(a@d.T+b@c.T)).tanh()
                z=z.view(len(v[-1]),len(h[-1]),v.size(2),h.size(2))
                return (z*h[-1][None,:,None,:]*v[-1][:,None,:,None]).reshape(len(x),len(y))
            return gram_block(x.view(-1,4,8).transpose(0,1),y.view(-1,4,8).transpose(0,1),h,v)
        if len(self.parts)==1:
            lam=block(0,0,o,o)
        else:
            groups=o.split(self.parts)
            lam=torch.cat([torch.cat([block(i,j,x,y) for j,y in enumerate(groups)],1) for i,x in enumerate(groups)])
        if ml:
            lam.diagonal().fill_(1.)
        return lam

    def cross(self,u,o,rows,ml):
        g = self.g
        base = g.ch[rows//N]%g.L
        if ml:
            x,y = u[rows].chunk(2,-1)
            a,b = o.chunk(2,-1)
            raw = (.5*(x@b.T+y@a.T)).tanh()
            val = raw*g.hh[-1,rows[:,None]%N,self.loc]*self.vlast[base]
            return torch.where(rows[:,None]==self.all_ids,1.,val)
        prod = torch.bmm(u[rows].view(-1,4,8).transpose(0,1),o.view(-1,4,8).permute(1,2,0))
        return (prod*g.hh[:,rows[:,None]%N,self.loc]*self.vcross[:,base]).sum(0)

    @property
    def vcross(self):
        if not hasattr(self,'_vc'):
            self._vc = torch.cat([v.repeat_interleave(len(s),dim=2)
                                   for (_,v),(_,s) in zip(self.factors,self.groups)],2)
        return self._vc

    @property
    def vlast(self):
        return self.vcross[-1]


    def flow_delta(self,u,o,a,ay,w,tile=2048):
        parts=[]
        for (ch,s),(h,v),y,obs,b in zip(self.groups,self.factors,ay.split(self.parts,1),o.split(self.parts),w.split(self.parts)):
            # 13L channels are complete variable blocks only for the full network.
            full=len(ch)==5*self.g.L
            q=obs.view(-1,4,8).transpose(0,1)
            if self.g.L==13 and not full:
                m=len(ch)//5
                q=(q[...,None]*(y.T[:,:,None]*b[:,None,:]).reshape(1,len(obs),1,-1)).view(4,5,m,len(s),-1).sum(1)
                z=torch.bmm(v[:,:,:m],q.reshape(4,m,-1)).view(4,self.g.L,len(s),-1)
                parts.append((h,z.transpose(1,2).reshape(4,len(s),-1)))
            else:
                parts.append(aggregate(q,y,b,h,v,full))
        return tiled_delta(u,a,parts,self.g.L,tile)[:,0]

    def gc_delta(self,parts,a,ay,w):
        k,r = len(a),w.shape[1]
        acc = None
        for (ch,s),(h,v),y,b in zip(self.groups,parts,ay.split(self.parts,1),w.split(self.parts)):
            q = (y.T[:,:,None]*b[:,None,:]).reshape(len(ch),-1)
            q = (v@q).view(5*self.g.L,len(s),-1).transpose(0,1).reshape(len(s),-1)
            z = (h@q).view(N,5*self.g.L,k,r).transpose(0,1).reshape(-1,k,r)
            acc = z if acc is None else acc+z
        return (acc*a.T[:,:,None]).sum(1)/(k-1)

    def ml_delta(self,u,o,a,ay,w,rows):
        def part(i):
            return ((self.cross(u,o,i,True)*(a[:,i].T@ay))@w).flatten()/(len(a)-1)
        return torch.cat([part(i) for i in rows.split(2*N)])


def pair(g,u,i,ml):
    h = g.hh[:,i[:,None]%N,i%N]
    v = g.vv[:,i[:,None]//N%g.L,i//N%g.L]
    if ml:
        x,y = u[i].chunk(2,-1)
        xy = x@y.T
        val = (.5*(xy+xy.T)).tanh()*h[-1]*v[-1]
        val.diagonal().fill_(1.)
        return val
    z = u[i].reshape(-1,4,8).transpose(0,1)
    return (torch.bmm(z,z.transpose(1,2))*h*v).sum(0)



ObservationNetwork=Network
