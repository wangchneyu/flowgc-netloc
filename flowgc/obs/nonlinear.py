import torch
import torch.nn.functional as F
from flowgc.geometry import Network,N
LV = (.15,.30,.70,1.50)
SCENES = ('NL1_WindSpeed_VectorRecovery','NL2_WindSpeed_LogQ_Combined','NL3_SatRadiance_Column')
FLOW_NL = 'FlowGC_3D_NL'
UNCON = 'Unconstrained_ML_3D_NL'
PLUGIN = 'FlowGC_ZeroShot_Plugin'


def unit(x):
    return F.normalize(x,dim=-1,eps=1e-12)


def wind_anchor(xb,u):
    a,b = xb[2:4].reshape(2,3,N,1).unbind()
    speed = (a.square()+b.square()+.25).sqrt()
    wind = (a*u[2]+b*u[3])/speed
    fallback = .5*(u[2]+u[3])
    fallback = torch.where(fallback.norm(dim=-1,keepdim=True)>1e-8,fallback,u[2])
    return unit(torch.where(wind.norm(dim=-1,keepdim=True)>1e-8,wind,fallback))


def operators(x,weights,beta,qref):
    x = x.flatten(-2)
    z,t,u,v,q = x.unbind(-3)
    spd = (u.square()+v.square()+.25).sqrt()
    logq = (q.clamp_min(1e-6)+5e-4).log()
    rad = (weights*t.unsqueeze(-3)*torch.exp(-beta*(q.clamp_min(0)/qref).unsqueeze(-3))).sum(-2)
    return torch.cat((x.flatten(-3,-2),spd,logq,rad),-2)


class NLNetwork(Network):
    def __init__(self,g,scene,sites,sat):
        dev = sites.device
        codes = [list(range(15)),[0,1,2,3,4,5,15,16,17,12,13,14],
                 [0,1,2,3,4,5,15,16,17,18,19,20],[0,1,6,7,9,10]]
        groups = [(torch.tensor(codes[scene],device=dev),sites)]
        if scene==3:
            groups.append((torch.tensor([21,22],device=dev),sat))
        super().__init__(g,scene,groups)
        self.scale = g.sigma[self.types]
        assert self.M==[2400,1920,1920,1440][scene]

    def pressures(self):
        return [(self.g.p[ch%3] if i==0 else self.g.peff,s) for i,(ch,s) in enumerate(self.groups)]

    def observe(self,x):
        g=self.g
        flat=x.flatten(-2)
        ch,sites=self.groups[0]
        data=flat.index_select(-1,sites)
        if self.scene in (1,2):
            z,t,u,v,q=data.unbind(-3)
            humidity=q if self.scene==1 else (q.clamp_min(1e-6)+5e-4).log()
            out=torch.cat([z,t,(u.square()+v.square()+.25).sqrt(),humidity],-2)
        else:
            out=data.flatten(-3,-2).index_select(-2,ch)
        out=out.flatten(-2)
        if self.scene==3:
            sat=flat.index_select(-1,self.groups[1][1])
            t,q=sat[...,1,:,:],sat[...,4,:,:]
            rad=(g.weights*t.unsqueeze(-3)*torch.exp(-g.beta*(q.clamp_min(0)/g.qref).unsqueeze(-3))).sum(-2)
            out=torch.cat([out,rad.flatten(-2)],-1)
        return out/self.scale
