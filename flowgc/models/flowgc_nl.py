import torch
from torch import nn
from torch.nn import functional as F
from .flowgc_3d import FlowGCNetLoc3Dv2,ML,FLOW,N
from flowgc.obs.nonlinear import unit,wind_anchor,PLUGIN,UNCON
class Nonlinear(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        self.body = FlowGCNetLoc3Dv2(ML if kind==UNCON else FLOW)
        if kind!=PLUGIN:
            # Two groups preserve the specified head widths within the 20k budget.
            self.head_spd = nn.Conv2d(96,96,1,groups=2)
            self.head_logq = nn.Conv2d(96,96,1,groups=2)
            self.head_rad = nn.Conv2d(96,64,1)
            self.alpha_nl = nn.Parameter(torch.tensor(.2))
            for layer in (self.head_spd,self.head_logq,self.head_rad):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
            assert sum(p.numel() for n,p in self.named_parameters() if not n.startswith('body.'))<20000

    def forward(self,x,xb,net):
        h = self.body.net[:-1](x)
        raw = self.body.net[-1](h).view(1,15,32,32,64)
        if self.kind!=UNCON:
            raw = F.normalize(self.body.anchor+self.body.alpha_res*raw,dim=2)
        u = raw.permute(0,1,3,4,2).reshape(5,3,N,32)
        obs = []
        for ch,sites in net.groups:
            if len(ch)==2:
                rad = net.g.weights.squeeze(-1)@u[1].flatten(1)
                anchor = rad.view(2,N,32)
                if self.kind!=UNCON:
                    anchor = unit(anchor)
                z = self.adjust(anchor,'rad',h)
            elif net.scene in (1,2):
                speed = self.adjust(wind_anchor(xb,u),'spd',h)
                q = u[4] if net.scene==1 else self.adjust(u[4],'logq',h)
                z = torch.cat((u[0],u[1],speed,q))
            else:
                z = u.flatten(0,1)[ch]
            obs.append(z[:,sites].reshape(-1,32))
        return u.reshape(-1,32),torch.cat(obs)

    def adjust(self,anchor,which,h):
        if self.kind==PLUGIN:
            return anchor
        residual = getattr(self,'head_'+which)(h).view(-1,32,N).transpose(1,2)
        z = anchor+self.alpha_nl*residual
        return z if self.kind==UNCON else unit(z)
