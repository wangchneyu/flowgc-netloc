import torch, math
from torch import nn
from torch.nn import functional as F
from flowgc.geometry import Network,N
LV = (.25,.55,1.10,2.20)
LEVELS = [50,100,150,200,250,300,400,500,600,700,850,925,1000]
SCENES = ('Full_13L_IGRA','UpperToBL_Extrap','LowerToJet_Extrap')
FULL = 'Full_FlowGC_13L'
SHARED = 'w/o_3D_NonSeparable_13L'
NOSHEAR = 'w/o_VerticalShearFeat'
UNCON = 'Unconstrained_ML_13L'
class VerticalNetwork(Network):
    def __init__(self,g,scene,sites,scale):
        ch = g.ch
        if scene==1:
            ch = ch[ch%13<10]
        if scene==2:
            ch = ch[ch%13>=6]
        super().__init__(g,scene,[(ch,sites)])
        self.scale = scale.flatten()[self.types]
        assert self.M==[3120,2400,1680][scene]

    def observe(self,x):
        return x.flatten(-4)[...,self.all_ids]/self.scale
class Sphere3DBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.horizontal = nn.Conv3d(64,64,(1,3,3))
        self.vertical = nn.Conv3d(64,64,(3,1,1),padding=(1,0,0),padding_mode="replicate")
        self.norm = nn.GroupNorm(8,64)

    def forward(self,x):
        y = F.pad(x,(1,1,0,0,0,0),mode='circular')
        y = self.horizontal(F.pad(y,(0,0,1,1,0,0),mode='replicate'))
        y = self.vertical(y)
        return x+F.silu(self.norm(y))


class FlowGCNetLoc3D13L(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        self.body = nn.Sequential(nn.Conv3d(21,64,1),*[Sphere3DBlock() for _ in range(3)])
        self.head = nn.Conv3d(64,160,1)
        if kind!=UNCON:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            self.alpha_res = nn.Parameter(torch.tensor(.2))
            w = torch.tensor([.25,.80,.50,.15])
            z = torch.zeros(5,4,8)
            z[:,:,0] = .5*w
            for j in range(5):
                z[j,:,j+1] = math.sqrt(.75)*w
            self.anchor = nn.Parameter(z.reshape(1,5,1,1,1,32))
            u = F.normalize(z.flatten(1),dim=1)
            assert ((u@u.T)-(.75*torch.eye(5)+.25)).abs().max()<1e-6

    def forward(self,x):
        res = self.head(self.body(x)).reshape(-1,5,32,13,32,64).permute(0,1,3,4,5,2)
        if self.kind==SHARED:
            res = res.mean(dim=2,keepdim=True).expand_as(res)
        if self.kind!=UNCON:
            res = F.normalize(self.anchor+self.alpha_res*res,dim=-1)
        return res.reshape(-1,32)
