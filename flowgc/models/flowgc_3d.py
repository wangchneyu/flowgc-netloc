import math
import torch
import torch.nn.functional as F
from torch import nn

N = 2048
DIM = 15*N
LH = (900., 1800., 3200., 5500.)
LV = (.25, .50, 1., 2.)
FLOW = 'FlowGC_NetLoc_3D'
ML = 'Unconstrained_ML_3D'
ABLATIONS = ('w_o_FlowContext', 'w_o_3D_NonSeparable', 'w_o_CrossVarDecouple')
def sphere_pad(x,pad=1):
    return F.pad(F.pad(x,(pad,pad,0,0),mode='circular'),(0,0,pad,pad),mode='replicate')


class SphereBlock(nn.Sequential):
    def __init__(self, cin):
        super().__init__(nn.Conv2d(cin,96,3),nn.GroupNorm(8,96),nn.SiLU())

    def forward(self,x):
        return super().forward(sphere_pad(x))


class FlowGCNetLoc3D(nn.Module):
    def __init__(self, kind=FLOW):
        super().__init__()
        self.kind = kind
        if kind != 'w_o_FlowContext':
            self.net = nn.Sequential(*(SphereBlock(c) for c in (36,96,96,96)),nn.Conv2d(96,480,1))
        if kind != ML:
            anchor = torch.zeros(15,4,8)
            anchor[:,:,0] = torch.tensor([.1,.7,.7,.1])
            self.anchor = nn.Parameter(anchor.reshape(1,15,32,1,1))
            if hasattr(self,'net'):
                self.alpha_res = nn.Parameter(torch.tensor(.2))
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        b = len(x)
        if hasattr(self,'net'):
            res = self.net(x).view(b,15,32,32,64)
            if self.kind == ML:
                return res
            raw = self.anchor+self.alpha_res*res
        else:
            raw = self.anchor.expand(b,-1,-1,32,64)
        if self.kind in ABLATIONS[1:]:
            dim = 2 if self.kind == ABLATIONS[1] else 1
            raw = raw.reshape(b,5,3,32,32,64).mean(dim,keepdim=True).expand(-1,5,3,-1,-1,-1).flatten(1,2)
        return F.normalize(raw,dim=2,eps=1e-8)

    def embed(self,x):
        assert len(x)==1
        u = self(x)[0].permute(0,2,3,1).reshape(DIM,32)
        return u if self.kind == ML else u.view(DIM,4,8)

class FlowGCNetLoc3Dv2(FlowGCNetLoc3D):
    # Reuse the v1 normalization, ablation sharing rules and output layout.
    def __init__(self,kind=FLOW):
        nn.Module.__init__(self)
        assert kind in (FLOW,ML,*ABLATIONS)
        self.kind = kind
        if kind!=ABLATIONS[0]:
            self.net = nn.Sequential(*(SphereBlock(c) for c in (37,96,96,96)),nn.Conv2d(96,480,1))
        if kind!=ML:
            w = torch.tensor([.25,.80,.50,.15])
            anchor = torch.zeros(5,3,4,8)
            anchor[...,0] = .5*w
            for v in range(5):
                anchor[v,:,:,1+v] = math.sqrt(.75)*w
            self.anchor = nn.Parameter(anchor.view(1,15,32,1,1))
            if hasattr(self,'net'):
                self.alpha_res = nn.Parameter(torch.tensor(.2))
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)


def sample_sites(igra,area,n,mixed,g):
    m = round(.7*n) if mixed else n
    selected = igra[torch.randperm(len(igra),device=igra.device,generator=g)[:m]]
    if mixed:
        weights = area.repeat_interleave(64)
        weights[selected] = 0
        extra = torch.multinomial(weights,n-m,replacement=False,generator=g)
        selected = torch.cat((selected,extra))
    return selected


class FlexFlowGC3D(nn.Module):
    def __init__(self, S: int, r_s: int, gamma_0: float, w_s: tuple[float, ...]):
        super().__init__()
        self.S = S
        self.r_s = r_s
        self.d_emb = S * r_s
        self.gamma_0 = gamma_0
        self.net = nn.Sequential(*(SphereBlock(c) for c in (37, 96, 96, 96)), nn.Conv2d(96, 15 * self.d_emb, 1))
        w = torch.tensor(w_s, dtype=torch.float32)
        anchor = torch.zeros(5, 3, S, r_s, dtype=torch.float32)
        if r_s >= 6:
            # Exact semi-orthogonal equicorrelation block: same=1.0, cross=gamma_0 after unit norm
            anchor[..., 0] = math.sqrt(gamma_0) * w
            for v in range(5):
                anchor[v, :, :, 1 + v] = math.sqrt(max(0.0, 1.0 - gamma_0)) * w
        else:
            # Rank-r_s best PSD spectral factor of C = (1 - gamma_0) I_5 + gamma_0 11^T, row-normalized
            C = (1.0 - gamma_0) * torch.eye(5) + gamma_0 * torch.ones(5, 5)
            vals, vecs = torch.linalg.eigh(C)
            B = vecs[:, -r_s:] * vals[-r_s:].clamp_min(0.0).sqrt()[None, :]
            B = F.normalize(B, dim=-1, eps=1e-8)
            anchor = (B[:, None, None, :] * w[None, None, :, None]).expand(5, 3, S, r_s).contiguous()
        self.anchor = nn.Parameter(anchor.view(1, 15, self.d_emb, 1, 1))
        self.alpha_res = nn.Parameter(torch.tensor(0.2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = len(x)
        res = self.net(x).view(b, 15, self.d_emb, 32, 64)
        raw = self.anchor + self.alpha_res * res
        return F.normalize(raw, dim=2, eps=1e-8)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        assert len(x) == 1
        return self(x)[0].permute(0, 2, 3, 1).reshape(DIM, self.S, self.r_s)


from flowgc.highres import FlowGCNetLoc3DHiRes
