import torch

def gaspari(d,r):
    x = d.double()/(r.double() if torch.is_tensor(r) else r)
    a,b = x.clamp_max(1),x.clamp(1,2)
    near = 1+a*a*(-5/3+a*(5/8+a*(.5-.25*a)))
    far = 4+b*(-5+b*(5/3+b*(5/8+b*(-.5+b/12))))-2/(3*b)
    return torch.where(x<=1,near,torch.where(x<2,far,0.)).float()

gaspari_cohn = gas = gaspari

def chordal(lat,lon):
    phi,theta=torch.meshgrid(lat.double().deg2rad(),lon.double().deg2rad(),indexing='ij')
    return torch.stack((phi.cos()*theta.cos(),phi.cos()*theta.sin(),phi.sin()),-1).view(-1,3)


def torus_chordal_1d(n: int, device=None) -> torch.Tensor:
    """Return FP64 1D circle chordal distance matrix (n, n) for periodic grid size n."""
    idx = torch.arange(n, device=device, dtype=torch.float64)
    diff = (idx[:, None] - idx[None, :]).abs()
    return (float(n) / torch.pi) * torch.sin(torch.pi * diff / float(n)).abs()


def torus_chordal_kernel(n: int, radius: float, device=None) -> torch.Tensor:
    """Separable S^1 x S^1 chordal Gaspari-Cohn kernel (n^2, n^2), unconditionally PSD on T^2."""
    d1 = torus_chordal_1d(n, device=device)
    k1 = gaspari(d1, float(radius))
    ys = torch.arange(n, device=device).repeat_interleave(n)
    xs = torch.arange(n, device=device).repeat(n)
    return k1[ys[:, None], ys[None, :]] * k1[xs[:, None], xs[None, :]]
