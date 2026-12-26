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
