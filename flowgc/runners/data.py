import torch,numpy as np
from ..io_utils import save as _save
from ..features import cached_dynamics
from ..kernels import gaspari

def save(obj,path):
    _save(path,obj)

STATION_HASH=SHA='5f1545af3777836609732f2eadda6ae9f92a20e5d1514c06c97f6465ca12cdcd'
VARS=['geopotential','temperature','u_component_of_wind','v_component_of_wind','specific_humidity']
SCENES=('IGRA_Real_Network','IGRA_NoMoisture_CrossVar','UpperAir_500_to_850_Tilt')
GC,PLAIN,RAW='GC_3D_Separable_CrossTuned','GC_3D_Separable_Tuned','Raw_EnKF'
KS=(5,8,10,15,25,50)
N=2048
DIM=N*15
def check(d):
    assert d['lead_hours']==72 and d['lead_index']==12
    assert d['levels_hpa'].tolist()==[500,700,850] and d['variables']==VARS
    assert d['igra']['sha256']==STATION_HASH and d['igra_mask'].sum()==526
    for split,n,k in [('train',364,24),('val',89,50),('test',182,50)]:
        assert d['ens_'+split].shape==(n,k,5,3,32,64) and d['era5_'+split].shape==(n,5,3,32,64)
        assert all(torch.isfinite(b).all() for b in d['ens_'+split].split(8))
        assert torch.isfinite(d['era5_'+split]).all()
    assert d['valid_train'][-1]<d['init_val'][0] and d['valid_val'][-1]<d['init_test'][0]
    assert (d['err_std']>0).all() and torch.equal(d['obs_std'],.30*d['err_std'])

def preload(d,device):
    if device.type=='cuda':
        for key in d:
            if key.startswith(('ens_','era5_')):
                d[key]=d[key].pin_memory()
    return d

def stats3(dataset,globe,device,fn,path,tag):
    def compute():
        if torch.is_tensor(dataset):
            blocks=dataset.split(8)
        else:
            blocks=(x[None] for x in dataset)
        dyn=torch.cat([fn(batch.to(device).float().mean(1),globe) for batch in blocks])
        return dict(dyn_mean=dyn.mean((0,2,3),keepdim=True),dyn_std=dyn.std((0,2,3),keepdim=True))
    return {k:v.to(device) for k,v in cached_dynamics(path,tag,compute).items()}

class Network:
    def __init__(self,sites,scene):
        self.sites=sites
        self.ch=torch.tensor([i for i in range(15) if (scene!=1 or i<12) and (scene!=2 or i%3!=2)],device=sites.device)
        self.idx=(self.ch[:,None]*N+sites).flatten()
        self.pos=torch.arange(len(self.idx),device=sites.device)

def anomalies(e,scale):
    return ((e-e.mean(0))/scale).reshape(len(e),DIM)

def innovation(xb,y,net,scale):
    return (y-xb.flatten()[net.idx])/scale.view(15)[net.idx//N]

def covariance(a,net):
    return a.T@a[:,net.idx]/(len(a)-1)

def dense_solve(cross,net,rhs):
    mat=cross.index_select(0,net.idx)
    mat.diagonal().add_(.09)
    return cross@torch.linalg.solve(mat,rhs)

def gc_columns(globe,net,params):
    h,v,gamma=params
    ch=torch.arange(15,device=net.ch.device)
    horizontal=gaspari(globe.dh[:,net.sites],h)
    vertical=gaspari(globe.dv,v)[ch[:,None]%3,net.ch%3]
    vertical*=torch.where(ch[:,None]//3==net.ch//3,1.,gamma)
    return (vertical[:,None,:,None]*horizontal[None,:,None,:]).view(DIM,-1)
