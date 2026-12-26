import numpy as np
import torch
from scipy.stats import wilcoxon
SEED=2026
def compare(left,right,field):
    a,b = (np.asarray(row['daily'][field]) for row in (left,right))
    diff = b-a
    means = np.random.default_rng(SEED).choice(diff,(10000,len(a))).mean(1)
    return dict(field=field,flow=left[field],reference=right[field],wins=int((diff>0).sum()),
                daily_difference=float(diff.mean()),relative_daily_pct=float(100*diff.mean()/b.mean()),
                relative_pct=100*(1-left[field]/right[field]),
                wilcoxon_p=float(wilcoxon(diff,alternative='two-sided').pvalue) if diff.any() else 1.,
                bootstrap_ci95=np.percentile(means,[2.5,97.5]).tolist())


def nrmse(pred,target,scale,area):
    error=((pred-target).double()/scale).square()
    w=area.reshape(-1,1) if area.ndim==1 else area
    return (error*w/w.mean()).mean().sqrt()

def zonal_highk_ratio(pred,truth,k_min=16,area=None):
    def energy(x):
        power=torch.fft.rfft(x,dim=-1)[...,k_min:].abs().square()
        if area is not None:
            power=power*area.reshape(-1,1)
        return power.mean()
    return energy(pred)/energy(truth).clamp_min(1e-30)

def block_bootstrap(differences,block=7,count=10000,seed=2026):
    x=np.asarray(differences)
    if not len(x) or block<1:
        raise ValueError("Empty sample or invalid block size")
    rng=np.random.default_rng(seed)
    starts=rng.integers(len(x),size=(count,(len(x)+block-1)//block))
    idx=(starts[...,None]+np.arange(block)).reshape(count,-1)[:,:len(x)]%len(x)
    return np.quantile(x[idx].mean(1),[.025,.975])

def adjust_p(values,method="holm"):
    p=np.asarray(values,dtype=float)
    order=p.argsort()
    q=p[order]
    if method=="holm":
        q=np.maximum.accumulate(q*np.arange(len(q),0,-1))
    elif method=="bh":
        q=np.minimum.accumulate((q*len(q)/np.arange(1,len(q)+1))[::-1])[::-1]
    else:
        raise ValueError(method)
    return np.minimum(1.,q)[order.argsort()]
