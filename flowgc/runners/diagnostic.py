from time import perf_counter
import torch

@torch.no_grad()
def forecast_latency(solver,zeta,q,update_ms,steps=80):
    if len(zeta)!=64 or len(q)!=64:
        raise ValueError("Expected 64 ensemble members")
    if zeta.is_cuda:
        torch.cuda.synchronize(zeta.device)
    start=perf_counter()
    solver.integrate(zeta,q,steps)
    if zeta.is_cuda:
        torch.cuda.synchronize(zeta.device)
    ms=(perf_counter()-start)*1000
    return dict(forecast_ms=ms,latency_ms_update_only=update_ms,latency_ms=update_ms+ms)
