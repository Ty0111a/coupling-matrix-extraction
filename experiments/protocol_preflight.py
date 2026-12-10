"""Preflight and short calibration outside the test sample."""
import time
import numpy as np
from pipeline import forward, data
from pipeline.protocol_objective import Objective
from tools.build_cache import parse_file
import case02_reference as ref


def run_checks(files, stats_path, deadline):
    stats=np.load(stats_path)
    lo=stats['target_lo'].astype(float);hi=stats['target_hi'].astype(float)
    if np.any(~np.isfinite(lo)) or np.any(~np.isfinite(hi)) or np.any(hi<=lo) or lo[-1]<=0:
        raise ValueError('Invalid model bounds')
    results=[]
    for path in files:
        if time.monotonic()>=deadline:
            raise TimeoutError('Preflight deadline')
        raw,f,_,_,_=parse_file((str(path),False))
        grid=stats['f_hz']
        if f[0]>grid[0]+1e-3 or f[-1]<grid[-1]-1e-3 or np.any(np.diff(f)<=0):
            raise ValueError('Frequency grid does not cover model input')
        z=np.zeros(30);x=lo+(z+1)*(hi-lo)/2
        t=time.monotonic()
        s,b,a=forward.forward(x[None],forward.omega_of(f))
        m=data.m29_to_m14(x[None,:29])[0]
        ref_s=ref.forward_s(f,m,float(x[-1]))[:,[0,1,1],[0,0,1]]
        error=float(np.max(np.abs(s[0]-ref_s)))
        if error>1e-9:
            raise ValueError(f'Forward mismatch: {error}')
        obs=data.s6_to_s2p(raw[None])[0,:,[0,1,1],[0,0,1]].T
        obj=Objective(f,obs,lo,hi,4,deadline)
        z2=np.full(30,.01)
        obj.value_grad(z);obj.value_grad(z2)
        results.append({'file':str(path),'frequencies':len(f),'forward_max_error':error,
                        'forward_calls':obj.calls,'jacobian_calls':obj.jac_calls,
                        'forward_seconds':obj.forward_seconds,'jacobian_seconds':obj.jac_seconds,
                        'total_seconds':time.monotonic()-t,
                        'reference_validation_calls':1,'validation_forward_calls':1})
    return results
