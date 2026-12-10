"""Reproduce selected same-start local solves and independently count work."""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import least_squares, minimize
from . import data, evaluate, forward
from .protocol_objective import Objective, StopSearch
from tools.build_cache import parse_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--combined',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    m=json.loads((a.combined/'manifest.json').read_text(encoding='utf-8'));links={}
    for link in m['original_logs']:
        if link['method'] in ('regressor_trf','regressor_lbfgsb'):
            links.setdefault(link['file'],{})[link['method']]=link['path']
    chosen=[]
    for dataset in ('synthetic','em'):
        subset=[x for x in m['selection'] if x['dataset']==dataset]
        for sample in subset[:(2 if dataset=='synthetic' else 1)]:chosen.append(sample)
    results=[];real_forward=forward.forward;real_jac=forward.jacobian
    for sample in chosen:
        original={key:json.loads(Path(path).read_text(encoding='utf-8')) for key,path in links[sample['file']].items()}
        trf=original['regressor_trf'];lb=original['regressor_lbfgsb']
        z=np.asarray(trf['prediction_projected_z'],dtype=float)
        if not np.array_equal(z,np.asarray(lb['prediction_projected_z'])):raise ValueError('Different starting points')
        raw,freq,*_=parse_file((sample['file'],False));target=data.s6_to_s2p(raw[None])[0,:,[0,1,1],[0,0,1]].T
        _,stats,_,_=evaluate.load_run(Path(trf['job']['run']));lo=stats['target_lo'].astype(float);hi=stats['target_hi'].astype(float)
        obj=Objective(freq,target,lo,hi,200,time.monotonic()+3600);value,gradient=obj.value_grad(z);h=1e-5;fd=[]
        for j in range(30):
            d=np.zeros(30);d[j]=h;fd.append((obj.scalar(z+d)-obj.scalar(z-d))/(2*h))
        fd=np.asarray(fd);err=float(np.linalg.norm(gradient-fd)/max(np.linalg.norm(fd),1e-15))
        audit={'dataset':sample['dataset'],'file':sample['file'],'same_x0':True,
               'gradient_check':{'step':h,'relative_error':err,'audit_forward_calls':obj.calls,'audit_jacobian_calls':obj.jac_calls},'methods':{}}
        for method in ('regressor_trf','regressor_lbfgsb'):
            counts={'forward':0,'jacobian':0};iteration=[]
            def fwd(*args,**kw):counts['forward']+=1;return real_forward(*args,**kw)
            def jac(*args,**kw):counts['jacobian']+=1;return real_jac(*args,**kw)
            forward.forward=fwd;forward.jacobian=jac
            obj=Objective(freq,target,lo,hi,10000,time.monotonic()+3600)
            start=time.monotonic();res=None;status='finished'
            try:
                if method=='regressor_trf':
                    res=least_squares(obj.residual,z,jac=obj.jacobian,method='trf',bounds=(-1,1),ftol=1e-10,xtol=1e-10,gtol=1e-10,max_nfev=10000)
                else:
                    res=minimize(obj.value_grad,z,method='L-BFGS-B',jac=True,bounds=[(-1,1)]*30,options={'ftol':1e-12,'gtol':1e-8,'maxls':30,'maxiter':10000},callback=lambda _:iteration.append([obj.calls,obj.best_loss]))
            except StopSearch as exc:
                status=str(exc)
            finally:
                elapsed=time.monotonic()-start;forward.forward=real_forward;forward.jacobian=real_jac
            old=original[method];record={'status':status,'instrumented':counts,'forward_calls':obj.calls,'jacobian_calls':obj.jac_calls,'requests':obj.requests,'cache_hits':obj.cache_hits,
                'elapsed_seconds':elapsed,'forward_seconds':obj.forward_seconds,'jacobian_seconds':obj.jac_seconds,'best_rmse':float(np.sqrt(obj.best_loss/(3*len(freq)))),
                'original_forward_calls':old['forward_calls'],'original_jacobian_calls':old['jacobian_calls'],'original_rmse':old['snapshots']['10000']['metrics']['complex_rmse'],
                'scipy_status':int(res.status) if res is not None else None,'scipy_success':bool(res.success) if res is not None else None,
                'scipy_message':str(res.message) if res is not None else None,'scipy_nfev':int(res.nfev) if res is not None else None,
                'scipy_njev':int(res.njev) if res is not None and res.njev is not None else None,
                'scipy_nit':int(res.nit) if res is not None and hasattr(res,'nit') else None,
                'scipy_optimality':float(res.optimality) if res is not None and hasattr(res,'optimality') else None,
                'accepted_iterations':iteration}
            if counts['forward']!=obj.calls or counts['jacobian']!=obj.jac_calls:raise ValueError('Counter mismatch')
            audit['methods'][method]=record
            print(json.dumps({'sample':Path(sample['file']).name,'method':method,'calls':obj.calls,'jac':obj.jac_calls,'original_calls':old['forward_calls'],'nit':record['scipy_nit'],'reason':record['scipy_message'],'elapsed':elapsed},ensure_ascii=False),flush=True)
        results.append(audit);(out/'audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'samples':len(results),'output':str(out)},ensure_ascii=False))


if __name__=='__main__':main()
