"""Resume the previous benchmark with independent seeds under a 100-minute cap."""
import os
from pipeline import _threads  # noqa: F401
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from pipeline.protocol_worker import atomic_json

ROOT=Path(__file__).resolve().parents[1]
METHODS=('trf','lbfgsb','lsrtde')
SEEDS=(1001,1002,1003,1004)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()

def select(manifest):
    rng=np.random.default_rng(20261211)
    s=sorted((x for x in manifest['selected'] if x['dataset']=='synthetic'),key=lambda x:x['file'])
    e=manifest['selected']; groups=[]
    if len(s)<16:
        raise ValueError('Not enough previous synthetic filters')
    syn=[s[i] for i in rng.choice(len(s),16,replace=False)]
    extras=set(rng.choice(6,4,replace=False).tolist())
    em=[]
    for i in range(6):
        x=sorted((v for v in e if v['dataset']=='em' and v['group']==f'N{i}'),key=lambda v:v['file'])
        if len(x)!=2:
            raise ValueError(f'Expected two previous filters in N{i}')
        groups.append([x[j] for j in rng.choice(len(x),1+(i in extras),replace=False)])
    for idx in range(2):
        for group in groups:
            if idx<len(group):
                em.append(group[idx])
    return syn,em

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--previous',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=12,choices=range(1,21));args=ap.parse_args()
    begin=time.monotonic();start_utc=datetime.now(timezone.utc).isoformat();end=begin+6000;deadline=end-90
    previous=args.previous.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    old=json.loads((previous/'manifest.json').read_text(encoding='utf-8'));syn,em=select(old)
    old_worker=sha(ROOT/'pipeline/protocol_worker.py'); intervention=json.loads((previous/'intervention.json').read_text(encoding='utf-8'))
    if old_worker!=intervention['after_sha256']:
        raise ValueError('Worker differs from the previous documented IO fix')
    for name in ('pipeline\\forward.py','pipeline\\protocol_objective.py','optimizers\\LSRTDE.py'):
        if sha(ROOT/name)!=old['source_hashes'][name]:
            raise ValueError(f'Numerical code changed: {name}')
    run=Path(old['run'])
    for name,h in old['artifacts'].items():
        if sha(run/name)!=h:
            raise ValueError(f'Weights changed: {name}')
    for item in syn+em:
        if sha(item['file'])!=item['sha256']:
            raise ValueError(f'Input changed: {item["file"]}')
    prev={}
    for p in (previous/'jobs').glob('*.json'):
        if p.name.endswith('.task.json'):
            continue
        x=json.loads(p.read_text(encoding='utf-8'))
        if x.get('status')=='completed':
            prev[(x['job']['file'],x['job']['method'])]=str(p.resolve())
    for item in syn+em:
        for method in ('regressor',*METHODS,'regressor_trf','regressor_lbfgsb'):
            if (item['file'],method) not in prev:
                raise ValueError(f'Missing previous result: {item["file"]} {method}')
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUTF8='1')
    manifest={'started_utc':start_utc,'limit_seconds':6000,'optimization_deadline_seconds':5910,
              'selection_seed':20261211,'previous':str(previous),'previous_manifest_sha256':sha(previous/'manifest.json'),
              'worker_sha256':old_worker,'artifacts':old['artifacts'],'workers':args.workers,'blas_threads_per_worker':1,
              'selection':syn+em,'original_logs':[{'file':x['file'],'method':m,'path':prev[(x['file'],m)]} for x in syn+em for m in ('regressor',*METHODS,'regressor_trf','regressor_lbfgsb')],
              'new_seeds':SEEDS,'methods':METHODS,'budgets':[5000,10000],'expected_jobs':312,'python':sys.version,'platform':platform.platform()}
    atomic_json(out/'manifest.json',manifest)
    ordered=[]
    for i in range(max(len(syn),len(em))):
        if i<len(em):
            ordered.append(em[i])
        if i<len(syn):
            ordered.append(syn[i])
    tasks=[]
    for seed in SEEDS:
        for sample in ordered:
            for method in METHODS:
                name=f"{sample['dataset']}_{sample['group']}_{sample['seed']:02}_{seed}_{method}"
                job={'dataset':sample['dataset'],'group':sample['group'],'file':sample['file'],'seed':seed,'method':method,'run':str(run),'log':str(out/'jobs'/f'{name}.json'),'deadline':deadline}
                task=out/'jobs'/f'{name}.task.json';atomic_json(task,job);tasks.append((task,job))
    active=[];finished=[];next_report=begin+300;report=None
    with (out/'controller.jsonl').open('a',encoding='utf-8',buffering=1) as log:
        def logevent(event,**kwargs):log.write(json.dumps({'event':event,'utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-begin,**kwargs},ensure_ascii=False)+'\n')
        while tasks or active:
            now=time.monotonic()
            while tasks and len(active)<args.workers and now<deadline:
                task,job=tasks.pop(0);stream=open(str(task)+'.console.log','w',encoding='utf-8')
                p=subprocess.Popen([sys.executable,'-m','experiments.protocol_worker_cli',str(task)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                active.append((p,stream,job));logevent('started',pid=p.pid,task=str(task))
                now=time.monotonic()
            for item in active[:]:
                p,stream,job=item;code=p.poll()
                if code is not None:
                    stream.close();active.remove(item);finished.append(job)
                    path=Path(job['log'])
                    try:
                        state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'job':job}
                    except (OSError,ValueError):
                        state={'job':job}
                    if state.get('status')=='running' or 'status' not in state:
                        state.update(status='failed',error=f'Worker exited with code {code} without final record');atomic_json(path,state)
                    logevent('finished',pid=p.pid,code=code,status=state.get('status'),log=str(path))
            if now>=next_report and now<deadline:
                if report is None or report.poll() is not None:
                    report=subprocess.Popen([sys.executable,'-m','experiments.seed_stability_report',str(out)],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                next_report=now+300
            if now>=end-30:
                for p,stream,job in active:
                    p.kill();p.wait();stream.close();path=Path(job['log'])
                    try:
                        state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'job':job}
                    except (OSError,ValueError):
                        state={'job':job}
                    state.update(status='timeout',error='Controller deadline');atomic_json(path,state);logevent('killed',pid=p.pid,log=str(path))
                active=[];break
            if now>=deadline and not active:
                break
            time.sleep(.2)
        for _,job in tasks:
            atomic_json(job['log'],{'job':job,'status':'not_started'})
        logevent('search_finished',finished=len(finished),not_started=len(tasks))
    if report is not None and report.poll() is None:
        report.kill()
        report.wait()
    remaining=end-time.monotonic();report_code=None
    if remaining>3:
        p=subprocess.Popen([sys.executable,'-m','experiments.seed_stability_report',str(out)],cwd=ROOT,env=env)
        try:
            report_code=p.wait(timeout=max(1,remaining-2))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            report_code='timeout'
    atomic_json(out/'series.json',{'started_utc':start_utc,'finished_utc':datetime.now(timezone.utc).isoformat(),
                                     'elapsed_seconds':time.monotonic()-begin,'planned':312,'finished_processes':len(finished),
                                     'not_started':len(tasks),'report_exit':report_code})

if __name__=='__main__':
    main()
