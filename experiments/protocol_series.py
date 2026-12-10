"""Run the protocol series. No work occurs on import."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Apply thread limits before importing NumPy or SciPy.
from pipeline import _threads  # noqa: F401
from pipeline.protocol_worker import atomic_json

METHODS = ('regressor','trf','lbfgsb','lsrtde','regressor_trf','regressor_lbfgsb')
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def select_files(synth, em, excluded):
    import numpy as np
    rng=np.random.default_rng(20261210)
    files=sorted(p for p in synth.glob('*.s2p') if p.name not in excluded)
    if len(files)<30:
        raise ValueError('Synthetic test requires 30 non-pilot files')
    chosen=[files[i] for i in rng.choice(len(files),30,replace=False)]
    groups=[]
    for i in range(6):
        dirs=sorted(em.glob(f'*_N{i}_1000'))
        if len(dirs)!=1:
            raise ValueError(f'Expected one directory for N{i}')
        paths=sorted(dirs[0].glob('*.s2p'))
        if len(paths)<2:
            raise ValueError(f'N{i}: too few files')
        groups.append([paths[j] for j in rng.choice(len(paths),2,replace=False)])
    return [('synthetic','test',str(p),i) for i,p in enumerate(chosen)] + [
        ('em',f'N{i}',str(groups[i][r]),r*6+i) for r in range(2) for i in range(6)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synth',required=True,type=Path)
    parser.add_argument('--em',required=True,type=Path)
    parser.add_argument('--pilot-manifest',required=True,type=Path)
    parser.add_argument('--run',default='weights/cnn_attn_800k',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    start=time.monotonic()
    started_utc=datetime.now(timezone.utc).isoformat()
    end=start+90*60
    # One minute is reserved for graceful shutdown and persisted summary.
    work_deadline=end-60
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
    run=args.run.resolve()
    excluded=set(json.loads(args.pilot_manifest.read_text(encoding='utf-8'))['selected'])
    selected=select_files(args.synth.resolve(),args.em.resolve(),excluded)
    selected_paths={Path(x[2]).resolve() for x in selected}
    calibration=[]
    for directory in (args.synth.resolve(), sorted(args.em.resolve().glob('*_N0_1000'))[0]):
        candidates=[p for p in sorted(directory.glob('*.s2p')) if p.resolve() not in selected_paths and p.name not in excluded]
        if not candidates:
            raise ValueError('No independent preflight examples')
        calibration.append(candidates[0])
    from experiments.protocol_preflight import run_checks
    try:
        checks=run_checks(calibration,run/'stats.npz',min(work_deadline,start+300))
    except Exception as exc:
        atomic_json(out/'series.json',{'status':'preflight_failed','error':f'{type(exc).__name__}: {exc}',
                                       'started_utc':started_utc,'elapsed_seconds':time.monotonic()-start})
        raise
    # Conservative throughput estimate based on pilot call counts, not result quality.
    estimated={}
    for key,c in zip(('synthetic','em'),checks):
        f=c['forward_seconds']/c['forward_calls']
        j=c['jacobian_seconds']/c['jacobian_calls']
        estimated[key]=1.5*((11800*(f+j)+10000*f)/4)
    selected_syn=[x for x in selected if x[0]=='synthetic']
    selected_em=[x for x in selected if x[0]=='em']
    provisional=[]
    for i in range(max(len(selected_syn),len(selected_em))):
        if i<len(selected_em):
            provisional.append(selected_em[i])
        if i<len(selected_syn):
            provisional.append(selected_syn[i])
    predicted=0.0; accepted=[]
    for item in provisional:
        duration=estimated[item[0]]
        if predicted+duration>max(0,work_deadline-time.monotonic()):
            break
        accepted.append(item); predicted+=duration
    selected=accepted
    if not selected:
        raise TimeoutError('Calibration indicates no complete sample fits in available time')
    atomic_json(out/'preflight.json',{'checks':checks,'estimate_seconds_per_sample':estimated,
                                      'estimated_total_seconds':predicted,'elapsed_seconds':time.monotonic()-start,
                                      'selection_count':len(selected),'note':'Approximate; not a runtime guarantee.'})
    metadata={'preflight':checks,'started_utc':started_utc, 'platform':platform.platform(),
              'python':sys.version,'workers':8,'budget':10000,'selection_seed':20261210,
              'versions':{name:__import__('importlib.metadata',fromlist=['version']).version(name) for name in ('numpy','scipy','torch','scikit-rf','matplotlib','PyYAML')},
              'source_hashes':{str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'pipeline/protocol_objective.py', ROOT/'pipeline/protocol_worker.py', ROOT/'pipeline/protocol_worker_cli.py', ROOT/'pipeline/protocol_series.py', ROOT/'pipeline/protocol_report.py', ROOT/'pipeline/protocol_preflight.py', ROOT/'pipeline/forward.py', ROOT/'optimizers/LSRTDE.py')},
              'run':str(run),'artifacts':{p.name:digest(p) for p in (run/'best.pt',run/'stats.npz',run/'config.yaml')},
              'selected':[{'dataset':d,'group':g,'file':f,'seed':s,'sha256':digest(f)} for d,g,f,s in selected]}
    atomic_json(out/'manifest.json',metadata)
    tasks=[]
    # Interleave EM and synthetic samples, then all six methods per sample.
    syn=[x for x in selected if x[0]=='synthetic']
    em=[x for x in selected if x[0]=='em']
    ordered=[]
    for i in range(max(len(syn),len(em))):
        if i<len(em):
            ordered.append(em[i])
        if i<len(syn):
            ordered.append(syn[i])
    for d,g,f,seed in ordered:
        for method in METHODS:
            name=f'{d}_{g}_{seed:02}_{method}'
            job={'dataset':d,'group':g,'file':f,'seed':seed,'method':method,
                 'run':str(run),'log':str(out/'jobs'/f'{name}.json'),'deadline':work_deadline}
            job_path=out/'jobs'/f'{name}.task.json'
            atomic_json(job_path,job)
            tasks.append((job_path,job))
    active=[]; completed=[]; live_report=None; next_report=time.monotonic()+300
    with (out/'controller.jsonl').open('a',encoding='utf-8',buffering=1) as log:
        while tasks or active:
            now=time.monotonic()
            while tasks and len(active)<8 and now<work_deadline:
                path,job=tasks.pop(0)
                stream=open(str(path)+'.console.log','w',encoding='utf-8')
                p=subprocess.Popen([sys.executable,'-m','experiments.protocol_worker_cli',str(path)],
                                   cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                active.append((p,stream,job))
                log.write(json.dumps({'event':'started','utc':datetime.now(timezone.utc).isoformat(),'pid':p.pid,'job':str(path)})+'\n')
            for item in active[:]:
                p,stream,job=item
                code=p.poll()
                if code is not None:
                    stream.close(); active.remove(item); completed.append(job)
                    result_path=Path(job['log'])
                    if not result_path.exists():
                        atomic_json(result_path, {'job':job, 'status':'failed',
                                                  'error':f'Worker exited with code {code} without a result'})
                    log.write(json.dumps({'event':'finished','utc':datetime.now(timezone.utc).isoformat(),'pid':p.pid,'code':code})+'\n')
            if now>=next_report and now<work_deadline:
                if live_report is None or live_report.poll() is not None:
                    live_report=subprocess.Popen([sys.executable,'-m','experiments.protocol_report',str(out)],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                next_report=now+300
            if now>=end-20:
                for p,stream,job in active:
                    p.kill()
                    try:
                        p.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                    stream.close()
                    path=Path(job['log'])
                    try:
                        state=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'job':job}
                    except (OSError,ValueError):
                        state={'job':job}
                    state['status']='timeout'
                    state['error']='Controller forced termination at deadline'
                    atomic_json(path,state)
                active=[]
                break
            if now>=work_deadline and not active:
                break
            time.sleep(.2)
        for _,job in tasks:
            atomic_json(job['log'],{'job':job,'status':'not_started'})
        log.write(json.dumps({'event':'controller_done','utc':datetime.now(timezone.utc).isoformat(),
                              'elapsed_seconds':time.monotonic()-start})+'\n')
    if live_report is not None and live_report.poll() is None:
        live_report.kill(); live_report.wait()
    remaining=end-time.monotonic()
    if remaining>2:
        proc=subprocess.Popen([sys.executable,'-m','experiments.protocol_report',str(out)],cwd=ROOT,env=env)
        try:
            proc.wait(timeout=max(1,remaining-1))
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
    atomic_json(out/'series.json',{'elapsed_seconds':time.monotonic()-start,'planned':len(selected)*6,
                                    'finished_processes':len(completed),'not_started':len(tasks),'status':'finished',
                                    'finished_utc':datetime.now(timezone.utc).isoformat()})

if __name__=='__main__':
    main()
