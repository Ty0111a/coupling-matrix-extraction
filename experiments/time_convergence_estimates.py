"""Estimated time curves and observed endpoint timings for the six-method study.

Original traces have no intermediate timestamps.  The interpolation here is a
visual heuristic, never a reconstruction of actual evaluation times.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.combined_seed_analysis import METHODS, RANDOM, LABELS, COLORS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--combined',type=Path,required=True)
    p.add_argument('--analysis',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();root=a.combined.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    summary=json.loads((a.analysis/'summary.json').read_text(encoding='utf-8'));rec={}
    for link in manifest['original_logs']:
        x=json.loads(Path(link['path']).read_text(encoding='utf-8'))
        rec.setdefault((x['job']['file'],x['job']['method']),[]).append(x)
    for path in (root/'jobs').glob('*.json'):
        x=json.loads(path.read_text(encoding='utf-8'))
        rec.setdefault((x['job']['file'],x['job']['method']),[]).append(x)
    metadata={'warning':'ESTIMATE ONLY: intermediate timestamps were not recorded. For every run, t(call) = inference_seconds + optimization_seconds * call / forward_calls. Cost of Jacobian and other solver work is spread uniformly across forward calls.',
              'origin':'After data parsing; recorded inference includes model loading and is added for every method, matching the original harness.',
              'postprocessing':'Excluded from time curves; included in separately plotted measured elapsed_seconds.',
              'load':'Wall times are from experiments with different concurrent system load; not controlled serial benchmarks.',
              'time_plot_censoring':'For a method, shown only when every filter and seed has reached its estimated first evaluation.',
              'seed_aggregation':'median over seeds then filters, filter IQR as band'}
    (out/'methodology.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    for dataset in ('synthetic','em'):
        samples=[x for x in manifest['selection'] if x['dataset']==dataset]; durations=[]
        for sample in samples:
            for m in METHODS:
                for e in rec[(sample['file'],m)]:
                    durations.append(e['inference_seconds']+e['optimization_seconds'])
        full=max(1,float(np.quantile(durations,.98))*1.05); full=max(full,20.)
        grid=np.linspace(0,full,5000); curves={}
        for method in METHODS:
            filter_curves=[]
            for sample in samples:
                entries=rec[(sample['file'],method)];seed_curves=[]
                if len(entries)!=(5 if method in RANDOM else 1):
                    raise ValueError('seed count mismatch')
                for e in entries:
                    met=e['snapshots']['10000']['metrics'];t0=e['inference_seconds']
                    if method=='regressor':
                        seed_curves.append(np.where(grid>=t0,met['complex_rmse'],np.nan))
                        continue
                    trace=np.asarray(e['trace']);n=e['forward_calls']
                    if not n or len(trace)==0:
                        raise ValueError('missing trace')
                    times=t0+e['optimization_seconds']*trace[:,0]/n
                    idx=np.searchsorted(times,grid,side='right')-1
                    values=np.sqrt(trace[np.maximum(idx,0),1]/(3*len(met['predicted_s6'])))
                    seed_curves.append(np.where(idx>=0,values,np.nan))
                filter_curves.append(np.median(np.asarray(seed_curves),axis=0))
            arr=np.asarray(filter_curves)
            curves[method]=(np.median(arr,axis=0),np.quantile(arr,.25,axis=0),np.quantile(arr,.75,axis=0))
        fig,axes=plt.subplots(1,2,figsize=(17,6),layout='constrained')
        short=min(20.,full)
        for ax,xmax,title in zip(axes,(full,short),('Full duration range','First 20 seconds')):
            for m in METHODS:
                med,lo,hi=curves[m];ax.step(grid,med,where='post',color=COLORS[m],label=LABELS[m],lw=1.8)
                ax.fill_between(grid,lo,hi,step='post',color=COLORS[m],alpha=.08)
            ax.set_xlim(0,xmax);ax.set_yscale('log');ax.set_xlabel('Estimated time (s), linear scale');ax.set_ylabel('Best complex RMSE');ax.set_title(title);ax.grid(alpha=.25)
        axes[0].legend(fontsize=8);fig.suptitle(f'{dataset.upper()} — APPROXIMATE curves, not measured timestamps\nUniform per-call time assumption; total recorded optimizer time includes Jacobians',fontsize=12,color='#a00000')
        fig.savefig(out/f'estimated_time_convergence_{dataset}.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
        for m in METHODS:
            x=summary['summaries'][f'{dataset}:10000:{m}'];t=x['elapsed_seconds'];y=x['metrics']['complex_rmse']
            ax.errorbar(t['median'],y['median'],xerr=[[t['median']-t['q25']],[t['q75']-t['median']]],yerr=[[y['median']-y['q25']],[y['q75']-y['median']]],fmt='o',capsize=3,color=COLORS[m],label=LABELS[m],markersize=7)
        ax.set(xscale='log',yscale='log',xlabel='Recorded elapsed time per job (s), log scale',ylabel='Final complex RMSE',title=f'{dataset}: measured endpoints, medians and filter IQR')
        ax.grid(alpha=.25);ax.legend(fontsize=8);fig.savefig(out/f'measured_time_endpoints_{dataset}.png',dpi=150);plt.close(fig)
    print(json.dumps({'datasets':['synthetic','em'],'output':str(out)}))

if __name__=='__main__':
    main()
