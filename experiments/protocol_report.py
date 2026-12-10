"""Summarize protocol job records; incomplete jobs remain visible."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pipeline import data, metrics
from pipeline.protocol_worker import atomic_json
from tools.build_cache import parse_file

METHODS=('regressor','trf','lbfgsb','lsrtde','regressor_trf','regressor_lbfgsb')

def describe(v):
    a=np.asarray(v,dtype=float); a=a[np.isfinite(a)]
    if not len(a):
        return {'n':0}
    return {'n':len(a),'mean':float(np.mean(a)),'min':float(np.min(a)),
            'median':float(np.median(a)),'std':float(np.std(a,ddof=1)) if len(a)>1 else None,
            'max':float(np.max(a)),'p90':float(np.quantile(a,.9))}


def summarize(root):
    root=Path(root)
    rows=[]
    for p in (root/'jobs').glob('*.json'):
        if p.name.endswith('.task.json'):
            continue
        try:
            r=json.loads(p.read_text(encoding='utf-8'))
            if 'job' in r:
                rows.append(r)
        except (OSError,ValueError):
            continue
    report={'jobs':len(rows),'statuses':{},'summaries':{},'tests':[]}
    for r in rows:
        report['statuses'][r.get('status','unknown')]=report['statuses'].get(r.get('status','unknown'),0)+1
    for dataset in ('synthetic','em'):
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for col,budget in enumerate(('5000','10000')):
            for method in METHODS:
                group=[r for r in rows if r['job']['dataset']==dataset and r['job']['method']==method and budget in r.get('snapshots',{}) and 'metrics' in r['snapshots'][budget]]
                values=[r['snapshots'][budget]['metrics'] for r in group]
                key=f'{dataset}:{budget}:{method}'
                report['summaries'][key]={'n':len(values)}
                if len(group) >= 2:
                    truth, predicted, grids = [], [], []
                    for entry in group:
                        raw, freq, _, _, _ = parse_file((entry['job']['file'], False))
                        truth.append(data.s6_to_s2p(raw))
                        predicted.append(data.s6_to_s2p(np.asarray(entry['snapshots'][budget]['metrics']['predicted_s6'])))
                        grids.append(freq)
                    if all(np.array_equal(grids[0], f) for f in grids[1:]):
                        report['summaries'][key]['r2'] = metrics.response_metrics(np.stack(truth),np.stack(predicted),np.ones(len(truth),bool)).get('r2')
                    else:
                        report['summaries'][key]['r2'] = None
                for name in ('complex_rmse','magnitude_mae','phase_mae_deg','nmae_percent','q_delta','q_absolute','q_mape_percent','boundary_fraction'):
                    report['summaries'][key][name]=describe([m[name] for m in values if name in m])
                for channel in ('s11','s21','s22'):
                    for metric in ('complex_rmse','magnitude_mae','phase_mae_deg'):
                        report['summaries'][key][channel+'_'+metric]=describe([m['channels'][channel][metric] for m in values])
                for g in ('diagonal','near','cross','ports'):
                    report['summaries'][key]['group_'+g]=describe([m['groups'][g] for m in values if 'groups' in m])
                for j in range(30):
                    for field in ('signed_errors','absolute_errors'):
                        report['summaries'][key][f'{field}_{j}']=describe([m[field][j] for m in values if field in m])
                if method=='regressor' or not group:
                    continue
                grid=np.unique(np.geomspace(1,int(budget),100).astype(int))
                lines=[]
                for r in group:
                    tr=np.asarray(r.get('trace',[]))
                    if not len(tr):
                        continue
                    idx=np.searchsorted(tr[:,0],grid,side='right')-1
                    lines.append(np.where(idx>=0,np.sqrt(tr[np.maximum(idx,0),1]/(3*len(r['snapshots'][budget]['metrics']['predicted_s6']))),np.nan))
                if lines:
                    axes[col].plot(grid,np.nanmedian(lines,axis=0),label=method)
            axes[col].set_xscale('log');axes[col].set_yscale('log');axes[col].grid(alpha=.25)
            axes[col].set_title(f'{dataset}: {budget}');axes[col].set_xlabel('Forward calls');axes[col].set_ylabel('Median best complex RMSE')
            if axes[col].lines:
                axes[col].legend(fontsize=7)
        fig.savefig(root/f'convergence_{dataset}.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for col,budget in enumerate(('5000','10000')):
            vals=[]; labels=[]
            for method in METHODS:
                x=[r['snapshots'][budget]['metrics']['complex_rmse'] for r in rows
                   if r['job']['dataset']==dataset and r['job']['method']==method
                   and budget in r.get('snapshots',{}) and 'metrics' in r['snapshots'][budget]]
                if x:
                    vals.append(x)
                    labels.append(method)
            if vals:
                axes[col].boxplot(vals,tick_labels=labels,showfliers=True)
                axes[col].set_yscale('log');axes[col].tick_params(axis='x',rotation=40)
            axes[col].set_title(f'{dataset}: {budget}');axes[col].set_ylabel('Complex RMSE');axes[col].grid(alpha=.25)
        fig.savefig(root/f'distribution_{dataset}.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,2 if dataset=='synthetic' else 1,figsize=(12 if dataset=='synthetic' else 7,5),squeeze=False,layout='constrained')
        panels=[('Channels',('s11_magnitude_mae','s21_magnitude_mae','s22_magnitude_mae'))]
        if dataset=='synthetic':
            panels.append(('Parameter groups',('group_diagonal','group_near','group_cross','group_ports','q_mape_percent')))
        for ax,(title,fields) in zip(axes[0],panels):
            width=.8/len(METHODS); x=np.arange(len(fields))
            has_positive = False
            for i,method in enumerate(METHODS):
                row=report['summaries'][f'{dataset}:10000:{method}']
                y=[row[f].get('median',np.nan) for f in fields]
                has_positive |= any(np.isfinite(v) and v > 0 for v in y)
                ax.bar(x+(i-(len(METHODS)-1)/2)*width,y,width,label=method)
            ax.set_xticks(x,fields,rotation=35,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.25)
            if has_positive:
                ax.set_yscale('log')
        axes[0,0].legend(fontsize=6)
        fig.savefig(root/f'groups_{dataset}.png',dpi=150);plt.close(fig)
        # One family of 30 comparisons per data set; paired filter IDs.
        tests=[]
        rng=np.random.default_rng(20261210)
        for budget in ('5000','10000'):
            maps={}
            for method in METHODS:
                maps[method]={r['job']['file']:r['snapshots'][budget]['metrics']['complex_rmse'] for r in rows
                              if r['job']['dataset']==dataset and r['job']['method']==method
                              and budget in r.get('snapshots',{}) and 'metrics' in r['snapshots'][budget]}
            for a,b in itertools.combinations(METHODS,2):
                common=sorted(set(maps[a]) & set(maps[b]))
                diff=np.array([maps[a][k]-maps[b][k] for k in common])
                test={'dataset':dataset,'budget':budget,'a':a,'b':b,'n_pairs':len(diff),'p':None,'adjusted_p':None}
                if len(diff)>=5:
                    obs=float(np.median(diff));nperm=9999
                    signs=rng.choice([-1,1],size=(nperm,len(diff)))
                    p=(1+np.count_nonzero(np.abs(np.median(signs*diff,axis=1))>=abs(obs)))/(nperm+1)
                    boot=np.median(diff[rng.integers(0,len(diff),size=(10000,len(diff)))],axis=1)
                    test.update({'median_difference':obs,'p':float(p),'ci95':np.quantile(boot,[.025,.975]).tolist(),
                                 'wins':int(np.sum(diff<0)),'ties':int(np.sum(diff==0)),'losses':int(np.sum(diff>0))})
                tests.append(test)
        valid=sorted((x for x in tests if x['p'] is not None),key=lambda x:x['p'])
        prior=0
        for i,x in enumerate(valid):
            prior=max(prior,min(1.0,(30-i)*x['p']))
            x['adjusted_p']=prior
        report['tests'].extend(tests)
    atomic_json(root/'summary.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    print(json.dumps(summarize(p.parse_args().directory)['statuses']))

if __name__=='__main__':
    main()
