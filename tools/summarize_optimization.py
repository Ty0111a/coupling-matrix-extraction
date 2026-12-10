"""Summarize complete optimization runs and plot incumbent SSE against model calls."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--root',default='runs/comparison-test20')
p.add_argument('--samples',type=int,default=20)
a=p.parse_args()
root=Path(a.root)
runs=[]
for budget in (5000,10000):
    for seed in (42,43,44):
        path=root/f'b{budget}_s{seed}'/'results.json'
        d=json.loads(path.read_text(encoding='utf-8'))
        if len(d['records']) < a.samples*8:
            raise SystemExit(f'Incomplete run: {path} ({len(d["records"])} records)')
        runs.extend(r for r in d['records'] if r['sample'] < a.samples)
methods=['trf','lbfgsb','powell','lsrtde','regressor_trf','regressor_lbfgsb','regressor_powell']
summary=[]
for budget in (5000,10000):
    for method in ['regressor']+methods:
        rows=[r for r in runs if r['budget']==budget and r['method']==method]
        summary.append({'budget':budget,'method':method,'n':len(rows),
                        **{f'median_{key}':float(np.median([r[key] for r in rows])) for key in ('sse','magnitude_mae','nmae_percent','forward_calls','jacobian_calls','seconds')},
                        'p90_sse':float(np.quantile([r['sse'] for r in rows],.9)),
                        'fraction_sse_below_1e-4':float(np.mean([r['sse'] < 1e-4 for r in rows]))})
(root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
colors={'trf':'#1f77b4','lbfgsb':'#ff7f0e','powell':'#2ca02c','lsrtde':'#d62728',
        'regressor_trf':'#1f77b4','regressor_lbfgsb':'#ff7f0e','regressor_powell':'#2ca02c'}
fig,axes=plt.subplots(2,2,figsize=(13,9),sharex='col',sharey=True,layout='constrained')
for col,budget in enumerate((5000,10000)):
    x=np.unique(np.r_[1,np.geomspace(2,budget,240).astype(int),budget])
    for row,ms in enumerate((methods[:4],methods[4:])):
        ax=axes[row,col]
        for method in ms:
            records=[r for r in runs if r['budget']==budget and r['method']==method]
            curves=[]
            for r in records:
                t=np.asarray(r['trace'])
                index=np.searchsorted(t[:,0],x,side='right')-1
                curves.append(np.where(index>=0,t[np.maximum(index,0),1],np.nan))
            y=np.nanmedian(np.asarray(curves),axis=0)
            ax.plot(x,y,label=method,color=colors[method])
        if row==1:
            base=[r['sse'] for r in runs if r['budget']==budget and r['method']=='regressor']
            ax.axhline(np.median(base),color='gray',linestyle='--',label='regressor')
        ax.set_xscale('log');ax.set_yscale('log');ax.grid(True,which='both',alpha=.25)
        ax.set_title(f'{"Random starts" if row==0 else "Regressor start"}; budget {budget:,}')
        ax.set_xlabel('Forward evaluations per sample');ax.set_ylabel('Median best complex SSE')
        ax.legend(fontsize=8)
fig.suptitle(f'Convergence: {a.samples} test samples, 3 seeds; LSRTDE population 200')
fig.savefig(root/'convergence.png',dpi=180)
fig.savefig(root/'convergence.svg')
print(json.dumps(summary,indent=2))
