"""Plot all methods against linear forward-call counts and seed sensitivity."""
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
    summary=json.loads((a.analysis/'summary.json').read_text(encoding='utf-8'))
    rec={}
    for link in manifest['original_logs']:
        e=json.loads(Path(link['path']).read_text(encoding='utf-8'))
        rec.setdefault((e['job']['file'],e['job']['method']),[]).append(e)
    for path in (root/'jobs').glob('*.json'):
        e=json.loads(path.read_text(encoding='utf-8'))
        rec.setdefault((e['job']['file'],e['job']['method']),[]).append(e)
    grid=np.arange(1,10001)
    for dataset in ('synthetic','em'):
        samples=[x for x in manifest['selection'] if x['dataset']==dataset]
        curves={}
        for method in METHODS:
            per=[]
            for sample in samples:
                entries=rec[(sample['file'],method)];sc=[]
                if len(entries)!=(5 if method in RANDOM else 1):
                    raise ValueError('seed count mismatch')
                for e in entries:
                    met=e['snapshots']['10000']['metrics']
                    if method=='regressor':
                        sc.append(np.full(len(grid),met['complex_rmse']))
                        continue
                    trace=np.asarray(e['trace']);idx=np.searchsorted(trace[:,0],grid,side='right')-1
                    sc.append(np.where(idx>=0,np.sqrt(trace[np.maximum(idx,0),1]/(3*len(met['predicted_s6']))),np.nan))
                per.append(np.nanmedian(sc,axis=0))
            ar=np.asarray(per);curves[method]=(np.nanmedian(ar,axis=0),np.nanquantile(ar,.25,axis=0),np.nanquantile(ar,.75,axis=0))
        fig,axes=plt.subplots(1,2,figsize=(17,6),layout='constrained')
        for ax,xmax,title in zip(axes,(10000,500),('Full budget','First 500 forward calls')):
            for method in METHODS:
                median,lo,hi=curves[method]
                ax.step(grid,median,where='post',color=COLORS[method],label=LABELS[method],lw=1.8)
                ax.fill_between(grid,lo,hi,step='post',color=COLORS[method],alpha=.08)
            ax.set_xlim(0,xmax);ax.set_yscale('log');ax.set_xlabel('Forward model evaluations (linear scale)');ax.set_ylabel('Best complex RMSE');ax.set_title(title);ax.grid(alpha=.25)
        axes[0].legend(fontsize=8,loc='best');fig.suptitle(f'{dataset}: median over seeds, then filters; bands: filter IQR');fig.savefig(out/f'convergence_linear_{dataset}.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,dataset in zip(axes,('synthetic','em')):
        vals=[]
        for method in ('trf','lbfgsb','lsrtde'):
            subset=[x for x in summary['per_filter'] if x['dataset']==dataset and x['method']==method and x['budget']=='10000']
            vals.append([max(x['seed_rmse'])/min(x['seed_rmse']) for x in subset])
        ax.boxplot(vals,tick_labels=['TRF','L-BFGS-B','L-SRTDE'],showfliers=False)
        for i,v in enumerate(vals,1):
            offsets=np.linspace(-.11,.11,len(v));ax.scatter(i+offsets,v,s=24,alpha=.8,color=COLORS[('trf','lbfgsb','lsrtde')[i-1]])
        ax.axhline(2,color='gray',linestyle='--',linewidth=1,label='2×');ax.set_yscale('log');ax.set_ylabel('Worst / best RMSE over five seeds');ax.set_title(f'{dataset}: one point per filter');ax.grid(axis='y',alpha=.25);ax.legend()
    fig.savefig(out/'seed_ratio_10000.png',dpi=150);plt.close(fig)
    print(json.dumps({'datasets':['synthetic','em'],'grid_points':len(grid),'output':str(out)}))

if __name__=='__main__':
    main()
