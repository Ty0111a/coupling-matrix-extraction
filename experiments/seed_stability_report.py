"""Summarize repeated seeds without treating seeds as independent filters."""
import argparse
import collections
import itertools
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from pipeline.protocol_worker import atomic_json

METHODS=('trf','lbfgsb','lsrtde')

def stats(values):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if len(a)==0:
        return {'n':0}
    return {'n':len(a),'mean':float(np.mean(a)),'median':float(np.median(a)),'min':float(np.min(a)),
            'max':float(np.max(a)),'std':float(np.std(a,ddof=1)) if len(a)>1 else None,
            'iqr':float(np.quantile(a,.75)-np.quantile(a,.25))}

def summarize(root):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    records=[];statuses=collections.Counter()
    for link in manifest['original_logs']:
        x=json.loads(Path(link['path']).read_text(encoding='utf-8'))
        x['origin']='previous';records.append(x)
    for path in (root/'jobs').glob('*.json'):
        if path.name.endswith('.task.json'):
            continue
        try:
            x=json.loads(path.read_text(encoding='utf-8'))
        except (ValueError,OSError):
            statuses['unreadable']+=1
            continue
        statuses[x.get('status','unknown')]+=1
        x['origin']='new';records.append(x)
    selected={x['file']:x for x in manifest['selection']}
    per=[];summary={'new_statuses':dict(statuses),'expected_new_jobs':312,'per_filter':per,'aggregate':{},'paired_tests':[]}
    for file,sample in selected.items():
        for method in METHODS:
            entries=[x for x in records if x.get('job',{}).get('file')==file and x['job']['method']==method and x.get('status') in ('completed','timeout')]
            for budget in ('5000','10000'):
                usable=[x for x in entries if budget in x.get('snapshots',{}) and 'metrics' in x['snapshots'][budget]]
                values=[x['snapshots'][budget]['metrics']['complex_rmse'] for x in usable]
                info={'dataset':sample['dataset'],'group':sample['group'],'file':file,'method':method,'budget':budget,'seeds':[x['job']['seed'] for x in usable],'rmse':stats(values),'nmae_percent':stats([x['snapshots'][budget]['metrics']['nmae_percent'] for x in usable if 'nmae_percent' in x['snapshots'][budget]['metrics']]),'groups':{}}
                for g in ('diagonal','near','cross','ports','q_mape_percent'):
                    info['groups'][g]=stats([x['snapshots'][budget]['metrics']['groups'][g] for x in usable if 'groups' in x['snapshots'][budget]['metrics'] and g in x['snapshots'][budget]['metrics']['groups']])
                per.append(info)
    for dataset in ('synthetic','em'):
        for budget in ('5000','10000'):
            for method in METHODS:
                items=[x for x in per if x['dataset']==dataset and x['budget']==budget and x['method']==method and x['rmse']['n']==5]
                summary['aggregate'][f'{dataset}:{budget}:{method}']={'complete_filters':len(items),'median_filter_rmse':stats([x['rmse']['median'] for x in items]),'within_filter_std':stats([x['rmse']['std'] for x in items])}
            # Paired analysis uses only filters with all five seeds for both methods.
            family=[]
            for a,b in itertools.combinations(METHODS,2):
                ma={x['file']:x for x in per if x['dataset']==dataset and x['budget']==budget and x['method']==a and x['rmse']['n']==5}
                mb={x['file']:x for x in per if x['dataset']==dataset and x['budget']==budget and x['method']==b and x['rmse']['n']==5}
                common=sorted(set(ma)&set(mb));d=np.array([ma[k]['rmse']['median']-mb[k]['rmse']['median'] for k in common])
                p=None
                if len(d)>=5:
                    p=1.0 if np.all(d==0) else float(wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='auto').pvalue)
                family.append({'dataset':dataset,'budget':budget,'a':a,'b':b,'n_filters':len(d),'p':p,'median_difference':float(np.median(d)) if len(d) else None})
            summary['paired_tests'].extend(family)
        fam=[x for x in summary['paired_tests'] if x['dataset']==dataset and x['p'] is not None]
        last=0
        for i,x in enumerate(sorted(fam,key=lambda x:x['p'])):
            last=max(last,min(1.,(6-i)*x['p']));x['holm_p']=last
    atomic_json(root/'summary.json',summary)
    # Plots preserve the filter as the statistical unit.
    for dataset in ('synthetic','em'):
        fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
        for col,budget in enumerate(('5000','10000')):
            ax=axes[col];labels=[];pos=0
            samples=[x for x in manifest['selection'] if x['dataset']==dataset]
            colors={'trf':'#377eb8','lbfgsb':'#ff7f00','lsrtde':'#4daf4a'}
            for sample in samples:
                for j,method in enumerate(METHODS):
                    matching=[x for x in records if x.get('job',{}).get('file')==sample['file'] and x['job']['method']==method and budget in x.get('snapshots',{}) and 'metrics' in x['snapshots'][budget]]
                    v=[x['snapshots'][budget]['metrics']['complex_rmse'] for x in matching]
                    if v:
                        ax.scatter(np.full(len(v),pos+(j-1)*.22),v,s=13,alpha=.7,color=colors[method],label=method if pos==0 else None)
                labels.append(f"{sample['group']}:{Path(sample['file']).stem[-6:]}");pos+=1
            ax.set_yscale('log');ax.set_title(f'{dataset}: {budget}');ax.set_ylabel('Complex RMSE');ax.set_xticks(range(len(labels)),labels,rotation=70,fontsize=7);ax.grid(axis='y',alpha=.25)
            if ax.collections:
                ax.legend(fontsize=8)
        fig.savefig(root/f'seed_distribution_{dataset}.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5),layout='constrained');grid=np.unique(np.geomspace(1,10000,160).astype(int))
        for method in METHODS:
            filter_curves=[]
            for sample in [x for x in manifest['selection'] if x['dataset']==dataset]:
                curves=[]
                for x in records:
                    if x.get('job',{}).get('file')!=sample['file'] or x['job']['method']!=method or x.get('status')!='completed':
                        continue
                    t=np.asarray(x.get('trace',[]))
                    snap=x.get('snapshots',{}).get('10000',{}).get('metrics',{})
                    if len(t)==0 or 'predicted_s6' not in snap:
                        continue
                    idx=np.searchsorted(t[:,0],grid,side='right')-1
                    curves.append(np.where(idx>=0,np.sqrt(t[np.maximum(idx,0),1]/(3*len(snap['predicted_s6']))),np.nan))
                if len(curves)==5:
                    filter_curves.append(np.nanmedian(curves,axis=0))
            if filter_curves:
                a=np.asarray(filter_curves);ax.plot(grid,np.nanmedian(a,axis=0),label=f'{method} (n={len(a)})')
                ax.fill_between(grid,np.nanquantile(a,.25,axis=0),np.nanquantile(a,.75,axis=0),alpha=.12)
        ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Forward calls');ax.set_ylabel('Median best complex RMSE');ax.set_title(f'{dataset}: median over seeds, then filters');ax.grid(alpha=.25)
        if ax.lines:
            ax.legend()
        fig.savefig(root/f'convergence_{dataset}.png',dpi=150);plt.close(fig)
    lines=['# Устойчивость к seed','','Каждый фильтр — единица анализа; только фильтры с пятью seed входят в агрегированное сравнение. Для подробностей см. summary.json.','',f"Новые задания: {dict(statuses)} из 312.",'','| Набор | Срез | Метод | Полных фильтров | Медиана RMSE по фильтрам | Медиана std по seed |','|---|---:|---|---:|---:|---:|']
    for key,x in summary['aggregate'].items():
        d,b,m=key.split(':');v=x['median_filter_rmse'].get('median');sd=x['within_filter_std'].get('median')
        lines.append(f"| {d} | {b} | {m} | {x['complete_filters']} | {v if v is not None else '—'} | {sd if sd is not None else '—'} |")
    lines+=['','Парные проверки — разведочные, на медианах seed по фильтрам; Holm на 6 сравнений каждого набора. Пропущенные фильтры и число seed видны в summary.json.']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'statuses':dict(statuses),'complete':{k:v['complete_filters'] for k,v in summary['aggregate'].items()}}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);summarize(p.parse_args().root)
