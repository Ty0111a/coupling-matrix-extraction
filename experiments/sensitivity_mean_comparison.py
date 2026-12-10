"""Compare RMS and arithmetic mean absolute Jacobian using saved derivatives."""
import argparse
import csv
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from pipeline.protocol_worker import atomic_json

GROUPS=('diagonal','near','cross','ports','Q')
CHANNELS=('S11','S21','S22')
METHODS=('rms_trapezoid','rms_points','mean_trapezoid','mean_points')


def metrics(j,f):
    if j.shape!=(len(f),3,30) or len(f)<2 or np.any(np.diff(f)<=0):
        raise ValueError('Bad Jacobian or frequency grid')
    mag=np.abs(j);span=f[-1]-f[0]
    return {'rms_trapezoid':np.sqrt(np.mean(np.trapezoid(mag**2,x=f,axis=0)/span,axis=0)),
            'rms_points':np.sqrt(np.mean(mag**2,axis=(0,1))),
            'mean_trapezoid':np.mean(np.trapezoid(mag,x=f,axis=0)/span,axis=0),
            'mean_points':np.mean(mag,axis=(0,1))}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    source=args.source.resolve();out=args.out.resolve();src=json.loads((source/'summary.json').read_text(encoding='utf-8'));names=src['parameters'];groups=np.array(src['groups'])
    if len(src['filters'])!=26 or len(names)!=30:
        raise ValueError('Unexpected source sample')
    out.mkdir(parents=True,exist_ok=False);begin=time.monotonic();started=datetime.now(timezone.utc).isoformat();rows=[]
    for r in src['filters']:
        path=Path(r['jacobian_file'])
        with np.load(path) as a:
            j=a['jacobian_dS_dz'];f=a['frequency_hz'];m=metrics(j,f)
            if not np.allclose(m['rms_trapezoid'],a['overall_rms'],rtol=1e-12,atol=1e-14):
                raise ValueError(f'Original RMS mismatch: {path}')
            if np.any(m['mean_trapezoid']>m['rms_trapezoid']+1e-12) or np.any(m['mean_points']>m['rms_points']+1e-12):
                raise ValueError('Mean must not exceed RMS under matching weights')
            delta=np.diff(f);spacing_variation=float((delta.max()-delta.min())/np.mean(delta))
        group_rms={kind:{g:float(np.sqrt(np.mean(v[groups==g]**2))) for g in GROUPS} for kind,v in m.items()}
        group_mean={kind:{g:float(np.mean(v[groups==g])) for g in GROUPS} for kind,v in m.items()}
        rows.append({'id':r['id'],'dataset':r['dataset'],'group':r['group'],'file':r['file'],'jacobian_file':str(path),'jacobian_sha256':sha(path),
                     'n_frequency':len(f),'relative_frequency_spacing_variation':spacing_variation,'parameter_metrics':{k:v.tolist() for k,v in m.items()},'group_rms':group_rms,'group_mean':group_mean})
    output={'source':str(source),'source_summary_sha256':sha(source/'summary.json'),'source_manifest_sha256':sha(source/'manifest.json'),
            'parameter_names':names,'parameter_groups':groups.tolist(),'datasets':{},'filters':rows,
            'definition':'mean_points[j] = mean over frequency points and channels of abs(dS_c/dz_j); rms_trapezoid is original.',
            'group_aggregation':'RMS across parameters as in original; group_mean also records arithmetic mean across parameters.',
            'calculation':'postprocess saved Jacobians only; no new model evaluations or training'}
    with (out/'parameter_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream);w.writerow(['dataset','filter_id','filter_group','parameter','parameter_group',*METHODS])
        for r in rows:
            for i,name in enumerate(names):
                w.writerow([r['dataset'],r['id'],r['group'],name,groups[i],*[r['parameter_metrics'][k][i] for k in METHODS]])
    with (out/'group_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream);w.writerow(['dataset','filter_id','filter_group','parameter_group','aggregation',*METHODS])
        for r in rows:
            for g in GROUPS:
                for agg in ('group_rms','group_mean'):
                    w.writerow([r['dataset'],r['id'],r['group'],g,agg,*[r[agg][k][g] for k in METHODS]])
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    for ax,dataset in zip(axes,('synthetic','em')):
        subset=[x for x in rows if x['dataset']==dataset];ag={}
        for kind in METHODS:
            v=np.array([r['parameter_metrics'][kind] for r in subset]);ag[kind]={'median':np.median(v,axis=0).tolist(),'q25':np.quantile(v,.25,axis=0).tolist(),'q75':np.quantile(v,.75,axis=0).tolist()}
        rankings={k:[names[i] for i in np.argsort(ag[k]['median'])[::-1]] for k in METHODS}
        corr=spearmanr(ag['rms_trapezoid']['median'],ag['mean_points']['median'])
        group_summary={}
        for g in GROUPS:
            a=np.array([r['group_rms']['rms_trapezoid'][g] for r in subset]);b=np.array([r['group_rms']['mean_points'][g] for r in subset]);c=np.array([r['group_mean']['mean_points'][g] for r in subset])
            group_summary[g]={'rms_trapezoid_median':float(np.median(a)),'mean_points_median_same_group_rms':float(np.median(b)),
                              'mean_points_median_group_mean':float(np.median(c)), 'ratio_of_medians':float(np.median(b)/np.median(a)),
                              'median_within_filter_ratio':float(np.median(b/a))}
        source_ag=src['datasets'][dataset]
        if not np.allclose(ag['rms_trapezoid']['median'],source_ag['median_parameter_rms'],rtol=1e-12,atol=1e-14):
            raise ValueError('Original aggregate differs')
        rmse_spacing=np.array(ag['rms_points']['median'])/np.array(ag['rms_trapezoid']['median'])-1
        mean_spacing=np.array(ag['mean_points']['median'])/np.array(ag['mean_trapezoid']['median'])-1
        output['datasets'][dataset]={'n':len(subset),'parameter_statistics':ag,'parameter_rankings':rankings,'spearman_median_rank':float(corr.statistic),
            'top5_rms':rankings['rms_trapezoid'][:5],'top5_mean':rankings['mean_points'][:5], 'groups':group_summary,
            'max_abs_relative_difference_of_parameter_medians_rms_points_vs_trapezoid':float(np.max(np.abs(rmse_spacing))),
            'max_abs_relative_difference_of_parameter_medians_mean_points_vs_trapezoid':float(np.max(np.abs(mean_spacing))),
            'max_relative_grid_spacing_variation':max(x['relative_frequency_spacing_variation'] for x in subset)}
        xx=np.arange(len(GROUPS));w=.37;orig=[group_summary[g]['rms_trapezoid_median'] for g in GROUPS];mean=[group_summary[g]['mean_points_median_same_group_rms'] for g in GROUPS]
        ax.bar(xx-w/2,orig,w,label='Original RMS');ax.bar(xx+w/2,mean,w,label='Arithmetic mean |dS/dz|');ax.set_xticks(xx,GROUPS);ax.set_yscale('log');ax.grid(axis='y',alpha=.25);ax.set_ylabel('Group sensitivity; median over filters');ax.set_title(f'{dataset}: {len(subset)} filters');ax.legend(fontsize=8)
    fig.suptitle('Same RMS aggregation within parameter groups; frequency/channel summary changed');fig.savefig(out/'group_comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    colors={'diagonal':'#377eb8','near':'#4daf4a','cross':'#984ea3','ports':'#ff7f00','Q':'#e41a1c'}
    for ax,dataset in zip(axes,('synthetic','em')):
        x=np.array(output['datasets'][dataset]['parameter_statistics']['rms_trapezoid']['median']);y=np.array(output['datasets'][dataset]['parameter_statistics']['mean_points']['median'])
        for g in GROUPS:
            mask=groups==g;ax.scatter(x[mask],y[mask],color=colors[g],label=g,s=42,alpha=.8)
        lower=min(x.min(),y.min())*.75;upper=max(x.max(),y.max())*1.3;ax.plot([lower,upper],[lower,upper],'k--',linewidth=1,label='y=x');ax.set(xscale='log',yscale='log',xlim=(lower,upper),ylim=(lower,upper),xlabel='Original RMS sensitivity',ylabel='Mean absolute sensitivity',title=f'{dataset}: median over filters');ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('One point per parameter; axes are logarithmic');fig.savefig(out/'parameter_comparison.png',dpi=150);plt.close(fig)
    atomic_json(out/'summary.json',output)
    lines=['# Среднее модуля производной и прежний RMS','','Переиспользованы сохранённые якобианы 16 синтетических и 10 ЭМ-фильтров. Новых прямых расчётов, вычислений якобианов и оптимизаций нет.','','Для каждого параметра `mean_points` — арифметическое среднее модуля комплексной производной |dS/dz| по исходным частотным точкам и трём каналам. Это не модуль среднего комплексной производной. Исходный `rms_trapezoid` — RMS с трапециевидным интегрированием по частоте. Чтобы менять только показатель по частотам и каналам, параметры внутри каждой группы, как и прежде, объединены через RMS. Затем берётся медиана по фильтрам.','','Для контроля влияния частотного взвешивания сохранены также `rms_points` и `mean_trapezoid`. Отдельно в group_metrics.csv и summary.json доступно арифметическое среднее по параметрам группы.','','| Набор | Группа | Прежний RMS | Среднее | Среднее / RMS (отношение медиан) | Среднее параметров группы |','|---|---|---:|---:|---:|---:|']
    for d in ('synthetic','em'):
        for g in GROUPS:
            x=output['datasets'][d]['groups'][g];lines.append(f"| {d} | {g} | {x['rms_trapezoid_median']:.7g} | {x['mean_points_median_same_group_rms']:.7g} | {x['ratio_of_medians']:.3f} | {x['mean_points_median_group_mean']:.7g} |")
    lines+=['','## Порядок параметров','','| Набор | Корреляция рангов Спирмена | Топ-5 RMS | Топ-5 среднего |','|---|---:|---|---|']
    for d in ('synthetic','em'):
        x=output['datasets'][d];lines.append(f"| {d} | {x['spearman_median_rank']:.6f} | {', '.join(x['top5_rms'])} | {', '.join(x['top5_mean'])} |")
    lines+=['','## Проверки и ограничения','','Восстановленные RMS совпали с ранее сохранёнными для каждого фильтра и параметра. Для совпадающих весов среднее модуля не превышает RMS. Сравнение средних между фильтрами и группами зависит от нормировки параметров, выбранной точки и весов каналов; оно не является анализом идентифицируемости или оценкой ошибки. Расстояния между частотами и различия между усреднением по точкам и интегрированием сохранены в summary.json.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic_json(out/'completion.json',{'started_utc':started,'finished_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-begin,'filters':len(rows),'forward_calls':0,'jacobian_calls':0})
    print(json.dumps({'status':'completed','filters':len(rows),'elapsed_seconds':time.monotonic()-begin,'output':str(out)},ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
