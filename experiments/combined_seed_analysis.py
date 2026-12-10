"""Compare all six methods on the seed-stability subset, with paired filters."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from pipeline import data, metrics
from pipeline.protocol_worker import atomic_json
from tools.build_cache import parse_file

METHODS = ('regressor', 'trf', 'lbfgsb', 'lsrtde', 'regressor_trf', 'regressor_lbfgsb')
RANDOM = {'trf', 'lbfgsb', 'lsrtde'}
LABELS = {'regressor':'Regressor', 'trf':'TRF multistart', 'lbfgsb':'L-BFGS-B multistart',
          'lsrtde':'L-SRTDE', 'regressor_trf':'Regressor + TRF', 'regressor_lbfgsb':'Regressor + L-BFGS-B'}
COLORS = dict(zip(METHODS, ('#8c564b', '#377eb8', '#ff7f00', '#4daf4a', '#984ea3', '#e41a1c')))
SCALARS = ('complex_rmse', 'magnitude_mae', 'phase_mae_deg', 'nmae_percent', 'q_delta', 'q_absolute', 'q_mape_percent', 'boundary_fraction')


def describe(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'n':0}
    return {'n':len(a), 'mean':float(np.mean(a)), 'min':float(np.min(a)), 'median':float(np.median(a)),
            'std':float(np.std(a, ddof=1)) if len(a)>1 else None, 'max':float(np.max(a)),
            'p90':float(np.quantile(a,.9)), 'q25':float(np.quantile(a,.25)), 'q75':float(np.quantile(a,.75))}


def holm(tests, source, target):
    ordered = sorted((x for x in tests if x[source] is not None), key=lambda x:x[source])
    last = 0.
    for i, x in enumerate(ordered):
        last = max(last, min(1., (len(ordered)-i)*x[source]))
        x[target] = last


def mdval(x):
    return '—' if x is None else f'{x:.6g}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--combined', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.combined.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    rec = {}
    for link in manifest['original_logs']:
        entry = json.loads(Path(link['path']).read_text(encoding='utf-8'))
        if entry['status'] != 'completed':
            raise ValueError(f'Original incomplete: {link["path"]}')
        rec.setdefault((entry['job']['file'], entry['job']['method']), []).append(entry)
    for path in (root/'jobs').glob('*.json'):
        entry = json.loads(path.read_text(encoding='utf-8'))
        if entry['status'] != 'completed':
            raise ValueError(f'Incomplete: {path}')
        rec.setdefault((entry['job']['file'], entry['job']['method']), []).append(entry)
    samples = manifest['selection']
    for sample in samples:
        for method in METHODS:
            entries = rec[(sample['file'], method)]
            expected = 5 if method in RANDOM else 1
            if len(entries) != expected or len({e['job']['seed'] for e in entries}) != expected:
                raise ValueError(f'Unexpected seed count: {sample["file"]} {method}')
    output = {'source':str(root), 'unit':'filter; stochastic scalar metrics are medians over five seeds',
              'samples':samples, 'per_filter':[], 'summaries':{}, 'friedman':[], 'tests':[],
              'method_names':LABELS, 'notes':['R2 uses the actual run with median RMSE per filter; scalar metrics use their own seed medians.',
              'Mann-Whitney ignores pairing and is descriptive only.',
              'Per-job elapsed time is affected by differing parallel loads.',
              'Signed parameter errors are unaligned; group errors use sign alignment.']}
    rows = output['per_filter']
    scalar_fields = list(SCALARS) + [f'{c}_{k}' for c in ('s11','s21','s22') for k in ('complex_rmse','magnitude_mae','phase_mae_deg')] + [f'group_{g}' for g in ('diagonal','near','cross','ports')]
    for sample in samples:
        for method in METHODS:
            entries = rec[(sample['file'], method)]
            for budget in ('5000','10000'):
                snaps = [e['snapshots'][budget] for e in entries]
                ms = [x['metrics'] for x in snaps]
                row = {'dataset':sample['dataset'], 'group':sample['group'], 'file':sample['file'], 'method':method,
                       'budget':budget, 'seeds':[e['job']['seed'] for e in entries], 'seed_rmse':[m['complex_rmse'] for m in ms],
                       'seed_rmse_stats':describe([m['complex_rmse'] for m in ms]), 'metrics':{}}
                for field in SCALARS:
                    v = [m[field] for m in ms if field in m]
                    if v:
                        row['metrics'][field] = float(np.median(v))
                for c in ('s11','s21','s22'):
                    for field in ('complex_rmse','magnitude_mae','phase_mae_deg'):
                        row['metrics'][f'{c}_{field}'] = float(np.median([m['channels'][c][field] for m in ms]))
                for g in ('diagonal','near','cross','ports'):
                    v = [m['groups'][g] for m in ms if 'groups' in m and g in m['groups']]
                    if v:
                        row['metrics'][f'group_{g}'] = float(np.median(v))
                for field in ('signed_errors','absolute_errors'):
                    v = [m[field] for m in ms if field in m]
                    if v:
                        row['metrics'][field] = np.median(np.asarray(v),axis=0).tolist()
                row['snapshot_calls'] = float(np.median([x['calls'] for x in snaps]))
                for field in ('elapsed_seconds','optimization_seconds','inference_seconds','forward_seconds','jacobian_seconds','jacobian_calls','forward_calls'):
                    v = [e[field] for e in entries if e.get(field) is not None]
                    if v:
                        row[field] = float(np.median(v))
                rows.append(row)
    # A true S-parameter response is chosen from the median-RMSE seed for dataset R2.
    for dataset in ('synthetic','em'):
        subset = [x for x in samples if x['dataset']==dataset]
        raw_data = {x['file']:parse_file((x['file'], False)) for x in subset}
        for budget in ('5000','10000'):
            for method in METHODS:
                rr = [x for x in rows if x['dataset']==dataset and x['budget']==budget and x['method']==method]
                result = {'n':len(rr), 'metrics':{}}
                for field in scalar_fields:
                    result['metrics'][field] = describe([x['metrics'][field] for x in rr if field in x['metrics']])
                for field in ('snapshot_calls','elapsed_seconds','optimization_seconds','inference_seconds','forward_seconds','jacobian_seconds','jacobian_calls','forward_calls'):
                    result[field] = describe([x[field] for x in rr if field in x])
                for field in ('signed_errors','absolute_errors'):
                    result['metrics'][field] = [describe([x['metrics'][field][j] for x in rr if field in x['metrics']]) for j in range(30)]
                truth=[]; pred=[]; grids=[]
                for sample in subset:
                    entries = rec[(sample['file'],method)]
                    chosen = sorted(entries, key=lambda e:e['snapshots'][budget]['metrics']['complex_rmse'])[len(entries)//2]
                    raw,freq,*_ = raw_data[sample['file']]
                    truth.append(data.s6_to_s2p(raw))
                    pred.append(data.s6_to_s2p(np.asarray(chosen['snapshots'][budget]['metrics']['predicted_s6'])))
                    grids.append(freq)
                result['r2_median_rmse_seed'] = metrics.response_metrics(np.stack(truth),np.stack(pred),np.ones(len(truth),bool)).get('r2') if all(np.array_equal(grids[0],g) for g in grids) else None
                output['summaries'][f'{dataset}:{budget}:{method}'] = result
    rng = np.random.default_rng(20261212)
    nperm, nboot = 19999, 10000
    for dataset in ('synthetic','em'):
        family=[]
        for budget in ('5000','10000'):
            maps = {m:{x['file']:x['metrics']['complex_rmse'] for x in rows if x['dataset']==dataset and x['budget']==budget and x['method']==m} for m in METHODS}
            common = sorted(set.intersection(*(set(maps[m]) for m in METHODS)))
            matrix = np.array([[maps[m][k] for m in METHODS] for k in common])
            fr = stats.friedmanchisquare(*(matrix[:,i] for i in range(len(METHODS))))
            ranks = stats.rankdata(matrix,axis=1); center=(len(METHODS)+1)/2
            observed = float(np.sum((np.mean(ranks,axis=0)-center)**2)); ge=0
            for _ in range(nperm):
                perm = np.argsort(rng.random(ranks.shape),axis=1)
                permuted = np.take_along_axis(ranks,perm,axis=1)
                ge += float(np.sum((np.mean(permuted,axis=0)-center)**2)) >= observed-1e-14
            output['friedman'].append({'dataset':dataset,'budget':budget,'n_filters':len(common),'chi2':float(fr.statistic),'p_chi2':float(fr.pvalue),'p_permutation':(ge+1)/(nperm+1)})
            for a,b in itertools.combinations(METHODS,2):
                va=np.array([maps[a][k] for k in common]);vb=np.array([maps[b][k] for k in common]);diff=va-vb
                w = stats.wilcoxon(diff,zero_method='wilcox',alternative='two-sided',method='auto') if np.any(diff!=0) else None
                u = stats.mannwhitneyu(va,vb,alternative='two-sided',method='auto')
                wins=int(np.sum(diff<0));losses=int(np.sum(diff>0));ties=int(np.sum(diff==0))
                psign=float(stats.binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
                obs=float(np.median(diff)); signs=rng.choice((-1,1),size=(nperm,len(diff)))
                pp=(1+np.count_nonzero(np.abs(np.median(signs*diff,axis=1))>=abs(obs)))/(nperm+1)
                boot=np.median(diff[rng.integers(0,len(diff),size=(nboot,len(diff)))],axis=1)
                family.append({'dataset':dataset,'budget':budget,'a':a,'b':b,'n':len(diff),'wins_a':wins,'wins_b':losses,'ties':ties,
                               'median_difference':obs,'bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist(),
                               'wilcoxon_stat':float(w.statistic) if w else 0.,'wilcoxon_p':float(w.pvalue) if w else 1.,
                               'mww_stat':float(u.statistic),'mww_p':float(u.pvalue),'sign_p':psign,'permutation_p':float(pp)})
        for name in ('wilcoxon','mww','sign','permutation'):
            holm(family,name+'_p',name+'_holm')
        output['tests'].extend(family)
    atomic_json(out/'summary.json',output)
    for dataset in ('synthetic','em'):
        subset=[x for x in samples if x['dataset']==dataset]
        fig,ax=plt.subplots(figsize=(9,5.5),layout='constrained');grid=np.unique(np.geomspace(1,10000,160).astype(int))
        for method in METHODS:
            curves=[]
            for sample in subset:
                entries=rec[(sample['file'],method)]
                seed_curves=[]
                for e in entries:
                    snapshot=e['snapshots']['10000']['metrics']
                    if method=='regressor':
                        seed_curves.append(np.full(len(grid),snapshot['complex_rmse']));continue
                    trace=np.asarray(e.get('trace',[]))
                    if len(trace)==0:
                        continue
                    idx=np.searchsorted(trace[:,0],grid,side='right')-1
                    seed_curves.append(np.where(idx>=0,np.sqrt(trace[np.maximum(idx,0),1]/(3*len(snapshot['predicted_s6']))),np.nan))
                if len(seed_curves)==len(entries):
                    curves.append(np.nanmedian(seed_curves,axis=0))
            if curves:
                a=np.asarray(curves);ax.plot(grid,np.nanmedian(a,axis=0),color=COLORS[method],label=LABELS[method]);ax.fill_between(grid,np.nanquantile(a,.25,axis=0),np.nanquantile(a,.75,axis=0),color=COLORS[method],alpha=.08)
        ax.set(xscale='log',yscale='log',xlabel='Forward calls',ylabel='Complex RMSE',title=f'{dataset}: median over seeds, then filters; bands: filter IQR');ax.grid(alpha=.25);ax.legend(fontsize=8);fig.savefig(out/f'convergence_{dataset}.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
        for ax,budget in zip(axes,('5000','10000')):
            values=[[x['metrics']['complex_rmse'] for x in rows if x['dataset']==dataset and x['budget']==budget and x['method']==m] for m in METHODS]
            ax.boxplot(values,tick_labels=[LABELS[m] for m in METHODS],showfliers=True);ax.set_yscale('log');ax.tick_params(axis='x',labelrotation=40,labelsize=7);ax.set_title(f'{dataset}: {budget}');ax.set_ylabel('Median-seed complex RMSE');ax.grid(alpha=.25)
        fig.savefig(out/f'distribution_{dataset}.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,5),layout='constrained'); fields=('s11_magnitude_mae','s21_magnitude_mae','s22_magnitude_mae');xx=np.arange(len(fields));width=.8/len(METHODS)
        for i,m in enumerate(METHODS):
            y=[output['summaries'][f'{dataset}:10000:{m}']['metrics'][f].get('median',np.nan) for f in fields]
            ax.bar(xx+(i-(len(METHODS)-1)/2)*width,y,width,label=LABELS[m],color=COLORS[m])
        ax.set_xticks(xx,('S11','S21','S22'));ax.set_yscale('log');ax.set_ylabel('Magnitude MAE, median over filters');ax.set_title(f'{dataset}: channel errors at 10000');ax.legend(fontsize=7);ax.grid(axis='y',alpha=.25);fig.savefig(out/f'channels_{dataset}.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained');fields=('group_diagonal','group_near','group_cross','group_ports');xx=np.arange(len(fields));width=.8/len(METHODS)
    for i,m in enumerate(METHODS):
        y=[output['summaries'][f'synthetic:10000:{m}']['metrics'][f].get('median',np.nan) for f in fields]
        ax.bar(xx+(i-(len(METHODS)-1)/2)*width,y,width,label=LABELS[m],color=COLORS[m])
    ax.set_xticks(xx,('diagonal','near','cross','ports'));ax.set_yscale('log');ax.set_ylabel('Aligned parameter-group MAE');ax.set_title('Synthetic: parameter groups at 10000');ax.legend(fontsize=7);ax.grid(axis='y',alpha=.25);fig.savefig(out/'parameter_groups_synthetic.png',dpi=150);plt.close(fig)
    lines=['# Объединённое сравнение шести методов','','16 синтетических и 10 ЭМ-фильтров — подвыборка прежней серии. Для случайных методов пять seed, для детерминированных — один результат прежней серии. Каждый фильтр — единица анализа; показатели случайных методов сначала агрегируются медианой по seed. Пересчёт моделей не выполнялся.','','Вычисления оптимизации включают все вызовы целевой функции, включая отклонённые шаги; оценочные реконструкции посчитаны отдельно в исходных логах. Время измерено при разной параллельной нагрузке. R² вычислен по реальным откликам запуска с медианной RMSE на каждом фильтре; это не усреднение предсказаний.','','## Описательная статистика RMSE','','| Набор | Срез | Метод | n | Среднее | Мин. | Медиана | Std | Макс. | R² | Медиана расчётов |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in output['summaries'].items():
        d,b,m=k.split(':');x=v['metrics']['complex_rmse'];lines.append(f"| {d} | {b} | {LABELS[m]} | {x['n']} | {mdval(x['mean'])} | {mdval(x['min'])} | {mdval(x['median'])} | {mdval(x['std'])} | {mdval(x['max'])} | {mdval(v['r2_median_rmse_seed'])} | {mdval(v['snapshot_calls'].get('median'))} |")
    lines+=['','## Синтетика: параметры при 10 000','','NMAE и Q MAPE — проценты; остальные значения — MAE групп после согласования знаков.','','| Метод | NMAE, % | Q MAPE, % | Диагональ | Ближние | Перекрёстные | Порты |','|---|---:|---:|---:|---:|---:|---:|']
    for m in METHODS:
        x=output['summaries'][f'synthetic:10000:{m}']['metrics'];lines.append('| '+LABELS[m]+' | '+' | '.join(mdval(x[f].get('median')) for f in ('nmae_percent','q_mape_percent','group_diagonal','group_near','group_cross','group_ports'))+' |')
    lines+=['','## Время при 10 000','','Медиана по seed, затем по фильтрам; секунды настенного времени, разные уровни параллельной нагрузки.','','| Набор | Метод | Общее | Оптимизация | Вывод регрессора |','|---|---|---:|---:|---:|']
    for d in ('synthetic','em'):
        for m in METHODS:
            x=output['summaries'][f'{d}:10000:{m}'];lines.append(f"| {d} | {LABELS[m]} | {mdval(x['elapsed_seconds'].get('median'))} | {mdval(x['optimization_seconds'].get('median'))} | {mdval(x['inference_seconds'].get('median'))} |")
    lines+=['','## Критерий Фридмана','','| Набор | Срез | n | χ² | p χ² | p перестановочный |','|---|---:|---:|---:|---:|---:|']
    for x in output['friedman']:
        lines.append(f"| {x['dataset']} | {x['budget']} | {x['n_filters']} | {mdval(x['chi2'])} | {mdval(x['p_chi2'])} | {mdval(x['p_permutation'])} |")
    lines+=['','## Попарные сравнения','','Двусторонний парный Уилкоксон, критерий знаков и парный перестановочный критерий для медианы. MWW приведён только для сопоставления: он не учитывает парность. Holm отдельно для каждого критерия и набора: 30 сравнений (15 пар × 2 среза). Интервал — 95% бутстреп фильтров для медианной разницы A−B. Минимальное p перестановочного теста: 1/20000. Малые различия порядка численной точности могут быть статистически значимыми, но не практически существенными.','','| Набор | Срез | A | B | n | A/B/ничьи | Медиана A−B | 95% ИД | Уилкоксон Holm | Знаков Holm | Перест. Holm | MWW Holm |','|---|---:|---|---|---:|---|---:|---|---:|---:|---:|---:|']
    for x in output['tests']:
        ci=x['bootstrap_ci95'];lines.append(f"| {x['dataset']} | {x['budget']} | {LABELS[x['a']]} | {LABELS[x['b']]} | {x['n']} | {x['wins_a']}/{x['wins_b']}/{x['ties']} | {mdval(x['median_difference'])} | [{mdval(ci[0])}; {mdval(ci[1])}] | {mdval(x['wilcoxon_holm'])} | {mdval(x['sign_holm'])} | {mdval(x['permutation_holm'])} | {mdval(x['mww_holm'])} |")
    lines+=['','EM-группы включают лишь один или два фильтра — достаточных оснований для выводов об отдельных группах нет. R², групповые статистики, отклонения каждого параметра, исходные значения по seed и некорректированные p см. summary.json.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'filters':len(samples),'rows':len(rows),'tests':len(output['tests']),'output':str(out)}))

if __name__ == '__main__':
    main()
