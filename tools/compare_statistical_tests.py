"""Secondary post-hoc statistical analysis of existing protocol results.

Mann-Whitney is reported as an independence-assuming diagnostic: observations
here are paired by sample, so its p-values are not confirmatory.
"""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import mannwhitneyu, wilcoxon, binomtest, friedmanchisquare, rankdata

METHODS=('regressor','trf','lbfgsb','lsrtde','regressor_trf','regressor_lbfgsb')

def holm(items, field):
    ordered=sorted((r for r in items if r[field] is not None),key=lambda r:r[field])
    previous=0.0
    # 30 planned tests per dataset per criterion, including any noncomputable cases.
    for i,r in enumerate(ordered):
        previous=max(previous,min(1.0,(30-i)*r[field]))
        r[field+'_holm']=previous


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    root=args.root; records=[]
    for path in (root/'jobs').glob('*.json'):
        if path.name.endswith('.task.json'):
            continue
        d=json.loads(path.read_text(encoding='utf-8'))
        if d.get('status')=='completed':
            records.append(d)
    results=[]; omni=[]
    for dataset in ('synthetic','em'):
        family=[]
        for budget in ('5000','10000'):
            maps={m:{r['job']['file']:r['snapshots'][budget]['metrics']['complex_rmse'] for r in records
                     if r['job']['dataset']==dataset and r['job']['method']==m and budget in r.get('snapshots',{}) and 'metrics' in r['snapshots'][budget]} for m in METHODS}
            common=sorted(set.intersection(*(set(maps[m]) for m in METHODS)))
            mat=np.array([[maps[m][k] for m in METHODS] for k in common])
            if len(common)>=2:
                ft=friedmanchisquare(*(mat[:,i] for i in range(len(METHODS))))
                ranks=rankdata(mat,axis=1,method='average').mean(axis=0)
                rank_matrix=rankdata(mat,axis=1,method='average')
                n,k=rank_matrix.shape
                tie=sum(sum(c**3-c for c in np.unique(row,return_counts=True)[1]) for row in rank_matrix)
                correction=1-tie/(n*(k**3-k))
                rng=np.random.default_rng(20261210)
                hits=0; permutations=99999
                for start in range(0,permutations,1000):
                    count=min(1000,permutations-start)
                    perm=np.argsort(rng.random((count,n,k)),axis=2)
                    shuffled=np.take_along_axis(np.broadcast_to(rank_matrix,(count,n,k)),perm,axis=2)
                    stat=(12/(n*k*(k+1))*(shuffled.sum(axis=1)**2).sum(axis=1)-3*n*(k+1))/correction
                    hits+=int(np.sum(stat>=ft.statistic-1e-10))
                omni.append({'dataset':dataset,'budget':budget,'n_blocks':n,'statistic':float(ft.statistic),'p':float(ft.pvalue),
                             'permutation_p':float((hits+1)/(permutations+1)), 'permutations':permutations,
                             'mean_ranks':dict(zip(METHODS,map(float,ranks)))})
            for a,b in itertools.combinations(METHODS,2):
                common_pair=sorted(set(maps[a]) & set(maps[b]));x=np.array([maps[a][k] for k in common_pair]);y=np.array([maps[b][k] for k in common_pair]); diff=x-y
                if not len(diff):
                    continue
                mw=mannwhitneyu(x,y,alternative='two-sided',method='asymptotic',use_continuity=True)
                nonzero=diff[diff!=0];wins=int(np.sum(diff<0));loss=int(np.sum(diff>0));ties=int(np.sum(diff==0))
                if len(nonzero):
                    # exact when there are no ties; auto selects a suitable method.
                    w=wilcoxon(diff,alternative='two-sided',zero_method='wilcox',method='auto')
                    wp=float(w.pvalue);ws=float(w.statistic)
                    sp=float(binomtest(wins,wins+loss,.5,alternative='two-sided').pvalue)
                else:
                    wp=sp=1.0
                    ws=0.0
                r={'dataset':dataset,'budget':budget,'a':a,'b':b,'n':len(x),'mw_u_a':float(mw.statistic),'mw_p':float(mw.pvalue),'paired_w_stat':ws,'paired_w_p':wp,'sign_p':sp,'wins_a':wins,'ties':ties,'wins_b':loss,'median_delta':float(np.median(diff))}
                family.append(r)
        for field in ('mw_p','paired_w_p','sign_p'):
            holm(family,field)
        results.extend(family)
    out={'scipy_version':scipy.__version__,'metric':'per-filter complex RMSE; lower is better','mw_warning':'The samples are paired; independent-sample Mann-Whitney p-values are descriptive only.', 'methods':{'mann_whitney':'two-sided asymptotic with continuity and tie correction','wilcoxon':'two-sided, scipy auto, zero_method=wilcox','sign':'two-sided exact binomial, zero differences excluded','friedman':'chi-square approximation, complete blocks','holm':'30 comparisons per dataset and criterion: 15 pairs times two budgets'},'omnibus':omni,'comparisons':results}
    target=root/'statistical_checks.json';target.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# Дополнительные критерии','',out['mw_warning'],'',f"SciPy {scipy.__version__}; Holm: 30 проверок на набор и критерий.",'','## Фридман','', '| Набор | Срез | n фильтров | χ² | p χ² | p перестановочный |','|---|---:|---:|---:|---:|---:|']
    for o in omni:
        lines.append(f"| {o['dataset']} | {o['budget']} | {o['n_blocks']} | {o['statistic']:.6g} | {o['p']:.6g} | {o['permutation_p']:.6g} |")
    for dataset in ('synthetic','em'):
      for budget in ('5000','10000'):
       lines += ['',f'## {dataset}: {budget}','','| A | B | n | U(A) | MWW p | MWW Holm p* | W | Wilcoxon p | Wilcoxon Holm p | Знаков p | Знаков Holm p | A/B/ничьи | медиана A−B |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|']
       for t in results:
        if t['dataset']!=dataset or t['budget']!=budget:
            continue
        def f(k):return f'{t[k]:.6g}' if t.get(k) is not None else '—'
        lines.append('| '+' | '.join([t['a'],t['b'],str(t['n']),f('mw_u_a'),f('mw_p'),f('mw_p_holm'),f('paired_w_stat'),f('paired_w_p'),f('paired_w_p_holm'),f('sign_p'),f('sign_p_holm'),f"{t['wins_a']}/{t['wins_b']}/{t['ties']}",f('median_delta')])+' |')
       lines+=['','* MWW игнорирует парную структуру, значения p приведены лишь как диагностический расчёт.','']
    (root/'statistical_checks.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'omnibus':omni,'comparisons':len(results),'path':str(target)},ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
