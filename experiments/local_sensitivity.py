"""Local response sensitivity at the archived regressor + TRF solutions."""
from pipeline import _threads  # noqa: F401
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
from matplotlib.patches import Patch
from pipeline import forward
from pipeline.protocol_worker import atomic_json
from tools.build_cache import parse_file

ROOT=Path(__file__).resolve().parents[1]
CHANNELS=('S11','S21','S22')
GROUPS=('diagonal','near','cross','ports','Q')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def names_and_groups():
    names=[];groups=[]
    for group,positions in forward.ref.GROUPS.items():
        for i,j in positions:
            names.append(f'M{i+1}_{j+1}');groups.append(group)
    names.append('Q');groups.append('Q')
    if len(names)!=30 or tuple(forward.POS)!=tuple(p for ps in forward.ref.GROUPS.values() for p in ps):
        raise ValueError('Parameter ordering mismatch')
    return names,groups


def sensitivity_scores(j,frequency):
    """Returns sqrt(mean-frequency |dS/dz|^2), shape (3,30)."""
    if j.shape!=(len(frequency),3,30) or len(frequency)<2 or np.any(np.diff(frequency)<=0):
        raise ValueError('Unexpected Jacobian shape or non-increasing frequencies')
    return np.sqrt(np.trapezoid(np.abs(j)**2,x=frequency,axis=0)/(frequency[-1]-frequency[0]))


def heatmap(array,frequency,names,title,path,vmin,vmax):
    fig,axes=plt.subplots(1,3,figsize=(17,9),layout='constrained',sharey=True)
    for i,ax in enumerate(axes):
        img=ax.imshow(np.log10(np.maximum(array[:,i,:].T,1e-14)),aspect='auto',origin='lower',
                      extent=[frequency[0]/1e9,frequency[-1]/1e9,-.5,29.5],cmap='viridis',vmin=vmin,vmax=vmax,
                      interpolation='nearest')
        ax.set_title(CHANNELS[i]);ax.set_xlabel('Frequency (GHz)');ax.set_yticks(range(30),names,fontsize=6)
        for y in (11.5,22.5,26.5,28.5):
            ax.axhline(y,color='white',linewidth=.55,alpha=.7)
    axes[0].set_ylabel('Parameter; derivative per unit normalized z')
    fig.colorbar(img,ax=axes,label='log10 |dS/dz|',shrink=.75);fig.suptitle(title,fontsize=12)
    fig.savefig(path,dpi=130);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--combined',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();source=args.combined.resolve();out=args.out.resolve()
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    old=json.loads((Path(manifest['previous'])/'manifest.json').read_text(encoding='utf-8'))
    if sha(ROOT/'pipeline/forward.py')!=old['source_hashes']['pipeline\\forward.py']:
        raise ValueError('Forward implementation differs')
    stats_path=Path(old['run'])/'stats.npz'
    if sha(stats_path)!=manifest['artifacts']['stats.npz']:
        raise ValueError('Normalization stats differ')
    names,groups=names_and_groups();groups=np.asarray(groups)
    with np.load(stats_path) as st:
        lo=st['target_lo'].astype(float);hi=st['target_hi'].astype(float)
    scale=(hi-lo)/2
    if lo.shape!=(30,) or np.any(scale<=0):
        raise ValueError('Invalid normalization')
    links={x['file']:Path(x['path']) for x in manifest['original_logs'] if x['method']=='regressor_trf'}
    if len(manifest['selection'])!=26 or len(links)!=26:
        raise ValueError('Selection or result count differs')
    for sample in manifest['selection']:
        if sha(sample['file'])!=sample['sha256']:
            raise ValueError(f'Input changed: {sample["file"]}')
        if sample['file'] not in links:
            raise ValueError('Missing prior solution')
    out.mkdir(parents=True,exist_ok=False);(out/'jacobians').mkdir();(out/'filter_heatmaps').mkdir()
    started=time.monotonic();stamp=datetime.now(timezone.utc).isoformat();counts={'forward':0,'jacobian':0,'fd_forward':0}
    plan={'started_utc':stamp,'source_manifest':str(source/'manifest.json'),'source_manifest_sha256':sha(source/'manifest.json'),
          'forward_sha256':sha(ROOT/'pipeline/forward.py'),'reference_sha256':sha(ROOT/'tools/case02_reference.py'),
          'analysis_code_sha256':sha(Path(__file__)),'stats_sha256':sha(stats_path),'selection':manifest['selection'],
          'solution_method':'regressor_trf','solution_budget':'10000','frequency_grid':'original of each filter',
          'parameter_names':names,'parameter_groups':groups.tolist(),'lo':lo.tolist(),'hi':hi.tolist(),
          'scaling':'z = 2(x-lo)/(hi-lo)-1; dS/dz = dS/dx * (hi-lo)/2',
          'sensitivity':'sqrt(integral(abs(dS/dz)^2 df)/frequency_span), per channel; RMS across 3 channels',
          'group_sensitivity':'RMS across parameters (not sum); group_energy_share is normalized sum of squared scores, not variance decomposition',
          'scope':'local model sensitivity at estimated solution; no retraining and no optimization'}
    atomic_json(out/'manifest.json',plan)
    records=[];arrays=[];fd_results=[];seen=set();rng=np.random.default_rng(20261212)
    with (out/'progress.jsonl').open('a',encoding='utf-8',buffering=1) as log:
        for sample in manifest['selection']:
            begin=time.monotonic();previous=json.loads(links[sample['file']].read_text(encoding='utf-8'))
            if previous.get('status')!='completed' or previous['job']['method']!='regressor_trf':
                raise ValueError('Prior solution unavailable')
            snap=previous['snapshots']['10000'];z=np.asarray(snap['z'],dtype=float);x=lo+(z+1)*scale
            if not np.allclose(x,snap['metrics']['x'],rtol=1e-12,atol=1e-12):
                raise ValueError('Saved point does not match normalization')
            if np.any(z < -1-1e-9) or np.any(z > 1+1e-9):
                raise ValueError('Point outside bounds')
            raw,freq,*_=parse_file((sample['file'],False));omg=forward.omega_of(freq)
            t=time.monotonic();s,b,a=forward.forward(x[None,:],omg);forward_seconds=time.monotonic()-t;counts['forward']+=1
            prior=np.asarray(snap['metrics']['predicted_s6']);prior=prior[:,::2]+1j*prior[:,1::2]
            response_diff=float(np.max(np.abs(s[0]-prior)))
            if response_diff>1e-8:
                raise ValueError(f'Prior response changed: {response_diff}')
            t=time.monotonic();j=forward.jacobian(x[None,:],omg,b,a)[0]*scale;jac_seconds=time.monotonic()-t;counts['jacobian']+=1
            if not np.isfinite(j).all():
                raise ValueError('Non-finite derivative')
            sc=sensitivity_scores(j,freq);overall=np.sqrt(np.mean(sc**2,axis=0));energies=np.array([np.sum(overall[groups==g]**2) for g in GROUPS]);energy_sum=float(np.sum(energies))
            group_rms={g:float(np.sqrt(np.mean(overall[groups==g]**2))) for g in GROUPS}
            group_share={g:float(v/energy_sum) if energy_sum else 0. for g,v in zip(GROUPS,energies)}
            stem=f"{sample['dataset']}_{sample['group']}_{sample['seed']:02d}"
            file=out/'jacobians'/f'{stem}.npz'
            np.savez_compressed(file,frequency_hz=freq,parameter_x=x,parameter_z=z,scale=scale,response=s[0],jacobian_dS_dz=j,channel_rms=sc,overall_rms=overall)
            record={'id':stem,'dataset':sample['dataset'],'group':sample['group'],'file':sample['file'],'input_sha256':sample['sha256'],
                    'original_log':str(links[sample['file']]),'original_log_sha256':sha(links[sample['file']]),'solution_calls':snap['calls'],
                    'source_rmse':snap['metrics']['complex_rmse'],'frequency_count':len(freq),'frequency_min_hz':float(freq[0]),'frequency_max_hz':float(freq[-1]),
                    'active_bound_parameters':[names[i] for i in np.flatnonzero(np.abs(z)>=1-1e-8)],'response_max_abs_difference':response_diff,
                    'channel_rms':sc.tolist(),'overall_rms':overall.tolist(),'group_rms':group_rms,'group_energy_share':group_share,
                    'forward_seconds':forward_seconds,'jacobian_seconds':jac_seconds,'jacobian_file':str(file),'seed':sample['seed']}
            records.append(record);arrays.append((record,freq,j))
            if sample['dataset'] not in seen:
                seen.add(sample['dataset']);h=1e-5;direction=rng.normal(size=30);direction[np.abs(z)>1-10*h]=0
                if np.linalg.norm(direction)==0:
                    raise ValueError('No feasible direction for finite difference check')
                direction/=np.linalg.norm(direction)
                plus=forward.forward((lo+(z+h*direction+1)*scale)[None,:],omg)[0][0]
                minus=forward.forward((lo+(z-h*direction+1)*scale)[None,:],omg)[0][0];counts['fd_forward']+=2
                fd=(plus-minus)/(2*h);ad=np.einsum('fcp,p->fc',j,direction)
                error=float(np.linalg.norm(fd-ad)/max(np.linalg.norm(fd),1e-15))
                check={'dataset':sample['dataset'],'filter':stem,'step_z':h,'relative_l2_error':error,'forward_calls':2,'active_components_zeroed':True}
                fd_results.append(check)
                if error>1e-5:
                    raise ValueError(f'Directional finite-difference check failed: {error}')
            log.write(json.dumps({'event':'filter_complete','id':stem,'utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-begin,'forward_seconds':forward_seconds,'jacobian_seconds':jac_seconds,'response_max_abs_difference':response_diff},ensure_ascii=False)+'\n')
            print(json.dumps({'completed':len(records),'total':26,'id':stem,'seconds':round(time.monotonic()-begin,3)},ensure_ascii=False),flush=True)
    # Shared colour scale: meaningful comparison across filters and data sets.
    all_logs=np.concatenate([np.log10(np.maximum(np.abs(j).ravel(),1e-14)) for _,_,j in arrays])
    vmin=float(np.floor(np.quantile(all_logs,.01)));vmax=float(np.ceil(np.quantile(all_logs,.99)))
    vmin=max(vmin,-14);vmax=max(vmax,vmin+1)
    for record,freq,j in arrays:
        heatmap(np.abs(j),freq,names,f"{record['id']} • {Path(record['file']).name}",out/'filter_heatmaps'/f"{record['id']}.png",vmin,vmax)
    summary={'parameters':names,'groups':groups.tolist(),'channels':CHANNELS,'counts':counts,'finite_difference':fd_results,'heatmap_log10_limits':[vmin,vmax],'filters':records,'datasets':{}}
    with (out/'per_filter_parameters.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['dataset','group','filter_id','input_file','parameter','parameter_group','channel','rms_abs_dS_dz'])
        for r in records:
            for k,name in enumerate(names):
                for c,channel in enumerate(CHANNELS):
                    writer.writerow([r['dataset'],r['group'],r['id'],r['file'],name,groups[k],channel,r['channel_rms'][c][k]])
                writer.writerow([r['dataset'],r['group'],r['id'],r['file'],name,groups[k],'all',r['overall_rms'][k]])
    fig,axes=plt.subplots(1,2,figsize=(15,5.5),layout='constrained')
    for ax,dataset in zip(axes,('synthetic','em')):
        selected=[(r,f,j) for r,f,j in arrays if r['dataset']==dataset]; low=max(f[0] for _,f,_ in selected);high=min(f[-1] for _,f,_ in selected)
        if not low<high:
            raise ValueError('No common frequency range')
        grid=np.linspace(low,high,401);interp=[]
        for _,f,j in selected:
            mag=np.abs(j);arr=np.empty((len(grid),3,30))
            for c in range(3):
                for k in range(30):
                    arr[:,c,k]=np.interp(grid,f,mag[:,c,k])
            interp.append(arr)
        med=np.median(interp,axis=0)
        np.savez_compressed(out/f'{dataset}_median_heatmap.npz',frequency_hz=grid,median_abs_dS_dz=med)
        heatmap(med,grid,names,f'{dataset}: median over {len(selected)} filters; common frequency range',out/f'{dataset}_median_heatmap.png',vmin,vmax)
        vals=np.array([r['overall_rms'] for r,_,_ in selected]);m=np.median(vals,axis=0);q25=np.quantile(vals,.25,axis=0);q75=np.quantile(vals,.75,axis=0)
        order=np.argsort(m)[::-1];ax.bar(np.arange(30),m[order],color=[{'diagonal':'#377eb8','near':'#4daf4a','cross':'#984ea3','ports':'#ff7f00','Q':'#e41a1c'}[groups[i]] for i in order]);ax.errorbar(np.arange(30),m[order],yerr=[m[order]-q25[order],q75[order]-m[order]],fmt='none',ecolor='black',elinewidth=.6,capsize=1)
        ax.set_xticks(np.arange(30),[names[i] for i in order],rotation=75,ha='right',fontsize=7);ax.set_yscale('log');ax.set_ylabel('RMS |dS/dz|; median and filter IQR');ax.set_title(f'{dataset}: {len(selected)} filters');ax.grid(axis='y',alpha=.2)
        summary['datasets'][dataset]={'n':len(selected),'common_frequency_hz':[float(low),float(high)],'median_parameter_rms':m.tolist(),
            'q25_parameter_rms':q25.tolist(),'q75_parameter_rms':q75.tolist(),'ranking':[{'parameter':names[i],'group':str(groups[i]),'median_rms':float(m[i])} for i in order],
            'group_median_rms':{g:float(np.median([r['group_rms'][g] for r,_,_ in selected])) for g in GROUPS},
            'group_median_energy_share':{g:float(np.median([r['group_energy_share'][g] for r,_,_ in selected])) for g in GROUPS}}
    fig.legend(handles=[Patch(color=c,label=g) for g,c in (('diagonal','#377eb8'),('near','#4daf4a'),('cross','#984ea3'),('ports','#ff7f00'),('Q','#e41a1c'))],loc='lower center',bbox_to_anchor=(.5,-.05),ncol=5,fontsize=8)
    fig.savefig(out/'parameter_ranking.png',dpi=150,bbox_inches='tight');plt.close(fig)
    atomic_json(out/'summary.json',summary)
    lines=['# Локальная чувствительность S к параметрам','','16 синтетических и 10 ЭМ-фильтров. Точки — сохранённые результаты «регрессор + TRF» на срезе 10000; расчёт на исходной частотной сетке каждого фильтра. Оптимизация и обучение не выполнялись.','','Нормировка: z = 2(x−lo)/(hi−lo)−1; dS/dz = dS/dx · (hi−lo)/2. Единица z соответствует половине исходного диапазона. Это локальная производная комплексного S, а не процент ошибки и не производная модуля S.','','Параметрический показатель: sqrt(среднее по трём каналам и интегралу по частоте от |dS/dz|²); интеграл делится на ширину частотного диапазона. Групповой показатель — RMS по параметрам группы, чтобы группы разного размера были сопоставимы; диапазон величин не интерпретируется как вероятность или причинный вклад.','','## Сводка по группам','','| Набор | n | '+ ' | '.join(GROUPS)+' |','|---|---:|'+'---:|'*len(GROUPS)]
    for d in ('synthetic','em'):
        r=summary['datasets'][d];lines.append(f"| {d} | {r['n']} | "+' | '.join(f"{r['group_median_rms'][g]:.6g}" for g in GROUPS)+' |')
    lines+=['','## Пять наиболее чувствительных параметров','','| Набор | Место | Параметр | Группа | Медиана RMS |','|---|---:|---|---|---:|']
    for d in ('synthetic','em'):
        for i,r in enumerate(summary['datasets'][d]['ranking'][:5],1):
            lines.append(f"| {d} | {i} | {r['parameter']} | {r['group']} | {r['median_rms']:.6g} |")
    lines+=['','## Проверки и ограничения','',f"Основной расчёт: {counts['forward']} forward и {counts['jacobian']} якобианов. Дополнительная проверка конечной разностью: {counts['fd_forward']} forward (две точки в каждом наборе). Исходный отклик сверяли с журналом предыдущего эксперимента; значения контрольных сумм — в manifest.json.",'',
            'Чувствительность локальная и зависит от выбранного решения, диапазонов и частотной сетки. Строки медианных карт получены интерполяцией модулей производных на общую часть диапазона без экстраполяции, затем медианой по фильтрам; это не является якобианом одного фильтра. Неравномерная сетка учитывается трапециевидным интегрированием.','',
            'Шум и ковариация измерений не заданы; равные веса каналов не являются моделью измерительной неопределённости. По одному-два ЭМ-фильтра в группе недостаточно для обобщения на группы. Индивидуальная чувствительность не доказывает различимость параметров: их совместное влияние и SVD здесь не рассчитывались.']
    for r in fd_results:
        lines.append(f"- Проверка направления {r['dataset']}: относительная ошибка {r['relative_l2_error']:.3g}.")
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    atomic_json(out/'completion.json',{'started_utc':stamp,'finished_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-started,'counts':counts,'filters':len(records),'finite_difference':fd_results})
    print(json.dumps({'status':'completed','filters':len(records),'counts':counts,'elapsed_seconds':time.monotonic()-started},ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
