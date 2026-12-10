"""Summarize frequency distribution of already calculated local Jacobians."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pipeline import forward
from pipeline.protocol_worker import atomic_json


def integrate_band(f,power,lo,hi):
    if not f[0] <= lo < hi <= f[-1]:
        raise ValueError('Passband outside observed grid')
    grid=np.r_[lo,f[(f>lo)&(f<hi)],hi]
    interpolated=np.column_stack([np.interp(grid,f,power[:,i]) for i in range(power.shape[1])])
    return np.trapezoid(interpolated,x=grid,axis=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args();root=args.root.resolve()
    s=json.loads((root/'summary.json').read_text(encoding='utf-8'));lo=forward.ref.F0_HZ-forward.ref.BW_HZ/2;hi=forward.ref.F0_HZ+forward.ref.BW_HZ/2
    result={'band_hz':[lo,hi],'description':'Per filter/channel, fraction of frequency-integral sum_j |dS/dz_j|^2 in nominal band; linear interpolation of energy at band endpoints. This is not a variance decomposition or measurement information.','filters':[],'dataset':{}}
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    for ax,dataset in zip(axes,('synthetic','em')):
        records=[x for x in s['filters'] if x['dataset']==dataset];grid=np.linspace(*s['datasets'][dataset]['common_frequency_hz'],801);curves=[];ratios=[]
        for r in records:
            with np.load(r['jacobian_file']) as z:
                f=z['frequency_hz'];j=z['jacobian_dS_dz'];power=np.sum(abs(j)**2,axis=2);total=np.trapezoid(power,x=f,axis=0);part=integrate_band(f,power,lo,hi)
                if np.any(total<=0):
                    raise ValueError('zero sensitivity energy')
                ratios.append(part/total);result['filters'].append({'dataset':dataset,'id':r['id'],'fraction_by_channel':dict(zip(s['channels'],map(float,part/total))),'fraction_all':float(part.sum()/total.sum())})
                curves.append(np.column_stack([np.interp(grid,f,np.sqrt(power[:,c]/30)) for c in range(3)]))
        curves=np.array(curves);ratios=np.array(ratios);median=np.median(curves,axis=0)
        for c,ch in enumerate(s['channels']):
            ax.plot(grid/1e9,median[:,c],label=ch);ax.fill_between(grid/1e9,np.quantile(curves[:,:,c],.25,axis=0),np.quantile(curves[:,:,c],.75,axis=0),alpha=.08)
        ax.axvspan(lo/1e9,hi/1e9,alpha=.12,color='gray',label='nominal passband');ax.set_yscale('log');ax.grid(alpha=.25);ax.set_title(f'{dataset}: {len(records)} filters');ax.set_xlabel('Frequency (GHz)');ax.set_ylabel('RMS |dS/dz| across 30 parameters');ax.legend(fontsize=8)
        result['dataset'][dataset]={'n':len(records),'median_fraction_by_channel':dict(zip(s['channels'],map(float,np.median(ratios,axis=0)))),
                                    'q25_fraction_by_channel':dict(zip(s['channels'],map(float,np.quantile(ratios,.25,axis=0)))),
                                    'q75_fraction_by_channel':dict(zip(s['channels'],map(float,np.quantile(ratios,.75,axis=0))))}
    fig.suptitle('Local frequency sensitivity; median over filters, bands: filter IQR');fig.savefig(root/'frequency_profile.png',dpi=150);plt.close(fig)
    atomic_json(root/'frequency_band_summary.json',result)
    report=root/'frequency_summary.md';lines=['# Частотное распределение локальной чувствительности','','Номинальная полоса 12,7095–12,7505 ГГц. Значение — доля интеграла по частоте от суммы |dS/dz|² по 30 параметрам, попадающая в эту полосу; сначала для каждого фильтра, затем медиана по фильтрам. Значение не является долей дисперсии или количеством информации измерения. Интерполяция на границах полосы линейная, без экстраполяции.','','| Набор | n | S11 | S21 | S22 |','|---|---:|---:|---:|---:|']
    for d in ('synthetic','em'):
        x=result['dataset'][d];lines.append(f"| {d} | {x['n']} | "+' | '.join(f"{100*x['median_fraction_by_channel'][c]:.2f}%" for c in s['channels'])+' |')
    report.write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(result['dataset'],ensure_ascii=False))

if __name__=='__main__':
    main()
