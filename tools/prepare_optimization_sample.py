"""Create the fixed random test subset used by the optimization benchmark."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',required=True,help='directory containing organizer test .s2p files')
p.add_argument('--out',default='.scratch/comparison-input')
p.add_argument('--seed',type=int,default=20261210)
p.add_argument('--count',type=int,default=20)
a=p.parse_args()
files=sorted(Path(a.source).glob('*.s2p'))
if len(files)<a.count or a.count<1:
    p.error('not enough source files')
out=Path(a.out)
out.mkdir(parents=True,exist_ok=True)
if any(out.iterdir()):
    p.error('output directory must be empty')
selected=np.sort(np.random.default_rng(a.seed).choice(len(files),size=a.count,replace=False))
for i in selected:
    shutil.copyfile(files[i],out/files[i].name)
manifest={'seed':a.seed,'population':len(files),'selected':[files[i].name for i in selected]}
(out.parent/'comparison-sample.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(f'Copied {len(selected)} of {len(files)} samples to {out}')
