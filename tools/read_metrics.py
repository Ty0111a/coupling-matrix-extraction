#!/usr/bin/env python3
"""Печать сводки metrics.json по прогонам: python tools/read_metrics.py runs/*/eval*"""
import json
import sys
from pathlib import Path

paths = sys.argv[1:] or [str(p) for p in sorted(Path('runs').glob('*/eval*/metrics.json'))]
for item in paths:
    p = Path(item)
    if p.is_dir():
        p = p / 'metrics.json'
    if not p.exists():
        print(f'{item}: нет файла')
        continue
    m = json.loads(p.read_text())
    name = str(p.parent)
    # включённые режимы инференса и их время
    modes = []
    if m.get('refine_iters'):
        modes.append(f"refine {m['refine_iters']} ({m.get('refine_sec', 0):.0f} s)")
    if m.get('direct_opt_epochs'):
        modes.append(f"do {m['direct_opt_epochs']}ep lr {m.get('direct_opt_lr', float('nan'))} "
                     f"sel {m.get('direct_opt_select', '?')} ({m.get('direct_opt_sec', 0):.0f} s)")
    print(f"{name:32s} R2 {m.get('r2'):.6f}  magMAE {m.get('magnitude_mae'):.2e}  "
          f"NMAE {m.get('nmae_percent', float('nan')):.3f}%  "
          f"phase {m.get('phase_mae_deg', float('nan')):.3f} deg  "
          f"{'; '.join(modes) or 'cnn'}  n={m.get('n_total')}")
    g = m.get('nmae_groups')
    if g:
        print('    группы: ' + ', '.join(f'{k}={v:.3f}' for k, v in g.items()))
