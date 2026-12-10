"""Дописать строку модели в out/full_bench/summary.tsv по готовым артефактам.

Нужен, когда прогон завершился не через tools/run_full_bench.sh (например, его
убил OOM-killer): обучение и чекпойнт на месте, а строки в сводке нет.

Запуск: python tools/bench_row.py <модель> [rc]
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

model = sys.argv[1]
rc = sys.argv[2] if len(sys.argv) > 2 else '0'
root = pathlib.Path(__file__).resolve().parents[1]
out = root / 'out' / 'full_bench'
summary = out / 'summary.tsv'

tmin = ''
tfile = out / f'{model}.train.time'
if tfile.exists():
    m = re.search(r'TIME\s+([\d.]+)', tfile.read_text(errors='ignore') or '')
    if m:
        tmin = f'{float(m.group(1)) / 60:.1f}'
if not tmin:
    # /usr/bin/time мог быть убит вместе с прогоном — берём счётчик из train.log
    log = out / f'{model}.train.log'
    if log.exists():
        ms = re.findall(r'всего ([\d.]+) мин', log.read_text(errors='ignore'))
        if ms:
            tmin = f'{float(ms[-1]):.1f}'

best = ''
log = out / f'{model}.train.log'
if log.exists():
    ms = re.findall(r'"best_val": ([0-9.]+)', log.read_text(errors='ignore'))
    if ms:
        best = ms[-1]
    else:
        ms = re.findall(r'лучший val loss: ([0-9.]+)', log.read_text(errors='ignore'))
        if ms:
            best = ms[-1]

run = root / 'runs' / f'{model}_800k'


def load(rel: str) -> dict:
    try:
        return json.loads((run / rel / 'metrics.json').read_text())
    except Exception:
        return {}


ev, em, val = load('eval'), load('eval_em'), load('eval_val20k')


def fmt(v, f: str) -> str:
    return format(v, f) if isinstance(v, (int, float)) else ''


row = [model, rc, tmin, best, '0',
       fmt(ev.get('r2'), '.6f'), fmt(ev.get('nmae_percent'), '.3f'),
       fmt(ev.get('magnitude_mae'), '.3e'), fmt(em.get('r2'), '.6f'),
       fmt(em.get('magnitude_mae'), '.3e'), fmt(val.get('r2'), '.6f')]
with summary.open('a') as f:
    f.write('\t'.join(row) + '\n')
print('\t'.join(row))
