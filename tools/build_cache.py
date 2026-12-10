#!/usr/bin/env python3
"""Сборка числового кэша из .s2p в .npy-шарды (для GPU-станция).

Читает каталог с s2p-файлами, пишет шарды:
  shard_XXXX_s.npy  (n, F, 6) float32  — ReS11, ImS11, ReS21, ImS21, ReS22, ImS22
  shard_XXXX_m.npy  (n, 29)   float32  — только с --labels
  shard_XXXX_q.npy  (n,)      float32  — только с --labels
  shard_XXXX_ids.txt                   — имена файлов
  meta.json                            — сетка частот (Гц), порядок каналов и параметров

Пример:
  python3 build_cache.py --root raw/bp12_.../train --out cache/synth/train --labels
  python3 build_cache.py --root raw/asmbl_..._N0_1000 --out cache/filter/N0
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# Порядок 29 независимых элементов M (0-based, как в case02_reference.POSITIONS):
# 12 диагональных, 11 соседних, 4 перекрёстных, 2 с портами.
POS = ([(i, i) for i in range(12)]
       + [(i, i + 1) for i in range(11)]
       + [(1, 10), (2, 9), (3, 8), (4, 7)]
       + [(0, 12), (11, 13)])
NAMES = [f'M{i + 1}_{j + 1}' for i, j in POS]
UNITS = {'Hz': 1.0, 'KHz': 1e3, 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}
# индексы колонок в файле: f, ReS11, ImS11, ReS21, ImS21, ReS12, ImS12, ReS22, ImS22
COLS = (1, 2, 3, 4, 7, 8)


def parse_file(job):
    path, with_labels = job
    text = Path(path).read_bytes().decode('utf-8', 'replace')
    unit, params, rows = 1.0, None, []
    for line in text.splitlines():
        if not line or line[0] == '!':
            if with_labels and line.startswith('! Parameters'):
                body = line[line.index('{') + 1:line.rindex('}')]
                params = dict(item.strip().split('=', 1)
                              for item in body.split(';') if item.strip())
            continue
        if line[0] == '#':
            parts = line.split()
            unit = UNITS.get(parts[1], 1.0) if len(parts) > 1 else 1.0
            continue
        rows.append(line)

    arr = np.array(' '.join(rows).split(), dtype=np.float64).reshape(-1, 9)
    s = np.ascontiguousarray(arr[:, COLS], dtype=np.float32)
    f = arr[:, 0] * unit

    if params is None:
        return s, f, None, None, Path(path).stem
    try:
        m = np.array([float(params[n]) for n in NAMES], dtype=np.float32)
        q = float(params['Q'])
    except KeyError:
        # Шапка есть, но это не M/Q (например, геометрические параметры
        # ЭМ-модели: cavity_l*, iris_h*). Значит разметки для этой задачи нет.
        return s, f, None, None, Path(path).stem
    return s, f, m, q, Path(path).stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='каталог с .s2p')
    ap.add_argument('--out', required=True, help='каталог для шардов')
    ap.add_argument('--labels', action='store_true', help='читать M и Q из шапки')
    ap.add_argument('--shard', type=int, default=20000)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    files = sorted(str(p) for p in Path(args.root).glob('*.s2p'))
    if args.limit:
        files = files[:args.limit]
    if not files:
        sys.exit(f'нет .s2p в {args.root}')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    f_ref, n_freq, n_ok, n_lab, shard_i = None, 0, 0, 0, 0
    buf_s, buf_m, buf_q, buf_ids = [], [], [], []

    def flush():
        nonlocal buf_s, buf_m, buf_q, buf_ids, shard_i
        if not buf_s:
            return
        s = np.stack(buf_s)
        tag = f'shard_{shard_i:04d}'
        np.save(out / f'{tag}_s.npy', s)
        if args.labels and all(x is not None for x in buf_m):
            np.save(out / f'{tag}_m.npy', np.stack(buf_m))
            np.save(out / f'{tag}_q.npy', np.asarray(buf_q, dtype=np.float32))
        (out / f'{tag}_ids.txt').write_text('\n'.join(buf_ids) + '\n')
        print(f'  {tag}: {len(buf_s)} x {s.shape[1]}', flush=True)
        shard_i += 1
        buf_s, buf_m, buf_q, buf_ids = [], [], [], []

    with Pool(args.workers) as pool:
        for s, f, m, q, name in pool.imap(parse_file,
                                          [(p, args.labels) for p in files],
                                          chunksize=64):
            if s.shape[0] != n_freq:
                if n_freq and s.shape[0] != n_freq:
                    raise SystemExit(f'{name}: {s.shape[0]} != {n_freq} точек')
                n_freq = s.shape[0]
            if f_ref is None:
                f_ref = f
            buf_s.append(s)
            buf_m.append(m)
            n_lab += int(m is not None)
            buf_q.append(q)
            buf_ids.append(name)
            n_ok += 1
            if len(buf_s) >= args.shard:
                flush()
    flush()

    meta = {
        'n_samples': n_ok,
        'n_freq': int(n_freq),
        'frequencies_hz': [float(x) for x in f_ref],
        'channels': ['ReS11', 'ImS11', 'ReS21', 'ImS21', 'ReS22', 'ImS22'],
        'params': NAMES,
        'labels': bool(args.labels and n_lab == n_ok),
        'source': str(args.root),
    }
    (out / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False))
    if args.labels and n_lab < n_ok:
        print(f'  внимание: M/Q найдены только в {n_lab} из {n_ok} файлов — '
              'остальные без разметки', flush=True)
    print(f'готово: {n_ok} примеров, {shard_i} шардов, {int(n_freq)} точек')


if __name__ == '__main__':
    main()
