"""Добавить белый шум в кэш S-параметров, сохранив метки M/Q.

Зачем: на синтетическом test отклик почти однозначно определяет 30 параметров,
поэтому любая подгонка по отклику упирается в шум float32 (NMAE ~0.02 %), и
сравнивать методы по качеству параметров не на чем. В ЭМ-данных невязка после
подгонки ~3·10⁻² (в Σ|r|² на пример), т.е. отклик согласуется с моделью лишь
приближённо, и параметры становятся неоднозначными. Этот скрипт переносит
неоднозначность на синтетику с известными метками.

Уровень σ откалиброван по сетке (300 примеров, cnn_attn_800k): при σ=10⁻⁴
база даёт NMAE 2.5 %, после TRF 0.35 %; σ=3·10⁻⁴ — 5.5 % → 0.44 % (медиана
0.07 %); σ=10⁻³ — 13.3 % → 3.45 %, но p90 15.7 % (часть примеров не
сходится); σ=4·10⁻³ — база 33 %, режим вырожденный. Рабочая точка —
σ=3·10⁻⁴: сеть ещё работает, а подгонка ограничена шумом, а не полом float32.

Шум добавляется в те же 6 каналов, что лежат в кэше (сырые S с d² портов),
поэтому он попадает и во вход сети (после deembed), и в S_in, по которому
идёт подгонка, — как у измерений.

Запуск:
    python tools/add_noise.py --src cache/synth/test --dst cache/synth/test_noisy \
        --sigma 4e-3 --seed 123
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

TEXT_FILES = ('meta.json', 'shard_0000_ids.txt')


def add_noise(src: Path, dst: Path, sigma: float, seed: int) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    shards = sorted(src.glob('shard_*_s.npy'))
    if not shards:
        raise SystemExit(f'нет shard_*_s.npy в {src}')
    for sp in shards:
        s = np.load(sp)
        noisy = (s + rng.normal(0.0, sigma, size=s.shape)).astype(np.float32)
        np.save(dst / sp.name, noisy)
        for suf in ('_m.npy', '_q.npy'):
            name = sp.name.replace('_s.npy', suf)
            if (src / name).exists():
                np.save(dst / name, np.load(src / name))
        ids = sp.name.replace('_s.npy', '_ids.txt')
        if (src / ids).exists():
            shutil.copyfile(src / ids, dst / ids)

    meta = json.loads((src / 'meta.json').read_text())
    meta['source'] = f'{meta.get("source", src.name)} + noise sigma={sigma:g}'
    meta['noise_sigma'] = float(sigma)
    (dst / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f'{dst}: шум σ={sigma:g}, шардов {len(shards)}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='каталог кэша-источника')
    ap.add_argument('--dst', required=True, help='куда писать шумную копию')
    ap.add_argument('--sigma', type=float, default=3e-4,
                    help='СКО на Re/Im-компоненту S (по умолчанию 3e-4 — см. калибровку в docstring)')
    ap.add_argument('--seed', type=int, default=123)
    args = ap.parse_args()
    add_noise(Path(args.src), Path(args.dst), args.sigma, args.seed)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
