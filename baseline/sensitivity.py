"""Насколько R² вообще «видит» каждую группу параметров.

Берём истинные M и Q, портим ОДНУ группу (заменяем на номинал/центр),
оставляя остальные точными, и смотрим, что происходит с R².
Это показывает, за что R² реально борется, а за что — почти нет.

Данные не входят в репозиторий: нужен каталог с синтетическими .s2p.

Запуск:
    python baseline/sensitivity.py --data /path/to/train --n 60
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import case02_reference as ref  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data', default=str(ROOT / 'data/synth/train'),
                help='каталог с синтетическими .s2p (train)')
ap.add_argument('--n', type=int, default=60, help='сколько примеров взять')
args = ap.parse_args()

files = sorted(glob.glob(str(Path(args.data) / '*.s2p')))
if not files:
    sys.exit(f'нет .s2p в {args.data}')
files = files[::max(1, len(files) // args.n)][:args.n]

NOM = ref.nominal_matrix()
QMID = 6500.0

S_true, S_pred = [], []
variants = {k: ([], []) for k in ('cross', 'near', 'diagonal', 'ports', 'Q')}
Mt, Mp, Qt, Qp = [], [], [], []

for p in files:
    f, s = ref.read_s2p(p)
    m, q = ref.read_labels(p)
    S_true.append(s)
    S_pred.append(s)                      # точное восстановление -> R2 = 1

    for group in ('cross', 'near', 'diagonal', 'ports'):
        m_bad = m.copy()
        for i, j in ref.GROUPS[group]:
            m_bad[i, j] = m_bad[j, i] = NOM[i, j]
        variants[group][0].append(ref.forward_s(f, m_bad, q))
    variants['Q'][0].append(ref.forward_s(f, m, QMID))

S_true = np.stack(S_true)

print("Портим одну группу, остальное — точно. R² по реальным примерам:\n")
for group in ('cross', 'near', 'diagonal', 'ports', 'Q'):
    pred = np.stack(variants[group][0])
    rm = ref.response_metrics(S_true, pred)
    # ошибка параметров именно этой группы
    if group == 'Q':
        err = np.mean([abs(QMID - ref.read_labels(p)[1]) / ref.read_labels(p)[1] for p in files]) * 100
        print(f"  Q -> 6500:            R2={rm['r2']:+.5f}  |S|MAE={rm['magnitude_mae']:.2e}  "
              f"(относительная ошибка Q ≈ {err:.0f}%)")
    else:
        errs = []
        for p in files:
            m, _ = ref.read_labels(p)
            errs += [abs(m[i, j] - NOM[i, j]) for i, j in ref.GROUPS[group]]
        print(f"  {group:6s} -> номинал:  R2={rm['r2']:+.5f}  |S|MAE={rm['magnitude_mae']:.2e}  "
              f"(MAE={np.mean(errs):.4f})")
