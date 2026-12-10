"""Что даёт «грубое извлечение» по сравнению с честным: R² vs MAE параметров.

Оценивает пять уровней «усилия» на реальных синтетических примерах:
  A. вообще без извлечения: M = номинал, Q = 6500 (центр распределения)
  B. M = номинал, подбирается только Q
  C. подбирается только диагональ (12) + Q
  D. полный поиск 30 параметров, но «наспех» (max_nfev=20)
  E. полный поиск 30 параметров, сходимость (max_nfev=600)

Данные не входят в репозиторий: нужен каталог с синтетическими .s2p
(у организатора — `.../bp12_assembly_synth_dataset_1000k_s2p/train`).

Запуск:
    python baseline/levels_of_effort.py --data /path/to/train --n 40
"""
import argparse
import glob
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import case02_reference as ref  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data', default=str(ROOT / 'data/synth/train'),
                help='каталог с синтетическими .s2p (train)')
ap.add_argument('--n', type=int, default=40, help='сколько примеров взять')
args = ap.parse_args()

files = sorted(glob.glob(str(Path(args.data) / '*.s2p')))
if not files:
    sys.exit(f'нет .s2p в {args.data}')
files = files[::max(1, len(files) // args.n)][:args.n]

POS = ref.POSITIONS                      # (диагональ 12, соседние 11, перекрёстные 4, порты 2)
GROUPS = ref.GROUPS
W = np.array([1.2] * 12 + [0.1] * 11 + [0.01] * 4 + [0.1] * 2)   # полуширины «ящика»
QMID, QHW = 6500.0, 1000.0
NOM = ref.nominal_matrix()
NOMV = np.array([NOM[i, j] for i, j in POS])


def build(x):
    """x = 29 значений M + Q  ->  (M 14x14, Q)."""
    m = np.zeros((14, 14))
    for v, (i, j) in zip(x[:29], POS):
        m[i, j] = m[j, i] = v
    return m, float(x[29])


def residual(x, f, s_true, mask):
    m, q = build(x)
    if q <= 0:
        return np.full(6 * len(f), 1e3)
    s = ref.forward_s(f, m, q)
    r = (s - s_true)[:, (0, 1, 1), (0, 0, 1)]          # S11, S21, S22, форма (F, 3)
    return np.concatenate([r.real.ravel(), r.imag.ravel()])


def fit(f, s_true, mode):
    """mode: 'q' | 'diagq' | 'full'. Возвращает вектор 30."""
    x0 = np.concatenate([NOMV, [QMID]])
    lo = np.concatenate([NOMV - W, [QMID - QHW]])
    hi = np.concatenate([NOMV + W, [QMID + QHW]])
    if mode == 'q':
        free = np.array([29])
    elif mode == 'diagq':
        free = np.arange(13)
    else:
        free = np.arange(30)

    def res_sub(z, f, s, mask):
        x = x0.copy()
        x[free] = z
        return residual(x, f, s, mask)

    kw = dict(method='trf', bounds=(lo[free], hi[free]))
    if mode == 'full':
        kw.update(max_nfev=600, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    elif mode == 'full_loose':
        kw.update(max_nfev=20, ftol=1e-6, xtol=1e-6)
    out = least_squares(res_sub, x0[free], args=(f, s_true, None), **kw)
    x = x0.copy()
    x[free] = out.x
    return x


def evaluate(name, predict, data):
    """predict(f, s) -> (M, Q). Считает R² и MAE параметров через хелперы кейса."""
    S_true, S_pred, Mt, Mp, Qt, Qp = [], [], [], [], [], []
    t0 = time.time()
    for f, s, m, q in data:
        m_hat, q_hat = predict(f, s)
        S_true.append(s)
        S_pred.append(ref.forward_s(f, m_hat, q_hat))
        Mt.append(m)
        Mp.append(m_hat)
        Qt.append(q)
        Qp.append(q_hat)
    rm = ref.response_metrics(np.stack(S_true), np.stack(S_pred))
    pm = ref.parameter_metrics(np.stack(Mt), np.stack(Mp), np.array(Qt), np.array(Qp))
    print(f"{name:34s} R2={rm['r2']:.5f}  |S|MAE={rm['magnitude_mae']:.2e}  "
          f"diag={pm['diagonal']:.3f} near={pm['near']:.3f} cross={pm['cross']:.4f} "
          f"ports={pm['ports']:.3f} Q%={pm['q_mape_percent']:.1f}  "
          f"({time.time()-t0:.1f} c)", flush=True)
    return rm, pm


data = []
for p in files:
    f, s = ref.read_s2p(p)
    m, q = ref.read_labels(p)
    data.append((f, s, m, q))
print(f"примеров: {len(data)}\n", flush=True)

# A. параметры-константы (никакого извлечения)
evaluate("A. номинал + Q=6500 (константа)",
         lambda f, s: (NOM, QMID), data)

# B. подбираем только Q
evaluate("B. номинал + подбор Q",
         lambda f, s: build(fit(f, s, 'q'))[:2], data)

# C. диагональ + Q
evaluate("C. диагональ(12) + Q",
         lambda f, s: build(fit(f, s, 'diagq'))[:2], data)

# D. все 30, наспех
evaluate("D. все 30, max_nfev=20",
         lambda f, s: build(fit(f, s, 'full_loose'))[:2], data)

# E. все 30, со сходимостью
evaluate("E. все 30, сходимость",
         lambda f, s: build(fit(f, s, 'full'))[:2], data)
