"""Статистическое сравнение моделей по NMAE: Фридман, Уилкоксон, Холм.

Единица наблюдения — тестовый фильтр. Для каждой модели считается
индивидуальный NMAE (pipeline.metrics.nmae_per_object), затем:
  1) критерий Фридмана для k >= 3 связанных выборок (alpha = 0.05);
  2) при p < alpha — все уникальные пары, двусторонний Уилкоксон;
  3) поправка Холма на все пары семейства;
  4) направление — по знаку медианы попарных разниц d = x - y.

Результаты: friedman_results.csv и wilcoxon_results.csv.
Запуск (из корня проекта):
  python -m pipeline.compare_stats --split cache/synth/test --limit 1000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, skew, wilcoxon
from statsmodels.stats.multitest import multipletests

from . import data, metrics
from .evaluate import load_run, predict

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05

# архитектуры полного бенча 800k (по одному прогону на архитектуру)
ARCH_RUNS = ('cnn_800k', 'cnn_pool_800k', 'cnn_attn_800k',
             'resnet_800k', 'mlp_800k', 'pidnn_800k')
# варианты уточнения поверх cnn_attn_800k; npz создаёт pipeline.opt_compare
REFINE_NPZ = (('base', 'results/stats/base_test.npz'),
              ('trf100', 'results/stats/trf100_test.npz'),
              ('refine5', 'results/stats/refine5_test.npz'))


def nmae_of_run(run_dir: Path, split: Path, limit: int | None) -> np.ndarray:
    """Индивидуальные NMAE одной модели на тестовой выборке."""
    cfg, stats, model, device = load_run(run_dir)
    f_hz = stats['f_hz']
    f_orig, S_raw, M29, Q_true, _ = data.load_split(split, limit=limit)
    S_model = (S_raw if (len(f_orig) == len(f_hz) and np.allclose(f_orig, f_hz))
               else data.resample_input(S_raw, f_orig, f_hz))
    X = data.deembed(S_model, f_hz) if cfg['data'].get('deembed', True) else S_model
    X = data.to_model_input(data.normalize(X, stats['input_mean'], stats['input_std']))
    Z = predict(model, X, device, cfg['train'].get('amp', 'bf16'))
    T = data.denorm_targets(Z, stats['target_lo'], stats['target_hi']).astype(np.float64)
    T_true = data.targets(M29, Q_true).astype(np.float64)
    ok = np.isfinite(T).all(axis=1)
    return metrics.nmae_per_object(T_true, T, stats['target_lo'], stats['target_hi'], ok)


def nmae_of_npz(path: Path) -> np.ndarray:
    """Индивидуальные NMAE, сохранённые pipeline.opt_compare (ключ 'nmae')."""
    return np.asarray(np.load(path)['nmae'], dtype=np.float64)


def as_matrix(arrays):
    """Общая маска конечных значений: сравнение только по одним и тем же объектам."""
    n = len(arrays[0])
    for a in arrays:
        if len(a) != n:
            raise ValueError('Выборки разной длины — объекты не согласованы')
    ok = np.ones(n, dtype=bool)
    for a in arrays:
        ok &= np.isfinite(a)
    return np.stack([a[ok] for a in arrays])


def run_family(name: str, labels, arrays) -> tuple[dict, list]:
    """Фридман по семейству, затем попарный Уилкоксон с поправкой Холма."""
    M = as_matrix(arrays)
    k, n = M.shape
    fried = None
    if k >= 3:
        stat, p = friedmanchisquare(*M)
        rejects = bool(p < ALPHA)
        fried = {'experiment': name, 'n_models': k, 'n_samples': n,
                 'statistic': float(stat), 'df': k - 1, 'p_value': float(p),
                 'decision': 'H0 отвергнута' if rejects else 'H0 не отвергнута'}
        print(f'{name}: k={k}, n={n}, Friedman={stat:.3f}, df={k-1}, p={p:.3g}')
    else:
        print(f'{name}: k=2, n={n} (Фридман не применяется)')
    for label, row in zip(labels, M):
        print(f'  {label:14s} медиана NMAE {np.median(row):.4f} %')
    rows = []
    if k >= 2 and (k == 2 or fried['p_value'] < ALPHA):
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        pvals, stats = [], []
        for i, j in pairs:
            x, y = M[i], M[j]
            if np.allclose(x - y, 0.0):
                w, pw = 0.0, 1.0  # выборки полностью совпадают
            else:
                w, pw = wilcoxon(x, y, alternative='two-sided')
            pvals.append(float(pw))
            stats.append(float(w))
        p_adj = multipletests(pvals, alpha=ALPHA, method='holm')[1]
        for (i, j), w, pw, pa in zip(pairs, stats, pvals, p_adj):
            d = M[i] - M[j]
            med = float(np.median(d))
            # предпосылка Уилкоксона: симметрия распределения попарных разниц
            print(f'  {labels[i]} vs {labels[j]}: медиана d {med:+.4f}, '
                  f'нулевых {int(np.sum(d == 0))}, асимметрия {skew(d):+.2f}')
            if pa < ALPHA and med > 0:
                better, decision = labels[j], 'H0 отвергнута'
            elif pa < ALPHA and med < 0:
                better, decision = labels[i], 'H0 отвергнута'
            elif pa < ALPHA:
                better, decision = '—', 'H0 отвергнута (направление не определено)'
            else:
                better, decision = '—', 'H0 не отвергнута'
            rows.append({'experiment': name, 'model_1': labels[i],
                         'model_2': labels[j], 'n_samples': int(n),
                         'statistic': w, 'p_value': pw, 'p_value_holm': float(pa),
                         'decision': decision, 'better_model': better})
    return fried, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='cache/synth/test')
    ap.add_argument('--limit', type=int, default=1000)
    ap.add_argument('--out', default='results/stats')
    ap.add_argument('--runs', default=','.join(ARCH_RUNS),
                    help='прогоны архитектур через запятую (каталоги в weights/)')
    ap.add_argument('--refine-npz', default=None,
                    help='name=path через запятую; по умолчанию base/trf100/refine5')
    args = ap.parse_args()

    split = ROOT / args.split
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    friedman_rows, wilcoxon_rows = [], []

    # 1. Разные архитектуры на одном и том же тесте
    labels, arrays = [], []
    for name in [s for s in args.runs.split(',') if s]:
        labels.append(name)
        arrays.append(nmae_of_run(ROOT / 'weights' / name, split, args.limit))
    fried, rows = run_family('architectures_800k', labels, arrays)
    if fried is not None:
        friedman_rows.append(fried)
    wilcoxon_rows += rows

    # 2. Разные стратегии уточнения (base / TRF / refine5)
    pairs = ([(a.split('=', 1)[0], a.split('=', 1)[1])
              for a in args.refine_npz.split(',')]
             if args.refine_npz else list(REFINE_NPZ))
    labels, arrays = [], []
    for name, path in pairs:
        p = ROOT / path
        if p.exists():
            labels.append(name)
            arrays.append(nmae_of_npz(p))
    if len(arrays) >= 2:
        fried, rows = run_family('refinement_strategy', labels, arrays)
        if fried is not None:
            friedman_rows.append(fried)
        wilcoxon_rows += rows

    pd.DataFrame(friedman_rows).to_csv(out_dir / 'friedman_results.csv', index=False)
    pd.DataFrame(wilcoxon_rows).to_csv(out_dir / 'wilcoxon_results.csv', index=False)
    print(f'CSV: {out_dir / "friedman_results.csv"}, {out_dir / "wilcoxon_results.csv"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
