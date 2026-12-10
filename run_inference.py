#!/usr/bin/env python3
"""Тестирование на своих данных: каталог ``.s2p`` -> ``cnn_attn`` -> TRF -> M/Q.

Конвейер:

  1. читает все ``*.s2p`` из ``--input`` (единицы Гц/кГц/МГц/ГГц — из заголовка
     ``# Hz S RI R 50``), сетка частот может быть любой;
  2. подаёт отклик в сеть ``cnn_attn`` — старт ``z0``;
  3. уточняет 30 параметров M/Q методом TRF по невязке отклика
     (`scipy.optimize.least_squares`, аналитический якобиан);
  4. пишет M/Q в CSV/JSON, восстановленный отклик в ``.s2p`` и графики PNG.

Метки M/Q не обязательны: если в шапке файла есть ``! Parameters = {...}``
(формат набора кейса), дополнительно считаются NMAE и R² по параметрам,
иначе — только метрики отклика.

Примеры:

    # штатный запуск на своих данных
    python run_inference.py --input my_data/ --out results/my_data

    # быстрая проверка на двух файлах без графиков
    python run_inference.py --input my_data/ --limit 2 --no-plots

    # сетка уже очищена от множителя портов, уточнение без deembed
    python run_inference.py --input my_data/ --no-deembed
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import case02_reference as ref  # noqa: E402
import build_cache  # noqa: E402
import make_synth_s2p  # noqa: E402
from pipeline import data, metrics  # noqa: E402
from pipeline.opt_compare import Problem, fit_trf  # noqa: E402
from pipeline import evaluate as ev  # noqa: E402

PARAM_NAMES = [f'M{i + 1}_{j + 1}' for i, j in build_cache.POS]
EPS = 1e-12


# ---------------------------------------------------------------------------
# чтение данных
# ---------------------------------------------------------------------------
def read_files(files: list[Path], workers: int, labels: bool):
    """Разбор .s2p в пуле процессов (тот же парсер, что у tools/build_cache)."""
    ctx = get_context('fork')
    with ctx.Pool(workers) as pool:
        out = pool.map(build_cache.parse_file,
                       [(str(p), labels) for p in files], chunksize=16)
    S = np.stack([o[0] for o in out]).astype(np.float32)
    f_hz = np.asarray(out[0][1], dtype=np.float64)
    names = [o[4] for o in out]
    all_lab = labels and all(o[2] is not None for o in out)
    if labels and not all_lab and any(o[2] is not None for o in out):
        print('  внимание: M/Q есть не во всех файлах — метрики параметров '
              'не считаются', flush=True)
    M29 = (np.stack([o[2] for o in out]).astype(np.float32) if all_lab else None)
    Q = (np.asarray([o[3] for o in out], dtype=np.float32) if all_lab else None)
    for name, o in zip(names, out):
        if o[0].shape != S.shape[1:]:
            sys.exit(f'{name}: {o[0].shape[0]} точек, у остальных {S.shape[1]}. '
                     'Нужен одинаковый частотный план во всех файлах.')
        if not np.allclose(o[1], f_hz):
            sys.exit(f'{name}: сетка частот отличается от первого файла.')
    return S, f_hz, M29, Q, names


# ---------------------------------------------------------------------------
# TRF
# ---------------------------------------------------------------------------
_G: dict = {}


def _init(prob: Problem, s_in: np.ndarray, z0: np.ndarray, steps: int,
          x_scale) -> None:
    _G.update(prob=prob, s_in=s_in, z0=z0, steps=steps, x_scale=x_scale)


def _task(i: int):
    t0 = time.time()
    z, nfev, ok = fit_trf(_G['prob'], _G['s_in'][i], _G['z0'][i],
                          _G['steps'], _G['x_scale'])
    return i, z, time.time() - t0, nfev, ok


def run_trf(prob: Problem, s_in: np.ndarray, z0: np.ndarray, steps: int,
            x_scale, workers: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(z0)
    if workers <= 1 or n == 1:
        _init(prob, s_in, z0, steps, x_scale)
        res = [_task(i) for i in range(n)]
    else:
        ctx = get_context('fork')
        with ctx.Pool(workers, initializer=_init,
                      initargs=(prob, s_in, z0, steps, x_scale)) as pool:
            res = []
            for k, r in enumerate(pool.imap_unordered(_task, range(n), chunksize=1), 1):
                res.append(r)
                if k % 20 == 0 or k == n:
                    print(f'  TRF: {k}/{n}', flush=True)
    res.sort(key=lambda r: r[0])
    return (np.stack([r[1] for r in res]),
            np.asarray([r[2] for r in res]),
            np.asarray([r[3] for r in res], dtype=np.int64),
            np.asarray([r[4] for r in res], dtype=bool))


# ---------------------------------------------------------------------------
# вывод
# ---------------------------------------------------------------------------
def write_csv(path: Path, names: list[str], M14: np.ndarray, q: np.ndarray,
              extra: dict[str, np.ndarray]) -> None:
    head = ['file'] + PARAM_NAMES + ['Q'] + list(extra)
    lines = [';'.join(head)]
    for k, name in enumerate(names):
        row = [name] + [f'{M14[k, i, j]:.10g}' for i, j in ref.POSITIONS] + [f'{q[k]:.10g}']
        row += [f'{v[k]:.10g}' for v in extra.values()]
        lines.append(';'.join(row))
    path.write_text('\n'.join(lines) + '\n')


def plot_example(path: Path, f_hz: np.ndarray, s_true: np.ndarray,
                 s_pred: np.ndarray, title: str) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ghz = f_hz / 1e9
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharex=True)
    for ax, (i, j), name in zip(axes, [(0, 0), (1, 0), (1, 1)], ['S11', 'S21', 'S22']):
        ax.plot(ghz, np.abs(s_true[:, i, j]), 'k-', lw=1.4, label='исходный')
        ax.plot(ghz, np.abs(s_pred[:, i, j]), 'r--', lw=1.2, label='восстановленный')
        ax.set_title(name)
        ax.set_xlabel('f, ГГц')
        ax.grid(alpha=.3)
    axes[0].set_ylabel('|S|')
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, help='каталог с .s2p (ищет рекурсивно)')
    ap.add_argument('--out', default='out/inference', help='каталог результатов')
    ap.add_argument('--run', default='weights/cnn_attn_800k',
                    help='каталог прогона: best.pt, stats.npz, config.yaml')
    ap.add_argument('--limit', type=int, default=None, help='взять первые N файлов')
    ap.add_argument('--steps', type=int, default=100, help='бюджет шагов TRF (max_nfev)')
    ap.add_argument('--workers', type=int, default=0,
                    help='процессов для TRF (0 = по числу CPU, максимум 8)')
    ap.add_argument('--device', default=None, help='cuda | cpu (по умолчанию из конфига)')
    ap.add_argument('--x-scale', default='jac', help='x_scale для TRF: jac | 1')
    ap.add_argument('--no-deembed', action='store_true',
                    help='не снимать известный множитель портов d² (данные уже очищены)')
    ap.add_argument('--phase-a', type=float, default=None, help='переопределить PHASE_A')
    ap.add_argument('--phase-b', type=float, default=None, help='переопределить PHASE_B')
    ap.add_argument('--eta-a', type=float, default=None, help='переопределить ETA_A')
    ap.add_argument('--eta-b', type=float, default=None, help='переопределить ETA_B')
    ap.add_argument('--plot-limit', type=int, default=6,
                    help='сколько примеров нарисовать (0 = ни одного)')
    ap.add_argument('--no-s2p', action='store_true', help='не писать восстановленные .s2p')
    args = ap.parse_args()

    # переопределение констант портов: data.deembed и forward читают их при
    # каждом вызове, поэтому достаточно подменить атрибуты модуля.
    for flag, attr in (('phase_a', 'PHASE_A'), ('phase_b', 'PHASE_B'),
                       ('eta_a', 'ETA_A'), ('eta_b', 'ETA_B')):
        val = getattr(args, flag)
        if val is not None:
            setattr(ref, attr, float(val))

    t_start = time.time()
    in_dir = Path(args.input)
    if not in_dir.is_dir():
        sys.exit(f'--input: нет каталога {in_dir}')
    files = sorted(p for p in in_dir.rglob('*') if p.suffix.lower() == '.s2p')
    if not files:
        sys.exit(f'в {in_dir} не найдено ни одного .s2p')
    if args.limit:
        files = files[:args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    workers = args.workers or min(8, (len(files) + 1) // 2 or 1, 8)
    print(f'файлов: {len(files)}  (каталог {in_dir})')

    # 1. чтение
    labels = True   # читаем шапку всегда: если M/Q нет, parse_file вернёт None
    S_raw, f_orig, M29, Q_true, names = read_files(files, max(1, workers), labels)
    has_labels = M29 is not None and Q_true is not None
    print(f'точек на файл: {len(f_orig)}  метки M/Q: {"есть" if has_labels else "нет"}')

    # 2. сеть
    run_dir = ROOT / args.run
    cfg, stats, model, device = ev.load_run(run_dir)
    if args.device:
        import torch
        device = torch.device(args.device)
        model = model.to(device)
    f_hz = np.asarray(stats['f_hz'], dtype=np.float64)
    lo, hi = np.asarray(stats['target_lo'], dtype=np.float64), \
        np.asarray(stats['target_hi'], dtype=np.float64)
    amp = cfg['train'].get('amp', 'bf16')

    same_grid = len(f_orig) == len(f_hz) and np.allclose(f_orig, f_hz)
    S_model = S_raw if same_grid else data.resample_input(S_raw, f_orig, f_hz)
    if not same_grid:
        print(f'сетка интерполирована: {len(f_orig)} -> {len(f_hz)} точек')

    deembed = (not args.no_deembed) and cfg['data'].get('deembed', True)
    X = data.deembed(S_model, f_hz) if deembed else np.asarray(S_model)
    X = data.to_model_input(data.normalize(X, stats['input_mean'], stats['input_std']))
    print(f'deembed: {"да" if deembed else "нет"}')

    t0 = time.time()
    Z0 = ev.predict(model, X, device, amp)
    t_pred = time.time() - t0
    print(f'сеть: {t_pred:.1f} с  ({len(files)} примеров)')

    s_in = data.s6_to_s2p(S_model)[:, :, [0, 1, 1], [0, 0, 1]].astype(np.complex128)
    z0 = np.clip(Z0, -1.0 + EPS, 1.0 - EPS)

    # 3. TRF
    prob = Problem(f_hz, lo, hi)
    x_scale = 1.0 if str(args.x_scale) == '1' else args.x_scale
    t0 = time.time()
    Z, sec, nfev, opt_ok = run_trf(prob, s_in, z0, args.steps, x_scale, workers)
    t_trf = time.time() - t0
    print(f'TRF ({args.steps} шагов): {t_trf:.1f} с, '
          f'{np.mean(sec):.2f} с/пример, сошлось {int(opt_ok.sum())}/{len(Z)}')

    # 4. параметры и отклик
    T = data.denorm_targets(Z, lo, hi).astype(np.float64)
    T0 = data.denorm_targets(Z0, lo, hi).astype(np.float64)
    m29, q = T[:, :29], T[:, 29]
    M14 = data.m29_to_m14(m29)

    S_pred, rec_ok, rec_errs = metrics.reconstruct(f_orig, m29, q)
    S_true = data.s6_to_s2p(S_raw)
    resp = metrics.response_metrics(S_true, S_pred, rec_ok)
    mismatch_before = prob.mismatch(z0, s_in)
    mismatch_after = prob.mismatch(Z, s_in)

    summary = {
        'input': str(in_dir), 'n_files': len(files), 'n_ok': int(rec_ok.sum()),
        'n_fail': int(len(files) - rec_ok.sum()), 'failures': rec_errs[:10],
        'run': str(run_dir), 'trf_steps': args.steps,
        'deembed': bool(deembed), 'labels': bool(has_labels),
        'n_freq': int(len(f_orig)), 'n_freq_model': int(len(f_hz)),
        'sec_predict': round(t_pred, 2), 'sec_trf': round(t_trf, 2),
        'sec_per_example': round(float(np.mean(sec)), 4),
        'nfev_mean': round(float(np.mean(nfev)), 1),
        'optimizer_ok': int(opt_ok.sum()),
        'r2': resp.get('r2'), 'magnitude_mae': resp.get('magnitude_mae'),
        'mismatch_before_mean': float(np.mean(mismatch_before)),
        'mismatch_after_mean': float(np.mean(mismatch_after)),
    }
    if summary['r2'] is None:
        # R² не определён: один пример (нет разброса по выборке) или ни одного
        # успешного восстановления. M/Q, |S|-MAE и невязки при этом посчитаны.
        summary['r2_note'] = ('нет успешных восстановлений' if summary['n_ok'] == 0
                              else 'нужно ≥2 разных отклика: R² не определён')
    if has_labels:
        M_true = data.m29_to_m14(M29)
        summary.update(metrics.parameter_metrics(M_true, M14, Q_true, q, rec_ok))
        T_true = data.targets(M29, Q_true)
        summary['nmae_percent'] = metrics.nmae_percent(
            T_true, T, lo, hi, rec_ok, norm='range')
        summary['nmae_before_percent'] = metrics.nmae_percent(
            T_true, T0, lo, hi, rec_ok, norm='range')
        summary['nmae_groups'] = {f'{k}_percent': round(float(v), 3) for k, v in
                                  metrics.groupwise_nmae_percent(
                                      T_true, T, lo, hi, rec_ok).items()}
        summary['phase_mae_deg'] = metrics.phase_mae_deg(S_true, S_pred, rec_ok)

    # 5. файлы
    extra = {
        'mismatch_before': mismatch_before,
        'mismatch_after': mismatch_after,
        'nfev': nfev.astype(np.float64),
        'sec': sec,
        'ok': rec_ok.astype(np.float64),
    }
    write_csv(out_dir / 'params.csv', names, M14, q, extra)

    records = []
    for k, name in enumerate(names):
        rec = {'file': name, 'Q': float(q[k]),
               'M': {f'M{i + 1}_{j + 1}': float(M14[k, i, j]) for i, j in ref.POSITIONS},
               'mismatch_before': float(mismatch_before[k]),
               'mismatch_after': float(mismatch_after[k]),
               'nfev': int(nfev[k]), 'sec': float(sec[k]), 'ok': bool(rec_ok[k])}
        if has_labels:
            rec['nmae_percent'] = float(
                100.0 * np.mean(np.abs(T[k, :29] - T_true[k, :29])
                                / np.maximum(hi - lo, 1e-12)[:29]))
            rec['nmae_before_percent'] = float(
                100.0 * np.mean(np.abs(T0[k, :29] - T_true[k, :29])
                                / np.maximum(hi - lo, 1e-12)[:29]))
        records.append(rec)
    (out_dir / 'params.json').write_text(json.dumps(
        {'summary': summary, 'examples': records}, indent=1, ensure_ascii=False))

    if not args.no_s2p:
        s2p_dir = out_dir / 's2p'
        s2p_dir.mkdir(exist_ok=True)
        for k, name in enumerate(names):
            make_synth_s2p.write_s2p(
                s2p_dir / f'{Path(name).stem}_trf.s2p', f_orig, S_pred[k],
                M14[k], float(q[k]),
                comment=f'Reconstructed by run_inference.py: cnn_attn + TRF '
                        f'({args.steps} шагов) из {Path(name).name}')
        print(f'восстановленные .s2p: {s2p_dir}  ({len(names)} файлов)')

    if args.plot_limit > 0:
        import os
        os.environ.setdefault('MPLCONFIGDIR', str(out_dir / '.mplcache'))
        plot_dir = out_dir / 'plots'
        plot_dir.mkdir(exist_ok=True)
        for k, name in enumerate(names[:args.plot_limit]):
            plot_example(plot_dir / f'{Path(name).stem}.png', f_orig,
                         S_true[k], S_pred[k], Path(name).stem)
        print(f'графики: {plot_dir}')

    print()
    print(f'готово за {time.time() - t_start:.1f} с: {out_dir}')
    mae_s = 'n/a' if summary['magnitude_mae'] is None else f"{summary['magnitude_mae']:.3e}"
    if summary['r2'] is None:
        print(f'  {summary["r2_note"]}  |S|-MAE {mae_s}  '
              f'невязка {summary["mismatch_before_mean"]:.3e} -> '
              f'{summary["mismatch_after_mean"]:.3e}')
    else:
        print(f'  R² {summary["r2"]:.5f}  |S|-MAE {mae_s}  '
              f'невязка {summary["mismatch_before_mean"]:.3e} -> '
              f'{summary["mismatch_after_mean"]:.3e}')
    if has_labels and summary.get('nmae_percent') is not None:
        print(f'  NMAE {summary["nmae_before_percent"]:.3f} % (сеть) -> '
              f'{summary["nmae_percent"]:.3f} % (после TRF)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
