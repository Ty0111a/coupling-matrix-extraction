"""Оценка обученной модели: R², magnitude MAE, MAE групп M, EQ, NMAE, графики.

Запуск:
  python -m pipeline.evaluate --run runs/cnn_800k
  python -m pipeline.evaluate --run runs/cnn_800k --refine 5 --out runs/cnn_800k/eval_refine5
  python -m pipeline.evaluate --run runs/cnn_800k --direct-opt      # Adam, 100 эпох

Метрики считаются функциями case02_reference.py; forward_s применяется к
предсказанным M и Q, сравнение — с исходными S из кэша.
С --refine N включается inference-time local refinement (вариант 2 статьи).
С --direct-opt [N] включается прямая оптимизация по отклику (третий режим
статьи, pipeline/direct_opt.py): CNN даёт старт, затем Adam минимизирует
невязку S. Режимы можно включать вместе: сначала refinement, потом
прямая оптимизация.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import data, direct_opt, metrics, models, refine

ROOT = Path(__file__).resolve().parents[1]


def predict(model, X: np.ndarray, device, amp: str, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                        enabled=(amp == 'bf16' and device.type == 'cuda')):
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(X[i:i+batch]).to(device)
            out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out)


def load_run(run_dir: Path):
    cfg = yaml.safe_load((run_dir / 'config.yaml').read_text())
    stats = np.load(run_dir / 'stats.npz')
    device = torch.device(cfg.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        device = torch.device('cpu')
    ckpt = torch.load(run_dir / 'best.pt', map_location=device, weights_only=True)
    model = models.build(cfg['model'], n_out=len(stats['target_lo']),
                         n_freq=len(stats['f_hz'])).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return cfg, stats, model, device


def delta_stats(run_dir: Path, cfg, stats, model, device, amp: str,
                n_val: int = 20000) -> np.ndarray:
    """Δ_k = μ_k + 5σ_k по ошибкам предсказания на валидационной выборке."""
    cache = run_dir / 'refine_delta.npy'
    if cache.exists():
        return np.load(cache)
    f_hz = stats['f_hz']
    _, S_v, M_v, Q_v, _ = data.load_split(ROOT / cfg['data']['val']['dir'], limit=n_val)
    X = data.deembed(S_v, f_hz) if cfg['data'].get('deembed', True) else S_v
    X = data.to_model_input(data.normalize(X, stats['input_mean'], stats['input_std']))
    Z_pred = predict(model, X, device, amp)
    Z_true = data.norm_targets(data.targets(M_v, Q_v), stats['target_lo'], stats['target_hi'])
    mu, sd = refine.error_stats(Z_pred, Z_true)
    delta = mu + 5.0 * sd
    np.save(cache, delta)
    return delta


def plot_curves(path: Path, f_hz: np.ndarray, s_true: np.ndarray,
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--split', default=None, help='каталог кэша; по умолчанию data.test из конфига')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--refine', type=int, default=0, help='итераций refinement; 0 = выключено')
    ap.add_argument('--nloc', type=int, default=256)
    ap.add_argument('--head-epochs', type=int, default=20)
    ap.add_argument('--lm-iters', type=int, default=8)
    ap.add_argument('--direct-opt', type=int, nargs='?', const=100, default=0,
                    metavar='N', help='эпох прямой оптимизации Adam (без значения 100); 0 = выключено')
    ap.add_argument('--do-lr', type=float, default=0.02, help='lr Adam в z (в статье 0.02)')
    ap.add_argument('--do-huber-delta', type=float, default=None,
                    help='δ Хьюбера; по умолчанию train.huber_delta из конфига')
    ap.add_argument('--do-patience', type=int, default=20,
                    help='остановка, если невязка не убывает столько шагов подряд')
    ap.add_argument('--do-select', choices=('best', 'last'), default='best',
                    help='best — точка с минимальной невязкой за траекторию, '
                         'last — финальный итерат (протокол статьи)')
    ap.add_argument('--do-chunk', type=int, default=32, help='примеров в пачке оптимизации')
    args = ap.parse_args()

    run_dir = ROOT / args.run
    cfg, stats, model, device = load_run(run_dir)
    f_hz = stats['f_hz']
    mean, std = stats['input_mean'], stats['input_std']
    lo, hi = stats['target_lo'], stats['target_hi']
    amp = cfg['train'].get('amp', 'bf16')

    split_dir = ROOT / (args.split or cfg['data']['test']['dir'])
    limit = args.limit if args.limit is not None else cfg['data'].get('n_test')
    t0 = time.time()
    f_orig, S_raw, M29, Q_true, _ = data.load_split(split_dir, limit=limit)
    S_model = S_raw if (len(f_orig) == len(f_hz) and np.allclose(f_orig, f_hz)) \
        else data.resample_input(S_raw, f_orig, f_hz)
    X = data.deembed(S_model, f_hz) if cfg['data'].get('deembed', True) else S_model
    X = data.to_model_input(data.normalize(X, mean, std))
    Z = predict(model, X, device, amp)
    t_pred = time.time() - t0

    # S текущего примера на сетке модели (с d²) — то, что объясняют параметры
    S_in = (data.s6_to_s2p(S_model)[:, :, [0, 1, 1], [0, 0, 1]]
            if (args.refine > 0 or args.direct_opt > 0) else None)

    t_ref = 0.0
    if args.refine > 0:
        rr = refine.Refinement(model, stats,
                               delta_stats(run_dir, cfg, stats, model, device, amp),
                               device, amp=amp, n_loc=args.nloc, iters=args.refine,
                               head_epochs=args.head_epochs, lm_iters=args.lm_iters,
                               seed=int(cfg.get('seed', 42)))
        t1 = time.time()
        for i in range(len(X)):
            Z[i] = rr.refine(X[i:i+1], S_in[i], Z[i])
            if (i + 1) % 50 == 0:
                print(f'  refine {i+1}/{len(X)}  {time.time()-t1:.0f} с', flush=True)
        t_ref = time.time() - t1

    t_do, do_info = 0.0, {}
    if args.direct_opt > 0:
        dof = direct_opt.DirectOptimization(
            stats, lr=args.do_lr, epochs=args.direct_opt,
            huber_delta=(args.do_huber_delta if args.do_huber_delta is not None
                         else cfg['train'].get('huber_delta', 1.0)),
            patience=args.do_patience, chunk=args.do_chunk, select=args.do_select)
        t1, printed = time.time(), [0]

        def progress(done: int, total: int) -> None:
            if done - printed[0] >= 100 or done == total:
                printed[0] = done
                print(f'  direct-opt {done}/{total}  {time.time()-t1:.0f} с', flush=True)

        Z = dof.optimize_batch(S_in, Z, progress=progress)
        t_do = time.time() - t1
        do_info = dict(dof.last_info)

    T = data.denorm_targets(Z, lo, hi)
    m29, q = T[:, :29].astype(np.float64), T[:, 29].astype(np.float64)

    t2 = time.time()
    S_pred, ok, errs = metrics.reconstruct(f_orig, m29, q)
    S_true = data.s6_to_s2p(S_raw)
    resp = metrics.response_metrics(S_true, S_pred, ok)
    result = {'split': str(split_dir), 'n_total': len(X), 'n_ok': int(ok.sum()),
              'n_fail': int(len(X) - ok.sum()), 'failures': errs[:10],
              'predict_sec': round(t_pred, 2), 'refine_sec': round(t_ref, 2),
              'reconstruct_sec': round(time.time()-t2, 2),
              'refine_iters': args.refine, 'n_loc': args.nloc,
              'direct_opt_epochs': args.direct_opt,
              'direct_opt_sec': round(t_do, 2),
              'direct_opt_lr': args.do_lr,
              'direct_opt_select': args.do_select,
              'direct_opt_iters_mean': round(do_info.get('iters_mean', 0.0), 1),
              'r2': resp.get('r2'), 'magnitude_mae': resp.get('magnitude_mae')}
    if M29 is not None and Q_true is not None:
        M_true = data.m29_to_m14(M29)
        M_pred = data.m29_to_m14(m29)
        result.update(metrics.parameter_metrics(M_true, M_pred, Q_true, q, ok))
        T_true = data.targets(M29, Q_true)
        result['nmae_percent'] = metrics.nmae_percent(T_true, T, lo, hi, ok, norm='range')
        result['nmae_half_percent'] = metrics.nmae_percent(T_true, T, lo, hi, ok, norm='half')
        gw = metrics.groupwise_nmae_percent(T_true, T, lo, hi, ok)
        result['nmae_groups'] = {f'{k}_percent': round(v, 3) for k, v in gw.items()}
        result['phase_mae_deg'] = metrics.phase_mae_deg(S_true, S_pred, ok)

    if args.out:
        out_dir = ROOT / args.out if not str(args.out).startswith('/') else Path(args.out)
    else:
        tag = ''
        if args.refine > 0:
            tag += f'_refine{args.refine}'
        if args.direct_opt > 0:
            tag += f'_do{args.direct_opt}'
        out_dir = run_dir / (f'eval{tag}' if tag else 'eval')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'metrics.json').write_text(json.dumps(result, indent=1, ensure_ascii=False))
    np.savez(out_dir / 'predictions.npz', m29=m29, q=q, ok=ok)

    if ok.any():
        sse = metrics.complex_sse(S_true, S_pred)
        sse[~ok] = np.inf
        for tag, idx in (('best', int(np.argmin(sse))), ('worst', int(np.argmax(sse)))):
            plot_curves(out_dir / f'{tag}.png', f_hz, S_true[idx], S_pred[idx],
                        f'{tag} пример (SSE={sse[idx]:.3e})')

    print(json.dumps(result, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
