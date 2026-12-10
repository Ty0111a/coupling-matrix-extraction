"""Инференс ЭМ-набора: 6x1000 примеров без эталонных M и Q.

Модель обучена на сетке 256 точек, ЭМ-данные содержат 2001 точку. Поэтому:
  1) вход интерполируется на сетку модели (приложение разрешает интерполяцию
     с сохранением амплитуды и фазы);
  2) S восстанавливаются через ref.forward_s на ИСХОДНОЙ сетке ЭМ;
  3) метрики считаются на исходной сетке (раздел 6 приложения).

Запуск: python -m pipeline.evaluate_em --run runs/cnn_800k
        python -m pipeline.evaluate_em --run runs/cnn_800k --direct-opt
        python -m pipeline.evaluate_em --run runs/cnn_800k --refine 5

--refine N и --direct-opt [N] работают как в pipeline.evaluate.py: сначала
локальное уточнение (если задано), затем прямая оптимизация по отклику.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--dirs', default='cache/filter/*')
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
    cfg = yaml.safe_load((run_dir / 'config.yaml').read_text())
    stats = np.load(run_dir / 'stats.npz')
    f_model = stats['f_hz']
    mean, std = stats['input_mean'], stats['input_std']
    lo, hi = stats['target_lo'], stats['target_hi']
    amp = cfg['train'].get('amp', 'bf16')

    device = torch.device(cfg.get('device', 'cuda'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        device = torch.device('cpu')
    ckpt = torch.load(run_dir / 'best.pt', map_location=device, weights_only=True)
    model = models.build(cfg['model'], n_out=len(lo), n_freq=len(f_model)).to(device)
    model.load_state_dict(ckpt['model'])

    dirs = sorted(d for d in ROOT.glob(args.dirs) if (d / 'meta.json').exists())
    if not dirs:
        raise SystemExit(f'Не найдены каталоги кэша по шаблону {args.dirs}')

    rr = None
    if args.refine > 0:
        from .evaluate import delta_stats
        delta = delta_stats(run_dir, cfg, stats, model, device, amp)
        rr = refine.Refinement(model, stats, delta, device, amp=amp, n_loc=args.nloc,
                               iters=args.refine, head_epochs=args.head_epochs,
                               lm_iters=args.lm_iters, seed=int(cfg.get('seed', 42)))
    dof = None
    if args.direct_opt > 0:
        dof = direct_opt.DirectOptimization(
            stats, lr=args.do_lr, epochs=args.direct_opt,
            huber_delta=(args.do_huber_delta if args.do_huber_delta is not None
                         else cfg['train'].get('huber_delta', 1.0)),
            patience=args.do_patience, chunk=args.do_chunk, select=args.do_select)

    S_true_all, S_pred_all, ok_all, per_set = [], [], [], {}
    t0, t_refine, t_do = time.time(), 0.0, 0.0
    for d in dirs:
        f_orig, S_raw, _, _, _ = data.load_split(d, limit=args.limit)
        S_grid = S_raw if (len(f_orig) == len(f_model) and np.allclose(f_orig, f_model)) \
            else data.resample_input(S_raw, f_orig, f_model)
        X = data.deembed(S_grid, f_model) if cfg['data'].get('deembed', True) else S_grid
        X = data.to_model_input(data.normalize(X, mean, std))
        Z = predict(model, X, device, amp)
        # S на сетке модели (с d²) — то, что объясняют параметры
        S_fit = (data.s6_to_s2p(S_grid)[:, :, [0, 1, 1], [0, 0, 1]]
                 if (rr is not None or dof is not None) else None)
        if rr is not None:
            t_r = time.time()
            for i in range(len(X)):
                Z[i] = rr.refine(X[i:i+1], S_fit[i], Z[i])
                if (i + 1) % 100 == 0:
                    print(f'  {d.name}: refine {i+1}/{len(X)} {time.time()-t_r:.0f} с', flush=True)
            t_refine += time.time() - t_r
        if dof is not None:
            t_d = time.time()
            Z = dof.optimize_batch(S_fit, Z)
            t_do += time.time() - t_d
            print(f'  {d.name}: direct-opt {len(X)} за {time.time()-t_d:.0f} с '
                  f'(итераций в среднем {dof.last_info["iters_mean"]:.0f})', flush=True)
        T = data.denorm_targets(Z, lo, hi)
        m29, q = T[:, :29].astype(np.float64), T[:, 29].astype(np.float64)

        S_pred, ok, errs = metrics.reconstruct(f_orig, m29, q)
        S_true = data.s6_to_s2p(S_raw)
        m = ref_metrics(S_true, S_pred, ok)
        m['phase_mae_deg'] = metrics.phase_mae_deg(S_true, S_pred, ok)
        per_set[d.name] = {**m, 'n_total': len(X), 'n_fail': int((~ok).sum()),
                           'failures': errs[:3]}
        print(f'{d.name}: n={len(X)} ok={m["n_ok"]} R2={m["r2"]} magMAE={m["magnitude_mae"]:.5f}')
        S_true_all.append(S_true[ok]); S_pred_all.append(S_pred[ok]); ok_all.append(ok[ok])

    S_true_cat = np.concatenate(S_true_all)
    S_pred_cat = np.concatenate(S_pred_all)
    overall = ref_metrics(S_true_cat, S_pred_cat, np.ones(len(S_true_cat), bool))
    overall['phase_mae_deg'] = metrics.phase_mae_deg(
        S_true_cat, S_pred_cat, np.ones(len(S_true_cat), bool))
    result = {'run': str(run_dir), 'sets': [d.name for d in dirs],
              'n_total': int(len(S_true_cat)), 'n_ok': int(overall['n_ok']),
              'n_fail': int(sum(v['n_fail'] for v in per_set.values())),
              'r2': overall['r2'], 'magnitude_mae': overall['magnitude_mae'],
              'phase_mae_deg': overall['phase_mae_deg'],
              'seconds': round(time.time() - t0, 1), 'refine_sec': round(t_refine, 1),
              'refine_iters': args.refine,
              'direct_opt_epochs': args.direct_opt, 'direct_opt_sec': round(t_do, 1),
              'direct_opt_lr': args.do_lr, 'direct_opt_select': args.do_select,
              'per_set': per_set,
              'note': 'вход интерполирован 2001 -> 256 точек; S и метрики на сетке 2001'}

    out_dir = ROOT / (args.out or 'runs_em') if args.out else run_dir / 'eval_em'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'metrics.json').write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({k: result[k] for k in ('n_total', 'n_ok', 'n_fail', 'r2',
                                            'magnitude_mae', 'seconds')},
                     indent=1, ensure_ascii=False))
    return 0


def ref_metrics(S_true, S_pred, ok):
    from .metrics import response_metrics
    return response_metrics(S_true, S_pred, ok)


if __name__ == '__main__':
    sys.exit(main())
