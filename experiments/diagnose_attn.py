"""Диагностика self-attention CNNAttn: карта внимания первого слоя.

Для n примеров val считается attention (B, F', F'), усреднённое по головам,
и сохраняется heatmap ``attn.png``. Дополнительно печатаются энтропия строк
относительно равномерной (ln F'), максимум веса и доля массы на диагонали —
по ним видно, не выродилось ли внимание в равномерное или дельта-функцию.

Запуск:
  python -m pipeline.diagnose_attn --run runs/cnn_attn_200k
  python -m pipeline.diagnose_attn --run runs/cnn_attn_200k --n 8 --split cache/synth/val
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from pipeline import data, models

ROOT = Path(__file__).resolve().parents[1]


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--split', default='cache/synth/val')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--out', default=None, help='по умолчанию <run>/attn.png')
    args = ap.parse_args()

    run_dir = ROOT / args.run
    cfg, stats, model, device = load_run(run_dir)

    enc = getattr(model, 'encoder', None)
    if enc is None or len(enc.layers) == 0:
        raise SystemExit('В модели нет Transformer-блоков (attn_layers=0) — '
                         'карту внимания строить не из чего')
    attn = enc.layers[0].self_attn

    captured: list[torch.Tensor] = []
    orig_forward = attn.forward

    def forward_with_weights(query, key, value, key_padding_mask=None,
                             need_weights=False, attn_mask=None,
                             average_attn_weights=True, is_causal=False, **kw):
        out, w = orig_forward(query, key, value,
                              key_padding_mask=key_padding_mask,
                              need_weights=True, attn_mask=attn_mask,
                              average_attn_weights=True, is_causal=is_causal, **kw)
        captured.append(w.detach().float().cpu())
        return out, w

    attn.forward = forward_with_weights  # type: ignore[method-assign]

    f_hz = stats['f_hz']
    _, S, _, _, _ = data.load_split(ROOT / args.split, limit=args.n)
    X = data.deembed(S, f_hz) if cfg['data'].get('deembed', True) else S
    X = data.to_model_input(data.normalize(X, stats['input_mean'], stats['input_std']))
    X = torch.from_numpy(X).to(device)

    amp = cfg['train'].get('amp', 'bf16')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16,
                                        enabled=(amp == 'bf16' and device.type == 'cuda')):
        model(X)

    if not captured:
        raise SystemExit('Не удалось перехватить веса внимания')
    w = captured[0].numpy()                       # (n, F', F')
    n, L, _ = w.shape

    row = np.clip(w, 1e-12, 1.0)
    ent = -(row * np.log(row)).sum(axis=-1)       # (n, F')
    ent_norm = ent / np.log(L)                    # 1.0 = равномерное
    max_w = w.max(axis=-1)
    diag = np.diagonal(w, axis1=1, axis2=2)
    stats_out = {
        'n': int(n), 'tokens': int(L),
        'entropy_mean': float(ent.mean()), 'entropy_max': float(np.log(L)),
        'entropy_normalized_mean': float(ent_norm.mean()),
        'entropy_normalized_per_example': [round(float(v), 4) for v in ent_norm.mean(1)],
        'max_weight_mean': float(max_w.mean()),
        'max_weight_uniform': float(1.0 / L),
        'diag_mass_mean': float(diag.mean()),
        'row_sum_mean': float(w.sum(-1).mean()),
    }
    print(json.dumps(stats_out, indent=1, ensure_ascii=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.2 * ((n + 1) // 2), 6.2),
                             squeeze=False)
    vmax = float(max(3.0 / L, np.quantile(w, 0.995)))
    for i, ax in enumerate(axes.ravel()):
        if i >= n:
            ax.axis('off')
            continue
        im = ax.imshow(w[i], aspect='auto', origin='upper', cmap='magma',
                       vmin=0.0, vmax=vmax)
        ax.set_title(f'{i}: H/Hmax={ent_norm[i].mean():.2f}  '
                     f'max={max_w[i].mean():.3f}  diag={diag[i].mean():.3f}',
                     fontsize=8)
        ax.set_xlabel('ключ (позиция по частоте)', fontsize=7)
        ax.set_ylabel('запрос', fontsize=7)
        ax.tick_params(labelsize=6)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label='вес внимания')
    fig.suptitle('CNNAttn: внимание 1-го слоя, среднее по головам')
    out_png = Path(args.out) if args.out else run_dir / 'attn.png'
    fig.savefig(out_png, dpi=140, bbox_inches='tight')
    plt.close(fig)
    (run_dir / 'attn_stats.json').write_text(
        json.dumps(stats_out, indent=1, ensure_ascii=False))
    print(f'сохранено: {out_png}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
