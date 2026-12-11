#!/usr/bin/env python3
"""Экспорт ``cnn_attn`` для статического сайта: ONNX + preprocess.json + демо.

Сайт считает в браузере только сеть (ONNX Runtime Web) и TRF (JS), поэтому
ему нужны ровно три вещи:

  * ``site/model/cnn_attn.onnx``   — сеть, вход ``(B, 6, 256)``, выход ``(B, 30)``;
  * ``site/model/preprocess.json`` — сетка частот, нормировки, константы портов,
    порядок 29 элементов M и группы;
  * ``site/demo/*.s2p``            — три демо-файла из ``data/demo/test`` для
    кнопки «попробовать без загрузки».

Числа берутся из ``weights/<run>/stats.npz`` и ``weights/<run>/config.yaml``,
константы задачи — из ``tools/case02_reference.py`` (эталон приложения к кейсу).

Пример:

    python tools/export_onnx.py
    python tools/export_onnx.py --run weights/cnn_attn_200k --out site
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import torch  # noqa: E402

from pipeline.models import build  # noqa: E402
import case02_reference as ref  # noqa: E402

#: Демо-файлы, которые лежат рядом с сайтом: три тестовых примера с метками.
DEMO = ('te_000009.s2p', 'te_000010.s2p', 'te_000011.s2p')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def export(run: Path, out: Path) -> dict:
    """Собрать ONNX и preprocess.json в ``out/model``, вернуть сводку."""
    ckpt_path = run / 'best.pt'
    stats_path = run / 'stats.npz'
    for p in (ckpt_path, stats_path):
        if not p.exists():
            sys.exit(f'нет {p}')
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    mcfg = dict(ckpt['cfg']['model'])
    model = build(mcfg, 30, 256).eval()
    model.load_state_dict(ckpt['model'])
    model.eval()

    model_dir = out / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = model_dir / 'cnn_attn.onnx'
    torch.onnx.export(
        model, (torch.zeros(1, 6, 256),), str(onnx_path),
        input_names=['x'], output_names=['z'],
        dynamic_axes={'x': {0: 'B'}, 'z': {0: 'B'}},
        opset_version=17, dynamo=False)

    # Сверка ONNX с torch: браузер получит тот же тензор, что и Python.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    x = torch.randn(4, 6, 256)
    y_onnx = sess.run(None, {'x': x.numpy()})[0]
    with torch.no_grad():
        y_torch = model(x).numpy()
    max_diff = float(np.abs(y_onnx - y_torch).max())
    if max_diff > 1e-4:
        sys.exit(f'ONNX расходится с torch: {max_diff:.3g}')

    stats = np.load(stats_path)
    preprocess = {
        'model': 'cnn_attn',
        'checkpoint': str(ckpt_path.relative_to(ROOT)),
        'checkpoint_sha256': sha256(ckpt_path),
        'onnx_sha256': sha256(onnx_path),
        'onnx_bytes': onnx_path.stat().st_size,
        'n_params': int(sum(p.numel() for p in model.parameters())),
        'input_shape': [6, 256],
        'n_out': 30,
        'f_hz': [float(v) for v in stats['f_hz']],
        'input_mean': [float(v) for v in stats['input_mean']],
        'input_std': [float(v) for v in stats['input_std']],
        'target_lo': [float(v) for v in stats['target_lo']],
        'target_hi': [float(v) for v in stats['target_hi']],
        'f0_hz': float(ref.F0_HZ),
        'bw_hz': float(ref.BW_HZ),
        'fbw': float(ref.BW_HZ / ref.F0_HZ),
        'phase_a': float(ref.PHASE_A),
        'phase_b': float(ref.PHASE_B),
        'eta_a': float(ref.ETA_A),
        'eta_b': float(ref.ETA_B),
        'positions': [[int(i), int(j)] for i, j in ref.POSITIONS],
        'groups': {k: [[int(i), int(j)] for i, j in v] for k, v in ref.GROUPS.items()},
    }
    (model_dir / 'preprocess.json').write_text(
        json.dumps(preprocess, ensure_ascii=False, indent=1) + '\n')

    demo_dir = out / 'demo'
    demo_dir.mkdir(parents=True, exist_ok=True)
    for name in DEMO:
        src = ROOT / 'data' / 'demo' / 'test' / name
        if not src.exists():
            sys.exit(f'нет демо-файла {src}')
        shutil.copyfile(src, demo_dir / name)

    return {
        'onnx': str(onnx_path.relative_to(ROOT)),
        'onnx_mb': round(onnx_path.stat().st_size / 1e6, 2),
        'n_params': preprocess['n_params'],
        'max_diff': max_diff,
        'demo': [str((demo_dir / n).relative_to(ROOT)) for n in DEMO],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default='weights/cnn_attn_800k',
                    help='каталог прогона: best.pt + stats.npz')
    ap.add_argument('--out', default='site', help='куда писать site/model и site/demo')
    args = ap.parse_args()

    info = export(ROOT / args.run, ROOT / args.out)
    print(f"модель: {info['onnx']}  {info['onnx_mb']} МБ  "
          f"({info['n_params']:,} параметров)")
    print(f'расхождение ONNX с torch: {info["max_diff"]:.2e}')
    print('демо: ' + ', '.join(info['demo']))
    print('готово')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
