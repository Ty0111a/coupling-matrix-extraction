"""Стоимость шага обучения: CNN против модели из реестра (batch 256, bf16).

Запуск: python tools/bench_step.py [имя_модели]

Печатает мс/шаг (forward + backward + step) для `cnn` и для указанной модели
(по умолчанию `cnn_pool`), по два раунда в разном порядке: дрейф частот GPU
тогда не благоприятствует ни одной из моделей. Синхронизация — только по краям
серии шагов, чтобы в замер не попал оверхед per-step sync.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import models  # noqa: E402


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def build(name: str, **kw):
    return models.build({'name': name, **kw}, n_out=30, n_freq=256)


def bench(m: torch.nn.Module, x: torch.Tensor, zb: torch.Tensor,
          iters: int = 20, warmup: int = 10) -> float:
    """мс на шаг (forward+backward+step) в bf16."""
    lossf = torch.nn.HuberLoss(delta=1.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = lossf(m(x), zb)
        loss.backward()
        opt.step()

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else 'cnn_pool'
    torch.manual_seed(42)
    if not torch.cuda.is_available():
        raise SystemExit('нужна CUDA')

    cnn = build('cnn').cuda()
    other = build(name).cuda()
    print(f'параметров: cnn={n_params(cnn)} ({n_params(cnn)/1e6:.3f}M)  '
          f'{name}={n_params(other)} ({n_params(other)/1e6:.3f}M)  '
          f'отношение={n_params(other)/n_params(cnn):.3f}')

    x = torch.randn(256, 6, 256, device='cuda')
    zb = torch.randn(256, 30, device='cuda')

    res: dict[str, list[float]] = {}
    for rnd in (1, 2):
        order = [('cnn', cnn), (name, other)] if rnd == 1 else [(name, other), ('cnn', cnn)]
        for tag, m in order:
            m.train()
            ms = bench(m, x, zb)
            res.setdefault(tag, []).append(ms)
            print(f'раунд {rnd} {tag}: {ms:.3f} мс/шаг')

    cnn_ms = sum(res['cnn']) / len(res['cnn'])
    other_ms = sum(res[name]) / len(res[name])
    print(f'ИТОГ: cnn {cnn_ms:.3f} мс/шаг   {name} {other_ms:.3f} мс/шаг   '
          f'отношение {other_ms/cnn_ms:.3f}')
    print(json.dumps({'ms_cnn': round(cnn_ms, 3), f'ms_{name}': round(other_ms, 3),
                      'ratio': round(other_ms / cnn_ms, 3)}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
