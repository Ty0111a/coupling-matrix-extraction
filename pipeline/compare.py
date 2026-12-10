"""Сводная таблица метрик по всем прогонам.

Запуск: python -m pipeline.compare            # ищет runs/*/eval*/metrics.json
        python -m pipeline.compare runs/a runs/b
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLS = [('r2', 'R2', '{:.4f}'), ('magnitude_mae', 'magMAE', '{:.5f}'),
        ('diagonal', 'diag', '{:.4f}'), ('near', 'near', '{:.4f}'),
        ('cross', 'cross', '{:.4f}'), ('ports', 'ports', '{:.4f}'),
        ('q_mape_percent', 'Q%', '{:.2f}'), ('nmae_percent', 'NMAE%', '{:.1f}'),
        ('n_ok', 'ok', '{:d}'), ('n_fail', 'fail', '{:d}')]


def rows(paths: list[Path]):
    for p in paths:
        m = json.loads((p / 'metrics.json').read_text())
        yield p, m


def main() -> int:
    args = sys.argv[1:]
    if args:
        paths = [Path(a) if Path(a).is_absolute() else ROOT / a for a in args]
    else:
        paths = sorted(ROOT.glob('runs/*/eval*/'))
    paths = [p for p in paths if (p / 'metrics.json').exists()]
    if not paths:
        print('Нет metrics.json — сначала запустите pipeline.evaluate')
        return 1
    head = f'{"run":<34}' + ''.join(f'{name:>10}' for _, name, _ in COLS)
    print(head)
    print('-' * len(head))
    for p, m in rows(paths):
        name = str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)[-33:]
        cells = []
        for key, _, fmt in COLS:
            v = m.get(key)
            cells.append(f'{fmt.format(v) if isinstance(v, (int, float)) else "-":>10}')
        print(f'{name:<34}' + ''.join(cells))
    return 0


if __name__ == '__main__':
    sys.exit(main())
