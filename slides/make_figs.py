#!/usr/bin/env python3
"""Фигуры для презентации пайплайна: SVG + PNG.

Числа — из results/*/metrics.json и history.json, графики ошибок — из
predictions.npz и исходных .s2p. Запуск: python slides/make_figs.py

Часть рисунков требует артефактов, которых нет в репозитории (полные .s2p
и predictions.npz): такие рисунки пропускаются с предупреждением, остальные
собираются. Данные ожидаются в data/synth/test (переопределяется
переменной SYNTH_TEST_DIR).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'slides' / 'fig'
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
import case02_reference as ref  # noqa: E402
from pipeline import data  # noqa: E402

INK, MUT, LINE = '#1b2430', '#5b6672', '#c8cfd6'
ACC, ACC2, SOFT = '#1f4e79', '#b45309', '#f2f5f8'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
    'axes.edgecolor': LINE, 'axes.labelcolor': INK, 'xtick.color': MUT,
    'ytick.color': MUT, 'text.color': INK, 'axes.titlecolor': INK,
})


def save(fig, name: str) -> None:
    fig.savefig(FIG / f'{name}.png', dpi=220, facecolor='white', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.svg', facecolor='white', bbox_inches='tight')
    plt.close(fig)


def box(ax, x, y, w, h, text, fc='white', ec=LINE, lw=1.0, fs=10,
        weight='normal', color=INK, ls='-', ha='center', family=None, pad=(0.015, 0.015)):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.07',
                                fc=fc, ec=ec, lw=lw, ls=ls))
    tx = x + (0.22 if ha == 'left' else w / 2)
    ax.text(tx, y + h / 2, text, ha=ha, va='center', fontsize=fs, weight=weight,
            color=color, linespacing=1.55, family=family or 'DejaVu Sans')


def arrow(ax, x1, y1, x2, y2, color=ACC, lw=1.2, ls='-', rad=0.0):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls,
                                shrinkA=3, shrinkB=3, mutation_scale=13,
                                connectionstyle=f'arc3,rad={rad}'))


def meta(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


# ---------------------------------------------------------------- 1. пайплайн
def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis('off')

    stages = [
        ('S-параметры\n*.s2p файлы', 'i0'),
        ('Кэш .npy\n(256, 6)', 'i1'),
        ('Вход\nснять d², станд.', 'i2'),
        ('Модель\nCNN / MLP', 'i3'),
        ('30 выходов\n29 M + Q', 'i4'),
        ('ref.forward_s\nпо M, Q', 'i5'),
        ('Метрики\nR², |S|-MAE', 'i6'),
    ]
    w, gap, h, y = 1.62, 0.22, 1.15, 4.55
    x = 0.2
    for i, (txt, _) in enumerate(stages):
        hot = i in (3, 6)
        box(ax, x, y, w, h, txt, fc=SOFT if hot else 'white',
            ec=ACC if hot else LINE, lw=1.3 if hot else 1.0, fs=9.2)
        if i < len(stages) - 1:
            arrow(ax, x + w, y + h / 2, x + w + gap, y + h / 2)
        x += w + gap

    ax.text(6.53, 4.24, 'имя модели из config.yaml', ha='center', va='center',
            fontsize=8.2, color=ACC2)

    # эталонный отклик сравнивается с восстановленным
    box(ax, 11.24, 3.02, 1.62, 0.72, 'S_true из кэша', fs=8.8)
    arrow(ax, 12.05, 3.74, 12.05, 4.5, color=MUT, lw=1.1)
    ax.text(11.05, 3.38, 'сравнение', fontsize=8.2, color=MUT, ha='right')

    ax.text(0.2, 2.72, 'Обвязка: по одной команде на шаг', fontsize=9.4,
            weight='bold', color=MUT)
    steps = [
        ('configs/*.yaml\nмодель · объём · бюджет', 0.2, 3.0),
        ('pipeline.train\nобучение → best.pt', 3.6, 2.9),
        ('pipeline.evaluate\nR², MAE, графики', 6.9, 2.9),
        ('experiments.compare\nтаблица прогонов', 10.2, 2.64),
    ]
    for txt, bx, bw in steps:
        box(ax, bx, 1.35, bw, 1.05, txt, fs=9.2)
    arrow(ax, 3.2, 1.87, 3.6, 1.87)
    arrow(ax, 6.5, 1.87, 6.9, 1.87)
    arrow(ax, 9.8, 1.87, 10.2, 1.87)

    ax.text(0.2, 0.72, 'tools/case02_reference.py — эталон организатора: прямой расчёт S, метрики,\n'
                       'согласование знаков. Пайплайн вызывает его функции и не изменяет файл.',
            fontsize=8.6, color=MUT, style='italic', va='top')
    save(fig, 'pipeline')


# ------------------------------------------------------------ 2. смена моделей
def fig_models() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.4); ax.axis('off')

    ax.text(0.25, 6.0, '1 · добавить класс', fontsize=10, weight='bold', color=ACC)
    box(ax, 0.25, 4.3, 5.1, 1.5,
        "@register('mynet')\nclass MyNet(nn.Module):\n    def forward(self, x):\n        # (B, 6, 256) → (B, 30)",
        fs=8.3, ha='left', family='monospace')
    ax.text(0.25, 3.9, '2 · выбрать в конфиге', fontsize=10, weight='bold', color=ACC)
    box(ax, 0.25, 3.15, 5.1, 0.62, 'model: {name: mynet, kernel: 5, width: 64}',
        fs=8.6, ha='left', family='monospace')
    ax.text(0.25, 2.72, '3 · train / evaluate / compare — без правок', fontsize=10,
            weight='bold', color=ACC)

    ax.text(6.15, 6.0, 'REGISTRY — единственная точка входа', fontsize=9.4,
            weight='bold', color=MUT)
    box(ax, 6.15, 4.95, 5.05, 0.62, 'REGISTRY', fs=10, weight='bold', fc=SOFT, ec=ACC, lw=1.3)
    chips = [('cnn', 6.15, 1.15, '-'), ('resnet', 7.4, 1.15, '-'),
             ('mlp', 8.65, 1.15, '-'), ('mynet', 9.9, 1.3, '--')]
    for name, cx, cw, spec in chips:
        box(ax, cx, 4.0, cw, 0.58, name, fs=9, ls=spec,
            ec=ACC if spec == '--' else LINE)
        arrow(ax, cx + cw / 2, 4.95, cx + cw / 2, 4.6, color=LINE, lw=1.0)

    box(ax, 6.15, 2.55, 5.05, 0.8, 'контракт: (B, 6, 256) → (B, 30)', fs=9.4, ec=ACC)
    for name, cx, cw, _ in chips:
        arrow(ax, cx + cw / 2, 4.0, cx + cw / 2, 3.37, color=LINE, lw=1.0)

    box(ax, 6.15, 1.35, 5.05, 0.8, 'pipeline.train · evaluate · compare', fs=9.2)
    arrow(ax, 8.67, 2.55, 8.67, 2.17)

    ax.text(0.25, 1.78, 'Артефакты прогона', fontsize=9.4, weight='bold', color=INK)
    box(ax, 0.25, 0.45, 5.1, 1.2,
        'runs/<имя>/\n'
        '  config.yaml · stats.npz · best.pt\n'
        '  train.log · history.json\n'
        '  eval/  metrics.json · *.png',
        fs=8.2, ha='left', family='monospace', color=MUT)
    save(fig, 'models')


# ---------------------------------------------------------------- 3. метрики
def fig_metrics() -> None:
    fig, ax = plt.subplots(figsize=(12.8, 6.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.6); ax.axis('off')

    ax.text(0.3, 6.0, 'Точность параметров', fontsize=10.5,
            weight='bold', color=ACC)
    ax.text(6.75, 6.0, 'Точность отклика', fontsize=10.5,
            weight='bold', color=ACC2)

    left = [
        'MAE по группам: diag 12 · near 11 · cross 4 · ports 2',
        'согласование знаков J: перебор 2¹² = 4096 вариантов',
        'EQ = среднее |Q̂ − Q| / Q · 100 %',
        'NMAE = среднее |M̂ − M| / полуширина диапазона',
    ]
    right = [
        'R² = 1 − Σ|Ŝ − S|² / Σ|S − S̄|²   (комплексно)',
        '|S|-MAE = среднее ||Ŝ| − |S||   (линейный масштаб)',
        'Ŝ считаются по найденным M, Q через ref.forward_s',
        'S11, S21, S22 на исходной сетке; S12 = S21',
    ]
    for i, (lt, rt) in enumerate(zip(left, right)):
        yy = 4.95 - i * 0.92
        box(ax, 0.3, yy, 6.05, 0.68, lt, fs=9.3)
        box(ax, 6.75, yy, 5.9, 0.68, rt, fs=9.3)

    box(ax, 0.3, 1.02, 12.35, 0.86,
        'Протокол: train — обучение, val — выбор модели, test — один раз в конце.\n'
        'Сбои (NaN/Inf, Q ≤ 0, битая матрица) считаются отдельно; метрики — по успешным примерам.',
        fs=9.4, fc=SOFT, ec=ACC, lw=1.2)
    ax.text(0.3, 0.52, 'Все метрики — функции tools/case02_reference.py; своих формул в пайплайне нет.',
            fontsize=8.8, color=MUT, style='italic')
    save(fig, 'metrics')


# --------------------------------------------------------------- 4. результаты
def fmt(v: float) -> str:
    if v < 0.005:
        return f'{v:.4f}'
    return f'{v:.3f}'


RUNS = [('100k', 'cnn_article'), ('200k', 'cnn_200k'), ('800k', 'cnn_800k')]
COLORS = ['#b3c7d9', '#5b87b3', '#1f4e79']


def runs_meta():
    """Все прогоны, для которых уже есть metrics.json."""
    out = []
    for name, dirname in RUNS:
        path = ROOT / f'results/{dirname}/metrics.json'
        if path.exists():
            out.append((name, json.loads(path.read_text()), dirname))
    return out


def fig_results() -> None:
    runs = runs_meta()
    colors = COLORS[:len(runs)]

    fig, axs = plt.subplots(1, 3, figsize=(12.8, 3.9))
    fig.subplots_adjust(wspace=0.26)

    ax = axs[0]
    vals = [m['r2'] for _, m, _ in runs]
    bars = ax.bar([n for n, _, _ in runs], vals, color=colors, width=.55)
    ax.set_ylim(0.90, 1.0)
    ax.set_title('R² на test (1000 примеров)', fontsize=10.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f'{v:.4f}', ha='center', fontsize=9.5)
    ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)

    ax = axs[1]
    vals = [m['magnitude_mae'] for _, m, _ in runs]
    bars = ax.bar([n for n, _, _ in runs], vals, color=colors, width=.55)
    ax.set_title('|S|-MAE на test', fontsize=10.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0003, f'{v:.5f}', ha='center', fontsize=9.5)
    ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)

    ax = axs[2]
    groups = [('diagonal', 'diag'), ('near', 'near'), ('cross', 'cross'), ('ports', 'ports')]
    xx = np.arange(len(groups))
    nrun = len(runs)
    bw = 0.8 / nrun
    for i, ((run, m, _), c) in enumerate(zip(runs, colors)):
        vals = [m[g] for g, _ in groups]
        off = (i - (nrun - 1) / 2) * bw
        ax.bar(xx + off, vals, width=bw * 0.92, color=c, label=run)
        for j, v in enumerate(vals):
            ax.text(j + off, v * 1.22, fmt(v), ha='center', fontsize=6.0, color=MUT)
    ax.set_yscale('log')
    ax.set_ylim(top=max(m[g] for _, m, _ in runs for g, _ in groups) * 3.0)
    ax.set_xticks(xx); ax.set_xticklabels([n for _, n in groups])
    ax.set_title('MAE групп M (лог. шкала)', fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)

    save(fig, 'results')


def fig_curves() -> None:
    """Отдельные графики потерь: обучающая и валидационная выборки."""
    runs = runs_meta()
    colors = COLORS[:len(runs)]
    panels = (('train_loss', 'Функция потерь на train'), ('val_loss', 'Функция потерь на val'))

    fig, axs = plt.subplots(1, 2, figsize=(12.8, 4.4), sharex=True)
    fig.subplots_adjust(wspace=0.2)
    for ax, (key, title) in zip(axs, panels):
        for (run, _, dirname), c in zip(runs, colors):
            h = json.loads((ROOT / f'results/{dirname}' / 'history.json').read_text())
            ax.plot([r['epoch'] for r in h], [r[key] for r in h], color=c, lw=1.5, label=run)
        for ep in (60, 120, 180):
            ax.axvline(ep, color=LINE, lw=0.9, ls=':')
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel('эпоха')
        ax.grid(color=LINE, lw=.6); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5)
    axs[0].set_ylabel('loss (z ∈ [−1,1])')
    axs[1].text(0.98, 0.96, 'пунктир — скорость обучения вдвое каждые 60 эпох',
                transform=axs[1].transAxes,
                ha='right', va='top', fontsize=8.2, color=MUT)
    save(fig, 'curves')


# ------------------------------------------------------- 4a. архитектуры
def fig_archs() -> None:
    """CNN против ResNet на одинаковых данных (200k) и тот же ResNet без refinement."""
    runs = [('CNN, 200k', meta('results/cnn_200k/metrics.json')),
            ('ResNet, 200k', meta('results/resnet_200k/metrics.json'))]
    colors = ['#b3c7d9', '#1f4e79']
    fig, axs = plt.subplots(1, 4, figsize=(12.8, 3.7))
    fig.subplots_adjust(wspace=0.34)
    panels = [('r2', 'R² на test', False, '{:.4f}'),
              ('magnitude_mae', '|S|-MAE', True, '{:.1e}'),
              ('nmae_percent', 'NMAE, %', False, '{:.2f}'),
              ('phase_mae_deg', 'фаза, °', False, '{:.2f}')]
    for ax, (key, title, logy, fmt) in zip(axs, panels):
        vals = [m[key] for _, m in runs]
        bars = ax.bar([n for n, _ in runs], vals, color=colors, width=.6)
        if logy:
            ax.set_yscale('log')
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis='x', labelsize=8.5)
        for b, v in zip(bars, vals):
            y = v + (0.006 if key == 'r2' else 0) if not logy else v * 1.15
            ax.text(b.get_x() + b.get_width() / 2, y, fmt.format(v),
                    ha='center', fontsize=8.5)
        ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)
        ax.margins(y=0.2 if not logy else 0.3)
        if key == 'r2':
            ax.set_ylim(0.90, 1.01)
    fig.text(0.5, 0.005, 'одинаковые данные и режим обучения: 200 000 / 20 000, 200 эпох, seed 42',
             ha='center', fontsize=8.5, color=MUT)
    save(fig, 'archs')


# ------------------------------------------------------------ 4b. refinement
def fig_refine() -> None:
    """База против inference-time refinement: 1 и 5 итераций."""
    runs = [('база', meta('results/cnn_800k/metrics.json')),
            ('1 итер.', meta('results/cnn_800k/refine1/metrics.json')),
            ('5 итер.', meta('results/cnn_800k/refine5/metrics.json'))]
    labels = [r[0] for r in runs]
    colors = ['#b3c7d9', '#5b87b3', '#1f4e79']

    fig, axs = plt.subplots(1, 3, figsize=(12.8, 3.9))
    fig.subplots_adjust(wspace=0.3)

    panels = [
        ('nmae_percent', 'NMAE, % (меньше — лучше)', False, '{:.2f}'),
        ('magnitude_mae', '|S|-MAE (лог. шкала)', True, '{:.1e}'),
        ('phase_mae_deg', 'круговая ошибка фазы, °', False, '{:.2f}'),
    ]
    for ax, (key, title, logy, fmt) in zip(axs, panels):
        vals = [m[key] for _, m in runs]
        bars = ax.bar(labels, vals, color=colors, width=.6)
        if logy:
            ax.set_yscale('log')
        ax.set_title(title, fontsize=10)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * (1.15 if logy else 1.04),
                    fmt.format(v), ha='center', fontsize=9)
        ax.grid(axis='y', color=LINE, lw=.6); ax.set_axisbelow(True)
    axs[0].margins(y=0.18); axs[1].margins(y=0.25); axs[2].margins(y=0.18)
    fig.text(0.5, 0.005, 'время на 1000 примеров: 0 / 235 / 1162 с',
             ha='center', fontsize=8.5, color=MUT)
    save(fig, 'refine')


# ------------------------------------------------------------- 5. best / worst
def fig_errors() -> None:
    pred_path = ROOT / 'results/cnn_200k/predictions.npz'
    base = Path(os.environ.get('SYNTH_TEST_DIR') or ROOT / 'data/synth/test')
    if not pred_path.exists() or not base.exists():
        raise FileNotFoundError(
            f'нужны {pred_path.relative_to(ROOT)} и каталог .s2p {base} '
            f'(см. docs/DATA.md); данные в репозиторий не входят')
    pred = np.load(pred_path)
    m29, q, ok = pred['m29'], pred['q'], pred['ok']
    files = sorted(base.glob('te_*.s2p'))
    f_hz = np.asarray(ref.read_s2p(files[0])[0], float)
    S_true = np.stack([ref.read_s2p(p)[1] for p in files])
    S_pred = np.stack([ref.forward_s(f_hz, data.m29_to_m14(m29[i]), float(q[i]))
                       for i in range(len(files))])
    sse = np.sum(np.abs(S_pred - S_true) ** 2, axis=(1, 2, 3))
    sse[~ok] = np.inf
    best, worst = int(np.argmin(sse)), int(np.argmax(sse))

    fig, axs = plt.subplots(2, 3, figsize=(12.8, 6.2), sharex=True)
    fig.subplots_adjust(hspace=0.28, top=0.86)
    ghz = f_hz / 1e9
    for row, (idx, tag) in enumerate(((best, 'лучший'), (worst, 'худший'))):
        for col, (i, j, name) in enumerate(((0, 0, 'S11'), (1, 0, 'S21'), (1, 1, 'S22'))):
            ax = axs[row, col]
            ax.plot(ghz, np.abs(S_true[idx][:, i, j]), color=INK, lw=1.5)
            ax.plot(ghz, np.abs(S_pred[idx][:, i, j]), color='#c0392b', lw=1.3, ls='--')
            ax.grid(color=LINE, lw=.6); ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(name, fontsize=11)
            if col == 0:
                ax.set_ylabel(f'{tag} пример\n|S|', fontsize=9.5)
            if row == 1:
                ax.set_xlabel('f, ГГц')
        axs[row, 0].text(0.03, 0.05, f'SSE = {sse[idx]:.1f}', transform=axs[row, 0].transAxes,
                         fontsize=8.5, color=MUT)

    handles = [plt.Line2D([], [], color=INK, lw=1.6, label='исходный'),
               plt.Line2D([], [], color='#c0392b', lw=1.4, ls='--', label='восстановленный')]
    fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False,
               fontsize=9.5, bbox_to_anchor=(0.5, 1.0))
    save(fig, 'errors')


# ------------------------------------- 5a. прямая оптимизация по отклику
def fig_directopt() -> None:
    """База против direct-opt и refinement: отклик почти идеален, параметры — нет.

    База и direct-opt измерены на 100 примерах test (смоук, out/do_check),
    refinement — на всех 1000; в подписи это указано, потому что подвыборки разные.
    """
    base = meta('results/cnn_800k/do_smoke/base100/metrics.json')
    do = meta('results/cnn_800k/do_smoke/do100x100/metrics.json')
    r1 = meta('results/cnn_800k/refine1/metrics.json')
    r5 = meta('results/cnn_800k/refine5/metrics.json')
    rows = [('база\n100 прим.', base), ('direct-opt\n100 прим.', do),
            ('refine 1\n1000 прим.', r1), ('refine 5\n1000 прим.', r5)]
    colors = ['#b3c7d9', ACC2, '#5b87b3', ACC]

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.7))
    fig.subplots_adjust(wspace=0.3, bottom=0.24)
    labels = [r[0] for r in rows]

    ax = axs[0]
    vals = [m['magnitude_mae'] for _, m in rows]
    bars = ax.bar(labels, vals, color=colors, width=.62)
    ax.set_yscale('log')
    ax.set_title('|S|-MAE: насколько воспроизведён отклик', fontsize=10.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f'{v:.1e}',
                ha='center', fontsize=9, color=INK)
    ax.set_ylim(top=max(vals) * 3.2)

    ax = axs[1]
    vals = [m['nmae_percent'] for _, m in rows]
    bars = ax.bar(labels, vals, color=colors, width=.62)
    ax.set_title('NMAE по параметрам M и Q, % (меньше — лучше)', fontsize=10.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.04, f'{v:.2f}',
                ha='center', fontsize=9, color=INK)
    ax.set_ylim(0, max(vals) * 1.22)

    for ax in axs:
        ax.grid(axis='y', color=LINE, lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', labelsize=8.6)
    fig.text(0.5, 0.02, 'база и direct-opt — 100 примеров test, refine — 1000; '
                        'на 1000 база даёт NMAE 4.72 % и R² 0.9745',
             ha='center', fontsize=8.5, color=MUT)
    save(fig, 'directopt')


# ------------------------------------ 6. полный бенч 800k: все модели сразу
BENCH800 = [
    ('cnn', 'cnn_800k', 8.752),
    ('pool (A)', 'cnn_pool_800k', 0.905),
    ('attn (B)', 'cnn_attn_800k', 1.005),
    ('resnet', 'resnet_800k', 9.625),
    ('mlp', 'mlp_800k', 3.704),
    ('pidnn', 'pidnn_800k', 0.037),
]
BENCH_COLORS = {'cnn': '#b3c7d9', 'pool (A)': '#5b87b3', 'attn (B)': ACC,
                'resnet': '#8fb0cc', 'mlp': '#c9d6e2', 'pidnn': ACC2}


def _metrics(dirname: str, rels=('metrics.json', 'eval/metrics.json')) -> dict | None:
    """metrics.json прогона: у старых прогонов он в корне, у новых — в eval/."""
    for rel in rels:
        path = ROOT / 'results' / dirname / rel
        if path.exists():
            return json.loads(path.read_text())
    return None


def bench_runs() -> list[tuple[str, float, dict, dict]]:
    out = []
    for label, dirname, params in BENCH800:
        ev = _metrics(dirname)
        if ev is None:
            continue
        em = _metrics(dirname, ('eval_em/metrics.json', 'em/metrics.json')) or {}
        out.append((label, params, ev, em))
    return out


def _bars(ax, labels, vals, colors, fmt, logy=False, note=None):
    bars = ax.bar(labels, vals, color=colors, width=.62)
    if logy:
        ax.set_yscale('log')
    for b, v in zip(bars, vals):
        y = v * 1.14 if logy else v
        ax.text(b.get_x() + b.get_width() / 2, y, fmt.format(v), ha='center',
                fontsize=8.8, color=INK)
    if logy:
        ax.set_ylim(top=max(vals) * 2.1)   # запас, чтобы подпись не лезла в заголовок
    ax.grid(axis='y', color=LINE, lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', labelsize=8.6)
    if note:
        ax.text(0.5, 0.02, note, transform=ax.transAxes, ha='center',
                fontsize=8.0, color=MUT)


def fig_bench800k() -> None:
    """Шесть моделей на одном наборе: 800k train, 200 эпох, одинаковый протокол."""
    runs = bench_runs()
    labels = [r[0] for r in runs]
    colors = [BENCH_COLORS[r[0]] for r in runs]
    good = [(l, ev, em) for l, p, ev, em in runs if l != 'pidnn']
    gcolors = [BENCH_COLORS[l] for l, _, _ in good]

    fig, axs = plt.subplots(2, 2, figsize=(12.4, 7.0))
    fig.subplots_adjust(hspace=0.38, wspace=0.24)

    ax = axs[0, 0]
    _bars(ax, [l for l, _, _ in good], [ev['r2'] for _, ev, _ in good], gcolors, '{:.5f}')
    ax.set_ylim(0.95, 1.0)
    ax.set_title('R² на синтетическом test (1000)', fontsize=10.5)

    ax = axs[0, 1]
    _bars(ax, labels, [ev['nmae_percent'] for _, p, ev, _ in runs], colors,
          '{:.2f}', logy=True)
    ax.set_title('NMAE по параметрам, % (лог. шкала, меньше — лучше)', fontsize=10.5)

    ax = axs[1, 0]
    _bars(ax, labels, [ev['magnitude_mae'] for _, p, ev, _ in runs], colors,
          '{:.1e}', logy=True)
    ax.set_title('|S|-MAE по восстановленному отклику (лог. шкала)', fontsize=10.5)

    ax = axs[1, 1]
    _bars(ax, [l for l, _, _ in good], [em['r2'] for _, _, em in good], gcolors, '{:.5f}')
    ax.set_ylim(0.95, 1.0)
    ax.set_title('R² на ЭМ-наборе (6000 фильтров)', fontsize=10.5)

    fig.text(0.5, 0.005, 'pidnn вне шкал R²: 0.682 на test и 0.680 на ЭМ; '
                         'у остальных — 200 эпох, у pidnn 192 (OOM-killer)',
             ha='center', fontsize=8.5, color=MUT)
    save(fig, 'bench800k')


def fig_pareto() -> None:
    """Качество против размера модели: где фронт Парето."""
    runs = bench_runs()
    # смещение подписи и выравнивание подбираны вручную, чтобы не наезжали
    ann = {'pidnn': (12, -4, 'left'), 'mlp': (10, 6, 'left'),
           'cnn': (-12, 8, 'right'), 'resnet': (-12, -22, 'right'),
           'pool (A)': (12, 2, 'left'), 'attn (B)': (12, -4, 'left')}
    fig, ax = plt.subplots(figsize=(9.4, 5.6))
    for label, params, ev, _ in runs:
        c = BENCH_COLORS[label]
        ax.scatter(params, ev['nmae_percent'], s=160, color=c, zorder=3,
                   edgecolor=INK if label == 'attn (B)' else 'white', linewidth=1.4)
        dx, dy, ha = ann.get(label, (10, 6, 'left'))
        ax.annotate(f'{label}\n{ev["nmae_percent"]:.2f} %',
                    (params, ev['nmae_percent']), textcoords='offset points',
                    xytext=(dx, dy), fontsize=8.8, color=INK, ha=ha)
    res_nmae = next(ev['nmae_percent'] for l, _, ev, _ in runs if l == 'resnet')
    ax.axhline(res_nmae, color=ACC2, lw=1.0, ls='--')
    ax.annotate('уровень resnet', (0.012, res_nmae), color=ACC2, fontsize=8.6,
                ha='left', va='bottom', xytext=(0, 4), textcoords='offset points',
                xycoords=ax.get_yaxis_transform())
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('параметров модели, млн (лог. шкала)')
    ax.set_ylabel('NMAE, % (лог. шкала, меньше — лучше)')
    ax.set_title('Качество против размера: 800k, синтетический test', fontsize=11)
    ax.grid(color=LINE, lw=.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0.025, 26)
    ax.set_ylim(1.6, 30)
    save(fig, 'pareto')


def fig_scale() -> None:
    """Что дал переход 200k -> 800k по каждой архитектуре."""
    runs = [('cnn', 'cnn_200k', 'cnn_800k'), ('pool (A)', 'cnn_pool_200k', 'cnn_pool_800k'),
            ('attn (B)', 'cnn_attn_200k', 'cnn_attn_800k'),
            ('resnet', 'resnet_200k', 'resnet_800k')]
    rows = []
    for label, d200, d800 in runs:
        a, b = _metrics(d200), _metrics(d800)
        if a and b:
            rows.append((label, a, b))

    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.5))
    fig.subplots_adjust(wspace=0.24)
    xx = np.arange(len(rows))
    bw = 0.36
    for ax, key, title, fmt in ((axs[0], 'nmae_percent', 'NMAE, % (меньше — лучше)', '{:.2f}'),
                                (axs[1], 'r2', 'R² на test', '{:.4f}')):
        v200 = [m200[key] for _, m200, _ in rows]
        v800 = [m800[key] for _, _, m800 in rows]
        ax.bar(xx - bw / 2, v200, width=bw, color='#b3c7d9', label='200k')
        ax.bar(xx + bw / 2, v800, width=bw, color=ACC, label='800k')
        for x, v in zip(xx - bw / 2, v200):
            ax.text(x, v, fmt.format(v), ha='center', va='bottom', fontsize=7.8, color=MUT)
        for x, v in zip(xx + bw / 2, v800):
            ax.text(x, v, fmt.format(v), ha='center', va='bottom', fontsize=7.8, color=INK)
        ax.set_xticks(xx)
        ax.set_xticklabels([r[0] for r in rows], fontsize=9)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis='y', color=LINE, lw=.6)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9, loc='upper right')
        ax.margins(y=0.24)

    axs[1].set_ylim(0.94, 1.005)   # иначе все R² слипаются у единицы
    for i, (label, m200, m800) in enumerate(rows):
        a, b = m200['nmae_percent'], m800['nmae_percent']
        axs[0].annotate(f'{(b / a - 1) * 100:+.0f} %', (i, max(a, b) * 1.13),
                        ha='center', va='bottom', fontsize=9.5, color=ACC2, weight='bold')
    fig.text(0.5, 0.005, 'шкала R² обрезана снизу (0.94), чтобы были видны разницы; '
                         'mlp и pidnn без прогона на 200k не показаны',
             ha='center', fontsize=8.5, color=MUT)
    save(fig, 'scale')


def fig_pidnn() -> None:
    """Где именно теряет PIDNN: ошибка по группам против mlp и cnn_attn."""
    keys = [('diagonal_percent', 'diag'), ('near_percent', 'near'),
            ('cross_percent', 'cross'), ('ports_percent', 'ports'),
            ('q_percent', 'Q')]
    models = [('mlp', 'mlp_800k'), ('attn (B)', 'cnn_attn_800k'), ('pidnn', 'pidnn_800k')]
    data = [(label, _metrics(d), _metrics(d, ('eval_em/metrics.json', 'em/metrics.json')) or {})
            for label, d in models]
    data = [(label, m, em) for label, m, em in data if m]
    colors = ['#c9d6e2', ACC, ACC2]

    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.4))
    fig.subplots_adjust(wspace=0.3)

    ax = axs[0]
    xx = np.arange(len(keys))
    bw = 0.8 / len(data)
    for i, ((label, m, em), c) in enumerate(zip(data, colors)):
        vals = [m['nmae_groups'][k] for k, _ in keys]
        off = (i - (len(data) - 1) / 2) * bw
        ax.bar(xx + off, vals, width=bw * 0.92, color=c, label=label)
        for x, v in zip(xx + off, vals):
            ax.text(x, v * 1.15, f'{v:.1f}', ha='center', fontsize=7.4, color=MUT)
    ax.set_yscale('log')
    ax.set_ylim(top=max(m['nmae_groups'][k] for _, m, _ in data for k, _ in keys) * 3.4)
    ax.set_xticks(xx)
    ax.set_xticklabels([n for _, n in keys])
    ax.set_title('NMAE по группам, % (лог. шкала)', fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, loc='upper left', ncol=1)
    ax.grid(axis='y', color=LINE, lw=.6)
    ax.set_axisbelow(True)

    ax = axs[1]
    xx = np.arange(2)
    bw = 0.8 / len(data)
    for i, ((label, m, em), c) in enumerate(zip(data, colors)):
        vals = [m['r2'], em.get('r2', np.nan)]
        off = (i - (len(data) - 1) / 2) * bw
        bars = ax.bar(xx + off, vals, width=bw * 0.92, color=c, label=label)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.3f}',
                        ha='center', fontsize=8.2)
    ax.set_xticks(xx)
    ax.set_xticklabels(['синтетический test', 'ЭМ-набор'])
    ax.set_ylim(0.6, 1.03)
    ax.set_title('R²: цена «физики вместо данных»', fontsize=10.5)
    ax.grid(axis='y', color=LINE, lw=.6)
    ax.set_axisbelow(True)

    fig.text(0.5, 0.005, 'pidnn: вход только |S11|, |S21| (без фазы) + невязка отклика '
                         'с весом 0.5; обучение 192 из 200 эпох, дальше OOM',
             ha='center', fontsize=8.3, color=MUT)
    save(fig, 'pidnn')


if __name__ == '__main__':
    builders = [fig_pipeline, fig_models, fig_metrics, fig_results, fig_archs,
                fig_curves, fig_refine, fig_errors, fig_bench800k, fig_pareto,
                fig_scale, fig_pidnn, fig_directopt]
    skipped = []
    for build in builders:
        try:
            build()
        except (FileNotFoundError, KeyError) as exc:
            skipped.append(f'{build.__name__}: {exc}')
            print(f'  пропуск {build.__name__}: {exc}', flush=True)
    print('\n'.join(str(p) for p in sorted(FIG.glob('*.png'))))
    if skipped:
        print('\nНе собраны (нет артефактов):')
        print('\n'.join(f'  {s}' for s in skipped))
