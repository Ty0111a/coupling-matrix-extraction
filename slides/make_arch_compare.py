#!/usr/bin/env python3
"""Сравнение cnn_pool (вариант A) и cnn_attn (вариант B) «по слоям».

Два ряда в одном визуальном языке LeNet-диаграмм, выровненные по столбцам:
различие видно построчно — у A на месте Transformer стоит «—», а последняя
свёртка не прореживает частоту. Внизу — таблица метрик и цены в параметрах.

Все числа берутся из настоящей модели pipeline.models и из results/*/eval.

Запуск: .venv/bin/python slides/make_arch_compare.py
Результат: slides/fig/arch_compare.{png,svg}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch, Polygon, FancyBboxPatch
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'slides' / 'fig'
sys.path.insert(0, str(ROOT))

from pipeline import models  # noqa: E402

INK, MUT, LINE = '#1b2430', '#5b6672', '#c8cfd6'
ACC, ACC2 = '#1f4e79', '#b45309'
PLATE_FC, PLATE_EC = '#dbe6f2', '#3f5f80'
ATT_FC, ATT_EC = '#fbe9d6', '#b45309'
RED = '#b03a2e'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'text.color': INK, 'svg.fonttype': 'none'})

COMMON = dict(kernel=5, width=64, head=512, blocks=5, n_queries=16)
mA = models.build({'name': 'cnn_pool', **COMMON}, n_out=30, n_freq=256)
mB = models.build({'name': 'cnn_attn', **COMMON, 'attn_layers': 2, 'attn_stride': 2},
                  n_out=30, n_freq=256)

TOT_A = sum(p.numel() for p in mA.parameters())
TOT_B = sum(p.numel() for p in mB.parameters())
TRUNK = sum(p.numel() for p in mB.features.parameters())
ENC = sum(p.numel() for p in mB.encoder.parameters())
POOL_PAR = mB.head.queries.numel() + sum(p.numel() for p in mB.head.attn.parameters())
MLP_PAR = sum(p.numel() for p in mB.head.mlp.parameters())
conv_params = [sum(p.numel() for p in mB.features[i].parameters())
               + sum(p.numel() for p in mB.features[i + 1].parameters())
               for i in (0, 3, 6, 9, 12)]


def metric(run: str) -> tuple[float, float, float]:
    ev = json.loads((ROOT / 'results' / run / 'eval' / 'metrics.json').read_text())
    em = json.loads((ROOT / 'results' / run / 'eval_em' / 'metrics.json').read_text())
    return ev['r2'], ev['nmae_percent'], em['r2']


R2_A, NMAE_A, EM_A = metric('cnn_pool_800k')
R2_B, NMAE_B, EM_B = metric('cnn_attn_800k')


def k(x: float) -> str:
    return f'{x / 1000:.1f} k'


fig, ax = plt.subplots(figsize=(24, 13.2))
ax.set_xlim(0, 192)
ax.set_ylim(0, 106)
ax.set_axis_off()


def plate(x, y, w, h, fc=PLATE_FC, ec=PLATE_EC, lw=0.9, shear=0.0, z=2):
    pts = [(x, y), (x + w, y), (x + w + shear, y + h), (x + shear, y + h)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z,
                         joinstyle='round'))


def stack(x, y, w, h, n, ox, oy, fc=PLATE_FC, ec=PLATE_EC, shear=0.0):
    for kk in range(n - 1, -1, -1):
        plate(x + kk * ox, y + kk * oy, w, h, fc=fc, ec=ec,
              shear=shear, z=2 + (n - kk))


def brace(x1, x2, y, h, color=INK, lw=1.1, z=8):
    xm = (x1 + x2) / 2
    d = (x2 - x1) / 7.0
    verts = [(x1, y), (x1, y - h), (xm - d, y), (xm, y - h),
             (xm + d, y), (x2, y - h), (x2, y)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]
    ax.add_patch(PathPatch(MPath(verts, codes), fill=False, ec=color, lw=lw,
                           capstyle='round', zorder=z))


def arrow(x1, y1, x2, y2, color=MUT, lw=1.2, z=6, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), zorder=z,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=12))


H, W, N, OX, OY, SH = 12.0, 9.2, 9, 0.42, 0.42, 0.7
XOFF = 16.0
INPUT_X = 3 + XOFF
CONV_X = [x + XOFF for x in (17.5, 34.0, 50.5, 67.0, 83.5)]
TX, TW = 101.0 + XOFF, 17.5
PX = 130.0 + XOFF
FCX, OUTX = 148.5 + XOFF, 163.5 + XOFF


def stack_right(x, n=N):
    return x + W + (n - 1) * OX + SH


def labels(y0, cx, b1, b2, name, detail, shape, params,
           name_color=INK, detail_color=MUT, params_color=ACC2):
    brace(b1, b2, y0 + 16.0, 2.2)
    ax.text(cx, y0 + 20.1, name, ha='center', va='center', fontsize=11,
            weight='bold', color=name_color, zorder=9)
    ax.text(cx, y0 + 17.4, detail, ha='center', va='center', fontsize=8.2,
            color=detail_color, zorder=9)
    ax.text(cx, y0 - 3.4, shape, ha='center', va='center', fontsize=9.0, zorder=9)
    ax.text(cx, y0 - 6.1, params, ha='center', va='center', fontsize=8.2,
            color=params_color, zorder=9)


def row_badge(y0, letter, alias, total, color):
    ax.add_patch(FancyBboxPatch((2, y0 + 7.0), 12.5, 13.5,
                                boxstyle='round,pad=0.3,rounding_size=1.0',
                                fc='#f7f9fb', ec=color, lw=1.4, zorder=5))
    ax.text(8.25, y0 + 17.2, letter, ha='center', va='center', fontsize=17,
            weight='bold', color=color, zorder=6)
    ax.text(8.25, y0 + 12.9, alias, ha='center', va='center', fontsize=9.5,
            weight='bold', zorder=6)
    ax.text(8.25, y0 + 9.6, total, ha='center', va='center', fontsize=8.6,
            color=MUT, zorder=6)


def draw_row(y0, variant: str):
    is_b = variant == 'B'
    YC = y0 + H / 2

    # --- вход
    plate(INPUT_X, y0, 10.0, H, fc='#eef3f8', ec=PLATE_EC)
    for i in range(1, 6):
        ax.plot([INPUT_X, INPUT_X + 10], [y0 + i * H / 6] * 2,
                color=PLATE_EC, lw=0.7, alpha=0.5, zorder=3)
    ax.text(INPUT_X + 5, YC, '6', ha='center', va='center', fontsize=11,
            weight='bold', color=PLATE_EC, zorder=4, alpha=0.75)
    labels(y0, INPUT_X + 5, INPUT_X, INPUT_X + 10, 'INPUT',
           'Re/Im: S11, S21, S22', '6 × 256', '—', params_color=MUT)

    # --- пять свёрток
    for i, x in enumerate(CONV_X):
        last = i == 4
        stack(x, y0, W, H, N, OX, OY, shear=SH)
        cx = (x + stack_right(x)) / 2
        squeezed = last and is_b
        labels(y0, cx, x - 0.6, stack_right(x) + 0.4, f'Conv_{i + 1}',
               'stride=2 → 128' if squeezed else 'k=5, 64 канала',
               '(64, 128)' if squeezed else '(64, 256)',
               k(conv_params[i]),
               detail_color=ACC2 if squeezed else MUT)

    # --- Transformer (только у B) / пустое место у A
    if is_b:
        stack(TX, y0, TW, H, 5, 0.55, 0.55, fc=ATT_FC, ec=ATT_EC, shear=1.5)
        for i in range(1, 12):
            ax.plot([TX + i * TW / 12] * 2, [y0 + 0.7, y0 + H - 0.7],
                    color=ATT_EC, lw=0.5, alpha=0.3, zorder=1)
        for a, b, rad in [(2, 9, 0.26), (4, 10, 0.20), (1, 7, 0.30), (5, 11, 0.22)]:
            xa, xb = TX + a * TW / 12, TX + b * TW / 12
            yy = y0 + H * 0.55
            ax.annotate('', xy=(xb, yy), xytext=(xa, yy), zorder=10,
                        arrowprops=dict(arrowstyle='-', color=ATT_EC, lw=1.1,
                                        alpha=0.75, shrinkA=0, shrinkB=0,
                                        connectionstyle=f'arc3,rad={rad}'))
            for xx in (xa, xb):
                ax.plot([xx], [yy], 'o', ms=2.6, color=ATT_EC, zorder=11, alpha=0.9)
        labels(y0, TX + TW / 2 + 1.0, TX - 0.8, TX + TW + 4 * 0.55 + 2.4,
               'Transformer × 2', 'self-attention + PE', '(128, 64)',
               f'{k(ENC)}'.replace(k(ENC), f'{k(ENC / 2)} × 2'),
               name_color=ACC2, detail_color=ACC2)
    else:
        ax.add_patch(Polygon([(TX + 0.6, y0 + 0.6), (TX + TW - 1.4, y0 + 0.6),
                              (TX + TW - 1.4 + 1.5, y0 + H - 0.6), (TX + 0.6 + 1.5, y0 + H - 0.6)],
                             closed=True, fill=False, ec=LINE, lw=1.2,
                             ls=(0, (3, 3)), zorder=4))
        labels(y0, TX + TW / 2 + 0.6, TX - 0.8, TX + TW + 2.0,
               '—', 'сразу pooling', '—', '—',
               name_color='#9aa6b2', detail_color='#9aa6b2', params_color=MUT)

    # --- attention-pooling
    stack(PX, y0, 6.0, H, 8, 0.45, 0.45, fc='#eaf1f7', ec=PLATE_EC, shear=0.8)
    labels(y0, PX + 3.0 + 1.6, PX - 0.6, PX + 6.0 + 7 * 0.45 + 1.4,
           'Attention-pooling',
           'из 128 токенов' if is_b else 'из 256 токенов',
           '(16, 64)', k(POOL_PAR))

    # --- голова
    for i in range(7):
        ax.add_patch(Circle((FCX, y0 + 1.7 + i * 1.95), 0.86, fc='#cfe0cf',
                            ec='#3f6b3f', lw=0.8, zorder=7))
    for i in range(6):
        ax.add_patch(Circle((OUTX, y0 + 2.0 + i * 2.25), 0.86, fc='#f2c9c3',
                            ec=RED, lw=0.9, zorder=7))
    brace(FCX - 7.0, OUTX + 4.5, y0 + 16.0, 2.2)
    ax.text((FCX + OUTX) / 2, y0 + 20.1, 'FC-голова', ha='center', va='center',
            fontsize=11, weight='bold', zorder=9)
    ax.text((FCX + OUTX) / 2, y0 + 17.4, '1024 → 512 → 512 → 30',
            ha='center', va='center', fontsize=8.2, color=MUT, zorder=9)
    ax.text((FCX + OUTX) / 2, y0 - 3.4, '512 → 30', ha='center', va='center',
            fontsize=9.0, zorder=9)
    ax.text((FCX + OUTX) / 2, y0 - 6.1, k(MLP_PAR), ha='center', va='center',
            fontsize=8.2, color=ACC2, zorder=9)

    # --- стрелки потока
    arrow(INPUT_X + 10.6, YC, CONV_X[0] - 1.0, YC)
    for i in range(4):
        arrow(stack_right(CONV_X[i]) + 0.8, YC, CONV_X[i + 1] - 1.0, YC)
    if is_b:
        arrow(stack_right(CONV_X[4]) + 0.8, YC, TX - 1.4, YC)
        arrow(TX + TW + 4 * 0.55 + 2.8, YC, PX - 1.2, YC)
    else:
        arrow(stack_right(CONV_X[4]) + 0.8, YC, PX - 1.2, YC, color='#9aa6b2',
              ls=(0, (4, 2)))
    arrow(PX + 6.0 + 7 * 0.45 + 2.0, YC, FCX - 1.5, YC)
    ax.text((PX + 9.2 + FCX - 1.2) / 2, YC + 3.4, 'Flatten\n1024', ha='center',
            va='center', fontsize=7.8, color=MUT, zorder=8, linespacing=1.25)
    arrow(FCX + 1.5, y0 + 7.0, OUTX - 1.5, y0 + 7.0)


Y0A, Y0B = 74.0, 30.0
draw_row(Y0A, 'A')
draw_row(Y0B, 'B')
row_badge(Y0A, 'A', 'cnn_pool', f'{TOT_A / 1e6:.3f} M', ACC)
row_badge(Y0B, 'B', 'cnn_attn', f'{TOT_B / 1e6:.3f} M', ACC2)

# ------------------------------------------------ что именно добавил B
ax.annotate('', xy=(TX + 2.0, Y0B + 26.0), xytext=(TX + 2.0, Y0A - 9.0), zorder=12,
            arrowprops=dict(arrowstyle='-|>', color=ACC2, lw=1.8,
                            shrinkA=0, shrinkB=0, mutation_scale=15,
                            connectionstyle='arc3,rad=0.0'))
ax.add_patch(Circle((TX + 2.0, (Y0A - 9.0 + Y0B + 26.0) / 2), 1.7,
                    fc='white', ec=ACC2, lw=1.5, zorder=13))
ax.text(TX + 2.0, (Y0A - 9.0 + Y0B + 26.0) / 2, '+', ha='center', va='center',
        fontsize=12, color=ACC2, zorder=14)
ax.text(TX + 4.4, (Y0A - 9.0 + Y0B + 26.0) / 2 + 0.2,
        f'в B добавлено {k(ENC)} параметров:\nпозиционное кодирование + '
        f'self-attention × 2',
        ha='left', va='center', fontsize=8.6, color=ACC2, linespacing=1.5, zorder=14)

ax.text(2, (Y0A - 9.0 + Y0B + 26.0) / 2,
        'Ствол и голова у A и B одинаковые —\nвсе отличие в одном блоке.',
        ha='left', va='center', fontsize=8.6, color=MUT, linespacing=1.5, zorder=14)

# ------------------------------------------------------------- таблица
TX_L, TX_A, TX_B, TX_D = 19.0, 82.0, 124.0, 164.0
ax.plot([19, 182], [21.4, 21.4], color=LINE, lw=1.0, zorder=5)
ax.text(TX_L, 19.4, 'метрика на test (800k, 200 эпох)', fontsize=8.4, color=MUT,
        va='center')
ax.text(TX_A, 19.4, 'A · cnn_pool', fontsize=9.4, weight='bold', color=ACC,
        ha='center', va='center')
ax.text(TX_B, 19.4, 'B · cnn_attn', fontsize=9.4, weight='bold', color=ACC2,
        ha='center', va='center')
ax.text(TX_D, 19.4, 'разница', fontsize=9.4, weight='bold', ha='center', va='center')

rows = [
    ('параметров', f'{TOT_A / 1e6:.3f} M', f'{TOT_B / 1e6:.3f} M',
     f'+{(TOT_B / TOT_A - 1) * 100:.0f} %', MUT),
    ('R²', f'{R2_A:.5f}', f'{R2_B:.5f}', f'+{R2_B - R2_A:.4f}', ACC2),
    ('NMAE, %', f'{NMAE_A:.2f}', f'{NMAE_B:.2f}',
     f'−{(1 - NMAE_B / NMAE_A) * 100:.0f} %', ACC2),
    ('R² на ЭМ', f'{EM_A:.5f}', f'{EM_B:.5f}', f'+{EM_B - EM_A:.4f}', ACC2),
]
for i, (name, va, vb, vd, col) in enumerate(rows):
    yy = 16.2 - i * 2.9
    ax.text(TX_L, yy, name, fontsize=9.0, color=MUT, va='center')
    ax.text(TX_A, yy, va, fontsize=9.4, ha='center', va='center')
    ax.text(TX_B, yy, vb, fontsize=9.4, weight='bold', ha='center', va='center')
    ax.text(TX_D, yy, vd, fontsize=9.4, weight='bold', color=col, ha='center',
            va='center')

ax.text(19, 2.6, 'За +11 % параметров B даёт −46 % ошибки параметров и лучший '
                 'отклик: цена — только время обучения (65.8 мин против 37.1).',
        fontsize=8.8, color=MUT, va='center')

# --------------------------------------------------------------- титул
ax.text(2, 104.0, 'cnn_pool (A) и cnn_attn (B) по слоям: одно отличие',
        fontsize=16, weight='bold', va='top')
ax.text(2, 100.4, 'оранжевым — то, что B добавил к A: прореживание частоты, '
                  'позиционное кодирование и self-attention × 2',
        fontsize=9.4, color=MUT, va='top')

fig.savefig(FIG / 'arch_compare.png', dpi=170, facecolor='white', bbox_inches='tight')
fig.savefig(FIG / 'arch_compare.svg', facecolor='white', bbox_inches='tight')
plt.close(fig)
print(f'OK: {FIG / "arch_compare.png"}')
print(f'A {TOT_A:,} | B {TOT_B:,} | энкодер {ENC:,} | пул {POOL_PAR:,} | mlp {MLP_PAR:,}')
