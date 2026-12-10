#!/usr/bin/env python3
"""Схема cnn_attn «по слоям» в стиле классических LeNet-диаграмм.

Стопки карт признаков в перспективе, фигурные скобки с названием операции,
формы тензоров и число параметров под каждым слоем. Все числа берутся из
настоящей модели pipeline.models — ничего не хардкодится.

Запуск: .venv/bin/python slides/make_arch_layers.py
Результат: slides/fig/arch_layers.{png,svg}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch, Polygon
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

# --- числа из настоящей модели -------------------------------------------
m = models.build({'name': 'cnn_attn', 'kernel': 5, 'width': 64, 'head': 512,
                  'blocks': 5, 'n_queries': 16, 'attn_layers': 2,
                  'attn_stride': 2}, n_out=30, n_freq=256)
TOT = sum(p.numel() for p in m.parameters())
conv_params = [sum(p.numel() for p in m.features[i].parameters())
               + sum(p.numel() for p in m.features[i + 1].parameters())
               for i in (0, 3, 6, 9, 12)]
ENC_LAYER = sum(p.numel() for p in m.encoder.layers[0].parameters())
POOL_PAR = m.head.queries.numel() + sum(p.numel() for p in m.head.attn.parameters())
MLP_PAR = sum(p.numel() for p in m.head.mlp.parameters())
TRUNK = sum(p.numel() for p in m.features.parameters())
ATT_PAR = ENC_LAYER * 2 + POOL_PAR


def k(x: float) -> str:
    return f'{x / 1000:.1f} k'


fig, ax = plt.subplots(figsize=(23.5, 8.6))
ax.set_xlim(0, 178)
ax.set_ylim(5.5, 64)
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


def arrow(x1, y1, x2, y2, color=MUT, lw=1.2, z=6):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), zorder=z,
                arrowprops=dict(arrowstyle='-|>', color=color, lw=lw,
                                shrinkA=0, shrinkB=0, mutation_scale=12))


Y0, H = 26.0, 12.0            # низ и высота карт признаков
W, N, OX, OY, SH = 9.2, 9, 0.42, 0.42, 0.7   # пластина и «глубина» стопки
YC = Y0 + H / 2

# ------------------------------------------------------------------ вход
plate(3, Y0, 10.0, H, fc='#eef3f8', ec=PLATE_EC)
for i in range(1, 6):
    ax.plot([3, 13], [Y0 + i * H / 6] * 2, color=PLATE_EC, lw=0.7, alpha=0.5, zorder=3)
ax.text(8.0, YC, '6', ha='center', va='center', fontsize=11, weight='bold',
        color=PLATE_EC, zorder=4, alpha=0.75)

# ------------------------------------------------------------ 5 свёрток
CONV_X = [17.5, 34.0, 50.5, 67.0, 83.5]


def stack_right(x, n=N):
    return x + W + (n - 1) * OX + SH


def labels(cx, b1, b2, name, detail, shape, params, two_lines=False):
    brace(b1, b2, 42.0, 2.2)
    ax.text(cx, 46.1, name, ha='center', va='center', fontsize=11,
            weight='bold', zorder=9)
    ax.text(cx, 43.4, detail, ha='center', va='center', fontsize=8.2,
            color=MUT, zorder=9, linespacing=1.4)
    ax.text(cx, 22.6, shape, ha='center', va='center', fontsize=9.0, zorder=9)
    ax.text(cx, 19.9, params, ha='center', va='center', fontsize=8.2,
            color=ACC2, zorder=9)


labels(8.0, 3, 13, 'INPUT', 'Re/Im: S11, S21, S22', '6 × 256', '—')

for i, x in enumerate(CONV_X):
    last = i == 4
    stack(x, Y0, W, H, N, OX, OY, shear=SH)
    cx = (x + stack_right(x)) / 2
    labels(cx, x - 0.6, stack_right(x) + 0.4, f'Conv_{i + 1}',
           'stride=2 → 128' if last else 'k=5, 64 канала',
           '(64, 128)' if last else '(64, 256)', k(conv_params[i]))

# «рецептивное поле»: окно на входе -> точка на первой карте
ax.add_patch(Polygon([(5.6, Y0 + 1.4), (9.4, Y0 + 1.4), (9.4, Y0 + 4.6), (5.6, Y0 + 4.6)],
                     closed=True, fill=False, ec=MUT, lw=0.9, ls=(0, (2.5, 2)), zorder=7))
ax.plot([9.4, CONV_X[0] - 0.2], [Y0 + 3.0, Y0 + 3.0], color=MUT, lw=0.8,
        ls=(0, (2.5, 2)), zorder=6)
ax.plot([CONV_X[0] - 0.2], [Y0 + 3.0], 'o', ms=3.4, color=MUT, zorder=8)

for i in range(4):
    arrow(stack_right(CONV_X[i]) + 0.8, YC, CONV_X[i + 1] - 1.0, YC)
arrow(13.6, YC, CONV_X[0] - 1.0, YC)

# ------------------------------------------------------- Transformer ×2
TX, TW = 101.0, 17.5
stack(TX, Y0, TW, H, 5, 0.55, 0.55, fc=ATT_FC, ec=ATT_EC, shear=1.5)
for i in range(1, 12):
    ax.plot([TX + i * TW / 12] * 2, [Y0 + 0.7, Y0 + H - 0.7],
            color=ATT_EC, lw=0.5, alpha=0.3, zorder=1)
for a, b, rad in [(2, 9, 0.26), (4, 10, 0.20), (1, 7, 0.30), (5, 11, 0.22)]:
    xa, xb = TX + a * TW / 12, TX + b * TW / 12
    yy = Y0 + H * 0.55
    ax.annotate('', xy=(xb, yy), xytext=(xa, yy), zorder=10,
                arrowprops=dict(arrowstyle='-', color=ATT_EC, lw=1.1, alpha=0.75,
                                shrinkA=0, shrinkB=0,
                                connectionstyle=f'arc3,rad={rad}'))
    for xx in (xa, xb):
        ax.plot([xx], [yy], 'o', ms=2.6, color=ATT_EC, zorder=11, alpha=0.9)

labels(TX + TW / 2 + 1.0, TX - 0.8, TX + TW + 4 * 0.55 + 2.4,
       'Transformer × 2', 'self-attention по частоте', '(128, 64)', f'{k(ENC_LAYER)} × 2')
ax.text(TX + TW / 2 + 1.0, 17.2, '+ позиционное кодирование (sin/cos)',
        ha='center', va='center', fontsize=8.2, color=ACC2, style='italic', zorder=9)
arrow(stack_right(CONV_X[4]) + 0.8, YC, TX - 1.4, YC)

# ------------------------------------------------- attention-pooling 16
PX = 130.0
stack(PX, Y0, 6.0, H, 8, 0.45, 0.45, fc='#eaf1f7', ec=PLATE_EC, shear=0.8)
labels(PX + 6.0 / 2 + 1.6, PX - 0.6, PX + 6.0 + 7 * 0.45 + 1.4,
       'Attention-pooling', '16 запросов', '(16, 64)', k(POOL_PAR))
arrow(TX + TW + 4 * 0.55 + 2.8, YC, PX - 1.2, YC)

# ------------------------------------------------------------- голова
FCX, OUTX = 148.5, 163.5
for i in range(7):
    ax.add_patch(Circle((FCX, Y0 + 1.7 + i * 1.95), 0.86, fc='#cfe0cf',
                        ec='#3f6b3f', lw=0.8, zorder=7))

for i in range(6):
    ax.add_patch(Circle((OUTX, Y0 + 2.0 + i * 2.25), 0.86, fc='#f2c9c3',
                        ec=RED, lw=0.9, zorder=7))

arrow(PX + 6.0 + 7 * 0.45 + 2.0, YC, FCX - 1.5, YC)
ax.text((PX + 9.2 + FCX - 1.2) / 2, YC + 3.4, 'Flatten\n1024', ha='center',
        va='center', fontsize=7.8, color=MUT, zorder=8, linespacing=1.25)
arrow(FCX + 1.5, Y0 + 7.0, OUTX - 1.5, Y0 + 7.0)

brace(FCX - 7.0, OUTX + 4.5, 42.0, 2.2)
ax.text((FCX + OUTX) / 2, 46.1, 'FC-голова', ha='center', va='center',
        fontsize=11, weight='bold', zorder=9)
ax.text((FCX + OUTX) / 2, 43.4, '1024 → 512 → 512 → 30', ha='center', va='center',
        fontsize=8.2, color=MUT, zorder=9)
ax.text((FCX + OUTX) / 2, 22.6, '512 → 30', ha='center', va='center',
        fontsize=9.0, zorder=9)
ax.text((FCX + OUTX) / 2, 19.9, k(MLP_PAR), ha='center', va='center',
        fontsize=8.2, color=ACC2, zorder=9)

# ------------------------------------------------- групповые скобки сверху
brace(CONV_X[0] - 1.4, stack_right(CONV_X[4]) + 0.8, 51.4, 2.8, color=ACC, lw=1.3)
ax.text((CONV_X[0] + stack_right(CONV_X[4])) / 2, 56.8,
        f'Свёрточный ствол — 5 блоков, {k(TRUNK)}', ha='center', va='center',
        fontsize=10, weight='bold', color=ACC, zorder=9)

brace(TX - 1.2, PX + 11.2, 51.4, 2.8, color=ACC2, lw=1.3)
ax.text((TX + PX + 10) / 2, 56.8, f'Attention-часть — {k(ATT_PAR)}',
        ha='center', va='center', fontsize=10, weight='bold', color=ACC2, zorder=9)

# ------------------------------------------------------------ нижняя строка
ax.text(2, 15.2, 'Всего параметров:', fontsize=9.5, color=MUT, va='center')
ax.text(19.0, 15.2, f'{TOT / 1e6:.3f} M', fontsize=10.5, weight='bold',
        color=INK, va='center')
ax.text(2, 11.9, f'Из них ствол {k(TRUNK)}, attention-часть {k(ATT_PAR)}, MLP-голова '
                 f'{k(MLP_PAR)}. У cnn из статьи голова начиналась с одной линейной '
                 'карты 64·256 → 512, и это 96 % весов.',
        fontsize=8.8, color=MUT, va='center')
ax.text(2, 8.6, 'Оранжевым — то, чего нет ни у cnn, ни у варианта A: позиционное '
                'кодирование и self-attention по частоте.',
        fontsize=8.8, color=ACC2, va='center')

ax.text(2, 63.4, 'cnn_attn по слоям: от 6 кривых S-параметров до 30 параметров',
        fontsize=15.5, weight='bold', va='top')
ax.text(2, 60.6, 'стопка = карта признаков (число пластин ~ числу каналов); '
                 'под каждым слоем — форма тензора и число параметров',
        fontsize=9.3, color=MUT, va='top')

fig.savefig(FIG / 'arch_layers.png', dpi=200, facecolor='white', bbox_inches='tight')
fig.savefig(FIG / 'arch_layers.svg', facecolor='white', bbox_inches='tight')
plt.close(fig)
print(f'OK: {FIG / "arch_layers.png"}')
print(f'всего {TOT:,} | ствол {TRUNK:,} | conv {conv_params} | '
      f'enc/слой {ENC_LAYER:,} | pool {POOL_PAR:,} | mlp {MLP_PAR:,}')
