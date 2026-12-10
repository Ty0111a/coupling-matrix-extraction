"""Сводка сравнения оптимизаторов: таблицы, summary.json и рисунок.

Читает JSON/NPZ из каталога прогона (tools/run_opt_compare.sh), собирает три
таблицы — synth test и ЭМ-наборы — и рисунок «ошибка–время».

Метрики ЭМ считаются по восстановленным S на исходной сетке 2001 точки и
агрегируются по шести наборам ровно так же, как в pipeline/evaluate_em.py
(R² по объединённым успешным примерам), а не средним по наборам.

Запуск (на qnode, где есть cache/filter):
    python tools/opt_report.py --dir out/opt_compare \
        --fig slides/fig/opt_compare.png \
        --out-json results/opt_compare/summary.json \
        --out-md results/opt_compare/summary.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from pipeline import data, metrics  # noqa: E402

DATASETS = ('synth',)   # шумовой synth убран из итогового сравнения

# Порядок альтернатив важен: сначала составные имена (trf_ms), иначе они
# разберутся как trf + шаги.
NAME_RE = re.compile(r'^(?P<tag>.+)_(?P<method>powell_ms|trf_ms|lbfgs_ms|refine'
                     r'|powell|lsrtde|direct|lbfgs|base|trf|lm)(?P<steps>\d+)$')
METHOD_ORDER = ('base', 'trf', 'lbfgs', 'powell', 'lsrtde',
                'trf_ms', 'lbfgs_ms', 'powell_ms', 'direct', 'lm', 'refine')
METHOD_LABEL = {'base': 'база (CNN)', 'trf': 'TRF', 'lbfgs': 'L-BFGS-B',
                'direct': 'direct (Adam)', 'lm': 'LM (без prior)', 'refine': 'refine',
                'powell': 'Powell', 'lsrtde': 'L-SRTDE',
                'trf_ms': 'TRF (мультистарт)', 'lbfgs_ms': 'L-BFGS-B (мультистарт)',
                'powell_ms': 'Powell (мультистарт)'}

#: Методы, у которых шаг таблицы — бюджет в прямых расчётах, а не итерации.
BUDGET_METHODS = ('powell', 'lsrtde', 'trf_ms', 'lbfgs_ms', 'powell_ms')


def load_rows(out_dir: Path) -> dict:
    rows = {}
    for jf in sorted(out_dir.glob('*.json')):
        m = NAME_RE.match(jf.stem)
        if not m:
            continue
        row = json.loads(jf.read_text())
        npz = jf.with_suffix('.npz')
        rows[(m['tag'], m['method'], int(m['steps']))] = (row, npz)
    return rows


def sort_key(item):
    (tag, method, steps), _ = item
    return (tag, METHOD_ORDER.index(method), steps)


def em_overall(rows: dict, method: str, steps: int) -> dict | None:
    """Объединить шесть ЭМ-наборов и посчитать метрики на общих массивах."""
    sets = sorted({tag for (tag, m, s) in rows if tag.startswith('em_')})
    if not sets:
        return None
    st, sp, oks, secs, fails, per_set = [], [], [], [], 0, {}
    for tag in sets:
        item = rows.get((tag, method, steps))
        if item is None:
            return None
        row, npz = item
        split = Path(str(row['split']))
        split = split if split.is_absolute() else ROOT / split
        f_orig, S_raw, M29, Q_true, _ = data.load_split(split, limit=row['n'])
        pred = np.load(npz)
        S_pred, ok, errs = metrics.reconstruct(f_orig, pred['m29'], pred['q'])
        S_true = data.s6_to_s2p(S_raw)
        fails += len(errs)
        per_set[tag.replace('em_', '')] = metrics.response_metrics(S_true, S_pred, ok).get('r2')
        st.append(S_true[ok])
        sp.append(S_pred[ok])
        oks.append(ok[ok])
        secs.append(row['sec_per_example'])
    S_true = np.concatenate(st)
    S_pred = np.concatenate(sp)
    ok = np.concatenate(oks)
    resp = metrics.response_metrics(S_true, S_pred, ok)
    return {'method': method, 'steps': steps, 'n': int(len(S_true)),
            'n_fail': fails, 'r2': resp.get('r2'),
            'magnitude_mae': resp.get('magnitude_mae'),
            'phase_mae_deg': metrics.phase_mae_deg(S_true, S_pred, ok),
            'sec_per_example': float(np.mean(secs)),
            'per_set_r2': per_set}


def table_synth(rows: dict, tag: str) -> list[dict]:
    out = []
    for (t, method, steps), (row, npz) in sorted(rows.items(), key=sort_key):
        if t != tag:
            continue
        d = {'method': method, 'steps': steps, 'n': row['n'],
             'nmae_percent': row.get('nmae_percent'),
             'nmae_median': row.get('nmae_median'),
             'nmae_p90': row.get('nmae_p90'),
             'r2': row.get('r2'), 'magnitude_mae': row.get('magnitude_mae'),
             'phase_mae_deg': row.get('phase_mae_deg'),
             'q_mape_percent': row.get('q_mape_percent'),
             'sec_per_example': row.get('sec_per_example'),
             'nfev_mean': row.get('nfev_mean'),
             'n_fail': row.get('n_fail')}
        out.append(d)
    return out


def fmt(v, nd=3, dash='—'):
    if v is None:
        return dash
    if isinstance(v, float) and (v != v):
        return dash
    return f'{v:.{nd}f}'


def md_tables(rows: dict) -> str:
    n_synth = next((d['n'] for d in table_synth(rows, 'synth')), None)
    lines = [f'## Синтетический test ({n_synth} примеров, метки)', '',
             '| Метод | Шагов | NMAE, % | медиана | p90 | R² | \\|S\\|-MAE | фаза, ° | Q, % | с/пример |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for d in table_synth(rows, 'synth'):
        lines.append(
            f"| {METHOD_LABEL[d['method']]} | {d['steps'] or '—'} | "
            f"{fmt(d['nmae_percent'])} | {fmt(d['nmae_median'], 4)} | {fmt(d['nmae_p90'])} | "
            f"{fmt(d['r2'], 6)} | {d['magnitude_mae']:.2e} | {fmt(d['phase_mae_deg'])} | "
            f"{fmt(d['q_mape_percent'], 2)} | {fmt(d['sec_per_example'])} |")

    lines += ['', '## ЭМ-наборы, 6×100 (меток M/Q нет, только отклик)', '',
              '| Метод | Шагов | R² | \\|S\\|-MAE | фаза, ° | сбоев | с/пример | R² по наборам N0…N5 |',
              '|---|---|---|---|---|---|---|---|']
    for method in METHOD_ORDER:
        steps = _default_steps(method)
        d = em_overall(rows, method, steps)
        if d is None:
            continue
        per_set = ' / '.join(fmt(v, 5) for v in d['per_set_r2'].values())
        lines.append(
            f"| {METHOD_LABEL[method]} | {steps or '—'} | {fmt(d['r2'], 6)} | "
            f"{d['magnitude_mae']:.2e} | {fmt(d['phase_mae_deg'])} | {d['n_fail']} | "
            f"{fmt(d['sec_per_example'])} | {per_set} |")
    return '\n'.join(lines) + '\n'


_PX = {}   # (tag, method, steps) -> |S|-MAE по примерам
_EM = {}   # (method, steps) -> сводка по шести ЭМ-наборам


def _default_steps(method: str) -> int:
    if method == 'base':
        return 0
    if method in BUDGET_METHODS:
        return 10000
    return 5 if method == 'refine' else 100


def _em_overall_cached(rows: dict, method: str, steps: int):
    key = (method, steps)
    if key not in _EM:
        _EM[key] = em_overall(rows, method, steps)
    return _EM[key]


def _mag_perex(rows: dict, key) -> np.ndarray | None:
    """|S|-MAE по каждому примеру: метрика отклика, определена и для synth, и для ЭМ.

    NMAE параметров у ЭМ нет (метки M/Q неизвестны), поэтому общая для двух
    наборов величина — ошибка отклика; её и показывают панели A и B.
    """
    if key in _PX:
        return _PX[key]
    item = rows.get(key)
    if item is None:
        return None
    row, npz = item
    split = Path(str(row['split']))
    split = split if split.is_absolute() else ROOT / split
    f_orig, S_raw, _, _, _ = data.load_split(split, limit=row['n'])
    with np.load(npz) as f:
        m29, q = f['m29'], f['q']
    S_pred, ok, _ = metrics.reconstruct(f_orig, m29, q)
    S_true = data.s6_to_s2p(S_raw)
    m = np.mean(np.abs(np.abs(S_pred) - np.abs(S_true)), axis=(1, 2, 3))
    _PX[key] = m
    return m


def _em_perex(rows: dict, method: str, steps: int) -> np.ndarray | None:
    parts = []
    for tag in sorted({t for (t, _m, _s) in rows if t.startswith('em_')}):
        m = _mag_perex(rows, (tag, method, steps))
        if m is None:
            return None
        parts.append(m)
    return np.concatenate(parts) if parts else None


def _synth_mae_points(rows: dict) -> list[dict]:
    pts = []
    for d in table_synth(rows, 'synth'):
        if d['method'] == 'base' or not d.get('magnitude_mae'):
            continue
        pts.append({'tag': 'synth', 'method': d['method'], 'steps': d['steps'],
                    'x': max(d['sec_per_example'], 2e-3), 'y': d['magnitude_mae']})
    return pts


def _em_mae_points(rows: dict) -> list[dict]:
    pts = []
    for m in METHOD_ORDER:
        if m == 'base':
            continue
        d = _em_overall_cached(rows, m, _default_steps(m))
        if d is None or not d.get('magnitude_mae'):
            continue
        pts.append({'tag': 'em', 'method': m, 'steps': _default_steps(m),
                    'x': max(d['sec_per_example'], 2e-3), 'y': d['magnitude_mae']})
    return pts


def _default_item(rows: dict, tag: str, method: str):
    """Строка метода на его «штатном» бюджете: base — 0, refine — 5, иначе 100."""
    cands = [(k, v) for k, v in rows.items() if k[0] == tag and k[1] == method]
    if not cands:
        return None
    prefer = _default_steps(method)
    for k, v in cands:
        if k[2] == prefer:
            return k, v
    return min(cands, key=lambda kv: kv[0][2])


def _nmae_perex(rows: dict, method: str) -> np.ndarray | None:
    item = _default_item(rows, 'synth', method)
    if item is None:
        return None
    with np.load(item[1][1]) as f:
        if 'nmae' not in f.files or f['nmae'].size == 0:
            return None
        return f['nmae']


def _draw_pareto(ax, pts: list[dict], colors: dict, markers: dict, short: dict,
                 stagger: bool = False) -> None:
    """Точки «ошибка–время»; бюджеты одного метода (в одном наборе) соединены.

    Подписи ставятся на штатных бюджетах; при stagger=True смещения чередуются
    между методами одного набора, чтобы близкие точки (L-BFGS-B и direct)
    не наезжали друг на друга.
    """
    offsets = (-11, 9, -20, 16, -29, 24)
    x_hi = max(p['x'] for p in pts)
    for tag in sorted({p['tag'] for p in pts}):
        tag_pts = [p for p in pts if p['tag'] == tag]
        for method in METHOD_ORDER:
            sel = sorted([p for p in tag_pts if p['method'] == method],
                         key=lambda d: d['x'])
            if not sel:
                continue
            if len(sel) > 1:
                ax.plot([d['x'] for d in sel], [d['y'] for d in sel],
                        color=colors[tag], lw=.8, alpha=.55, zorder=2)
            ax.scatter([d['x'] for d in sel], [d['y'] for d in sel],
                       marker=markers[tag], color=colors[tag], s=40, alpha=.9, zorder=3)
        defaults = sorted([p for p in tag_pts
                           if p['steps'] == _default_steps(p['method'])],
                          key=lambda d: d['x'])
        for i, d in enumerate(defaults):
            dy = offsets[i % len(offsets)] if stagger else -11
            right_edge = d['x'] > 0.82 * x_hi
            ax.annotate(short[d['method']], (d['x'], d['y']),
                        xytext=(-6 if right_edge else 5, dy),
                        textcoords='offset points', fontsize=6.5, color=colors[tag],
                        ha='right' if right_edge else 'left',
                        va='bottom' if dy > 0 else 'top')
    import matplotlib.ticker as mticker
    ys = [p['y'] for p in pts]
    ax.set_yscale('log')
    ax.set_xscale('linear')
    ax.set_ylim(min(ys) * 0.22, max(ys) * 3.2)
    ax.set_xlim(0.0, x_hi * 1.10)
    ticks = np.arange(0.0, x_hi * 1.10 + 1e-9, 0.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{v:g}' for v in ticks])
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel('время на пример, с')
    ax.grid(alpha=.3)


def _draw_dist(ax, boxes: list[tuple], colors: dict, short: dict,
               methods: list[str], rotate: int = 0) -> None:
    """Ящики распределений: по элементу boxes на (набор, метод)."""
    positions = {m: i for i, m in enumerate(methods)}
    tags = sorted({t for (t, _m, _a) in boxes})
    for tag in tags:
        idx = tags.index(tag)
        for t, method, arr in boxes:
            if t != tag or arr is None or arr.size == 0:
                continue
            pos = positions[method] + (idx - (len(tags) - 1) / 2.0) * 0.36
            bp = ax.boxplot([arr], positions=[pos], widths=0.32, patch_artist=True,
                            showfliers=True, medianprops={'color': 'k', 'lw': 1},
                            flierprops={'marker': '.', 'markersize': 2.5, 'alpha': .3,
                                        'markerfacecolor': colors[tag],
                                        'markeredgecolor': 'none'})
            bp['boxes'][0].set_facecolor(colors[tag])
            bp['boxes'][0].set_alpha(.55)
            ax.scatter([pos], [float(np.mean(arr))], marker='D', s=14,
                       facecolor='white', edgecolor='k', linewidths=.6, zorder=4)
    ax.set_xticks([positions[m] for m in methods])
    ax.set_xticklabels([short[m] for m in methods], fontsize=7.5, rotation=rotate,
                       ha='right' if rotate else 'center')
    ax.set_yscale('log')
    ax.grid(alpha=.3, axis='y')


def figure(rows: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    short = {'base': 'база', 'trf': 'TRF', 'lbfgs': 'L-BFGS-B',
             'direct': 'direct', 'lm': 'LM', 'refine': 'refine'}
    colors = {'synth': '#1f77b4', 'em': '#ff7f0e'}
    markers = {'synth': 'o', 'em': 's'}
    n_syn = next((d['n'] for d in table_synth(rows, 'synth')), None)
    title = {'synth': f'synth {n_syn}', 'em': 'ЭМ 6×100'}

    mae = _synth_mae_points(rows) + _em_mae_points(rows)
    if not mae:
        raise SystemExit('нет данных для рисунка')
    methods = [m for m in METHOD_ORDER if _default_item(rows, 'synth', m) is not None]

    fig = plt.figure(figsize=(13.8, 9.6))
    gs = GridSpec(2, 2, figure=fig, wspace=0.24, hspace=0.34)
    ax_mae = fig.add_subplot(gs[0, 0])
    ax_mae_dist = fig.add_subplot(gs[0, 1])
    ax_nm_dist = fig.add_subplot(gs[1, 0])
    ax_em = fig.add_subplot(gs[1, 1])

    # --- верх: ошибка отклика (оба набора), одна точка на метод ------
    mae_pts = [p for p in mae if p['steps'] == _default_steps(p['method'])]
    _draw_pareto(ax_mae, mae_pts, colors, markers, short, stagger=True)
    ax_mae.set_ylabel('|S|-MAE (среднее)')
    ax_mae.set_title('Ошибка отклика против стоимости')
    ax_mae.legend(handles=[Line2D([], [], marker=markers[t], ls='', color=colors[t],
                                  label=title[t]) for t in ('synth', 'em')],
                  fontsize=7, loc='lower right')

    boxes = [('synth', m, _mag_perex(rows, _default_item(rows, 'synth', m)[0]))
             for m in methods]
    boxes += [('em', m, _em_perex(rows, m, _default_steps(m))) for m in methods]
    _draw_dist(ax_mae_dist, boxes, colors, short, methods, rotate=15)
    ax_mae_dist.set_ylabel('|S|-MAE примера')
    ax_mae_dist.set_title('Ошибка отклика по примерам')
    ax_mae_dist.legend(handles=[Patch(facecolor=colors[t], alpha=.55, label=title[t])
                                for t in ('synth', 'em')]
                               + [Line2D([], [], marker='D', ls='', markerfacecolor='white',
                                         markeredgecolor='k', markersize=5, label='среднее')],
                       fontsize=7, loc='upper left')

    # --- низ: NMAE по примерам (только synth — у ЭМ меток нет) --------
    boxes = [('synth', m, _nmae_perex(rows, m)) for m in methods]
    _draw_dist(ax_nm_dist, boxes, colors, short, methods, rotate=15)
    ax_nm_dist.set_ylabel('NMAE примера, %')
    ax_nm_dist.set_title('Ошибка параметров по примерам (synth)')
    ax_nm_dist.legend(handles=[Patch(facecolor=colors['synth'], alpha=.55, label=title['synth']),
                               Line2D([], [], marker='D', ls='', markerfacecolor='white',
                                      markeredgecolor='k', markersize=5, label='среднее')],
                      fontsize=7, loc='upper left')

    # --- справа: ЭМ, качество отклика (как было) ----------------------
    names, mags, r2s = [], [], []
    for method in METHOD_ORDER:
        d = _em_overall_cached(rows, method, _default_steps(method))
        if d is None:
            continue
        names.append(short[method]); mags.append(d['magnitude_mae'])
        r2s.append(d['r2'])
    if not names:
        ax_em.text(.5, .5, 'нет данных ЭМ', ha='center', va='center',
                   transform=ax_em.transAxes)
        ax_em.set_axis_off()
    else:
        pos = np.arange(len(names))
        ax_em.bar(pos, mags, color='#2ca02c', alpha=.8, width=.7)
        ax_em.set_xticks(pos)
        ax_em.set_xticklabels(names, fontsize=8)
        ax_em.set_ylabel('|S|-MAE (ЭМ)')
        ax_em.grid(alpha=.3, axis='y')
        ax_em.set_title('ЭМ-наборы (6×100): качество отклика')
        top = max(mags)
        for p, m, r in zip(pos, mags, r2s):
            ax_em.text(p, m + top * 0.02, f'{r:.5f}', ha='center', va='bottom',
                       fontsize=5.5, rotation=90)
        ax_em.set_ylabel('|S|-MAE (ЭМ); над баром — R²')
        ax_em.set_ylim(0, top * 1.18)

    fig.savefig(path, dpi=150, bbox_inches='tight')
    if path.suffix != '.svg':
        fig.savefig(path.with_suffix('.svg'), bbox_inches='tight')
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default='out/opt_compare')
    ap.add_argument('--fig', default=None)
    ap.add_argument('--out-json', default='results/opt_compare/summary.json')
    ap.add_argument('--out-md', default='results/opt_compare/summary.md')
    args = ap.parse_args()

    rows = load_rows(Path(args.dir))
    if not rows:
        raise SystemExit(f'нет результатов в {args.dir}')

    summary = {
        'n_runs': len(rows),
        'synth': table_synth(rows, 'synth'),
        'em': [d for m in METHOD_ORDER
               for d in [em_overall(rows, m, _default_steps(m))]
               if d is not None],
    }
    out_json = ROOT / args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    md = md_tables(rows)
    out_md = ROOT / args.out_md
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md)
    print(md)

    if args.fig:
        figure(rows, ROOT / args.fig)
        print(f'рисунок: {args.fig}')
    print(f'JSON: {args.out_json}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
