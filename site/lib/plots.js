/** Графики без зависимостей: |S| до/после и матрица связи 14×14. */

const NS = 'http://www.w3.org/2000/svg';

function svgEl(name, attrs = {}) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

/** Модули одного коэффициента по сетке файла. */
function magnitudes(s, n, c) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = Math.hypot(s.re[i * 3 + c], s.im[i * 3 + c]);
  return out;
}

function chart(fHz, series, title) {
  const W = 340;
  const H = 210;
  const ml = 42;
  const mr = 10;
  const mt = 28;
  const mb = 32;
  const iw = W - ml - mr;
  const ih = H - mt - mb;
  const f0 = fHz[0] / 1e9;
  const f1 = fHz[fHz.length - 1] / 1e9;
  // шкала по Y подбирается под кривые: |S21| обычно на порядок меньше |S11|
  let yMax = 0;
  for (const s of series) for (const v of s.v) yMax = Math.max(yMax, v);
  const nice = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1];
  yMax = nice.find((v) => v >= yMax * 1.05) ?? 1;
  const x = (f) => ml + ((f - f0) / (f1 - f0 || 1)) * iw;
  const y = (v) => mt + ih - (Math.min(v, yMax) / yMax) * ih;

  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'chart', role: 'img' });
  svg.appendChild(svgEl('title')).textContent = title;

  // три отметки по |S|: 0, 0.5, 1 — без лишней сетки
  for (let i = 0; i <= 2; i++) {
    const v = i / 2;
    const yy = mt + ih - v * ih;
    svg.appendChild(svgEl('line', {
      x1: ml, x2: W - mr, y1: yy, y2: yy, stroke: '#e5e7eb', 'stroke-width': 1,
    }));
    const t = svgEl('text', { x: ml - 6, y: yy + 3, 'text-anchor': 'end', class: 'tick' });
    const val = v * yMax;
    t.textContent = val === 0 ? '0' : String(Number(val.toPrecision(2)));
    svg.appendChild(t);
  }
  for (let i = 0; i <= 4; i++) {
    const f = f0 + ((f1 - f0) * i) / 4;
    const xx = ml + (iw * i) / 4;
    const anchor = i === 0 ? 'start' : i === 4 ? 'end' : 'middle';
    const t = svgEl('text', { x: xx, y: H - mb + 14, 'text-anchor': anchor, class: 'tick' });
    t.textContent = f.toFixed(2);
    svg.appendChild(t);
  }
  const caption = svgEl('text', { x: ml, y: mt - 8, class: 'tick chart-title' });
  caption.textContent = title;
  svg.appendChild(caption);

  const n = fHz.length;
  for (const s of series) {
    let d = '';
    for (let i = 0; i < n; i++) {
      d += `${i === 0 ? 'M' : 'L'}${x(fHz[i] / 1e9).toFixed(2)},${y(s.v[i]).toFixed(2)}`;
    }
    svg.appendChild(svgEl('path', {
      d,
      fill: 'none',
      stroke: s.color,
      'stroke-width': s.dash ? 1.3 : 1.6,
      'stroke-dasharray': s.dash ?? 'none',
      'stroke-linejoin': 'round',
    }));
  }
  return svg;
}

/** Три графика |S11|, |S21|, |S22|: исходный и восстановленный отклик. */
export function plotSpectra(host, fHz, sTrue, sPred) {
  host.textContent = '';
  const n = fHz.length;
  const names = ['|S11|', '|S21|', '|S22|'];
  for (let c = 0; c < 3; c++) {
    const box = document.createElement('div');
    box.className = 'plot';
    box.appendChild(chart(fHz, [
      { label: 'исходный', v: magnitudes(sTrue, n, c), color: '#111827' },
      { label: 'восстановленный', v: magnitudes(sPred, n, c), color: '#b91c1c', dash: '6 5' },
    ], names[c]));
    host.appendChild(box);
  }
  const legend = document.createElement('div');
  legend.className = 'legend';
  legend.innerHTML = '<span><i class="sw sw-in"></i>исходный</span>'
    + '<span><i class="sw sw-out"></i>восстановленный</span>'
    + '<span class="legend-note">ось X — частота, ГГц; ось Y — |S| в линейном масштабе</span>';
  host.appendChild(legend);
}

/** Тепловая карта матрицы 14×14: значения вне MASK равны нулю. */
export function plotHeatmap(host, m14) {
  host.textContent = '';
  const cell = 22;
  const ml = 22;
  const mt = 22;
  const W = ml + 14 * cell + 6;
  const H = mt + 14 * cell + 6;
  let maxAbs = 0;
  for (const v of m14) maxAbs = Math.max(maxAbs, Math.abs(v));
  const scale = maxAbs || 1;

  const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'heat', role: 'img' });
  svg.appendChild(svgEl('title')).textContent = 'Матрица связи 14×14';

  for (let i = 0; i < 14; i++) {
    const t = svgEl('text', { x: ml - 4, y: mt + i * cell + 13, 'text-anchor': 'end', class: 'tick' });
    t.textContent = String(i + 1);
    svg.appendChild(t);
    const c = svgEl('text', { x: ml + i * cell + cell / 2, y: mt - 6, 'text-anchor': 'middle', class: 'tick' });
    c.textContent = String(i + 1);
    svg.appendChild(c);
  }

  for (let i = 0; i < 14; i++) {
    for (let j = 0; j < 14; j++) {
      const v = m14[i * 14 + j];
      const t = Math.max(-1, Math.min(1, v / scale));
      const fill = t >= 0
        ? `rgb(${255 - Math.round(215 * t)},${255 - Math.round(120 * t)},${255 - Math.round(60 * t)})`
        : `rgb(${255 - Math.round(60 * -t)},${255 - Math.round(120 * -t)},${255 - Math.round(215 * -t)})`;
      svg.appendChild(svgEl('rect', {
        x: ml + j * cell, y: mt + i * cell, width: cell, height: cell,
        fill, stroke: '#ffffff', 'stroke-width': 1,
      }));
      if (Math.abs(v) >= 0.005) {
        const txt = svgEl('text', {
          x: ml + j * cell + cell / 2, y: mt + i * cell + cell / 2 + 3,
          'text-anchor': 'middle', class: 'cell',
        });
        txt.textContent = v.toFixed(2);
        svg.appendChild(txt);
      }
    }
  }
  host.appendChild(svg);
}
