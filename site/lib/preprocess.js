/** Предобработка входа — порт pipeline/data.py.
 *
 * Порядок как в run_inference.py: сырые 6 каналов → линейная интерполяция на
 * модельную сетку 256 точек → снятие известного множителя участков портов
 * (de-embed) → стандартизация по input_mean/input_std → (6, 256).
 */

import { omegaOf } from './forward.js';

/**
 * Линейная интерполяция Re/Im трёх коэффициентов на другую сетку.
 * Поведение как у data.resample_input: за границами — крайние значения.
 */
export function resample(re, im, fFrom, fTo) {
  const nFrom = fFrom.length;
  const nTo = fTo.length;
  const outRe = new Float64Array(nTo * 3);
  const outIm = new Float64Array(nTo * 3);
  let j = 0;
  for (let t = 0; t < nTo; t++) {
    const f = fTo[t];
    while (j + 1 < nFrom && fFrom[j + 1] < f) j++;
    let i0 = j;
    let i1 = j + 1;
    if (i1 >= nFrom) { i1 = nFrom - 1; i0 = Math.max(0, nFrom - 2); }
    const f0 = fFrom[i0];
    const f1 = fFrom[i1];
    const w = f1 === f0 ? 0 : (f - f0) / (f1 - f0);
    for (let c = 0; c < 3; c++) {
      const a = i0 * 3 + c;
      const b = i1 * 3 + c;
      outRe[t * 3 + c] = re[a] + (re[b] - re[a]) * w;
      outIm[t * 3 + c] = im[a] + (im[b] - im[a]) * w;
    }
  }
  return { re: outRe, im: outIm };
}

/** Разделить сырой отклик на d² = exp(−2η − 2jφ), η и φ — от Ω этой сетки. */
export function deembed(re, im, fHz, pre) {
  const omega = omegaOf(fHz, pre.f0_hz, pre.fbw);
  const n = omega.length;
  const outRe = new Float64Array(n * 3);
  const outIm = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    const om = omega[i];
    const eta = pre.eta_a * om + pre.eta_b;
    const phi = pre.phase_a * om + pre.phase_b;
    const amp = Math.exp(2 * eta);
    const cs = Math.cos(2 * phi);
    const sn = Math.sin(2 * phi);
    for (let c = 0; c < 3; c++) {
      const k = i * 3 + c;
      const sr = re[k];
      const si = im[k];
      outRe[k] = amp * (sr * cs - si * sn);
      outIm[k] = amp * (sr * sn + si * cs);
    }
  }
  return { re: outRe, im: outIm };
}

/** Стандартизация и сборка входа сети: (6, F) в порядке ReS11…ImS22. */
export function toModelInput(re, im, pre) {
  const F = re.length / 3;
  const mean = pre.input_mean;
  const std = pre.input_std;
  const x = new Float32Array(6 * F);
  const chans = [
    (k) => re[k], (k) => im[k],
    (k) => re[k + 1], (k) => im[k + 1],
    (k) => re[k + 2], (k) => im[k + 2],
  ];
  for (let ch = 0; ch < 6; ch++) {
    const get = chans[ch];
    const mu = mean[ch];
    const sd = std[ch];
    for (let f = 0; f < F; f++) {
      x[ch * F + f] = (get(f * 3) - mu) / sd;
    }
  }
  return x;
}

/** z ∈ [−1,1]³⁰ → физические 29 M + Q. */
export function denormTargets(z, pre) {
  const t = new Float64Array(30);
  for (let i = 0; i < 30; i++) {
    t[i] = ((z[i] + 1) / 2) * (pre.target_hi[i] - pre.target_lo[i]) + pre.target_lo[i];
  }
  return t;
}

/** 29 элементов → симметричная матрица 14×14 (порядок как в pre.positions). */
export function m29to14(m29, pre) {
  const m = new Float64Array(14 * 14);
  for (let k = 0; k < 29; k++) {
    const i = pre.positions[k][0];
    const j = pre.positions[k][1];
    m[i * 14 + j] = m29[k];
    m[j * 14 + i] = m29[k];
  }
  return m;
}
