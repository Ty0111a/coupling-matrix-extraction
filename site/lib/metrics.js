/** Метрики — порт pipeline/metrics.py и tools/case02_reference.py.
 *
 * R² и |S|-MAE считаются по формуле раздела 6 приложения: R² по комплексным
 * значениям, среднее для знаменателя берётся по файлам, отдельно для каждой
 * частоты и коэффициента; |S|-MAE — по модулям в линейном масштабе.
 *
 * Для одного файла R² не определён (знаменатель нулевой) — как в эталоне,
 * возвращается null, а |S|-MAE считается.
 */

/** Накопитель метрик отклика по пачке файлов. */
export class ResponseMetrics {
  /** @param {number} m число элементов (F·3) */
  constructor(m) {
    this.m = m;
    this.n = 0;
    this.num = 0;
    this.mag = 0;
    this.sumRe = new Float64Array(m);
    this.sumIm = new Float64Array(m);
    this.sumAbs2 = new Float64Array(m);
    this.firstRe = null;
    this.firstIm = null;
    this.constant = true;
  }

  /** Добавить пару откликов (исходный и восстановленный). */
  add(t, p) {
    const m = this.m;
    if (t.re.length !== m) throw new Error('размер отклика не совпадает');
    if (this.firstRe === null) {
      this.firstRe = Float64Array.from(t.re);
      this.firstIm = Float64Array.from(t.im);
    }
    for (let k = 0; k < m; k++) {
      const tr = t.re[k];
      const ti = t.im[k];
      const pr = p.re[k];
      const pi = p.im[k];
      this.sumRe[k] += tr;
      this.sumIm[k] += ti;
      this.sumAbs2[k] += tr * tr + ti * ti;
      const dr = pr - tr;
      const di = pi - ti;
      this.num += dr * dr + di * di;
      const mt = Math.hypot(tr, ti);
      const mp = Math.hypot(pr, pi);
      this.mag += Math.abs(mp - mt);
      if (this.constant && (tr !== this.firstRe[k] || ti !== this.firstIm[k])) {
        this.constant = false;
      }
    }
    this.n++;
  }

  finalize() {
    const n = this.n;
    if (n === 0) return { r2: null, magnitude_mae: null, n: 0 };
    const m = this.m;
    let den = 0;
    for (let k = 0; k < m; k++) {
      const mr = this.sumRe[k] / n;
      const mi = this.sumIm[k] / n;
      den += this.sumAbs2[k] - n * (mr * mr + mi * mi);
    }
    let r2 = null;
    if (!this.constant && den > 0) r2 = 1 - this.num / den;
    return {
      r2,
      magnitude_mae: this.mag / (m * n),
      n,
    };
  }
}

/** NMAE по 30 параметрам, %: |Δ| нормируется на диапазон параметра. */
export function nmaePercent(tTrue, tPred, span) {
  let s = 0;
  for (let i = 0; i < span.length; i++) {
    s += Math.abs(tPred[i] - tTrue[i]) / Math.max(span[i], 1e-12);
  }
  return (100 * s) / span.length;
}

/** Относительная ошибка Q, % (как q_mape_percent эталона). */
export function qMapePercent(qTrue, qPred) {
  if (!(qTrue > 0)) return null;
  return (100 * Math.abs(qPred - qTrue)) / qTrue;
}

/** |S|-MAE по одному отклику (линейный масштаб, не дБ). */
export function magnitudeMae(t, p) {
  let s = 0;
  for (let k = 0; k < t.re.length; k++) {
    s += Math.abs(Math.hypot(p.re[k], p.im[k]) - Math.hypot(t.re[k], t.im[k]));
  }
  return s / t.re.length;
}

/** Круговая ошибка фазы, градусы: Δφ = ∠(S·conj(Ŝ)). */
export function phaseMaeDeg(t, p) {
  let s = 0;
  for (let k = 0; k < t.re.length; k++) {
    const re = t.re[k] * p.re[k] + t.im[k] * p.im[k];
    const im = t.im[k] * p.re[k] - t.re[k] * p.im[k];
    s += Math.abs(Math.atan2(im, re));
  }
  return (s / t.re.length) * (180 / Math.PI);
}

/** Σ|S_rec − S_in|² по одному отклику (невязка «после» в физике). */
export function mismatchOf(t, p) {
  let s = 0;
  for (let k = 0; k < t.re.length; k++) {
    const dr = p.re[k] - t.re[k];
    const di = p.im[k] - t.im[k];
    s += dr * dr + di * di;
  }
  return s;
}
