/** Уточнение 30 параметров по невязке отклика — порт TRF из scipy.
 *
 * Оригинал: ``scipy.optimize.least_squares(method='trf', bounds=(-1, 1),
 * x_scale='jac', max_nfev=100)``. Здесь — Левенберг–Марквардт с доверительной
 * областью: шаг из (JᵀJ + λ·diag) d = −Jᵀr, проекция на куб [−1,1] и
 * backtracking по фактической невязке. Для 30 переменных и 1536 невязок
 * этого достаточно; полный TRF SciPy здесь не нужен.
 *
 * Невязка r(z) = S_rec(z) − S_in по Re/Im S11, S21, S22 на сетке модели,
 * где S_rec — полный отклик с множителем участков портов d².
 */

import { NPAR, NCH } from './forward.js';

/** Задача наименьших квадратов: невязка и якобиан по z. */
export class Problem {
  constructor(physics, sInRe, sInIm) {
    this.ph = physics;
    this.sRe = Float64Array.from(sInRe);
    this.sIm = Float64Array.from(sInIm);
    this.F = physics.F;
    this.M = this.F * NCH;
    this.r = new Float64Array(2 * this.M);
    this.J = new Float64Array(2 * this.M * NPAR);
    this.x = new Float64Array(NPAR);
    this.z = new Float64Array(NPAR);
    this.s = { re: new Float64Array(this.M), im: new Float64Array(this.M) };
    this.nfev = 0;
  }

  /** Только невязка. Возвращает внутренний буфер (перезаписывается). */
  residual(z) {
    const ph = this.ph;
    const M = this.M;
    for (let i = 0; i < NPAR; i++) this.x[i] = ph.lo[i] + ((z[i] + 1) / 2) * ph.span[i];
    ph.evalS(this.x, this.s);
    const r = this.r;
    const sr = this.s.re;
    const si = this.s.im;
    for (let k = 0; k < M; k++) {
      r[k] = sr[k] - this.sRe[k];
      r[M + k] = si[k] - this.sIm[k];
    }
    this.nfev++;
    return r;
  }

  /** Невязка и якобиан dR/dz (M·2 × 30, row-major). */
  residualJac(z) {
    const ph = this.ph;
    const M = this.M;
    for (let i = 0; i < NPAR; i++) this.x[i] = ph.lo[i] + ((z[i] + 1) / 2) * ph.span[i];
    const out = ph.evalSJac(this.x);
    const r = this.r;
    const J = this.J;
    for (let k = 0; k < M; k++) {
      r[k] = out.sRe[k] - this.sRe[k];
      r[M + k] = out.sIm[k] - this.sIm[k];
    }
    for (let k = 0; k < M; k++) {
      const jr = k * NPAR;
      const ji = (M + k) * NPAR;
      for (let p = 0; p < NPAR; p++) {
        J[jr + p] = out.jacRe[jr + p] * ph.half[p];
        J[ji + p] = out.jacIm[jr + p] * ph.half[p];
      }
    }
    this.nfev++;
    return { r, J };
  }

  /** Σ|S_rec − S_in|² в точке z. */
  mismatch(z) {
    const r = this.residual(z);
    let s = 0;
    for (let i = 0; i < r.length; i++) s += r[i] * r[i];
    return s;
  }
}

/** Квадратичная форма: H = JᵀJ (30×30, полная) и g = Jᵀr. */
function normalEquations(J, r, H, g, M) {
  const n = NPAR;
  H.fill(0);
  g.fill(0);
  for (let i = 0; i < M; i++) {
    const row = i * n;
    const ri = r[i];
    for (let a = 0; a < n; a++) {
      const ja = J[row + a];
      g[a] += ja * ri;
      for (let b = a; b < n; b++) H[a * n + b] += ja * J[row + b];
    }
  }
  for (let a = 0; a < n; a++) {
    for (let b = a + 1; b < n; b++) H[b * n + a] = H[a * n + b];
  }
}

/** Разложение Холецкого A = L Lᵀ (на месте, нижний треугольник). */
function cholesky(A, n) {
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
      if (i === j) {
        if (!(s > 0) || !Number.isFinite(s)) return false;
        A[i * n + j] = Math.sqrt(s);
      } else {
        A[i * n + j] = s / A[j * n + j];
      }
    }
  }
  return true;
}

/** Решить L Lᵀ x = b по готовому разложению. */
function cholSolve(A, b, x, n) {
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= A[i * n + k] * x[k];
    x[i] = s / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i];
    for (let k = i + 1; k < n; k++) s -= A[k * n + i] * x[k];
    x[i] = s / A[i * n + i];
  }
}

/**
 * Подогнать z под отклик s_in.
 *
 * @returns {{z: Float64Array, cost: number, mismatch: number, nfev: number,
 *            iterations: number, ok: boolean}}
 */
export function fitTRF(prob, z0, steps = 100) {
  const n = NPAR;
  const z = new Float64Array(n);
  for (let i = 0; i < n; i++) z[i] = Math.min(1, Math.max(-1, z0[i]));

  const H = new Float64Array(n * n);
  const A = new Float64Array(n * n);
  const g = new Float64Array(n);
  const d = new Float64Array(n);
  const zt = new Float64Array(n);
  const bt = new Float64Array(n);

  prob.nfev = 0;
  let { r, J } = prob.residualJac(z);
  let cost = 0;
  for (let i = 0; i < r.length; i++) cost += r[i] * r[i];
  cost *= 0.5;

  let lambda = 1e-3;
  let iterations = 0;
  let ok = false;
  const eps = 1e-12;

  for (let it = 0; it < steps; it++) {
    iterations = it + 1;
    const M = prob.M * 2;
    normalEquations(J, r, H, g, M);
    let gmax = 0;
    for (let i = 0; i < n; i++) gmax = Math.max(gmax, Math.abs(g[i]));
    if (gmax <= 1e-12) { ok = true; break; }

    // масштаб шага как у x_scale='jac': диагональ H задаёт порядок величин
    let accepted = false;
    for (let attempt = 0; attempt < 14; attempt++) {
      for (let a = 0; a < n; a++) {
        for (let b = 0; b < n; b++) A[a * n + b] = H[a * n + b];
        A[a * n + a] += lambda * Math.max(H[a * n + a], 1e-12);
      }
      for (let a = 0; a < n; a++) bt[a] = -g[a];
      if (!cholesky(A, n)) { lambda *= 10; continue; }
      cholSolve(A, bt, d, n);

      let dmax = 0;
      for (let i = 0; i < n; i++) {
        zt[i] = Math.min(1, Math.max(-1, z[i] + d[i]));
        dmax = Math.max(dmax, Math.abs(zt[i] - z[i]));
      }
      if (dmax <= 1e-12) { ok = true; break; }

      const rt = prob.residual(zt);
      let ct = 0;
      for (let i = 0; i < rt.length; i++) ct += rt[i] * rt[i];
      ct *= 0.5;
      if (Number.isFinite(ct) && ct < cost) {
        for (let i = 0; i < n; i++) z[i] = zt[i];
        ({ r, J } = prob.residualJac(z));
        cost = ct;
        lambda = Math.max(lambda * 0.3, 1e-15);
        accepted = true;
        break;
      }
      lambda *= 10;
      if (lambda > 1e12) break;
    }
    if (ok) break;
    if (!accepted) break;
    if (cost < eps) { ok = true; break; }
  }

  const mismatch = 2 * cost;
  return { z, cost, mismatch, nfev: prob.nfev, iterations, ok };
}
