/** Прямой расчёт S(M, Q) и аналитический якобиан — порт pipeline/forward.py.
 *
 * Формулы приложения к кейсу:
 *   A = R + U/(Q·FBW) + j(ΩU − M),  S = f(A⁻¹)·d²,  d = exp(−η − jφ),
 *   η = ETA_A·Ω + ETA_B,  φ = PHASE_A·Ω + PHASE_B.
 *
 * Матрица A (14×14) имеет вид P + jS, где P = R + U/(Q·FBW) — вещественная
 * диагональ, S = ΩU − M — вещественная симметричная. Решаем комплексами:
 * LU с выбором ведущего элемента и обращение через 14 правых частей. Для
 * F = 256 это ~1 млн комплексных умножений на обращение — единицы-десятки мс.
 *
 * Все массивы — Float64Array, буферы выделяются один раз в конструкторе.
 */

export const NF = 14;
export const NPAR = 30;
export const NCH = 3;
const NN = NF * NF;
const NCOL = 2;

/** Нормированная расстройка Ω = (f/f0 − f0/f)/FBW для произвольной сетки. */
export function omegaOf(fHz, f0, fbw) {
  const n = fHz.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const f = fHz[i];
    out[i] = (f / f0 - f0 / f) / fbw;
  }
  return out;
}

/** Множитель участков портов d² = exp(−2η − 2jφ); на него домножен сырой S. */
export function portD2(omega, pre) {
  const n = omega.length;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const om = omega[i];
    const eta = pre.eta_a * om + pre.eta_b;
    const phi = pre.phase_a * om + pre.phase_b;
    const amp = Math.exp(-2 * eta);
    re[i] = amp * Math.cos(2 * phi);
    im[i] = -amp * Math.sin(2 * phi);
  }
  return { re, im };
}

/** Обращение A по частотам: A разлагается на месте, обратная — в Ir/Ii. */
export class Physics {
  /**
   * @param {object} pre preprocess.json (константы, ло/хи, позиции)
   * @param {Float64Array|number[]} fHz сетка частот в Гц (модельная или файла)
   */
  constructor(pre, fHz) {
    this.pre = pre;
    this.F = fHz.length;
    this.f = Float64Array.from(fHz);
    this.omega = omegaOf(this.f, pre.f0_hz, pre.fbw);
    const d2 = portD2(this.omega, pre);
    this.d2r = d2.re;
    this.d2i = d2.im;
    this.lo = Float64Array.from(pre.target_lo);
    this.hi = Float64Array.from(pre.target_hi);
    this.span = new Float64Array(NPAR);
    this.half = new Float64Array(NPAR);
    for (let i = 0; i < NPAR; i++) {
      this.span[i] = this.hi[i] - this.lo[i];
      this.half[i] = this.span[i] / 2;
    }
    this.posI = Int32Array.from(pre.positions.map((p) => p[0]));
    this.posJ = Int32Array.from(pre.positions.map((p) => p[1]));
    const F = this.F;
    this.Ar = new Float64Array(F * NN);
    this.Ai = new Float64Array(F * NN);
    this.Ir = new Float64Array(F * NN);
    this.Ii = new Float64Array(F * NN);
    this.Br = new Float64Array(F * NF * NCOL);
    this.Bi = new Float64Array(F * NF * NCOL);
    this.piv = new Int32Array(NF);
    this.perm = new Int32Array(NF);
    this.yr = new Float64Array(NF);
    this.yi = new Float64Array(NF);
    this.xr = new Float64Array(NF);
    this.xi = new Float64Array(NF);
    this.mr = new Float64Array(NN);
    this.mi = new Float64Array(NN);
  }

  /** z ∈ [−1,1]³⁰ → физические M/Q. */
  denorm(z, out = new Float64Array(NPAR)) {
    for (let i = 0; i < NPAR; i++) {
      out[i] = ((z[i] + 1) / 2) * this.span[i] + this.lo[i];
    }
    return out;
  }

  /** Заполнить A (Ar/Ai) по физическим параметрам x. */
  buildA(x) {
    const { Ar, Ai, omega, F } = this;
    const m = this.mr;
    const q = x[29];
    const invQ = 1 / (q * this.pre.fbw);
    m.fill(0);
    for (let k = 0; k < 29; k++) {
      const i = this.posI[k];
      const j = this.posJ[k];
      m[i * NF + j] = x[k];
      m[j * NF + i] = x[k];
    }
    for (let f = 0; f < F; f++) {
      const o = f * NN;
      const om = omega[f];
      for (let i = 0; i < NF; i++) {
        const base = o + i * NF;
        for (let j = 0; j < NF; j++) {
          const idx = base + j;
          Ar[idx] = 0;
          Ai[idx] = -m[i * NF + j];
        }
        if (i < 12) {
          Ar[base + i] = invQ;
          Ai[base + i] += om;
        } else {
          Ar[base + i] = 1;
        }
      }
    }
  }

  /** Разложение A на месте + обращение и B = A⁻¹·E (E — столбцы 12,13). */
  invert() {
    const { Ar, Ai, Ir, Ii, Br, Bi, piv, perm, yr, yi, xr, xi } = this;
    const F = this.F;
    for (let f = 0; f < F; f++) {
      const o = f * NN;
      // --- LU с выбором ведущего элемента по модулю
      for (let k = 0; k < NF; k++) {
        let p = k;
        let best = Ar[o + k * NF + k] ** 2 + Ai[o + k * NF + k] ** 2;
        for (let i = k + 1; i < NF; i++) {
          const v = Ar[o + i * NF + k] ** 2 + Ai[o + i * NF + k] ** 2;
          if (v > best) { best = v; p = i; }
        }
        piv[k] = p;
        if (p !== k) {
          for (let j = 0; j < NF; j++) {
            const a = o + k * NF + j;
            const b = o + p * NF + j;
            let t = Ar[a]; Ar[a] = Ar[b]; Ar[b] = t;
            t = Ai[a]; Ai[a] = Ai[b]; Ai[b] = t;
          }
        }
        const dr = Ar[o + k * NF + k];
        const di = Ai[o + k * NF + k];
        const den = dr * dr + di * di;
        for (let i = k + 1; i < NF; i++) {
          const nr = Ar[o + i * NF + k];
          const ni = Ai[o + i * NF + k];
          const mr = (nr * dr + ni * di) / den;
          const mi = (ni * dr - nr * di) / den;
          Ar[o + i * NF + k] = mr;
          Ai[o + i * NF + k] = mi;
          for (let j = k + 1; j < NF; j++) {
            const ai = o + i * NF + j;
            const ak = o + k * NF + j;
            Ar[ai] -= mr * Ar[ak] - mi * Ai[ak];
            Ai[ai] -= mr * Ai[ak] + mi * Ar[ak];
          }
        }
      }
      // --- перестановка строк: perm[i] = из какой строки пришло x[i]
      for (let i = 0; i < NF; i++) perm[i] = i;
      for (let k = 0; k < NF; k++) {
        const p = piv[k];
        if (p !== k) { const t = perm[k]; perm[k] = perm[p]; perm[p] = t; }
      }
      // --- 14 решений A x = e_c
      for (let c = 0; c < NF; c++) {
        for (let i = 0; i < NF; i++) {
          const bi = perm[i] === c ? 1 : 0;
          let sr = bi;
          let si = 0;
          for (let j = 0; j < i; j++) {
            const lr = Ar[o + i * NF + j];
            const li = Ai[o + i * NF + j];
            sr -= lr * yr[j] - li * yi[j];
            si -= lr * yi[j] + li * yr[j];
          }
          yr[i] = sr;
          yi[i] = si;
        }
        for (let i = NF - 1; i >= 0; i--) {
          let sr = yr[i];
          let si = yi[i];
          for (let j = i + 1; j < NF; j++) {
            const ur = Ar[o + i * NF + j];
            const ui = Ai[o + i * NF + j];
            sr -= ur * xr[j] - ui * xi[j];
            si -= ur * xi[j] + ui * xr[j];
          }
          const dr = Ar[o + i * NF + i];
          const di = Ai[o + i * NF + i];
          const den = dr * dr + di * di;
          xr[i] = (sr * dr + si * di) / den;
          xi[i] = (si * dr - sr * di) / den;
        }
        for (let i = 0; i < NF; i++) {
          Ir[o + i * NF + c] = xr[i];
          Ii[o + i * NF + c] = xi[i];
        }
      }
      // --- B = A⁻¹·E: столбцы 12 (вход) и 13 (выход)
      for (let i = 0; i < NF; i++) {
        Br[f * NF * NCOL + i * NCOL + 0] = Ir[o + i * NF + 12];
        Bi[f * NF * NCOL + i * NCOL + 0] = Ii[o + i * NF + 12];
        Br[f * NF * NCOL + i * NCOL + 1] = Ir[o + i * NF + 13];
        Bi[f * NF * NCOL + i * NCOL + 1] = Ii[o + i * NF + 13];
      }
    }
  }

  /** S(x) с множителем d²: {re, im} длины F·3 (S11, S21, S22). */
  evalS(x, out) {
    this.buildA(x);
    this.invert();
    const F = this.F;
    const re = out?.re ?? new Float64Array(F * NCH);
    const im = out?.im ?? new Float64Array(F * NCH);
    const { Br, Bi, d2r, d2i } = this;
    for (let f = 0; f < F; f++) {
      const b = f * NF * NCOL;
      const k = f * NCH;
      // s11 = 1 − 2·B[12][0], s21 = 2·B[13][0], s22 = 1 − 2·B[13][1]
      const s11r = 1 - 2 * Br[b + 12 * NCOL];
      const s11i = -2 * Bi[b + 12 * NCOL];
      const s21r = 2 * Br[b + 13 * NCOL];
      const s21i = 2 * Bi[b + 13 * NCOL];
      const s22r = 1 - 2 * Br[b + 13 * NCOL + 1];
      const s22i = -2 * Bi[b + 13 * NCOL + 1];
      const dr = d2r[f];
      const di = d2i[f];
      re[k] = s11r * dr - s11i * di;
      im[k] = s11r * di + s11i * dr;
      re[k + 1] = s21r * dr - s21i * di;
      im[k + 1] = s21r * di + s21i * dr;
      re[k + 2] = s22r * dr - s22i * di;
      im[k + 2] = s22r * di + s22i * dr;
    }
    return { re, im };
  }

  /** S(x) и dS/dx: jacRe/jacIm формы (F·3, 30), порядок строк — как у S. */
  evalSJac(x) {
    const { F, Ir, Ii, Br, Bi, d2r, d2i, posI, posJ } = this;
    this.buildA(x);
    this.invert();
    const s = this.evalSNoRebuild();
    const jr = new Float64Array(F * NCH * NPAR);
    const ji = new Float64Array(F * NCH * NPAR);
    const dbr = new Float64Array(NF * NCOL);
    const dbi = new Float64Array(NF * NCOL);
    const q = x[29];
    const invQ2 = 1 / (q * q * this.pre.fbw);

    for (let f = 0; f < F; f++) {
      const o = f * NN;
      const b = f * NF * NCOL;
      const dr = d2r[f];
      const di = d2i[f];
      for (let p = 0; p < NPAR; p++) {
        // db = dA⁻¹(θ_p)·E = A⁻¹ (dA/dθ_p) B
        if (p < 29) {
          const i1 = posI[p];
          const i2 = posJ[p];
          if (i1 === i2) {
            for (let i = 0; i < NF; i++) {
              const ar = Ir[o + i * NF + i1];
              const ai = Ii[o + i * NF + i1];
              for (let c = 0; c < NCOL; c++) {
                const br = Br[b + i1 * NCOL + c];
                const bi = Bi[b + i1 * NCOL + c];
                // 1j·(ar + j·ai)(br + j·bi)
                dbr[i * NCOL + c] = -(ar * bi + ai * br);
                dbi[i * NCOL + c] = ar * br - ai * bi;
              }
            }
          } else {
            for (let i = 0; i < NF; i++) {
              const a1r = Ir[o + i * NF + i1];
              const a1i = Ii[o + i * NF + i1];
              const a2r = Ir[o + i * NF + i2];
              const a2i = Ii[o + i * NF + i2];
              for (let c = 0; c < NCOL; c++) {
                const b1r = Br[b + i1 * NCOL + c];
                const b1i = Bi[b + i1 * NCOL + c];
                const b2r = Br[b + i2 * NCOL + c];
                const b2i = Bi[b + i2 * NCOL + c];
                const tr = a1r * b2r - a1i * b2i + a2r * b1r - a2i * b1i;
                const ti = a1r * b2i + a1i * b2r + a2r * b1i + a2i * b1r;
                dbr[i * NCOL + c] = -ti;
                dbi[i * NCOL + c] = tr;
              }
            }
          }
        } else {
          // Q: dA/dQ = −U/(Q²·FBW) → db = A⁻¹ U A⁻¹ E /(Q²·FBW)
          for (let i = 0; i < NF; i++) {
            for (let c = 0; c < NCOL; c++) {
              let sr = 0;
              let si = 0;
              for (let mm = 0; mm < 12; mm++) {
                const ar = Ir[o + i * NF + mm];
                const ai = Ii[o + i * NF + mm];
                const br = Br[b + mm * NCOL + c];
                const bi = Bi[b + mm * NCOL + c];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
              }
              dbr[i * NCOL + c] = sr * invQ2;
              dbi[i * NCOL + c] = si * invQ2;
            }
          }
        }
        // dS/dθ: s11 = 1 − 2B[12][0], s21 = 2B[13][0], s22 = 1 − 2B[13][1]
        const k0 = f * NCH;
        const v11r = -(2 * dbr[12 * NCOL]);
        const v11i = -(2 * dbi[12 * NCOL]);
        const v21r = 2 * dbr[13 * NCOL];
        const v21i = 2 * dbi[13 * NCOL];
        const v22r = -(2 * dbr[13 * NCOL + 1]);
        const v22i = -(2 * dbi[13 * NCOL + 1]);
        jr[(k0 + 0) * NPAR + p] = v11r * dr - v11i * di;
        ji[(k0 + 0) * NPAR + p] = v11r * di + v11i * dr;
        jr[(k0 + 1) * NPAR + p] = v21r * dr - v21i * di;
        ji[(k0 + 1) * NPAR + p] = v21r * di + v21i * dr;
        jr[(k0 + 2) * NPAR + p] = v22r * dr - v22i * di;
        ji[(k0 + 2) * NPAR + p] = v22r * di + v22i * dr;
      }
    }
    return { sRe: s.re, sIm: s.im, jacRe: jr, jacIm: ji };
  }

  /** S по уже разложенной A (после buildA + invert). */
  evalSNoRebuild() {
    const F = this.F;
    const re = new Float64Array(F * NCH);
    const im = new Float64Array(F * NCH);
    const { Br, Bi, d2r, d2i } = this;
    for (let f = 0; f < F; f++) {
      const b = f * NF * NCOL;
      const k = f * NCH;
      const s11r = 1 - 2 * Br[b + 12 * NCOL];
      const s11i = -2 * Bi[b + 12 * NCOL];
      const s21r = 2 * Br[b + 13 * NCOL];
      const s21i = 2 * Bi[b + 13 * NCOL];
      const s22r = 1 - 2 * Br[b + 13 * NCOL + 1];
      const s22i = -2 * Bi[b + 13 * NCOL + 1];
      const dr = d2r[f];
      const di = d2i[f];
      re[k] = s11r * dr - s11i * di;
      im[k] = s11r * di + s11i * dr;
      re[k + 1] = s21r * dr - s21i * di;
      im[k + 1] = s21r * di + s21i * dr;
      re[k + 2] = s22r * dr - s22i * di;
      im[k + 2] = s22r * di + s22i * dr;
    }
    return { re, im };
  }
}
