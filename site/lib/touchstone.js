/** Чтение данных заказчика: Touchstone .s2p и .zip, метки M/Q из шапки.
 *
 * Формат набора кейса (docs/S2P_FORMAT.md, tools/build_cache.py):
 *   ! Parameters = {M1_1=…; …; Q=…}
 *   # Hz S RI R 50
 *   !freq ReS11 ImS11 ReS21 ImS21 ReS12 ImS12 ReS22 ImS22
 *
 * Поддерживаются 2-портовые файлы (9 колонок), форматы RI/MA/DB и единицы
 * Hz/kHz/MHz/GHz. Метки необязательны: без них считаются только метрики
 * отклика. Ошибка в одном файле не останавливает пачку.
 */

import { unzipSync, strFromU8 } from '../vendor/fflate.js';

const UNITS = { hz: 1, khz: 1e3, mhz: 1e6, ghz: 1e9 };

/** Имена 29 элементов M в порядке positions из preprocess.json. */
export function positionNames(positions) {
  return positions.map(([i, j]) => `M${i + 1}_${j + 1}`);
}

function parseUnits(line) {
  const parts = line.replace('#', ' ').trim().split(/\s+/);
  let unit = 1;
  let format = 'RI';
  for (const p of parts) {
    const low = p.toLowerCase();
    if (UNITS[low] !== undefined) unit = UNITS[low];
    else if (['ri', 'ma', 'db'].includes(low)) format = low.toUpperCase();
  }
  return { unit, format };
}

function toComplex(v1, v2, format) {
  if (format === 'RI') return { re: v1, im: v2 };
  const deg = v2;
  let mag = v1;
  if (format === 'DB') mag = 10 ** (v1 / 20);
  const rad = (deg * Math.PI) / 180;
  return { re: mag * Math.cos(rad), im: mag * Math.sin(rad) };
}

function parseLabels(line, positions) {
  const open = line.indexOf('{');
  const close = line.lastIndexOf('}');
  if (open < 0 || close < open) return null;
  const fields = new Map();
  for (const item of line.slice(open + 1, close).split(';')) {
    const eq = item.indexOf('=');
    if (eq < 0) continue;
    fields.set(item.slice(0, eq).trim(), item.slice(eq + 1).trim());
  }
  const names = positionNames(positions);
  const m29 = new Float64Array(29);
  for (let k = 0; k < 29; k++) {
    const raw = fields.get(names[k]);
    if (raw === undefined) return null;
    const v = Number(raw);
    if (!Number.isFinite(v)) return null;
    m29[k] = v;
  }
  const qRaw = fields.get('Q');
  if (qRaw === undefined) return null;
  const q = Number(qRaw);
  if (!Number.isFinite(q) || q <= 0) return null;
  return { m29, q };
}

/**
 * Разобрать текст .s2p.
 * @returns {{name: string, fHz: Float64Array, sRe: Float64Array,
 *            sIm: Float64Array, labels: null|{m29: Float64Array, q: number}}}
 */
export function parseS2P(text, name, positions) {
  let unit = 1;
  let format = 'RI';
  let labels = null;
  const rows = [];

  const lines = text.split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith('!')) {
      if (trimmed.startsWith('! Parameters')) labels = parseLabels(trimmed, positions);
      continue;
    }
    if (trimmed.startsWith('#')) {
      const parsed = parseUnits(trimmed);
      unit = parsed.unit;
      format = parsed.format;
      continue;
    }
    const nums = trimmed.split(/\s+/).map(Number);
    if (nums.length === 0) continue;
    if (nums.some((v) => !Number.isFinite(v))) {
      throw new Error(`строка ${rows.length + 1}: не число`);
    }
    rows.push(nums);
  }

  if (rows.length === 0) throw new Error('нет отсчётов');
  const width = rows[0].length;
  if (width !== 9) {
    throw new Error(
      `ожидается 9 колонок для 2-портового файла (f, Re/Im S11, S21, S12, S22), найдено ${width}`,
    );
  }
  for (const r of rows) {
    if (r.length !== width) throw new Error('разное число колонок в строках');
  }

  // сортировка по частоте: дальше нужна монотонная сетка
  rows.sort((a, b) => a[0] - b[0]);
  const F = rows.length;
  const fHz = new Float64Array(F);
  const sRe = new Float64Array(F * 3);
  const sIm = new Float64Array(F * 3);
  for (let i = 0; i < F; i++) {
    const r = rows[i];
    fHz[i] = r[0] * unit;
    const s11 = toComplex(r[1], r[2], format);
    const s21 = toComplex(r[3], r[4], format);
    const s22 = toComplex(r[7], r[8], format);
    sRe[i * 3] = s11.re; sIm[i * 3] = s11.im;
    sRe[i * 3 + 1] = s21.re; sIm[i * 3 + 1] = s21.im;
    sRe[i * 3 + 2] = s22.re; sIm[i * 3 + 2] = s22.im;
  }
  return { name, fHz, sRe, sIm, labels };
}

/** Распаковать zip: вернуть [{name, text}] только для .s2p внутри. */
export function unzipS2P(buffer) {
  const files = unzipSync(new Uint8Array(buffer));
  const out = [];
  for (const [path, data] of Object.entries(files)) {
    const base = path.split('/').pop();
    if (!base || base.startsWith('.')) continue;
    if (!/\.s2p$/i.test(base)) continue;
    out.push({ name: base, text: strFromU8(data) });
  }
  return out;
}
