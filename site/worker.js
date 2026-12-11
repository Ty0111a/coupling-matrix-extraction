/** Воркер сайта: ONNX-сеть + TRF + метрики, вне главного потока.
 *
 * Классический (не модульный) воркер: ONNX Runtime Web подключается через
 * importScripts — так не зависим от того, как хостинг отдаёт .mjs. Библиотеки
 * сайта — ES-модули, подгружаются динамическим import().
 */

importScripts('./vendor/ort/ort.wasm.min.js');

// importScripts объявляет глобальный var ort; свой const с тем же именем
// в классическом воркере недопустим — работаем через ORT.
const ORT = self.ort;
ORT.env.wasm.numThreads = 1;
ORT.env.wasm.wasmPaths = new URL('./vendor/ort/', self.location.href).href;

let libs = null;
let pre = null;
let session = null;
let cancelled = false;

async function loadLibs() {
  if (libs) return libs;
  const [fw, trf, ts, pp, mt] = await Promise.all([
    import('./lib/forward.js'),
    import('./lib/trf.js'),
    import('./lib/touchstone.js'),
    import('./lib/preprocess.js'),
    import('./lib/metrics.js'),
  ]);
  libs = { ...fw, ...trf, ...ts, ...pp, ...mt };
  return libs;
}

async function loadModel() {
  if (session && pre) return;
  const L = await loadLibs();
  if (!pre) {
    const res = await fetch('./model/preprocess.json', { cache: 'force-cache' });
    if (!res.ok) throw new Error('не загрузился preprocess.json');
    pre = await res.json();
  }
  if (!session) {
    const res = await fetch('./model/cnn_attn.onnx', { cache: 'force-cache' });
    if (!res.ok) throw new Error('не загрузилась модель');
    const bytes = new Uint8Array(await res.arrayBuffer());
    session = await ORT.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
  }
  return L;
}

/** np.allclose с допусками по умолчанию: rtol 1e-5, atol 1e-8. */
function allclose(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (Math.abs(a[i] - b[i]) > 1e-8 + 1e-5 * Math.abs(b[i])) return false;
  }
  return true;
}

/** Кэш Physics по сетке: у файлов одной серии сетка общая. */
const gridCache = new Map();
function physicsFor(L, fHz) {
  const key = `${fHz.length}|${fHz[0]}|${fHz[fHz.length - 1]}`;
  let ph = gridCache.get(key);
  if (!ph) {
    ph = new L.Physics(pre, fHz);
    gridCache.set(key, ph);
    if (gridCache.size > 8) gridCache.delete(gridCache.keys().next().value);
  }
  return ph;
}

function status(message, phase = 'load') {
  self.postMessage({ type: 'status', message, phase });
}

/** Прочитать элемент задания: File или уже прочитанный текст. */
async function itemsOf(entries) {
  const out = [];
  for (const e of entries) {
    if (e.text !== undefined) { out.push({ name: e.name, text: e.text }); continue; }
    const file = e.file;
    if (/\.zip$/i.test(file.name)) {
      const L = await loadLibs();
      const buf = await file.arrayBuffer();
      for (const z of L.unzipS2P(buf)) out.push(z);
    } else if (/\.s2p$/i.test(file.name)) {
      out.push({ name: file.name, text: await file.text() });
    } else {
      out.push({ name: file.name, error: 'не .s2p и не .zip' });
    }
  }
  return out;
}

async function run(entries, steps) {
  const L = await loadModel();
  status('читаю файлы', 'load');
  const items = await itemsOf(entries);
  const total = items.length;
  if (total === 0) throw new Error('в загруженных данных нет .s2p');

  const fModel = Float64Array.from(pre.f_hz);
  const phModel = physicsFor(L, fModel);
  const names = L.positionNames(pre.positions);
  const posIndex = new Map(pre.positions.map((p, k) => [`${p[0]},${p[1]}`, k]));
  const groups = {};
  for (const [g, pairs] of Object.entries(pre.groups)) {
    groups[g] = pairs.map(([i, j]) => posIndex.get(`${i},${j}`));
  }
  const spanAll = Float64Array.from(pre.target_hi.map((h, i) => h - pre.target_lo[i]));
  let rm = null; // метрики отклика считаются на сетке файла, не модели
  let gridRef = null;
  let okCount = 0;
  const t0 = performance.now();

  for (let i = 0; i < total; i++) {
    if (cancelled) break;
    const item = items[i];
    status(`файл ${i + 1} из ${total}: ${item.name}`, 'run');
    self.postMessage({ type: 'start', index: i, total, name: item.name });
    const tFile = performance.now();
    try {
      if (item.error) throw new Error(item.error);
      const parsed = L.parseS2P(item.text, item.name, pre.positions);
      if (gridRef === null) gridRef = { f: Float64Array.from(parsed.fHz), name: item.name };
      else if (!allclose(parsed.fHz, gridRef.f)) {
        throw new Error(`частотная сетка отличается от ${gridRef.name}`);
      }
      const res = L.resample(parsed.sRe, parsed.sIm, parsed.fHz, fModel);
      const clean = L.deembed(res.re, res.im, fModel, pre);
      const x = L.toModelInput(clean.re, clean.im, pre);
      const tensor = new ORT.Tensor('float32', x, [1, 6, phModel.F]);
      const inName = session.inputNames?.[0] ?? 'x';
      const outName = session.outputNames?.[0] ?? 'z';
      const out = await session.run({ [inName]: tensor });
      const z0f = out[outName].data;
      const z0 = new Float64Array(30);
      for (let k = 0; k < 30; k++) z0[k] = Math.min(1 - 1e-12, Math.max(-1 + 1e-12, z0f[k]));

      const prob = new L.Problem(phModel, res.re, res.im);
      const mismatchBefore = prob.mismatch(z0);
      const fit = L.fitTRF(prob, z0, steps);
      const params = L.denormTargets(fit.z, pre);
      const m29 = params.subarray(0, 29);
      const q = params[29];

      const m14 = L.m29to14(Float64Array.from(m29), pre);
      const phOrig = physicsFor(L, parsed.fHz);
      const sPred = phOrig.evalS(params);
      const sTrue = { re: parsed.sRe, im: parsed.sIm };
      const magMae = L.magnitudeMae(sTrue, sPred);
      const phase = L.phaseMaeDeg(sTrue, sPred);

      let nmaeBefore = null;
      let nmaeAfter = null;
      let qErr = null;
      let qTrue = null;
      if (parsed.labels) {
        const tTrue = Float64Array.from(Array.from(parsed.labels.m29).concat([parsed.labels.q]));
        const t0p = L.denormTargets(z0, pre);
        nmaeBefore = L.nmaePercent(tTrue, t0p, spanAll);
        nmaeAfter = L.nmaePercent(tTrue, params, spanAll);
        qErr = L.qMapePercent(parsed.labels.q, q);
        qTrue = parsed.labels.q;
      }

      if (!rm) rm = new L.ResponseMetrics(parsed.sRe.length);
      rm.add(sTrue, sPred);
      okCount++;
      const result = {
        index: i,
        name: item.name,
        ok: true,
        n: parsed.fHz.length,
        fHz: Float64Array.from(parsed.fHz),
        q,
        m29: Float64Array.from(m29),
        m14,
        mismatchBefore,
        mismatchAfter: fit.mismatch,
        magMae,
        phaseDeg: phase,
        nfev: fit.nfev,
        iterations: fit.iterations,
        sec: (performance.now() - tFile) / 1000,
        nmaeBefore,
        nmaeAfter,
        qErr,
        qTrue,
        hasLabels: !!parsed.labels,
        sTrueRe: parsed.sRe,
        sTrueIm: parsed.sIm,
        sPredRe: sPred.re,
        sPredIm: sPred.im,
      };
      self.postMessage({ type: 'file', result }, [
        result.fHz.buffer, result.m29.buffer, result.m14.buffer,
        result.sTrueRe.buffer, result.sTrueIm.buffer,
        result.sPredRe.buffer, result.sPredIm.buffer,
      ]);
    } catch (err) {
      self.postMessage({
        type: 'file',
        result: { index: i, name: item.name, ok: false, error: String(err.message || err) },
      });
    }
  }

  const summary = rm ? rm.finalize() : { r2: null, magnitude_mae: null, n: 0 };
  self.postMessage({
    type: 'done',
    cancelled,
    total,
    ok: okCount,
    seconds: (performance.now() - t0) / 1000,
    r2: summary.r2,
    magnitudeMae: summary.magnitude_mae,
    names,
    groups,
  });
}

self.onmessage = async (ev) => {
  const msg = ev.data;
  if (msg.type === 'cancel') { cancelled = true; return; }
  if (msg.type !== 'run') return;
  cancelled = false;
  try {
    await run(msg.entries, msg.steps ?? 100);
  } catch (err) {
    self.postMessage({ type: 'fatal', message: String(err.message || err) });
  }
};
