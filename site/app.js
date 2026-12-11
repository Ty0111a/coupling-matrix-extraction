/** Интерфейс сайта: загрузка, прогресс, результаты, экспорт. */

import { plotSpectra, plotHeatmap } from './lib/plots.js';
import { zipSync, strToU8 } from './vendor/fflate.js';

const $ = (id) => document.getElementById(id);

const DEMO = ['te_000009.s2p', 'te_000010.s2p', 'te_000011.s2p'];
const STEPS = 100;
const GROUP_TITLES = {
  diagonal: 'Диагональ (расстройки)',
  near: 'Соседние связи',
  cross: 'Перекрёстные связи',
  ports: 'Связи с портами',
};

const state = {
  worker: null,
  results: [],
  summary: null,
  names: [],
  groups: null,
  selected: -1,
  running: false,
  total: 0,
  done: 0,
  startedAt: 0,
  cancelled: false,
};

// --- форматирование ---------------------------------------------------------

/** 10 значащих цифр, как '%.10g' в run_inference.py. */
function fmtG(v) {
  if (!Number.isFinite(v)) return 'nan';
  const s = v.toPrecision(10);
  return s.includes('e') ? s : String(Number(s));
}

function fmtSci(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toExponential(2);
}

function fmtSec(v) {
  if (!Number.isFinite(v)) return '—';
  if (v < 60) return `${v.toFixed(1)} с`;
  return `${Math.floor(v / 60)} мин ${Math.round(v % 60)} с`;
}

function baseName(name) {
  return name.replace(/\.s2p$/i, '');
}

// --- данные и запуск --------------------------------------------------------

function show(el, on = true) {
  el.classList.toggle('hidden', !on);
}

function setBusy(busy) {
  state.running = busy;
  $('pick').disabled = busy;
  $('demo').disabled = busy;
  $('drop').classList.toggle('disabled', busy);
}

function resetRun() {
  state.results = [];
  state.summary = null;
  state.selected = -1;
  state.total = 0;
  state.done = 0;
  state.cancelled = false;
  $('detail').textContent = '';
  $('stats').textContent = '';
  $('table').querySelector('tbody').textContent = '';
  show($('results'), false);
  show($('progressCard'), false);
  const fatal = document.querySelector('.fatal');
  if (fatal) fatal.remove();
}

function start(entries) {
  if (!entries.length) return;
  resetRun();
  setBusy(true);
  state.total = entries.length;
  state.startedAt = performance.now();
  $('progressText').textContent = 'загружаю движок и модель (~16 МБ, один раз)…';
  $('bar').style.width = '0%';
  show($('progressCard'), true);
  show($('results'), false);

  const w = ensureWorker();
  w.postMessage({ type: 'run', entries, steps: STEPS });
}

function ensureWorker() {
  if (state.worker) return state.worker;
  const w = new Worker('./worker.js');
  w.onmessage = (ev) => handleMessage(ev.data);
  w.onerror = (ev) => {
    showFatal(ev.message || 'ошибка воркера');
    stopProgress();
  };
  state.worker = w;
  return w;
}

function stopProgress() {
  setBusy(false);
  state.running = false;
  show($('progressCard'), false);
}

function showFatal(message) {
  const box = document.createElement('div');
  box.className = 'fatal';
  box.textContent = message;
  $('drop').after(box);
}

function handleMessage(msg) {
  if (msg.type === 'status') {
    $('progressText').textContent = msg.message;
    return;
  }
  if (msg.type === 'start') {
    if (msg.total) state.total = msg.total;
    const pct = state.total ? (msg.index / state.total) * 100 : 0;
    $('bar').style.width = `${pct}%`;
    return;
  }
  if (msg.type === 'file') {
    state.results[msg.result.index] = msg.result;
    state.done++;
    const pct = state.total ? (state.done / state.total) * 100 : 0;
    $('bar').style.width = `${pct}%`;
    $('progressText').textContent = `готово ${state.done} из ${state.total}`;
    return;
  }
  if (msg.type === 'done') {
    state.summary = {
      total: msg.total,
      ok: msg.ok,
      seconds: msg.seconds,
      r2: msg.r2,
      magnitudeMae: msg.magnitudeMae,
      cancelled: msg.cancelled,
    };
    state.names = msg.names ?? [];
    state.groups = msg.groups ?? null;
    finishRun();
    return;
  }
  if (msg.type === 'fatal') {
    stopProgress();
    showFatal(`Расчёт не запустился: ${msg.message}`);
  }
}

function finishRun() {
  stopProgress();
  show($('results'), true);
  renderSummary();
  const okIndexes = state.results.filter((r) => r.ok).map((r) => r.index);
  // таблицу показываем и для одного файла, если он не посчитался
  if (state.summary.total > 1 || okIndexes.length === 0) {
    show($('tableCard'), true);
    renderTable();
  } else {
    show($('tableCard'), false);
  }
  if (okIndexes.length) selectFile(okIndexes[0]);
}

// --- сводка и таблица -------------------------------------------------------

function statCard(label, value, sub) {
  const div = document.createElement('div');
  div.className = 'stat';
  const l = document.createElement('div');
  l.className = 'stat-label';
  l.textContent = label;
  const v = document.createElement('div');
  v.className = 'stat-value';
  v.textContent = value;
  div.append(l, v);
  if (sub) {
    const s = document.createElement('div');
    s.className = 'stat-sub';
    s.textContent = sub;
    div.append(s);
  }
  return div;
}

function labeledResults() {
  return state.results.filter((r) => r.ok && r.hasLabels);
}

function renderSummary() {
  const s = state.summary;
  const el = $('stats');
  el.textContent = '';
  const ok = state.results.filter((r) => r.ok);
  const failed = state.results.length - ok.length;
  el.append(statCard('файлов', `${s.ok} из ${s.total}`,
    failed > 0 ? `${failed} с ошибкой` : 'все обработаны'));
  el.append(statCard('время', fmtSec(s.seconds)));
  let r2sub = `${s.ok} шт.`;
  if (s.r2 === null) r2sub = s.ok < 2 ? 'нужно ≥ 2 файла' : 'отклики совпадают';
  el.append(statCard('R² по пачке', s.r2 === null ? '—' : s.r2.toFixed(6), r2sub));
  const labeled = labeledResults();
  if (labeled.length) {
    const after = labeled.reduce((a, r) => a + r.nmaeAfter, 0) / labeled.length;
    const before = labeled.reduce((a, r) => a + r.nmaeBefore, 0) / labeled.length;
    el.append(statCard('NMAE после TRF', `${after.toFixed(3)} %`,
      `до TRF: ${before.toFixed(3)} %`));
  }
  show($('batchActions'), ok.length > 0);
}

function renderTable() {
  const tbody = $('table').querySelector('tbody');
  tbody.textContent = '';
  const rows = state.results.filter(Boolean).sort((a, b) => a.index - b.index);
  for (const r of rows) {
    const tr = document.createElement('tr');
    tr.dataset.index = String(r.index);
    if (r.index === state.selected) tr.classList.add('selected');
    if (r.ok) {
      const cells = [
        baseName(r.name), r.q.toFixed(1), fmtSci(r.mismatchBefore),
        fmtSci(r.mismatchAfter), fmtSci(r.magMae),
        r.hasLabels ? `${r.nmaeAfter.toFixed(3)} %` : '—',
      ];
      for (const [i, text] of cells.entries()) {
        const td = document.createElement('td');
        td.textContent = text;
        if (i > 0 && i < 6) td.className = 'num';
        tr.append(td);
      }
      const st = document.createElement('td');
      st.className = 'status-ok';
      st.textContent = 'ок';
      tr.append(st);
      tr.addEventListener('click', () => selectFile(r.index));
    } else {
      const td = document.createElement('td');
      td.textContent = baseName(r.name);
      tr.append(td);
      for (let i = 0; i < 5; i++) tr.append(document.createElement('td'));
      const st = document.createElement('td');
      st.className = 'status-fail';
      st.textContent = r.error;
      tr.append(st);
    }
    tbody.append(tr);
  }
}

// --- детальный экран --------------------------------------------------------

function selectFile(index) {
  const r = state.results[index];
  if (!r || !r.ok) return;
  state.selected = index;
  for (const tr of $('table').querySelectorAll('tbody tr')) {
    tr.classList.toggle('selected', Number(tr.dataset.index) === index);
  }
  renderDetail(r);
}

function renderDetail(r) {
  const host = $('detail');
  host.textContent = '';

  const card = document.createElement('section');
  card.className = 'card';

  const head = document.createElement('div');
  head.className = 'row between';
  const h2 = document.createElement('h2');
  h2.textContent = `${baseName(r.name)}.s2p`;
  const dl = document.createElement('div');
  dl.className = 'downloads';
  dl.append(
    downloadButton('params.csv', () => saveCSV([r])),
    downloadButton('params.json', () => saveJSON([r], false)),
    downloadButton('восстановленный .s2p', () => saveS2P(r)),
  );
  head.append(h2, dl);

  const stats = document.createElement('div');
  stats.className = 'stats';
  stats.append(statCard('Q', r.q.toFixed(1)));
  stats.append(statCard('невязка', fmtSci(r.mismatchAfter), `до TRF: ${fmtSci(r.mismatchBefore)}`));
  stats.append(statCard('|S|-MAE', fmtSci(r.magMae), 'линейный масштаб'));
  stats.append(statCard('фаза, MAE', `${r.phaseDeg.toFixed(2)}°`));
  if (r.hasLabels) {
    stats.append(statCard('NMAE', `${r.nmaeAfter.toFixed(3)} %`,
      `до TRF: ${r.nmaeBefore.toFixed(3)} %`));
    stats.append(statCard('ошибка Q', `${r.qErr.toFixed(3)} %`,
      `истинное Q: ${r.qTrue.toFixed(1)}`));
  }
  stats.append(statCard('TRF', `${r.iterations} итераций`,
    `${r.sec.toFixed(2)} с на файл`));

  const grid = document.createElement('div');
  grid.className = 'detail-grid';

  const left = document.createElement('div');
  const h3a = document.createElement('h3');
  h3a.textContent = 'Матрица связи 14×14';
  const heat = document.createElement('div');
  plotHeatmap(heat, r.m14);

  const h3c = document.createElement('h3');
  h3c.className = 'spaced';
  h3c.textContent = 'Отклик: исходный и восстановленный';
  const plots = document.createElement('div');
  plots.className = 'plots';
  plotSpectra(plots, r.fHz,
    { re: r.sTrueRe, im: r.sTrueIm },
    { re: r.sPredRe, im: r.sPredIm });
  left.append(h3a, heat, h3c, plots);

  const right = document.createElement('div');
  const h3b = document.createElement('h3');
  h3b.textContent = 'Элементы M и добротность';
  right.append(h3b, paramsTable(r));

  grid.append(left, right);
  card.append(head, stats, grid);
  host.append(card);
}

function paramsTable(r) {
  const table = document.createElement('table');
  table.className = 'params';
  const tbody = document.createElement('tbody');
  const names = state.names;
  const groups = state.groups;
  if (groups) {
    for (const [key, title] of Object.entries(GROUP_TITLES)) {
      const idxs = groups[key];
      if (!idxs) continue;
      const head = document.createElement('tr');
      const th = document.createElement('th');
      th.colSpan = 2;
      th.textContent = title;
      head.append(th);
      tbody.append(head);
      for (const k of idxs) {
        const tr = document.createElement('tr');
        const n = document.createElement('td');
        n.className = 'param-name';
        n.textContent = names[k] ?? `M${k + 1}`;
        const v = document.createElement('td');
        v.className = 'param-value';
        v.textContent = fmtG(r.m29[k]);
        tr.append(n, v);
        tbody.append(tr);
      }
    }
  }
  const qrow = document.createElement('tr');
  const qn = document.createElement('td');
  qn.className = 'param-name';
  qn.textContent = 'Q';
  const qv = document.createElement('td');
  qv.className = 'param-value';
  qv.textContent = fmtG(r.q);
  qrow.append(qn, qv);
  tbody.append(qrow);
  table.append(tbody);
  return table;
}

function downloadButton(label, fn) {
  const b = document.createElement('button');
  b.className = 'btn small';
  b.type = 'button';
  b.textContent = label;
  b.addEventListener('click', fn);
  return b;
}

// --- экспорт ----------------------------------------------------------------

function okResults() {
  return state.results.filter((r) => r.ok).sort((a, b) => a.index - b.index);
}

function csvText(rows) {
  const head = ['file', ...state.names, 'Q',
    'mismatch_before', 'mismatch_after', 'nfev', 'ok'];
  const lines = [head.join(';')];
  for (const r of rows) {
    const values = [r.name, ...Array.from(r.m29, fmtG), fmtG(r.q),
      fmtSciPlain(r.mismatchBefore), fmtSciPlain(r.mismatchAfter),
      String(r.nfev), '1'];
    lines.push(values.join(';'));
  }
  return `${lines.join('\n')}\n`;
}

function fmtSciPlain(v) {
  return Number.isFinite(v) ? v.toPrecision(10) : 'nan';
}

function jsonPayload(rows, withSummary) {
  const summary = {
    input: 'сайт (браузер)',
    n_files: state.summary?.total ?? rows.length,
    n_ok: state.summary?.ok ?? rows.length,
    n_fail: (state.summary?.total ?? rows.length) - (state.summary?.ok ?? rows.length),
    trf_steps: STEPS,
    deembed: true,
    labels: rows.some((r) => r.hasLabels),
    r2: state.summary?.r2 ?? null,
    magnitude_mae: state.summary?.magnitudeMae ?? null,
  };
  if (summary.labels && rows.length) {
    summary.nmae_percent = rows.reduce((a, r) => a + r.nmaeAfter, 0) / rows.length;
    summary.nmae_before_percent = rows.reduce((a, r) => a + r.nmaeBefore, 0) / rows.length;
  }
  return {
    summary: withSummary ? summary : {
      input: summary.input, n_files: rows.length, n_ok: rows.length, n_fail: 0,
      trf_steps: STEPS, deembed: true, labels: summary.labels,
    },
    examples: rows.map((r) => {
      const rec = {
        file: r.name,
        Q: r.q,
        M: Object.fromEntries(state.names.map((n, k) => [n, r.m29[k]])),
        mismatch_before: r.mismatchBefore,
        mismatch_after: r.mismatchAfter,
        nfev: r.nfev,
        iterations: r.iterations,
        sec: r.sec,
        ok: true,
        magnitude_mae: r.magMae,
        phase_mae_deg: r.phaseDeg,
      };
      if (r.hasLabels) {
        rec.nmae_percent = r.nmaeAfter;
        rec.nmae_before_percent = r.nmaeBefore;
      }
      return rec;
    }),
  };
}

function s2pText(r) {
  const params = state.names.map((n, k) => `${n}=${fmtG(r.m29[k])}`);
  params.push(`Q=${fmtG(r.q)}`);
  const lines = [
    '! Восстановлено на сайте: сеть cnn_attn + уточнение TRF',
    `! Parameters = {${params.join('; ')}}`,
    '# Hz S RI R 50',
    '!freq ReS11 ImS11 ReS21 ImS21 ReS12 ImS12 ReS22 ImS22',
  ];
  const n = r.fHz.length;
  for (let i = 0; i < n; i++) {
    const k = i * 3;
    const re11 = fmtSciPlain(r.sPredRe[k]);
    const im11 = fmtSciPlain(r.sPredIm[k]);
    const re21 = fmtSciPlain(r.sPredRe[k + 1]);
    const im21 = fmtSciPlain(r.sPredIm[k + 1]);
    const re22 = fmtSciPlain(r.sPredRe[k + 2]);
    const im22 = fmtSciPlain(r.sPredIm[k + 2]);
    lines.push([
      fmtSciPlain(r.fHz[i]), re11, im11, re21, im21, re21, im21, re22, im22,
    ].join(' '));
  }
  return `${lines.join('\n')}\n`;
}

function saveText(name, text) {
  const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
  saveBlob(name, blob);
}

function saveBlob(name, blob) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function saveCSV(rows) {
  saveText('params.csv', csvText(rows));
}

function saveJSON(rows, withSummary) {
  saveText('params.json', `${JSON.stringify(jsonPayload(rows, withSummary), null, 1)}\n`);
}

function saveS2P(r) {
  saveText(`${baseName(r.name)}_trf.s2p`, s2pText(r));
}

function saveZip() {
  const rows = okResults();
  const files = {
    'params.csv': strToU8(csvText(rows)),
    'params.json': strToU8(`${JSON.stringify(jsonPayload(rows, true), null, 1)}\n`),
  };
  for (const r of rows) {
    files[`s2p/${baseName(r.name)}_trf.s2p`] = strToU8(s2pText(r));
  }
  const zipped = zipSync(files, { level: 6 });
  saveBlob('results.zip', new Blob([zipped], { type: 'application/zip' }));
}

// --- события ----------------------------------------------------------------

function filesFromList(list) {
  return Array.from(list).filter((f) => /\.(s2p|zip)$/i.test(f.name));
}

$('pick').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', (e) => {
  const items = filesFromList(e.target.files);
  e.target.value = '';
  if (items.length) start(items.map((file) => ({ file })));
});

$('demo').addEventListener('click', async () => {
  const entries = [];
  for (const name of DEMO) {
    const res = await fetch(`./demo/${name}`, { cache: 'force-cache' });
    if (!res.ok) { showFatal(`не загрузился демо-файл ${name}`); return; }
    entries.push({ name, text: await res.text() });
  }
  start(entries);
});

$('cancel').addEventListener('click', () => {
  if (state.worker) {
    state.worker.terminate();
    state.worker = null;
  }
  state.cancelled = true;
  stopProgress();
  $('notice').textContent = 'запуск отменён';
});

$('zip').addEventListener('click', saveZip);

const drop = $('drop');
for (const type of ['dragenter', 'dragover']) {
  drop.addEventListener(type, (e) => {
    e.preventDefault();
    if (!state.running) drop.classList.add('over');
  });
}
for (const type of ['dragleave', 'dragend']) {
  drop.addEventListener(type, () => drop.classList.remove('over'));
}
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  drop.classList.remove('over');
  if (state.running) return;
  const items = filesFromList(e.dataTransfer.files);
  if (items.length) start(items.map((file) => ({ file })));
});
