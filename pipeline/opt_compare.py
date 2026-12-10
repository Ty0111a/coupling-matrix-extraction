"""Сравнение post-hoc оптимизаторов после предсказания сети.

Одна обученная модель (по умолчанию ``cnn_attn``) даёт старт ``z0``, дальше
разные методы подгоняют 30 параметров M/Q под отклик примера.

Методы (у всех один старт и одна невязка):

  ``trf``     scipy.optimize.least_squares(method='trf'), границы z ∈ [-1,1];
  ``lbfgs``   scipy.optimize.minimize(method='L-BFGS-B'), тот же SSE;
  ``direct``  pipeline/direct_opt.py — Adam, 100 эпох, lr 0.02 (протокол статьи);
  ``lm``      ЛМ из refine._lm без дообучения головы (контроль: сколько даёт
              сам оптимизатор, без prior'а);
  ``refine``  полный pipeline/refine.py: LHS → дообучение головы → ЛМ.

Невязка одна и та же, что в refine._lm:

    r(z) = S_rec(z) − S_in ∈ C^{F×3},   L(z) = ½ ‖r(z)‖²,

S_rec считается прямым расчётом pipeline/forward.py (с известным d² портов),
якобиан и градиент — аналитические (forward.jacobian). Один «шаг» у всех
методов — одно вычисление forward+якобиана, поэтому ``--steps`` сравним
между методами (у refine шаг — внешняя итерация, внутри 8 шагов ЛМ).

Два режима CLI:

  prepare — посчитать z0 сети и S_in на сетке модели, сохранить в .npz;
  run     — прогнать один метод с заданным бюджетом и посчитать метрики.

Разделение на два вызова нужно для безопасности: `prepare` работает с
torch/CUDA, а `run` — чистый numpy и раскидывается по процессам через fork,
где инициализированный CUDA-контекст нежелателен.

Примеры:

  python -m pipeline.opt_compare prepare --run runs/cnn_attn_800k \\
      --split cache/synth/test --limit 1000 --out out/opt/synth_base.npz
  python -m pipeline.opt_compare run --base out/opt/synth_base.npz \\
      --method trf --steps 100 --workers 24 --out out/opt/synth_trf100
"""
from __future__ import annotations

import os

# потоки BLAS в воркерах: параллелизм даёт пул процессов, а не BLAS.
# Ставим до импорта numpy.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import case02_reference as ref  # noqa: E402,F401

from . import data, direct_opt, forward as fw, metrics, refine  # noqa: E402
from .opt_solvers import lhs_starts, solve_lsrtde, solve_starts  # noqa: E402
from .protocol_objective import Objective  # noqa: E402

#: Методы с бюджетом в шагах/итерациях (прежние таблицы воспроизводятся как есть).
STEP_METHODS = ('base', 'trf', 'lbfgs', 'direct', 'lm', 'refine')

#: Методы с бюджетом в прямых расчётах отклика и отдельным счётом якобианов.
BUDGET_METHODS = ('powell', 'lsrtde', 'trf_ms', 'lbfgs_ms', 'powell_ms')

#: Мультистарт: 16 LHS-стартов, бюджет делится поровну (протокол серии).
MULTISTART = {'trf_ms': 'trf', 'lbfgs_ms': 'lbfgsb', 'powell_ms': 'powell'}

METHODS = STEP_METHODS + BUDGET_METHODS


# ---------------------------------------------------------------------------
# целевая функция
# ---------------------------------------------------------------------------
class Problem:
    """Невязка отклика и её производные в пространстве z ∈ [-1,1]^30."""

    def __init__(self, f_hz: np.ndarray, lo: np.ndarray, hi: np.ndarray):
        self.f_hz = np.asarray(f_hz, dtype=np.float64)
        self.omg = fw.omega_of(self.f_hz)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.scale = (self.hi - self.lo) / 2.0          # dx/dz
        self.cache = None                                # (z, s, j)

    def denorm(self, z: np.ndarray) -> np.ndarray:
        return (z + 1.0) / 2.0 * (self.hi - self.lo) + self.lo

    def s(self, z: np.ndarray) -> np.ndarray:
        s, _, _ = fw.forward(self.denorm(np.asarray(z, np.float64))[None], self.omg)
        return s[0]

    def _eval(self, z: np.ndarray):
        """S(z) и dS/dz с кэшем на один вызов: scipy зовёт fun и jac на одной z."""
        z = np.asarray(z, dtype=np.float64)
        c = self.cache
        if c is not None and np.array_equal(c[0], z):
            return c[1], c[2]
        x = self.denorm(z)[None]
        s, b, a = fw.forward(x, self.omg)
        j = fw.jacobian(x, self.omg, b, a)[0]      # dS/dx
        self.cache = (z.copy(), s[0], j)
        return s[0], j

    def resvec(self, z: np.ndarray, s_in: np.ndarray) -> np.ndarray:
        """Re/Im невязки, вектор длины 2·F·3 (формат scipy.least_squares)."""
        r = self.s(z) - s_in
        return np.concatenate([r.real.ravel(), r.imag.ravel()])

    def jacmat(self, z: np.ndarray) -> np.ndarray:
        """dRe/dz и dIm/dz, вектор-строка на каждый отсчёт (для TRF)."""
        _, j = self._eval(z)
        j = j * self.scale[None, None, :]          # dS/dx -> dS/dz
        return np.concatenate([j.real.reshape(-1, 30), j.imag.reshape(-1, 30)], axis=0)

    def fg(self, z: np.ndarray, s_in: np.ndarray):
        """Половина SSE и её градиент по z (аналитический)."""
        s, j = self._eval(z)
        r = s - s_in
        f = 0.5 * float(np.sum(np.abs(r) ** 2))
        g = np.einsum('fnp,fn->p', j, np.conj(r)).real * self.scale
        return f, g

    def mismatch(self, Z: np.ndarray, s_in: np.ndarray, chunk: int = 128) -> np.ndarray:
        """Σ|S_rec − S_in|² по каждому примеру (память — по чанкам)."""
        Z = np.asarray(Z, dtype=np.float64)
        out = np.empty(len(Z))
        for i in range(0, len(Z), chunk):
            s, _, _ = fw.forward(self.denorm(Z[i:i + chunk]), self.omg)
            out[i:i + chunk] = np.sum(np.abs(s - s_in[i:i + chunk]) ** 2, axis=(1, 2))
        return out


# ---------------------------------------------------------------------------
# отдельные методы
# ---------------------------------------------------------------------------
def fit_trf(prob: Problem, s_in: np.ndarray, z0: np.ndarray, steps: int,
            x_scale: float | str = 'jac', ftol: float = 1e-12,
            xtol: float = 1e-12, gtol: float = 1e-12):
    from scipy.optimize import least_squares
    out = least_squares(
        lambda z: prob.resvec(z, s_in), z0, jac=lambda z: prob.jacmat(z),
        method='trf', bounds=(-1.0, 1.0), x_scale=x_scale,
        ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=int(steps))
    return np.clip(out.x, -1.0, 1.0), int(out.nfev), bool(out.success)


def fit_lbfgs(prob: Problem, s_in: np.ndarray, z0: np.ndarray, steps: int,
              ftol: float = 1e-15, gtol: float = 1e-12):
    from scipy.optimize import minimize
    out = minimize(lambda z: prob.fg(z, s_in), z0, jac=True, method='L-BFGS-B',
                   bounds=[(-1.0, 1.0)] * 30,
                   options={'maxiter': int(steps), 'maxfun': 20 * int(steps),
                            'ftol': ftol, 'gtol': gtol, 'maxls': 50})
    return np.clip(out.x, -1.0, 1.0), int(out.nit), bool(out.success)


def fit_direct(prob: Problem, s_in: np.ndarray, z0: np.ndarray, steps: int,
               lr: float = 0.02, huber_delta: float = 1.0):
    """Adam из pipeline/direct_opt.py; chunk=1 — один пример на вызов."""
    stats = {'f_hz': prob.f_hz, 'target_lo': prob.lo, 'target_hi': prob.hi}
    dof = direct_opt.DirectOptimization(
        stats, lr=lr, epochs=int(steps), huber_delta=huber_delta,
        patience=int(steps), chunk=1, select='best')
    z = dof.optimize_batch(np.asarray(s_in)[None], np.asarray(z0)[None])[0]
    return z, int(round(dof.last_info['iters_mean'])), True


def fit_lm(prob: Problem, s_in: np.ndarray, z0: np.ndarray, steps: int):
    """ЛМ из refine._lm без prior'а головы (модель не нужна)."""
    rr = refine.Refinement(None, {'f_hz': prob.f_hz, 'input_mean': 0.0,
                                  'input_std': 1.0, 'target_lo': prob.lo,
                                  'target_hi': prob.hi},
                           np.zeros(30), 'cpu')
    rr.lm_iters = int(steps)
    z, _ = rr._lm(np.asarray(z0, np.float64), s_in)
    return z, int(steps), True


# ---------------------------------------------------------------------------
# воркеры пула (fork: массивы наследуются, не пиклятся)
# ---------------------------------------------------------------------------
_G = {}


def _np_init(prob, s_in, z0, method, opts):
    _G.update(prob=prob, s_in=s_in, z0=z0, method=method, opts=opts)


def _np_task(i: int):
    t0 = time.time()
    p, s_in, z0 = _G['prob'], _G['s_in'][i], _G['z0'][i]
    m, o = _G['method'], _G['opts']
    if m == 'trf':
        z, nfev, ok = fit_trf(p, s_in, z0, o['steps'], o['x_scale'])
    elif m == 'lbfgs':
        z, nfev, ok = fit_lbfgs(p, s_in, z0, o['steps'])
    elif m == 'direct':
        z, nfev, ok = fit_direct(p, s_in, z0, o['steps'], o['lr'], o['huber_delta'])
    elif m == 'lm':
        z, nfev, ok = fit_lm(p, s_in, z0, o['steps'])
    else:
        raise ValueError(m)
    return i, z, time.time() - t0, nfev, bool(ok)


# --- бюджетный режим: счёт прямых расчётов и якобианов --------------------
_B = {}


def _bgt_init(f_hz, s_in, lo, hi, z0, method, opts):
    _B.update(f_hz=f_hz, s_in=s_in, lo=lo, hi=hi, z0=z0, method=method, opts=opts)


def _bgt_task(i: int):
    t0 = time.time()
    o = _B['opts']
    obj = Objective(_B['f_hz'], _B['s_in'][i], _B['lo'], _B['hi'], o['budget'])
    seed = int(o['seed']) + i
    method = _B['method']
    if method == 'lsrtde':
        solve_lsrtde(obj, seed=seed, population=o['population'], budget=o['budget'])
    elif method in MULTISTART:
        solve_starts(obj, MULTISTART[method], lhs_starts(o['starts'], seed), o['budget'])
    else:
        # Одиночный старт от регрессора: тот же старт, что у методов из STEP_METHODS.
        solve_starts(obj, method, [_B['z0'][i]], o['budget'])
    z = np.asarray(obj.best_z if obj.best_z is not None else _B['z0'][i], dtype=np.float64)
    return i, z, time.time() - t0, obj.calls, obj.jac_calls, True


# --- refine: отдельный пул, каждому воркеру свой CUDA-контекст -------------
_R = {}


def _refine_init(run_dir, delta, iters, lm_iters, n_loc, head_epochs, seed, amp):
    import torch
    torch.set_num_threads(1)
    from . import evaluate as ev
    _, stats, model, device = ev.load_run(Path(run_dir))
    _R['rr'] = refine.Refinement(model, stats, np.asarray(delta, dtype=np.float64),
                                 device, amp=amp, n_loc=n_loc, iters=iters,
                                 head_epochs=head_epochs, lm_iters=lm_iters,
                                 seed=seed)
    _R['seed'] = int(seed)


def _refine_task(args):
    i, X_row, s_in_row, z0_row = args
    import torch
    rr = _R['rr']
    # Детерминизм по примеру: свой ГПСЧ и свой torch-seed на индекс. Иначе
    # результат зависит от того, какому воркеру достался пример (rng и
    # randperm у Refinement общие на процесс).
    rr.rng = np.random.default_rng(_R['seed'] + i)
    torch.manual_seed(_R['seed'] + i)
    t0 = time.time()
    z = rr.refine(X_row[None], s_in_row, z0_row)
    return i, np.asarray(z, np.float64), time.time() - t0, 0, True


# ---------------------------------------------------------------------------
# prepare: z0 сети и S_in на сетке модели
# ---------------------------------------------------------------------------
def _split_inputs(split: Path, f_hz: np.ndarray, limit: int | None, cfg, stats):
    """Вход сети и S на сетке модели — так же, как в pipeline/evaluate.py."""
    f_orig, S_raw, M29, Q_true, _ = data.load_split(split, limit=limit)
    S_model = (S_raw if (len(f_orig) == len(f_hz) and np.allclose(f_orig, f_hz))
               else data.resample_input(S_raw, f_orig, f_hz))
    X = data.deembed(S_model, f_hz) if cfg['data'].get('deembed', True) else S_model
    X = data.to_model_input(data.normalize(X, stats['input_mean'], stats['input_std']))
    S_in = data.s6_to_s2p(S_model)[:, :, [0, 1, 1], [0, 0, 1]].astype(np.complex128)
    return X, S_in


def prepare(args) -> int:
    import torch
    from . import evaluate as ev

    run_dir = ROOT / args.run
    cfg, stats, model, device = ev.load_run(run_dir)
    if args.device:
        device = torch.device(args.device)
        model = model.to(device)
    f_hz = np.asarray(stats['f_hz'], dtype=np.float64)
    lo, hi = np.asarray(stats['target_lo']), np.asarray(stats['target_hi'])
    split = ROOT / args.split

    X, S_in = _split_inputs(split, f_hz, args.limit, cfg, stats)
    t0 = time.time()
    Z0 = ev.predict(model, X, device, cfg['train'].get('amp', 'bf16'))
    # Δ_k = μ_k + 5σ_k нужен refine; считаем здесь, где уже есть модель и GPU,
    # чтобы воркеры не зависели от val-сплита и не падали в initializer.
    delta = ev.delta_stats(run_dir, cfg, stats, model, device,
                           cfg['train'].get('amp', 'bf16'))

    out = Path(args.out) if args.out else ROOT / 'out/opt/base.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    # путь к сплиту храним относительно корня репозитория — база переносима
    # между ноутбуком и qnode
    split_ref = str(split.relative_to(ROOT)) if split.is_relative_to(ROOT) else str(split)
    run_ref = str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir)
    np.savez(out, z0=Z0, s_in=S_in, f_hz=f_hz, lo=lo, hi=hi, delta=delta,
             split=split_ref, run=run_ref, limit=len(Z0),
             predict_sec=time.time() - t0)
    print(f'{out}: n={len(Z0)} predict={time.time()-t0:.1f} с', flush=True)
    return 0


# ---------------------------------------------------------------------------
# run: один метод на готовой базе
# ---------------------------------------------------------------------------
def run(args) -> int:
    base_path = Path(args.base)
    base = np.load(base_path)
    z0 = np.asarray(base['z0'], dtype=np.float64)
    s_in = np.asarray(base['s_in'])
    f_hz = np.asarray(base['f_hz'], dtype=np.float64)
    lo = np.asarray(base['lo'], dtype=np.float64)
    hi = np.asarray(base['hi'], dtype=np.float64)
    split = Path(str(base['split']))
    split = split if split.is_absolute() else ROOT / split
    run_dir = Path(str(base['run']))
    run_dir = run_dir if run_dir.is_absolute() else ROOT / run_dir
    n = len(z0) if not args.limit else min(args.limit, len(z0))
    z0, s_in = z0[:n], s_in[:n]
    # сеть может выдать z чуть за пределами [-1,1]; TRF такой старт отвергает,
    # а L-BFGS-B молча срезает. Срезаем одинаково для всех методов, чтобы
    # старт был один; базовая строка метрик считается по исходному z0.
    z0_fit = np.clip(z0, -1.0 + 1e-12, 1.0 - 1e-12)

    prob = Problem(f_hz, lo, hi)
    budget_mode = args.method in BUDGET_METHODS
    # Ключ бюджета для имени файла и таблиц: вызовы в бюджетном режиме, шаги в прежнем.
    budget_key = int(args.budget) if budget_mode else int(args.steps)
    t_wall = time.time()

    if args.method == 'base':
        Z = z0.copy()
        sec = np.zeros(n)
        nfev = np.zeros(n, dtype=np.int64)
        ok = np.ones(n, dtype=bool)
        res = None
    elif args.method == 'refine':
        import yaml
        cfg = yaml.safe_load((run_dir / 'config.yaml').read_text())
        stats = np.load(run_dir / 'stats.npz')
        X, _ = _split_inputs(split, f_hz, n, cfg, stats)
        tasks = [(i, X[i], s_in[i], z0_fit[i]) for i in range(n)]
        from concurrent.futures import ProcessPoolExecutor
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(
                max_workers=int(args.workers), mp_context=ctx,
                initializer=_refine_init,
                initargs=(str(run_dir), np.asarray(base['delta']),
                          args.refine_iters, args.lm_iters, args.n_loc,
                          args.head_epochs, int(args.seed),
                          cfg['train'].get('amp', 'bf16'))) as pool:
            res = _collect(pool.map(_refine_task, tasks, chunksize=1), n,
                           label=f'refine {n}')
    elif budget_mode:
        opts = {'budget': int(args.budget), 'starts': int(args.starts),
                'population': int(args.population), 'seed': int(args.seed)}
        ctx = mp.get_context('fork')
        with ctx.Pool(int(args.workers), initializer=_bgt_init,
                      initargs=(f_hz, s_in, lo, hi, z0_fit, args.method, opts)) as pool:
            res = _collect(pool.imap_unordered(_bgt_task, range(n), chunksize=1), n,
                           label=f'{args.method} {n}')
    else:
        opts = {'steps': args.steps, 'x_scale': args.x_scale,
                'lr': args.lr, 'huber_delta': args.huber_delta}
        ctx = mp.get_context('fork')
        with ctx.Pool(int(args.workers), initializer=_np_init,
                      initargs=(prob, s_in, z0_fit, args.method, opts)) as pool:
            res = _collect(pool.imap_unordered(_np_task, range(n), chunksize=2), n,
                           label=f'{args.method} {n}')

    calls = jac_calls = None
    if res is not None:
        res.sort(key=lambda r: r[0])
        Z = np.stack([r[1] for r in res])
        sec = np.array([r[2] for r in res], dtype=np.float64)
        if budget_mode:
            calls = np.array([r[3] for r in res], dtype=np.int64)
            jac_calls = np.array([r[4] for r in res], dtype=np.int64)
            nfev = calls.copy()
            ok = np.array([r[5] for r in res], dtype=bool)
        else:
            nfev = np.array([r[3] for r in res], dtype=np.int64)
            ok = np.array([r[4] for r in res], dtype=bool)
    wall = time.time() - t_wall

    extra = {'workers': int(args.workers), 'wall_sec': round(wall, 2),
                          'sec_per_example': round(float(sec.mean()), 4),
                          'sec_median': round(float(np.median(sec)), 4),
                          'sec_total': round(float(sec.sum()), 1),
                          'nfev_mean': round(float(nfev.mean()), 1),
                          'optimizer_ok': int(ok.sum()),
                          'refine_iters': args.refine_iters if args.method == 'refine' else 0,
                          'lm_iters': args.lm_iters if args.method == 'refine' else 0}
    if budget_mode:
        extra.update({'budget_calls': int(args.budget),
                      'starts': int(args.starts) if args.method in MULTISTART else 1,
                      'population': int(args.population) if args.method == 'lsrtde' else 0,
                      'calls_mean': round(float(calls.mean()), 1),
                      'jacobian_calls_mean': round(float(jac_calls.mean()), 1)})
    row, aux = evaluate(Z, z0, s_in, split, n, lo, hi, prob, method=args.method,
                        steps=budget_key, extra=extra)

    out = Path(args.out) if args.out else ROOT / f'out/opt/{split.name}_{args.method}{budget_key}'
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.with_suffix('.json')).write_text(json.dumps(row, indent=1, ensure_ascii=False))
    T = data.denorm_targets(Z, lo, hi)
    fields = {}
    if calls is not None:
        fields = {'calls': calls, 'jacobian_calls': jac_calls}
    np.savez(out.with_suffix('.npz'), z=Z, m29=T[:, :29], q=T[:, 29],
             sec=sec, nfev=nfev, base=base_path.name, **fields,
             nmae=(aux['nmae'] if aux['nmae'] is not None else np.array([])),
             sse=aux['sse'], ok=aux['ok'])
    print(json.dumps(row, indent=1, ensure_ascii=False), flush=True)
    return 0


def _collect(it, n, label='', every=200):
    out = []
    t0 = time.time()
    for k, r in enumerate(it, 1):
        out.append(r)
        if k % every == 0 or k == n:
            print(f'  {label}: {k}/{n}  {time.time()-t0:.0f} с', flush=True)
    return out


# ---------------------------------------------------------------------------
# метрики
# ---------------------------------------------------------------------------
def evaluate(Z, Z0, s_in, split: Path, n: int, lo, hi, prob: Problem,
             method: str = '', steps: int = 0, extra: dict | None = None) -> dict:
    f_orig, S_raw, M29, Q_true, _ = data.load_split(split, limit=n)
    T = data.denorm_targets(Z, lo, hi).astype(np.float64)
    m29, q = T[:, :29], T[:, 29]
    S_pred, ok, errs = metrics.reconstruct(f_orig, m29, q)
    S_true = data.s6_to_s2p(S_raw)
    resp = metrics.response_metrics(S_true, S_pred, ok)
    row = {'method': method, 'steps': int(steps), 'split': str(split), 'n': int(n),
           'n_ok': int(ok.sum()), 'n_fail': int(n - ok.sum()),
           'failures': errs[:5],
           'r2': resp.get('r2'), 'magnitude_mae': resp.get('magnitude_mae')}
    if M29 is not None and Q_true is not None:
        span = hi - lo
        T_true = data.targets(M29, Q_true)[:n]
        e_base = 100.0 * np.mean(
            np.abs(data.denorm_targets(Z0, lo, hi)[:n] - T_true) / span[None, :], axis=1)
        e = 100.0 * np.mean(np.abs(T - T_true) / span[None, :], axis=1)
        row.update({
            'nmae_base_percent': round(float(e_base.mean()), 4),
            'nmae_percent': round(float(e.mean()), 4),
            'nmae_median': round(float(np.median(e)), 4),
            'nmae_p90': round(float(np.percentile(e, 90)), 4),
            'nmae_max': round(float(e.max()), 4),
            'n_le_1pct': int((e <= 1.0).sum()),
        })
        row.update(metrics.parameter_metrics(
            data.m29_to_m14(M29), data.m29_to_m14(m29), Q_true, q, ok))
        row['nmae_groups'] = {f'{k}_percent': round(float(v), 3) for k, v in
                              metrics.groupwise_nmae_percent(
                                  T_true, T, lo, hi, ok).items()}
        row['phase_mae_deg'] = metrics.phase_mae_deg(S_true, S_pred, ok)

    r0 = prob.mismatch(Z0[:n], s_in[:n])
    r1 = prob.mismatch(Z, s_in[:n])
    row['mismatch_start_mean'] = float(r0.mean())
    row['mismatch_end_mean'] = float(r1.mean())
    if extra:
        row.update(extra)
    aux = {'nmae': e if (M29 is not None and Q_true is not None) else None,
           'sse': metrics.complex_sse(S_true, S_pred), 'ok': ok}
    return row, aux


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)

    p = sub.add_parser('prepare', help='z0 сети и S_in на сетке модели')
    p.add_argument('--run', required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--out', default=None)
    p.add_argument('--device', default=None, help='cuda | cpu (по умолчанию из конфига)')
    p.set_defaults(func=prepare)

    r = sub.add_parser('run', help='один метод на готовой базе')
    r.add_argument('--base', required=True)
    r.add_argument('--method', required=True, choices=METHODS)
    r.add_argument('--steps', type=int, default=100,
                   help='прежний бюджет шагов/итераций для STEP_METHODS')
    r.add_argument('--budget', type=int, default=10000,
                   help='бюджет прямых расчётов отклика для BUDGET_METHODS')
    r.add_argument('--starts', type=int, default=16, help='LHS-стартов у *_ms')
    r.add_argument('--population', type=int, default=200, help='начальная популяция L-SRTDE')
    r.add_argument('--workers', type=int, default=16)
    r.add_argument('--limit', type=int, default=None)
    r.add_argument('--out', default=None)
    r.add_argument('--x-scale', default='jac', help='x_scale для TRF: jac | 1')
    r.add_argument('--lr', type=float, default=0.02, help='lr Adam для direct')
    r.add_argument('--huber-delta', type=float, default=1.0)
    r.add_argument('--refine-iters', type=int, default=5)
    r.add_argument('--lm-iters', type=int, default=8)
    r.add_argument('--n-loc', type=int, default=256)
    r.add_argument('--head-epochs', type=int, default=20)
    r.add_argument('--seed', type=int, default=42)
    r.set_defaults(func=run)

    args = ap.parse_args()
    if args.mode == 'run' and str(args.x_scale) == '1':
        args.x_scale = 1.0
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
