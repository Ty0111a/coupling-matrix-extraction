"""Compare bounded local optimization, LSRTDE and a pretrained regressor.

Example: python -m pipeline.optimize --split data/demo_cache/test --budget 5000
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import qmc

from optimizers.LSRTDE import LSRTDE, OptProblem
from . import data, evaluate, forward, metrics


class BudgetExhausted(Exception):
    pass


class Objective:
    def __init__(self, frequency, target, lo, hi, budget):
        self.omega = forward.omega_of(frequency)
        self.target = target
        self.lo, self.scale = lo.astype(float), (hi - lo).astype(float) / 2
        self.budget = budget
        self.calls = self.jac_calls = 0
        self.trace = []
        self.limit = budget
        self.best_loss, self.best_z = float('inf'), None
        self.last_z = self.last_res = self.last_b = self.last_a = None

    def residual(self, z):
        if self.last_z is not None and np.array_equal(z, self.last_z):
            return self.last_res
        if self.calls >= self.limit:
            raise BudgetExhausted
        self.calls += 1
        x = self.lo + (z + 1) * self.scale
        s, b, a = forward.forward(x[None, :], self.omega)
        d = s[0] - self.target
        r = np.r_[d.real.ravel(), d.imag.ravel()]
        loss = float(r @ r)
        if not np.isfinite(loss):
            raise ValueError('Non-finite forward response')
        if loss < self.best_loss:
            self.best_loss, self.best_z = loss, z.copy()
        self.trace.append([self.calls, self.best_loss])
        self.last_z, self.last_res, self.last_b, self.last_a = z.copy(), r, b, a
        return r

    def jacobian(self, z):
        self.residual(z)
        x = self.lo + (z + 1) * self.scale
        j = forward.jacobian(x[None, :], self.omega, self.last_b, self.last_a)[0]
        self.jac_calls += 1
        j = j * self.scale
        return np.concatenate([j.real.reshape(-1, 30), j.imag.reshape(-1, 30)])

    def value_grad(self, z):
        r = self.residual(z)
        return float(r @ r), 2 * self.jacobian(z).T @ r

    def scalar(self, z):
        r = self.residual(z)
        return float(r @ r)


def run_local(obj, starts, per_start, method):
    for z in starts:
        if obj.calls >= obj.budget:
            break
        obj.limit = min(obj.budget, obj.calls + per_start)
        try:
            if method == 'trf':
                least_squares(obj.residual, np.clip(z, -1, 1), jac=obj.jacobian,
                              method='trf', bounds=(-1, 1), max_nfev=per_start,
                              ftol=1e-10, xtol=1e-10, gtol=1e-10)
            elif method == 'lbfgsb':
                minimize(obj.value_grad, np.clip(z, -1, 1), method='L-BFGS-B', jac=True,
                         bounds=[(-1, 1)] * 30, options={'maxfun': per_start, 'maxiter': per_start,
                         'ftol': 1e-12, 'gtol': 1e-8, 'maxls': 30})
            elif method == 'powell':
                minimize(obj.scalar, np.clip(z, -1, 1), method='Powell',
                         bounds=[(-1, 1)] * 30, options={'maxfev': per_start, 'ftol': 1e-10, 'xtol': 1e-8})
        except BudgetExhausted:
            pass
    obj.limit = obj.budget


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', default='data/demo_cache/test')
    p.add_argument('--run', default='weights/cnn_attn_800k')
    p.add_argument('--budget', type=int, default=5000)
    p.add_argument('--starts', type=int, default=16)
    p.add_argument('--population', type=int, default=200)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--out', default='runs/optimization')
    args = p.parse_args()
    if args.budget < 4 or args.starts < 1 or args.population < 4:
        p.error('budget and population must be >= 4, starts >= 1')
    cfg, stats, model, device = evaluate.load_run(Path(args.run))
    f, raw, labels, q, meta = data.load_split(args.split, limit=args.limit)
    f_model = stats['f_hz']
    model_raw = raw if len(f) == len(f_model) and np.allclose(f, f_model, rtol=0, atol=1e-3) else data.resample_input(raw, f, f_model)
    inp = data.deembed(model_raw, f_model) if cfg['data'].get('deembed', True) else model_raw
    inp = data.to_model_input(data.normalize(inp, stats['input_mean'], stats['input_std']))
    pred = evaluate.predict(model, inp, device, cfg['train'].get('amp', 'bf16'))
    target = data.s6_to_s2p(raw)[:, :, [0, 1, 1], [0, 0, 1]]
    lo, hi = stats['target_lo'], stats['target_hi']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(len(raw)):
        for method in ('regressor', 'trf', 'lbfgsb', 'powell', 'lsrtde', 'regressor_trf', 'regressor_lbfgsb', 'regressor_powell'):
            start = time.perf_counter()
            obj = Objective(f, target[i], lo, hi, 1 if method == 'regressor' else args.budget)
            if method == 'regressor':
                obj.residual(np.clip(pred[i].astype(float), -1, 1))
            elif method.startswith('regressor_'):
                run_local(obj, [pred[i].astype(float)], args.budget, method.removeprefix('regressor_'))
            elif method in ('trf', 'lbfgsb', 'powell'):
                starts = qmc.LatinHypercube(30, seed=args.seed + i).random(args.starts) * 2 - 1
                run_local(obj, starts, max(1, args.budget // args.starts), method)
            else:
                solver = LSRTDE()
                solver.optimize(OptProblem(30, -np.ones(30), np.ones(30), obj.scalar),
                                np.random.default_rng(args.seed + i), args.budget, 4,
                                min(args.population, args.budget), args.budget + 1)
            x = obj.lo + (obj.best_z + 1) * obj.scale
            s_hat, ok, errors = metrics.reconstruct(f, x[None, :29], x[None, 29])
            true_s = data.s6_to_s2p(raw[i:i+1])
            record = {'sample': i, 'method': method, 'seed': args.seed, 'budget': args.budget,
                      'forward_calls': obj.calls, 'jacobian_calls': obj.jac_calls,
                      'seconds': round(time.perf_counter() - start, 3), 'sse': obj.best_loss,
                      'magnitude_mae': float(np.abs(np.abs(s_hat[0, :, [0, 1, 1], [0, 0, 1]]) - np.abs(target[i].T)).mean()),
                      'x': x.tolist(), 'trace': obj.trace, 'postprocess_forward_calls': 1}
            if labels is not None:
                record.update(metrics.parameter_metrics(data.m29_to_m14(labels[i:i+1]), data.m29_to_m14(x[None, :29]), q[i:i+1], x[None, 29], ok))
                record['nmae_percent'] = metrics.nmae_percent(data.targets(labels[i:i+1], q[i:i+1]), x[None, :], lo, hi, ok, norm='range')
            records.append(record)
            (out / 'results.json').write_text(json.dumps({'settings': vars(args), 'records': records}, indent=2, ensure_ascii=False), encoding='utf-8')
            print(json.dumps({k:v for k,v in record.items() if k not in ('x', 'trace')}, ensure_ascii=False), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.json').write_text(json.dumps({'settings': vars(args), 'records': records}, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
