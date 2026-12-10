"""One protocol optimization job; imported by the series controller."""
import hashlib
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import qmc
from optimizers.LSRTDE import LSRTDE, OptProblem
from . import data, evaluate, metrics
from .protocol_objective import Objective, StopSearch


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    for attempt in range(100):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.05)


def stable_seed(dataset, sample, seed):
    payload = f'{dataset}\0{sample}\0{seed}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')


def evaluate_point(z, lo, scale, frequency, observed, labels):
    x = lo + (np.asarray(z, dtype=float) + 1) * scale
    pred, ok, errors = metrics.reconstruct(frequency, x[None, :29], x[None, 29])
    if not ok[0]:
        raise ValueError(str(errors))
    truth = data.s6_to_s2p(observed[None])
    ds = pred[0, :, [0, 1, 1], [0, 0, 1]].T - truth[0, :, [0, 1, 1], [0, 0, 1]].T
    pt = truth[0, :, [0, 1, 1], [0, 0, 1]].T
    pp = ds + pt
    channels = {}
    for i, name in enumerate(('s11', 's21', 's22')):
        channels[name] = {'complex_rmse': float(np.sqrt(np.mean(np.abs(ds[:, i])**2))),
                          'magnitude_mae': float(np.mean(np.abs(np.abs(pp[:, i])-np.abs(pt[:, i])))),
                          'phase_mae_deg': float(np.degrees(np.mean(np.abs(np.angle(pp[:, i]*np.conj(pt[:, i]))))))}
    result = {'x': x.tolist(), 'complex_rmse': float(np.sqrt(np.mean(np.abs(ds)**2))),
              'magnitude_mae': float(np.mean(np.abs(np.abs(pp)-np.abs(pt)))),
              'phase_mae_deg': float(np.degrees(np.mean(np.abs(np.angle(pp*np.conj(pt)))))),
              'channels': channels,
              'boundary_fraction': float(np.mean(np.abs(np.asarray(z)) >= 1-1e-8)),
              'predicted_s6': np.stack([pred[0,:,0,0].real, pred[0,:,0,0].imag,
                                        pred[0,:,1,0].real, pred[0,:,1,0].imag,
                                        pred[0,:,1,1].real, pred[0,:,1,1].imag],axis=-1).tolist()}
    if labels is not None:
        m, q = labels
        true = np.r_[m, q]
        delta = x - true
        result['signed_errors'] = delta.tolist()
        result['absolute_errors'] = np.abs(delta).tolist()
        result['nmae_percent'] = float(100*np.mean(np.abs(delta)/(2*scale)))
        result['q_delta'] = float(delta[-1])
        result['q_absolute'] = float(abs(delta[-1]))
        result['q_mape_percent'] = float(100*abs(delta[-1])/q)
        result['groups'] = metrics.parameter_metrics(data.m29_to_m14(m[None]), data.m29_to_m14(x[None,:29]),
                                                     np.array([q]), x[None,29], np.array([True]))
    return result


def run_job(job):
    # Thread counts are set in the controller before child processes start.
    from tools.build_cache import parse_file
    started = time.monotonic()
    stamp = datetime.now(timezone.utc).isoformat()
    path = Path(job['file'])
    record = {'job': job, 'started_utc': stamp, 'status': 'running', 'snapshots': {}, 'trace': []}
    log = Path(job['log'])
    atomic_json(log, record)
    obj = None
    optimization_started = None
    try:
        raw, freq, _, _, _ = parse_file((str(path), False))
        target = data.s6_to_s2p(raw[None])[0, :, [0, 1, 1], [0, 0, 1]].T
        t = time.monotonic()
        cfg, stats, model, device = evaluate.load_run(Path(job['run']))
        fm = stats['f_hz']
        if fm[0] < freq[0]-1e-3 or fm[-1] > freq[-1]+1e-3:
            raise ValueError('Input does not cover model frequency grid')
        s = raw[None] if len(freq)==len(fm) and np.allclose(freq, fm, rtol=0, atol=1e-3) else data.resample_input(raw[None], freq, fm)
        inp = data.deembed(s, fm) if cfg['data'].get('deembed', True) else s
        inp = data.to_model_input(data.normalize(inp, stats['input_mean'], stats['input_std']))
        prediction = evaluate.predict(model, inp, device, cfg['train'].get('amp', 'bf16'))[0].astype(float)
        record['inference_seconds'] = time.monotonic()-t
        record['prediction_raw_z'] = prediction.tolist()
        record['prediction_projected_z'] = np.clip(prediction, -1, 1).tolist()
        lo, hi = stats['target_lo'].astype(float), stats['target_hi'].astype(float)
        scale = (hi-lo)/2
        derived = stable_seed(job['dataset'], path.name, job['seed'])
        record['derived_seed'] = derived
        def progress(o):
            record.update({'calls':o.calls, 'requests':o.requests, 'cache_hits':o.cache_hits,
                           'jacobian_calls':o.jac_calls, 'trace':o.trace, 'snapshots':o.snapshots,
                           'best_z':None if o.best_z is None else o.best_z.tolist()})
            atomic_json(log, record)
        obj = Objective(freq, target, lo, hi, 10000, job['deadline'], progress)
        t = time.monotonic()
        optimization_started = t
        method = job['method']
        if method == 'regressor':
            record['snapshots'] = {str(b): {'z':prediction.tolist(), 'calls':0} for b in (5000,10000)}
        elif method == 'lsrtde':
            solver = LSRTDE()
            try:
                solver.optimize(OptProblem(30,-np.ones(30),np.ones(30),obj.scalar),
                                np.random.default_rng(derived),10000,4,200,10001)
            except StopSearch as exc:
                if str(exc) != 'budget':
                    raise
        else:
            starts = [np.clip(prediction,-1,1)] if method.startswith('regressor_') else qmc.LatinHypercube(30,seed=derived).random(16)*2-1
            local = method.removeprefix('regressor_')
            for z in starts:
                obj.limit = min(10000, obj.calls + (10000 if method.startswith('regressor_') else 625))
                try:
                    if local == 'trf':
                        least_squares(obj.residual,z,jac=obj.jacobian,method='trf',bounds=(-1,1),
                                      ftol=1e-10,xtol=1e-10,gtol=1e-10,max_nfev=10000)
                    else:
                        minimize(obj.value_grad,z,method='L-BFGS-B',jac=True,bounds=[(-1,1)]*30,
                                 options={'ftol':1e-12,'gtol':1e-8,'maxls':30,'maxiter':10000})
                except StopSearch as exc:
                    if str(exc) == 'deadline':
                        raise
        record['optimization_seconds'] = time.monotonic()-t
        if method != 'regressor':
            progress(obj)
            for b in (5000,10000):
                if str(b) not in obj.snapshots and obj.best_z is not None:
                    obj.snapshots[str(b)] = {'calls':obj.calls,'loss':obj.best_loss,'z':obj.best_z.tolist(),'early_stop':True}
            record['snapshots'] = obj.snapshots
        # Only now read labels, never during the optimization.
        t = time.monotonic()
        labels = None
        if job['dataset'] == 'synthetic':
            _, _, m, q, _ = parse_file((str(path), True))
            if m is None or q is None:
                raise ValueError('Synthetic labels missing')
            labels = (m,q)
        for snapshot in record['snapshots'].values():
            snapshot['metrics'] = evaluate_point(snapshot['z'],lo,scale,freq,raw,labels)
        record['postprocess_forward_calls'] = len(record['snapshots'])
        record['evaluation_seconds'] = time.monotonic()-t
        record['status'] = 'completed'
    except StopSearch:
        if optimization_started is not None:
            record['optimization_seconds'] = time.monotonic() - optimization_started
        record['status'] = 'timeout'
        if obj is not None:
            progress(obj)
            # A reached checkpoint remains usable even if the later search timed out.
            if obj.snapshots:
                t = time.monotonic()
                try:
                    labels = None
                    if job['dataset'] == 'synthetic':
                        _, _, m, q, _ = parse_file((str(path), True))
                        if m is None or q is None:
                            raise ValueError('Synthetic labels missing')
                        labels = (m,q)
                    for snapshot in obj.snapshots.values():
                        snapshot['metrics'] = evaluate_point(snapshot['z'],lo,scale,freq,raw,labels)
                    record['snapshots'] = obj.snapshots
                    record['postprocess_forward_calls'] = len(obj.snapshots)
                except Exception as exc:
                    record['checkpoint_error'] = f'{type(exc).__name__}: {exc}'
                record['evaluation_seconds'] = time.monotonic()-t
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = f'{type(exc).__name__}: {exc}'
        record['traceback'] = traceback.format_exc()
    finally:
        if obj is not None:
            record.update({'forward_seconds':obj.forward_seconds,'jacobian_seconds':obj.jac_seconds,
                           'forward_calls':obj.calls,'requests':obj.requests,'cache_hits':obj.cache_hits,
                           'jacobian_calls':obj.jac_calls})
        record['elapsed_seconds'] = time.monotonic()-started
        record['finished_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(log, record)
    return str(log)
