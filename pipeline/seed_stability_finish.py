"""Rerun unfinished seed jobs, retain all attempts, and build a combined report."""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from .protocol_worker import atomic_json
from .seed_stability_series import ROOT, sha


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=12, choices=range(1, 21))
    a = p.parse_args()
    previous, out = a.previous.resolve(), a.out.resolve()
    manifest = json.loads((previous / 'manifest.json').read_text(encoding='utf-8'))
    old = json.loads((Path(manifest['previous']) / 'manifest.json').read_text(encoding='utf-8'))
    if sha(ROOT / 'pipeline/protocol_worker.py') != manifest['worker_sha256']:
        raise ValueError('Worker differs from original run')
    for name in ('pipeline\\forward.py', 'pipeline\\protocol_objective.py', 'optimizers\\LSRTDE.py'):
        if sha(ROOT / name) != old['source_hashes'][name]:
            raise ValueError(f'Numerical code changed: {name}')
    for name, digest in manifest['artifacts'].items():
        if sha(Path(old['run']) / name) != digest:
            raise ValueError(f'Model artifact changed: {name}')
    for item in manifest['selection']:
        if sha(item['file']) != item['sha256']:
            raise ValueError(f'Input changed: {item["file"]}')
    entries = []
    for path in sorted((previous / 'jobs').glob('*.json')):
        if path.name.endswith('.task.json'):
            continue
        record = json.loads(path.read_text(encoding='utf-8'))
        entries.append((path, record))
    if len(entries) != manifest['expected_jobs']:
        raise ValueError(f'Expected {manifest["expected_jobs"]} original job records, got {len(entries)}')
    pending = [(p, x) for p, x in entries if x.get('status') != 'completed']
    if not pending or any(x.get('status') not in ('timeout', 'not_started') for _, x in pending):
        raise ValueError('Unexpected statuses; inspect before rerunning')
    out.mkdir(parents=True, exist_ok=False)
    attempts = out / 'attempts'
    attempts.mkdir()
    start = time.monotonic()
    start_utc = now()
    plan = {'started_utc': start_utc, 'previous': str(previous), 'previous_manifest_sha256': sha(previous / 'manifest.json'),
            'worker_sha256': manifest['worker_sha256'], 'cli_sha256': sha(ROOT / 'pipeline/protocol_worker_cli.py'),
            'workers': a.workers, 'pending': [{'original': str(p), 'original_sha256': sha(p), 'status': x['status']} for p, x in pending]}
    atomic_json(out / 'resume_manifest.json', plan)
    tasks = []
    for original, x in pending:
        job = dict(x['job'])
        job.update(log=str(attempts / original.name), deadline=1e100)
        task = attempts / (original.stem + '.task.json')
        atomic_json(task, job)
        tasks.append((original, task, job))
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUTF8='1')
    active = []
    failed = []
    with (out / 'controller.jsonl').open('a', encoding='utf-8', buffering=1) as log:
        def event(kind, **fields):
            log.write(json.dumps({'event': kind, 'utc': now(), 'elapsed_seconds': time.monotonic()-start, **fields}, ensure_ascii=False) + '\n')
        event('series_started', planned=len(tasks))
        while tasks or active:
            while tasks and len(active) < a.workers:
                original, task, job = tasks.pop(0)
                stream = open(str(task) + '.console.log', 'w', encoding='utf-8')
                child = subprocess.Popen([sys.executable, '-m', 'pipeline.protocol_worker_cli', str(task)], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                active.append((child, stream, original, job))
                event('started', pid=child.pid, original=str(original), task=str(task))
            for entry in active[:]:
                child, stream, original, job = entry
                code = child.poll()
                if code is None:
                    continue
                stream.close()
                active.remove(entry)
                try:
                    result = json.loads(Path(job['log']).read_text(encoding='utf-8'))
                    status = result.get('status')
                except (OSError, ValueError):
                    status = 'unreadable'
                event('finished', pid=child.pid, code=code, status=status, log=job['log'])
                if code != 0 or status != 'completed':
                    failed.append({'log': job['log'], 'status': status, 'code': code})
            time.sleep(.2)
        event('series_finished', failed=failed)
    if failed:
        atomic_json(out / 'series.json', {'started_utc': start_utc, 'finished_utc': now(), 'elapsed_seconds': time.monotonic()-start, 'failed': failed})
        raise RuntimeError(f'{len(failed)} resumed jobs did not complete')
    combined = out / 'combined'
    (combined / 'jobs').mkdir(parents=True)
    atomic_json(combined / 'manifest.json', manifest)
    provenance = []
    for original, old_record in entries:
        source = original if old_record['status'] == 'completed' else attempts / original.name
        result = json.loads(source.read_text(encoding='utf-8'))
        if result.get('status') != 'completed':
            raise ValueError(f'Not complete: {source}')
        for key in ('dataset', 'group', 'file', 'seed', 'method', 'run'):
            if result['job'][key] != old_record['job'][key]:
                raise ValueError(f'Job identity mismatch: {source} {key}')
        checkpoints = {}
        for budget, snapshot in old_record.get('snapshots', {}).items():
            if budget in result.get('snapshots', {}) and 'loss' in snapshot:
                x, y = snapshot['loss'], result['snapshots'][budget]['loss']
                checkpoints[budget] = {'old_loss': x, 'new_loss': y, 'close': bool(np.isclose(x, y, rtol=1e-8, atol=1e-12))}
        shutil.copy2(source, combined / 'jobs' / original.name)
        provenance.append({'original': str(original), 'selected': str(source), 'sha256': sha(source), 'old_status': old_record['status'], 'checkpoint_comparison': checkpoints})
    atomic_json(combined / 'provenance.json', provenance)
    report = subprocess.run([sys.executable, '-m', 'pipeline.seed_stability_report', str(combined)], cwd=ROOT, env=env)
    summary = {'started_utc': start_utc, 'finished_utc': now(), 'elapsed_seconds': time.monotonic()-start,
               'planned': len(pending), 'failed': failed, 'report_exit': report.returncode,
               'checkpoint_mismatches': [x for x in provenance if any(not c['close'] for c in x['checkpoint_comparison'].values())]}
    atomic_json(out / 'series.json', summary)
    if report.returncode:
        raise RuntimeError('Combined report failed')


if __name__ == '__main__':
    main()
