#!/usr/bin/env python3
"""Проверка кэша: S из кэша против S, посчитанных по эталонным M и Q.

Если кэш корректен, R² ≈ 1 (остаток — float32 в исходных файлах).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import case02_reference as ref


def load_split(cache_dir):
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / 'meta.json').read_text())
    f = np.asarray(meta['frequencies_hz'], dtype=float)
    shards = sorted(cache_dir.glob('shard_*_s.npy'))
    S = np.concatenate([np.load(p) for p in shards])
    M = np.concatenate([np.load(p.with_name(p.name.replace('_s.npy', '_m.npy')))
                        for p in shards])
    Q = np.concatenate([np.load(p.with_name(p.name.replace('_s.npy', '_q.npy')))
                        for p in shards])
    return f, S, M, Q, meta


def to_s2p(S):
    """(N, F, 6) -> (N, F, 2, 2) комплексный."""
    s = np.empty((S.shape[0], S.shape[1], 2, 2), dtype=np.complex128)
    s[..., 0, 0] = S[..., 0] + 1j * S[..., 1]
    s[..., 1, 0] = S[..., 2] + 1j * S[..., 3]
    s[..., 1, 1] = S[..., 4] + 1j * S[..., 5]
    s[..., 0, 1] = s[..., 1, 0]
    return s


def build_m(m29):
    m = np.zeros((14, 14))
    for value, (i, j) in zip(m29, ref.POSITIONS):
        m[i, j] = m[j, i] = float(value)
    return m


def main():
    cache_dir = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    f, S, M, Q, meta = load_split(cache_dir)
    print(f'{cache_dir}: s={S.shape} m={M.shape} q={Q.shape} '
          f'f={len(f)} точек, labels={meta["labels"]}')

    idx = np.linspace(0, len(S) - 1, min(n, len(S))).astype(int)
    s_true = to_s2p(S[idx])
    s_pred = np.stack([ref.forward_s(f, build_m(M[i]), float(Q[i])) for i in idx])
    print('  метрики по эталонным M и Q:', ref.response_metrics(s_true, s_pred))
    print(f'  max|dS| = {np.abs(s_pred - s_true).max():.2e}')


if __name__ == '__main__':
    main()
