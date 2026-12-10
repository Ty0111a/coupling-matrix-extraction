"""Чтение числового кэша и предобработка входов.

Кэш: shard_XXXX_s.npy (n, F, 6) float32, каналы ReS11, ImS11, ReS21, ImS21,
ReS22, ImS22; _m.npy (n, 29) в порядке case02_reference.POSITIONS; _q.npy (n,);
meta.json с сеткой частот в Гц.

Вход сети — отклик фильтра S0, очищенный от известных участков портов:
S = d^2 * S0, d = exp(-(ETA_A*W + ETA_B) - 1j*(PHASE_A*W + PHASE_B)).
Константы берутся из case02_reference.py; сам файл не изменяется.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import case02_reference as ref  # noqa: E402

CHANNELS = ('ReS11', 'ImS11', 'ReS21', 'ImS21', 'ReS22', 'ImS22')


def omega_of(f_hz: np.ndarray) -> np.ndarray:
    """Нормированная низкочастотная переменная W = (f/f0 - f0/f)/FBW."""
    f_hz = np.asarray(f_hz, dtype=np.float64)
    fbw = ref.BW_HZ / ref.F0_HZ
    return (f_hz / ref.F0_HZ - ref.F0_HZ / f_hz) / fbw


def deembed(S: np.ndarray, f_hz: np.ndarray, block: int = 20000) -> np.ndarray:
    """Разделить сырые 6 каналов на известный d^2 и вернуть те же 6 каналов.

    Обработка блоками: на 800k примерах полный complex128-массив занял бы
    несколько ГБ, а так пик — единицы сотен МБ.
    """
    S = np.asarray(S)
    out = np.empty(S.shape, dtype=np.float32)
    w = omega_of(f_hz)[None, :]
    d2 = np.exp(-2.0 * (ref.ETA_A * w + ref.ETA_B) - 2j * (ref.PHASE_A * w + ref.PHASE_B))
    for i in range(0, len(S), block):
        sl = slice(i, i + block)
        s11 = (S[sl, :, 0] + 1j * S[sl, :, 1]) / d2
        s21 = (S[sl, :, 2] + 1j * S[sl, :, 3]) / d2
        s22 = (S[sl, :, 4] + 1j * S[sl, :, 5]) / d2
        out[sl, :, 0], out[sl, :, 1] = s11.real, s11.imag
        out[sl, :, 2], out[sl, :, 3] = s21.real, s21.imag
        out[sl, :, 4], out[sl, :, 5] = s22.real, s22.imag
    return out


def load_split(cache_dir: Path | str, limit: int | None = None):
    """Загрузить кэш-разбиение. limit — сколько первых примеров взять."""
    cache_dir = Path(cache_dir)
    meta = json.loads((cache_dir / 'meta.json').read_text())
    f_hz = np.asarray(meta['frequencies_hz'], dtype=np.float64)
    S, M, Q, taken = [], [], [], 0
    for sp in sorted(cache_dir.glob('shard_*_s.npy')):
        n = len(np.load(sp, mmap_mode='r'))
        n = n if limit is None else min(n, limit - taken)
        if n <= 0:
            break
        S.append(np.load(sp)[:n])
        taken += n
        if meta.get('labels'):
            M.append(np.load(sp.with_name(sp.name.replace('_s.npy', '_m.npy')))[:n])
            Q.append(np.load(sp.with_name(sp.name.replace('_s.npy', '_q.npy')))[:n])
        if limit is not None and taken >= limit:
            break
    S = np.concatenate(S)
    M = np.concatenate(M) if M else None
    Q = np.concatenate(Q) if Q else None
    return f_hz, S, M, Q, meta


def input_stats(X: np.ndarray, block: int = 50000) -> tuple[np.ndarray, np.ndarray]:
    """Среднее и СКО по каждому каналу, потоково (без float64-копии всей выборки).

    На 800k прямой вызов std(axis=(0,1), dtype=float64) даёт временный массив
    ~9 ГБ; блочный расчёт держит пик на уровне ~0.6 ГБ.
    """
    x = np.asarray(X)
    n = len(x)
    ch = x.shape[-1]
    s = np.zeros(ch, dtype=np.float64)
    s2 = np.zeros(ch, dtype=np.float64)
    for i in range(0, n, block):
        b = x[i:i + block].reshape(-1, ch).astype(np.float64)
        s += b.sum(axis=0)
        s2 += (b * b).sum(axis=0)
    cnt = n * int(np.prod(x.shape[1:-1]))
    mean = s / cnt
    var = np.maximum(s2 / cnt - mean ** 2, 0.0)
    return mean.astype(np.float32), np.maximum(np.sqrt(var), 1e-6).astype(np.float32)


def targets(M: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """(n, 29) + (n,) -> (n, 30); Q — последний столбец."""
    return np.concatenate([np.asarray(M, np.float32),
                           np.asarray(Q, np.float32)[:, None]], axis=1)


def target_stats(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = T.min(axis=0).astype(np.float32)
    hi = T.max(axis=0).astype(np.float32)
    return lo, np.maximum(hi, lo + 1e-9)


def normalize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def normalize_inplace(X: np.ndarray, mean: np.ndarray, std: np.ndarray,
                      block: int = 50000) -> np.ndarray:
    """То же, что normalize, но блоками и без второй полной копии массива."""
    for i in range(0, len(X), block):
        sl = slice(i, i + block)
        X[sl] -= mean
        X[sl] /= std
    return X


def norm_targets(T: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Мин-макс в [-1, 1], как z = g(x) в статье."""
    return (2.0 * (T - lo) / (hi - lo) - 1.0).astype(np.float32)


def denorm_targets(Z: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return ((Z + 1.0) / 2.0 * (hi - lo) + lo).astype(np.float32)


def interp_weights(f_from: np.ndarray, f_to: np.ndarray):
    """Индексы и веса линейной интерполяции f_from -> f_to (сетки отсортированы)."""
    f_from = np.asarray(f_from, dtype=np.float64)
    f_to = np.asarray(f_to, dtype=np.float64)
    idx = np.clip(np.searchsorted(f_from, f_to), 1, len(f_from) - 1)
    x0, x1 = f_from[idx - 1], f_from[idx]
    w = ((f_to - x0) / (x1 - x0)).astype(np.float32)
    return idx - 1, idx, w


def resample_input(S: np.ndarray, f_from: np.ndarray, f_to: np.ndarray) -> np.ndarray:
    """Линейно интерполировать 6 каналов (Re/Im) на другую частотную сетку.

    Приложение разрешает интерполяцию S-параметров с сохранением амплитуды и
    фазы; интерполируем Re и Im по отдельности. Используется для ЭМ-набора
    (2001 точка) при подаче в модель, обученную на 256 точках.
    """
    i0, i1, w = interp_weights(f_from, f_to)
    a = S[:, i0, :]
    b = S[:, i1, :]
    return (a + (b - a) * w[None, :, None]).astype(np.float32)


def to_model_input(X: np.ndarray) -> np.ndarray:
    """(n, F, 6) -> (n, 6, F) для Conv1d."""
    return np.ascontiguousarray(np.asarray(X).transpose(0, 2, 1))


def m29_to_m14(m29: np.ndarray) -> np.ndarray:
    """(..., 29) -> (..., 14, 14) по POSITIONS приложения."""
    m29 = np.asarray(m29, dtype=np.float64)
    out = np.zeros(m29.shape[:-1] + (14, 14))
    for k, (i, j) in enumerate(ref.POSITIONS):
        out[..., i, j] = m29[..., k]
        out[..., j, i] = m29[..., k]
    return out


def s6_to_s2p(S6: np.ndarray) -> np.ndarray:
    """(..., 6) -> (..., 2, 2) комплексные; S12 = S21 (взаимный фильтр)."""
    S6 = np.asarray(S6)
    s = np.empty(S6.shape[:-1] + (2, 2), dtype=np.complex128)
    s[..., 0, 0] = S6[..., 0] + 1j * S6[..., 1]
    s[..., 1, 0] = S6[..., 2] + 1j * S6[..., 3]
    s[..., 1, 1] = S6[..., 4] + 1j * S6[..., 5]
    s[..., 0, 1] = s[..., 1, 0]
    return s
