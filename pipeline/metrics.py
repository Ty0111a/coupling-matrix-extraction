"""Метрики пайплайна. Считаются функциями case02_reference.py (не дублируются).

R² и magnitude MAE — раздел 6 приложения (ref.response_metrics).
MAE по четырём группам M и ошибка Q — раздел 5.2 (ref.parameter_metrics),
согласование знаков J из 2^12 вариантов выполняется внутри ref.matrix_group_errors.
NMAE — как в статье: |dz| нормируется на полуширину диапазона параметра.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import case02_reference as ref  # noqa: E402

from . import data  # noqa: E402


def reconstruct(f_hz: np.ndarray, m29: np.ndarray, q: np.ndarray):
    """Восстановить S по предсказанным M и Q через ref.forward_s.

    Возвращает (S_pred (n, F, 2, 2), ok_mask, errors).
    """
    n = len(m29)
    M = data.m29_to_m14(m29)
    S = np.empty((n, len(f_hz), 2, 2), dtype=np.complex128)
    ok = np.zeros(n, dtype=bool)
    errors = []
    for i in range(n):
        try:
            S[i] = ref.forward_s(f_hz, M[i], float(q[i]))
            ok[i] = True
        except Exception as exc:  # NaN/Inf, Q <= 0, битая матрица
            errors.append(f'{i}: {type(exc).__name__}: {exc}')
    return S, ok, errors


def response_metrics(S_true: np.ndarray, S_pred: np.ndarray, ok: np.ndarray) -> dict:
    """R² и magnitude MAE по успешным примерам (раздел 6)."""
    if ok.sum() == 0:
        return {'r2': None, 'magnitude_mae': None, 'n_ok': 0}
    out = ref.response_metrics(S_true[ok], S_pred[ok])
    out['n_ok'] = int(ok.sum())
    return out


def parameter_metrics(M_true: np.ndarray, M_pred: np.ndarray,
                      Q_true: np.ndarray, Q_pred: np.ndarray, ok: np.ndarray) -> dict:
    """Групповые MAE и q_mape_percent по успешным примерам (раздел 5.2)."""
    if ok.sum() == 0:
        return {}
    return ref.parameter_metrics(M_true[ok], M_pred[ok], Q_true[ok], Q_pred[ok])


def nmae_percent(m_true: np.ndarray, m_pred: np.ndarray, lo: np.ndarray,
                 hi: np.ndarray, ok: np.ndarray, norm: str = 'range') -> float | None:
    """NMAE по всем 30 параметрам, %.

    norm='range' — нормировка на диапазон параметра (hi - lo), как в статье
    (sampling range). norm='half' — на полуширину, т.е. ровно в 2 раза больше.
    """
    if ok.sum() == 0:
        return None
    span = np.maximum(hi - lo, 1e-12)
    scale = span if norm == 'range' else span / 2.0
    err = np.abs(m_pred[ok] - m_true[ok])
    return float(100.0 * np.mean(err / scale[None, :]))


def nmae_per_object(m_true: np.ndarray, m_pred: np.ndarray, lo: np.ndarray,
                    hi: np.ndarray, ok: np.ndarray, norm: str = 'range') -> np.ndarray:
    """NMAE по каждому объекту, % (форма (n,)); нормировка как в nmae_percent."""
    m_true = np.asarray(m_true)
    m_pred = np.asarray(m_pred)
    ok = np.asarray(ok, dtype=bool)
    span = np.maximum(np.asarray(hi) - np.asarray(lo), 1e-12)
    scale = span if norm == 'range' else span / 2.0
    out = np.full(len(m_pred), np.nan)
    out[ok] = 100.0 * np.mean(np.abs(m_pred[ok] - m_true[ok]) / scale[None, :], axis=1)
    return out


def groupwise_nmae_percent(T_true: np.ndarray, T_pred: np.ndarray, lo: np.ndarray,
                           hi: np.ndarray, ok: np.ndarray) -> dict:
    """NMAE по группам параметров, % (нормировка на диапазон, как в статье).

    T — векторы (n, 30) в порядке 29 элементов M + Q.
    """
    if ok.sum() == 0:
        return {}
    span = np.maximum(hi - lo, 1e-12)
    err = np.abs(T_pred[ok] - T_true[ok]) / span[None, :]
    out = {}
    start = 0
    for name, positions in ref.GROUPS.items():
        n = len(positions)
        out[name] = float(100.0 * np.mean(err[:, start:start + n]))
        start += n
    out['mean'] = float(100.0 * np.mean(err[:, :29]))
    out['q'] = float(100.0 * np.mean(err[:, 29]))
    return out


def phase_mae_deg(S_true: np.ndarray, S_pred: np.ndarray, ok: np.ndarray) -> float | None:
    """Круговая ошибка фазы (градусы), как circular phase MAE в статье.

    Δφ = ∠(Ŝ · S*), берётся главная ветвь; усреднение по S11, S21, S22 и частотам.
    """
    if ok.sum() == 0:
        return None
    sel = ([0, 1, 1], [0, 0, 1])
    t = S_true[ok][..., sel[0], sel[1]]
    p = S_pred[ok][..., sel[0], sel[1]]
    d = np.angle(t * np.conj(p))
    return float(np.degrees(np.mean(np.abs(d))))


def complex_sse(S_true: np.ndarray, S_pred: np.ndarray) -> np.ndarray:
    """Суммарная квадратичная ошибка по S11, S21, S22 для ранжирования примеров."""
    t = S_true[..., [0, 1, 1], [0, 0, 1]]
    p = S_pred[..., [0, 1, 1], [0, 0, 1]]
    return np.sum(np.abs(p - t) ** 2, axis=(1, 2))
