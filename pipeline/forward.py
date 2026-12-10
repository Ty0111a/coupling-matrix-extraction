"""Векторизованный прямой расчёт S(M, Q) и аналитический якобиан.

Нужен для inference-time refinement: локальные выборки считаются пачками,
а шаг оптимизации использует якобиан по 30 параметрам.

Формулы совпадают с tools/case02_reference.py (раздел 4 приложения):
    A = R + U/(Q·FBW) + j(ΩU − M),  S = d²·f(A⁻¹),  d = exp(−η − jφ).
Числа сверяются с ref.forward_s в тестах пайплайна.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT))
import case02_reference as ref  # noqa: E402

POS = ref.POSITIONS
NPAR = 30
_EYE14 = np.eye(14)
_U = np.diag([1.0] * 12 + [0.0, 0.0])
_R = np.diag([0.0] * 12 + [1.0, 1.0])
_FBW = ref.BW_HZ / ref.F0_HZ


def omega_of(f_hz: np.ndarray) -> np.ndarray:
    f_hz = np.asarray(f_hz, dtype=np.float64)
    return (f_hz / ref.F0_HZ - ref.F0_HZ / f_hz) / _FBW


def _unpack(x: np.ndarray):
    """(K, 30) -> M (K,14,14) и Q (K,)."""
    k = len(x)
    m = np.zeros((k, 14, 14))
    for j, (i1, i2) in enumerate(POS):
        m[:, i1, i2] = x[:, j]
        m[:, i1, i2] = m[:, i2, i1] = x[:, j]
    return m, x[:, 29]


def forward(x: np.ndarray, omg: np.ndarray, chunk: int = 64):
    """S для K наборов параметров. Возвращает (K,F,3) комплексных, B и A."""
    x = np.asarray(x, dtype=np.float64)
    omg = np.asarray(omg, dtype=np.float64)
    k_all, f = len(x), len(omg)
    s_out = np.empty((k_all, f, 3), dtype=np.complex128)
    b_out = np.empty((k_all, f, 14, 2), dtype=np.complex128)
    a_out = np.empty((k_all, f, 14, 14), dtype=np.complex128)
    for lo in range(0, k_all, chunk):
        hi = min(lo + chunk, k_all)
        m, q = _unpack(x[lo:hi])
        a = (_R[None, None] + _U[None, None] / (q[:, None, None, None] * _FBW)
             + 1j * (omg[None, :, None, None] * _U[None, None] - m[:, None]))
        rhs = np.broadcast_to(_EYE14[:, 12:], (hi - lo, f, 14, 2))
        b = np.linalg.solve(a, rhs)
        phi = ref.PHASE_A * omg + ref.PHASE_B
        eta = ref.ETA_A * omg + ref.ETA_B
        d2 = np.exp(-2.0 * eta - 2j * phi)
        s = np.stack([1 - 2 * b[:, :, 12, 0],
                      2 * b[:, :, 13, 0],
                      1 - 2 * b[:, :, 13, 1]], axis=-1) * d2[None, :, None]
        s_out[lo:hi] = s
        b_out[lo:hi] = b
        a_out[lo:hi] = a
    return s_out, b_out, a_out


def jacobian(x: np.ndarray, omg: np.ndarray, b: np.ndarray, a: np.ndarray):
    """dS/dx, (K,F,3,30) комплексных."""
    x = np.asarray(x, dtype=np.float64)
    k_all, f = len(x), len(omg)
    ainv = np.linalg.inv(a)
    db = np.empty((k_all, f, 14, 2, NPAR), dtype=np.complex128)
    for j, (i1, i2) in enumerate(POS):
        if i1 == i2:
            db[:, :, :, :, j] = 1j * ainv[:, :, :, i1][:, :, :, None] * b[:, :, i1, :][:, :, None, :]
        else:
            db[:, :, :, :, j] = 1j * (
                ainv[:, :, :, i1][:, :, :, None] * b[:, :, i2, :][:, :, None, :]
                + ainv[:, :, :, i2][:, :, :, None] * b[:, :, i1, :][:, :, None, :])
    _, q = _unpack(x)
    db[:, :, :, :, 29] = (1.0 / (q ** 2 * _FBW))[:, None, None, None] * np.einsum(
        'kfim,kfmp->kfip', ainv[:, :, :, :12], b[:, :, :12, :])
    phi = ref.PHASE_A * omg + ref.PHASE_B
    eta = ref.ETA_A * omg + ref.ETA_B
    d2 = np.exp(-2.0 * eta - 2j * phi)
    ds = np.stack([-2 * db[:, :, 12, 0, :],
                   2 * db[:, :, 13, 0, :],
                   -2 * db[:, :, 13, 1, :]], axis=2) * d2[None, :, None, None]
    return ds
