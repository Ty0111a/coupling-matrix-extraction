"""Физическая часть потерь: дифференцируемый прямой расчёт S(M, Q) на torch.

Формулы совпадают с tools/case02_reference.forward_s (раздел 4 приложения) и
pipeline/forward.py:

    A = R + U/(Q·FBW) + j(ΩU − M),   S = f(A⁻¹)·d²,
    d = exp(−(η_a·Ω + η_b) − j(φ_a·Ω + φ_b)).

Здесь расчёт идёт на torch и дифференцируем по M и Q, поэтому невязку
‖S(M, Q) − S_вход‖² можно использовать как функцию потерь (PIDNN, Sallam &
Attiya, Sci. Rep. 16:17192, 2026): сеть предсказывает M и Q, а прямой расчёт
по ним сравнивается с откликом из входа. Метки M, Q для такой потери не нужны.

Вход PhysicsLoss — нормированные параметры z ∈ [-1, 1] и стандартизованный
вход сети x (B, 6, F). Восстановление S считается по z, целевой отклик — по x
(стандартизация отменяется), поэтому потерю можно подмешать к обычной
регрессии на метки или обучать только на ней.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import case02_reference as ref  # noqa: E402

NF = 14                                  # порядок матрицы: 12 резонаторов + 2 порта
FBW = ref.BW_HZ / ref.F0_HZ
POSITIONS = tuple(ref.POSITIONS)         # 29 независимых элементов M
KINDS = ('complex', 'mag', 'both')


def omega_np(f_hz: np.ndarray) -> np.ndarray:
    """Нормированная расстройка Ω = (f/f0 − f0/f)/FBW."""
    f_hz = np.asarray(f_hz, dtype=np.float64)
    return (f_hz / ref.F0_HZ - ref.F0_HZ / f_hz) / FBW


def _port_loads() -> tuple[torch.Tensor, torch.Tensor]:
    """Матрицы R (нагрузки портов) и U (резонаторы), как в эталоне."""
    u = torch.zeros(NF, NF)
    u[range(12), range(12)] = 1.0
    r = torch.zeros(NF, NF)
    r[12, 12] = r[13, 13] = 1.0
    return r, u


class PhysicsS(nn.Module):
    """(M29, Q) -> S11, S21, S22 для сетки частот; всё дифференцируемо.

    Аргументы:
        f_hz    — частоты в Гц (форма (F,));
        deembed — считать S уже без известных участков портов (как вход сети
                  при data.deembed: true). Если False, на S домножается d²;
        chunk   — сколько примеров считать за раз (память: A имеет вид
                  (chunk, F, 14, 14) complex64).
    """

    def __init__(self, f_hz: np.ndarray, deembed: bool = True, chunk: int = 32):
        super().__init__()
        omg = omega_np(f_hz)
        self.register_buffer('omega', torch.as_tensor(omg, dtype=torch.float32))
        r, u = _port_loads()
        self.register_buffer('r', r)
        self.register_buffer('u', u)
        idx = torch.tensor(POSITIONS, dtype=torch.long)
        self.register_buffer('pos_i', idx[:, 0])
        self.register_buffer('pos_j', idx[:, 1])
        eta = ref.ETA_A * omg + ref.ETA_B
        phi = ref.PHASE_A * omg + ref.PHASE_B
        d2 = np.exp(-2.0 * eta - 2j * phi)
        self.register_buffer(
            'd2',
            torch.complex(torch.as_tensor(d2.real, dtype=torch.float32),
                          torch.as_tensor(d2.imag, dtype=torch.float32)).reshape(-1, 1))
        self.deembed = bool(deembed)
        self.chunk = max(int(chunk), 1)

    def forward(self, m29: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """m29 (B, 29), q (B,) -> (B, F, 3) complex64: [S11, S21, S22]."""
        m29 = m29.to(torch.float32)
        q = q.to(torch.float32).clamp_min(1e-6)
        outs = []
        for lo in range(0, m29.shape[0], self.chunk):
            m = m29[lo:lo + self.chunk]
            qq = q[lo:lo + self.chunk]
            k = m.shape[0]
            mm = torch.zeros(k, NF, NF, dtype=m.dtype, device=m.device)
            mm[:, self.pos_i, self.pos_j] = m
            mm[:, self.pos_j, self.pos_i] = m
            a = (self.r.to(mm.dtype)[None, None]
                 + self.u.to(mm.dtype)[None, None] / (qq[:, None, None, None] * FBW)
                 + 1j * (self.omega[None, :, None, None] * self.u.to(mm.dtype)[None, None]
                         - mm[:, None]))
            rhs = torch.zeros(k, a.shape[1], NF, 2, dtype=a.dtype, device=a.device)
            rhs[:, :, 12, 0] = 1.0
            rhs[:, :, 13, 1] = 1.0
            b = torch.linalg.solve(a, rhs)
            s11 = 1.0 - 2.0 * b[:, :, 12, 0]
            s21 = 2.0 * b[:, :, 13, 0]
            s22 = 1.0 - 2.0 * b[:, :, 13, 1]
            s = torch.stack([s11, s21, s22], dim=-1)
            if not self.deembed:
                s = s * self.d2[None]
            outs.append(s)
        return torch.cat(outs, dim=0)


class PhysicsLoss(nn.Module):
    """Невязка отклика: S(предсказанные M, Q) против S из входа сети.

    Режимы (kind):
        'complex' — ‖S − S_вход‖² по Re/Im (сильнее всего: фаза тоже);
        'mag'     — ‖|S| − |S_вход|‖², как в статье (только модули);
        'both'    — сумма обоих.

    Буферы mean/std/lo/hi — статистики из stats.npz: по ним отменяется
    стандартизация входа и нормировка предсказаний.
    """

    def __init__(self, f_hz: np.ndarray, input_mean, input_std, target_lo, target_hi,
                 deembed: bool = True, kind: str = 'complex', chunk: int = 32):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f'Неизвестный вид физической потери {kind!r}; есть: {KINDS}')
        self.s = PhysicsS(f_hz, deembed=deembed, chunk=chunk)
        self.kind = kind
        self.register_buffer('mean', torch.as_tensor(input_mean, dtype=torch.float32))
        self.register_buffer('std', torch.as_tensor(input_std, dtype=torch.float32))
        self.register_buffer('lo', torch.as_tensor(target_lo, dtype=torch.float32))
        self.register_buffer('hi', torch.as_tensor(target_hi, dtype=torch.float32))

    def forward(self, z_pred: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """z_pred (B, 30) в [-1, 1], x (B, 6, F) стандартизован -> скаляр."""
        z = z_pred.to(torch.float32)
        xp = x.to(torch.float32).permute(0, 2, 1)          # (B, F, 6)
        s_in = xp * self.std + self.mean                   # отмена стандартизации
        target = torch.stack([
            torch.complex(s_in[..., 0], s_in[..., 1]),     # S11
            torch.complex(s_in[..., 2], s_in[..., 3]),     # S21
            torch.complex(s_in[..., 4], s_in[..., 5]),     # S22
        ], dim=-1)
        p = (z + 1.0) / 2.0 * (self.hi - self.lo) + self.lo
        s_pred = self.s(p[:, :29], p[:, 29])
        if self.kind == 'mag':
            d = s_pred.abs() - target.abs()
            return (d * d).mean()
        dc = s_pred - target
        loss = (dc.real ** 2 + dc.imag ** 2).mean()
        if self.kind == 'both':
            d = s_pred.abs() - target.abs()
            loss = loss + (d * d).mean()
        return loss


def self_check(trials: int = 5) -> int:
    """Сверить PhysicsS с эталонным ref.forward_s (нужен torch).

    Запуск: .venv/bin/python -m pipeline.physics --self-check
    Расхождение должно быть на уровне float32 (~1e-6): формула в physics.py
    повторяет раздел 4 приложения, но считается дифференцируемо.
    """
    rng = np.random.default_rng(0)
    f_hz = np.linspace(12.628e9, 12.833e9, 256)
    phys = PhysicsS(f_hz, deembed=True)
    phys_raw = PhysicsS(f_hz, deembed=False)
    omg = omega_np(f_hz)
    d2 = np.exp(-2.0 * (ref.ETA_A * omg + ref.ETA_B) - 2j * (ref.PHASE_A * omg + ref.PHASE_B))
    worst = 0.0
    for _ in range(trials):
        m29 = rng.uniform(-0.6, 0.6, len(POSITIONS))
        m29[0] = rng.uniform(0.8, 1.4)
        q = rng.uniform(200.0, 3000.0)
        m14 = np.zeros((NF, NF))
        for k, (i, j) in enumerate(POSITIONS):
            m14[i, j] = m14[j, i] = m29[k]
        s_ref = ref.forward_s(f_hz, m14, q)[:, [0, 1, 1], [0, 0, 1]]
        with torch.no_grad():
            m_t = torch.as_tensor(m29, dtype=torch.float32)[None]
            q_t = torch.as_tensor([q], dtype=torch.float32)
            s_t = phys(m_t, q_t)[0].numpy()
            s_raw = phys_raw(m_t, q_t)[0].numpy()
        err = max(np.abs(s_t - s_ref / d2[:, None]).max(),
                  np.abs(s_raw - s_ref).max())
        worst = max(worst, err)
        print(f'  проба: max|dS| = {err:.2e}')
    ok = worst < 1e-4
    print(f'{"OK" if ok else "FAIL"}: худшее расхождение с ref.forward_s = {worst:.2e}')
    return 0 if ok else 1


if __name__ == '__main__':
    import argparse

    ap = argparse.ArgumentParser(description='Проверка физического прямого расчёта')
    ap.add_argument('--self-check', action='store_true', help='сверить с ref.forward_s')
    ap.add_argument('--trials', type=int, default=5)
    args = ap.parse_args()
    if args.self_check:
        sys.exit(self_check(args.trials))
    ap.print_help()

