"""Прямая оптимизация параметров по отклику — третий режим из статьи.

Помимо локального уточнения (pipeline/refine.py) в статье рассмотрен более
простой вариант: CNN даёт начальную оценку z^(0), после чего параметры
подбираются прямым минимумом невязки отклика, без LHS-выборки и без
дообучения головы:

    z* = argmin_z Huber(S_rec(z) − S_in),   Adam, 100 эпох, lr = 0.02,

где z = g(x) ∈ [-1, 1]^K — та же мин-макс нормировка, что при обучении
(data.norm_targets), а S_rec считается прямым расчётом (1)–(4) приложения
(pipeline/forward.py). Инициализация z^(0) — предсказание обученной CNN,
как в статье («using the CNN prediction as the initial estimate ẑ(0)»).

Градиент невязки по параметрам берётся аналитически: dS/dx из
forward.jacobian, поэтому шаг Adam получает точный градиент, а не
конечно-разностную аппроксимацию. Уравнение шага:

    dL/dx_k = Re Σ_m g_m · dS_m/dx_k,  g = h'(Re r) − j·h'(Im r),
    dL/dz_k = dL/dx_k · (hi_k − lo_k)/2,

где h — производная функции Хьюбера. Это ровно тот градиент, который дал бы
autograd для той же невязки, посчитанной по Re/Im компонентам.

Отличие от refine.Refinement: там шаг — ЛМ с аналитическим якобианом, а здесь
— Adam с фиксированным lr, как в статье. Поэтому числа двух режимов нельзя
сравнивать между собой как «метод лучше/хуже»: это разные оптимизаторы
(статья тоже специально оговаривает, что прямая оптимизация даёт лучший
отклик, но худшие параметры — ошибки разных параметров компенсируют друг
друга: NMAE 1.200 % против 0.377 % у refinement).

Выбор оценки вдоль траектории: по умолчанию (`select='best'`) возвращается z
с минимальной невязкой отклика за все шаги — так же, как refine выбирает
лучшую итерацию и как статья формулирует правило отбора («we select the
estimate ẑ* with the lowest reconstruction mismatch»). `select='last'`
возвращает последний итерат, воспроизводя протокол статьи буквально
(100 эпох Adam, берётся финальная точка).
"""
from __future__ import annotations

import time

import numpy as np

from . import forward as fw

ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8


def huber(t: np.ndarray, delta: float) -> np.ndarray:
    """Функция Хьюбера поэлементно (как torch.nn.HuberLoss при delta)."""
    a = np.abs(t)
    return np.where(a <= delta, 0.5 * t * t, delta * (a - 0.5 * delta))


def huber_grad(t: np.ndarray, delta: float) -> np.ndarray:
    """Производная Хьюбера: t при |t| <= delta, иначе delta·sign(t)."""
    a = np.abs(t)
    return np.where(a <= delta, t, delta * np.sign(t))


class DirectOptimization:
    """Adam по z минимизирует невязку отклика; z^(0) — предсказание CNN."""

    def __init__(self, stats: dict, lr: float = 0.02, epochs: int = 100,
                 huber_delta: float = 1.0, patience: int = 20, tol: float = 1e-12,
                 chunk: int = 32, select: str = 'best', verbose: bool = False):
        if select not in ('best', 'last'):
            raise ValueError(f"select: 'best' | 'last', получено {select!r}")
        self.f_hz = np.asarray(stats['f_hz'], dtype=np.float64)
        self.omg = fw.omega_of(self.f_hz)
        self.lo = np.asarray(stats['target_lo'], dtype=np.float64)
        self.hi = np.asarray(stats['target_hi'], dtype=np.float64)
        self.scale = (self.hi - self.lo) / 2.0  # dx/dz
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.delta = float(huber_delta)
        self.patience = int(patience)
        self.tol = float(tol)
        self.chunk = max(int(chunk), 1)
        self.select = select
        self.verbose = verbose
        self.last_info: dict = {}

    # --- преобразования и диагностика -----------------------------------
    def denorm(self, z: np.ndarray) -> np.ndarray:
        return (z + 1.0) / 2.0 * (self.hi - self.lo) + self.lo

    def mismatch(self, z: np.ndarray, S_in: np.ndarray) -> np.ndarray:
        """Σ|S_rec − S_in|² по (F, 3) для каждого примера — та же невязка, что в refine."""
        s, _, _ = fw.forward(self.denorm(np.asarray(z, dtype=np.float64)), self.omg)
        return np.sum(np.abs(s - S_in) ** 2, axis=(1, 2))

    # --- ядро: Adam на пачке примеров -----------------------------------
    def _run(self, S_in: np.ndarray, z0: np.ndarray):
        k = len(z0)
        z = np.clip(np.asarray(z0, dtype=np.float64).copy(), -1.0, 1.0)
        m = np.zeros_like(z)
        v = np.zeros_like(z)
        best_z = z.copy()
        loss0 = self.mismatch(z, S_in)
        best_loss = loss0.copy()
        since = np.zeros(k, dtype=np.int64)
        active = np.ones(k, dtype=bool)
        iters = np.zeros(k, dtype=np.int64)
        n_elem = 2 * S_in.shape[1] * S_in.shape[2]

        for step in range(1, self.epochs + 1):
            x = self.denorm(z)
            s, b, a = fw.forward(x, self.omg)
            r = s - S_in
            loss = np.sum(np.abs(r) ** 2, axis=(1, 2))

            # отбор лучшей точки траектории (невязка отклика)
            better = loss < best_loss - self.tol
            best_z[better] = z[better]
            best_loss[better] = loss[better]
            since = np.where(better, 0, since + 1)
            iters[active] = step
            active &= since <= self.patience
            if not active.any():
                break

            # аналитический градиент невязки по z
            g = (huber_grad(r.real, self.delta)
                 - 1j * huber_grad(r.imag, self.delta)) / n_elem
            j = fw.jacobian(x, self.omg, b, a)
            grad_z = np.einsum('kfnp,kfn->kp', j, g).real * self.scale[None, :]

            # Adam (torch-семантика), шаг только по активным примерам
            m = ADAM_BETA1 * m + (1.0 - ADAM_BETA1) * grad_z
            v = ADAM_BETA2 * v + (1.0 - ADAM_BETA2) * grad_z ** 2
            m_hat = m / (1.0 - ADAM_BETA1 ** step)
            v_hat = v / (1.0 - ADAM_BETA2 ** step)
            dz = self.lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)
            z_new = np.clip(z - dz, -1.0, 1.0)
            z = np.where(active[:, None], z_new, z)

        # финальная точка тоже участвует в отборе
        loss_end = self.mismatch(z, S_in)
        better = loss_end < best_loss - self.tol
        best_z[better] = z[better]
        best_loss[better] = loss_end[better]

        return (best_z if self.select == 'best' else z), iters, loss0, best_loss

    # --- публичный интерфейс --------------------------------------------
    def optimize_batch(self, S_in: np.ndarray, Z0: np.ndarray,
                       progress=None) -> np.ndarray:
        """Прямая оптимизация пачки: S_in (K,F,3), Z0 (K,30) -> Z (K,30).

        progress — необязательный колбэк progress(done, total).
        Диагностика последнего вызова — в self.last_info.
        """
        S_in = np.asarray(S_in)
        Z0 = np.asarray(Z0, dtype=np.float64)
        if S_in.shape[0] != Z0.shape[0]:
            raise ValueError(f'K не совпадает: S_in {S_in.shape[0]} vs Z0 {Z0.shape[0]}')
        n = len(Z0)
        Z = np.empty_like(Z0)
        iters = np.empty(n, dtype=np.int64)
        loss0 = np.empty(n)
        loss1 = np.empty(n)
        t0 = time.time()
        for lo in range(0, n, self.chunk):
            hi = min(lo + self.chunk, n)
            z, it, l0, l1 = self._run(S_in[lo:hi], Z0[lo:hi])
            Z[lo:hi], iters[lo:hi] = z, it
            loss0[lo:hi], loss1[lo:hi] = l0, l1
            if progress is not None:
                progress(hi, n)
            elif self.verbose:
                print(f'  direct-opt {hi}/{n}  {time.time() - t0:.0f} с', flush=True)
        self.last_info = {
            'epochs': self.epochs, 'lr': self.lr, 'patience': self.patience,
            'select': self.select, 'huber_delta': self.delta,
            'iters_mean': float(iters.mean()), 'iters_max': int(iters.max()),
            'loss_start_mean': float(loss0.mean()), 'loss_end_mean': float(loss1.mean()),
            'sec': round(time.time() - t0, 2),
        }
        return Z

    def optimize(self, s_in: np.ndarray, z0: np.ndarray) -> np.ndarray:
        """Один пример: s_in (F,3), z0 (30,) -> z (30,)."""
        return self.optimize_batch(np.asarray(s_in)[None], np.asarray(z0)[None])[0]
