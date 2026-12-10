"""Невязка отклика в пространстве z ∈ [-1,1]^30 и её производные.

Единственная реализация «посчитать S(z) и dS/dz» для всего репозитория:

* библиотечный путь (`fit_*` стенда, `run_inference.py`) — методы
  ``s``/``resvec``/``jacmat``/``fg``/``mismatch``;
* бюджетный слой (`protocol_objective.Objective`) — методы ``s_of``/``j_of``,
  которые считают сигналы и якобиан раздельно, чтобы вызывающий код мог вести
  раздельный счёт прямых расчётов и якобианов.

Кэши разные намеренно: у библиотечного пути scipy зовёт fun и jac на одной и
той же точке и ожидает один forward на пару, у бюджетного — forward и якобиан
учитываются отдельно. Совмещать их нельзя, не изменив счётчики прогонов.
"""
import numpy as np

from . import forward as fw


class Problem:
    """SSE невязки S11/S21/S22 и аналитические производные по z."""

    def __init__(self, f_hz: np.ndarray, lo: np.ndarray, hi: np.ndarray):
        self.f_hz = np.asarray(f_hz, dtype=np.float64)
        self.omg = fw.omega_of(self.f_hz)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.scale = (self.hi - self.lo) / 2.0          # dx/dz
        self.cache = None                                # (z, s, j) — библиотечный путь
        self.signals = None                              # (z, s, b, a, j) — бюджетный слой

    def denorm(self, z: np.ndarray) -> np.ndarray:
        return (z + 1.0) / 2.0 * (self.hi - self.lo) + self.lo

    # --- библиотечный путь -------------------------------------------------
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

    # --- бюджетный слой ----------------------------------------------------
    def s_of(self, z: np.ndarray) -> np.ndarray:
        """S(z) одним forward; сигналы и b/a запоминаются для якобиана."""
        z = np.asarray(z, dtype=np.float64)
        c = self.signals
        if c is not None and np.array_equal(c[0], z):
            return c[1]
        x = self.denorm(z)[None]
        s, b, a = fw.forward(x, self.omg)
        self.signals = (z.copy(), s[0], b, a, None)
        return s[0]

    def j_of(self, z: np.ndarray) -> np.ndarray:
        """dS/dx по z; forward повторно не считается, если его уже сделал s_of."""
        z = np.asarray(z, dtype=np.float64)
        c = self.signals
        if c is not None and np.array_equal(c[0], z):
            if c[4] is not None:
                return c[4]
            j = fw.jacobian(self.denorm(z)[None], self.omg, c[2], c[3])[0]
            self.signals = (c[0], c[1], c[2], c[3], j)
            return j
        self.s_of(z)
        return self.j_of(z)
