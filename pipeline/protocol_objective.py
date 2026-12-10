"""Protocol objective: hard call budget, deadline, checkpoint and timing."""
import time
import numpy as np
from . import forward

class StopSearch(Exception):
    pass

class Objective:
    def __init__(self, frequency, target, lo, hi, budget=10000, deadline=float('inf'), on_progress=None):
        self.omega = forward.omega_of(frequency)
        self.target = np.asarray(target)
        self.lo = np.asarray(lo, dtype=float)
        self.scale = (np.asarray(hi, dtype=float) - self.lo) / 2
        if np.any(self.scale <= 0) or self.lo[-1] <= 0:
            raise ValueError('Invalid parameter bounds')
        self.budget = budget
        self.limit = budget
        self.deadline = deadline
        self.on_progress = on_progress
        self.calls = self.requests = self.cache_hits = self.jac_calls = 0
        self.forward_seconds = self.jac_seconds = 0.0
        self.best_loss = float('inf')
        self.best_z = self.last_z = self.last_res = self.last_b = self.last_a = None
        self.trace = []
        self.snapshots = {}

    def residual(self, z):
        self.requests += 1
        if time.monotonic() >= self.deadline:
            raise StopSearch('deadline')
        z = np.asarray(z, dtype=float)
        if self.last_z is not None and np.array_equal(z, self.last_z):
            self.cache_hits += 1
            return self.last_res
        if self.calls >= self.limit:
            raise StopSearch('budget')
        self.calls += 1
        x = self.lo + (z + 1) * self.scale
        t = time.monotonic()
        try:
            s, b, a = forward.forward(x[None, :], self.omega)
        finally:
            self.forward_seconds += time.monotonic() - t
        d = s[0] - self.target
        r = np.r_[d.real.ravel(), d.imag.ravel()]
        loss = float(r @ r)
        if not np.isfinite(loss):
            raise ValueError('Non-finite forward response')
        if loss < self.best_loss:
            self.best_loss, self.best_z = loss, z.copy()
        self.last_z, self.last_res, self.last_b, self.last_a = z.copy(), r, b, a
        self.trace.append([self.calls, self.best_loss])
        if self.calls in (5000, 10000):
            self.snapshots[str(self.calls)] = {'calls': self.calls, 'loss': self.best_loss, 'z': self.best_z.tolist()}
        if self.on_progress and (self.calls % 100 == 0 or self.calls in (5000, 10000)):
            self.on_progress(self)
        return r

    def jacobian(self, z):
        self.residual(z)
        if time.monotonic() >= self.deadline:
            raise StopSearch('deadline')
        x = self.lo + (z + 1) * self.scale
        self.jac_calls += 1
        t = time.monotonic()
        try:
            j = forward.jacobian(x[None, :], self.omega, self.last_b, self.last_a)[0] * self.scale
        finally:
            self.jac_seconds += time.monotonic() - t
        return np.concatenate([j.real.reshape(-1, 30), j.imag.reshape(-1, 30)])

    def scalar(self, z):
        r = self.residual(z)
        return float(r @ r)

    def value_grad(self, z):
        r = self.residual(z)
        return float(r @ r), 2 * self.jacobian(z).T @ r
