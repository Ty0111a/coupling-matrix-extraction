"""Бюджетный слой поверх невязки: жёсткий лимит вызовов, дедлайн, срезы, время.

Математика (S(z) и dS/dz) живёт в `pipeline/problem.py`; здесь только учёт:
сколько прямых расчётов и якобианов сделано, сколько времени заняло, где лучшая
точка и что попало в срез на 5000/10000 вызовов.
"""
import time

import numpy as np

from .problem import Problem


class StopSearch(Exception):
    pass


class Objective:
    def __init__(self, frequency, target, lo, hi, budget=10000, deadline=float('inf'), on_progress=None):
        self.prob = Problem(frequency, lo, hi)
        self.target = np.asarray(target)
        self.lo = self.prob.lo
        self.scale = self.prob.scale
        if np.any(self.scale <= 0) or self.lo[-1] <= 0:
            raise ValueError('Invalid parameter bounds')
        self.budget = budget
        self.limit = budget
        self.deadline = deadline
        self.on_progress = on_progress
        self.calls = self.requests = self.cache_hits = self.jac_calls = 0
        self.forward_seconds = self.jac_seconds = 0.0
        self.best_loss = float('inf')
        self.best_z = self.last_z = self.last_res = None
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
        t = time.monotonic()
        try:
            s = self.prob.s_of(z)
        finally:
            self.forward_seconds += time.monotonic() - t
        d = s - self.target
        r = np.r_[d.real.ravel(), d.imag.ravel()]
        loss = float(r @ r)
        if not np.isfinite(loss):
            raise ValueError('Non-finite forward response')
        if loss < self.best_loss:
            self.best_loss, self.best_z = loss, z.copy()
        self.last_z, self.last_res = z.copy(), r
        self.trace.append([self.calls, self.best_loss])
        if self.calls in (5000, 10000):
            self.snapshots[str(self.calls)] = {'calls': self.calls, 'loss': self.best_loss,
                                               'z': self.best_z.tolist()}
        if self.on_progress and (self.calls % 100 == 0 or self.calls in (5000, 10000)):
            self.on_progress(self)
        return r

    def jacobian(self, z):
        self.residual(z)
        if time.monotonic() >= self.deadline:
            raise StopSearch('deadline')
        self.jac_calls += 1
        t = time.monotonic()
        try:
            j = self.prob.j_of(z) * self.scale
        finally:
            self.jac_seconds += time.monotonic() - t
        return np.concatenate([j.real.reshape(-1, 30), j.imag.reshape(-1, 30)])

    def scalar(self, z):
        r = self.residual(z)
        return float(r @ r)

    def value_grad(self, z):
        r = self.residual(z)
        return float(r @ r), 2 * self.jacobian(z).T @ r
