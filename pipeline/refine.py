"""Inference-time local refinement (вариант 2 статьи).

Для каждого примера:
  1) в нормированном пространстве z строится LHS-выборка N_loc точек в боксе
     ẑ ± Δ_k, где Δ_k = μ_k + 5σ_k по ошибкам на валидации;
  2) для этих точек считается S прямым расчётом и собирается локальная выборка;
  3) дообучается ТОЛЬКО регрессионная голова (свёрточный экстрактор заморожен);
  4) LM-уточнение по S текущего примера (аналитический якобиан);
  шаги 1-4 повторяются до max_iters с early stopping по невязке отклика.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

from . import data, forward as fw, models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


def error_stats(Z_pred: np.ndarray, Z_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """μ и σ абсолютной ошибки по каждому нормированному параметру."""
    err = np.abs(Z_pred - Z_true)
    return err.mean(axis=0), err.std(axis=0)


class Refinement:
    def __init__(self, model, stats: dict, delta: np.ndarray, device,
                 amp: str = 'bf16', n_loc: int = 256, iters: int = 5,
                 head_epochs: int = 20, head_lr: float = 1e-3,
                 lm_iters: int = 8, seed: int = 0, verbose: bool = False):
        self.model = model
        self.device = device
        self.amp = amp
        self.delta = np.asarray(delta, dtype=np.float64)
        self.f_hz = stats['f_hz']
        self.omg = fw.omega_of(self.f_hz)
        self.mean, self.std = stats['input_mean'], stats['input_std']
        self.lo, self.hi = stats['target_lo'], stats['target_hi']
        self.n_loc = n_loc
        self.max_iters = iters
        self.head_epochs = head_epochs
        self.head_lr = head_lr
        self.lm_iters = lm_iters
        self.rng = np.random.default_rng(seed)
        self.verbose = verbose

    # --- преобразования -------------------------------------------------
    def denorm(self, z: np.ndarray) -> np.ndarray:
        return (z + 1.0) / 2.0 * (self.hi - self.lo) + self.lo

    def x_to_z(self, x: np.ndarray) -> np.ndarray:
        return 2.0 * (x - self.lo) / (self.hi - self.lo) - 1.0

    def x_to_input(self, x: np.ndarray) -> np.ndarray:
        """Параметры (K,30) -> вход сети (K,6,F): forward -> снять d² -> станд."""
        s, _, _ = fw.forward(x, self.omg)
        S6 = np.stack([s[..., 0].real, s[..., 0].imag, s[..., 1].real,
                       s[..., 1].imag, s[..., 2].real, s[..., 2].imag], axis=-1)
        X = data.deembed(S6.astype(np.float32), self.f_hz)
        return data.to_model_input(data.normalize(X, self.mean, self.std))

    def _features(self, X: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            xb = torch.from_numpy(X).to(self.device)
            feats = models.encode(self.model, xb)
        return feats

    def _s_samples(self, zs: np.ndarray) -> np.ndarray:
        s, _, _ = fw.forward(self.denorm(zs), self.omg)
        return s

    # --- локальная выборка ---------------------------------------------
    def _lhs(self, z0: np.ndarray, delta: np.ndarray) -> np.ndarray:
        d = self.delta.shape[0]
        sampler = qmc.LatinHypercube(d=d, seed=int(self.rng.integers(1 << 30)))
        u = sampler.random(self.n_loc)
        z = z0[None, :] + (u - 0.5) * 2.0 * delta[None, :]
        return np.clip(z, -1.0, 1.0)

    def _fit_head(self, zs: np.ndarray, feats: torch.Tensor, head: torch.nn.Module,
                  head_lr: float):
        opt = torch.optim.Adam(head.parameters(), lr=head_lr)
        target = torch.from_numpy(zs.astype(np.float32)).to(self.device)
        lossf = torch.nn.HuberLoss(delta=1.0)
        n = len(zs)
        for _ in range(self.head_epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, 256):
                idx = perm[i:i + 256]
                if len(idx) < 8:
                    continue
                opt.zero_grad(set_to_none=True)
                loss = lossf(head(feats[idx]), target[idx])
                loss.backward()
                opt.step()
        return head

    # --- шаг оптимизации по отклику ------------------------------------
    def _lm(self, z: np.ndarray, s_in: np.ndarray) -> tuple[np.ndarray, float]:
        """LM по z: минимизируем ||S(z) - s_in||², K=1."""
        lam = 1e-3
        x = self.denorm(z)[None, :]
        s, b, a = fw.forward(x, self.omg)
        res = np.concatenate([(s[0] - s_in).real.ravel(), (s[0] - s_in).imag.ravel()])
        loss = float(np.sum(res ** 2))
        best_z, best_loss = z.copy(), loss
        scale = (self.hi - self.lo) / 2.0  # dx/dz
        for _ in range(self.lm_iters):
            j = fw.jacobian(x, self.omg, b, a)[0] * scale[None, None, :]
            jr = np.concatenate([j.real.reshape(-1, 30), j.imag.reshape(-1, 30)], axis=0)
            h = jr.T @ jr
            g = jr.T @ res
            try:
                dz = -np.linalg.solve(h + lam * np.diag(np.diag(h) + 1e-12), g)
            except np.linalg.LinAlgError:
                break
            nrm = np.abs(dz).max()
            if nrm > 0.5:
                dz *= 0.5 / nrm
            z_new = np.clip(z + dz, -1.0, 1.0)
            x_new = self.denorm(z_new)[None, :]
            s_new, b_new, a_new = fw.forward(x_new, self.omg)
            r_new = np.concatenate([(s_new[0] - s_in).real.ravel(),
                                    (s_new[0] - s_in).imag.ravel()])
            loss_new = float(np.sum(r_new ** 2))
            if loss_new < loss:
                z, x, s, b, a, res, loss = z_new, x_new, s_new, b_new, a_new, r_new, loss_new
                lam = max(lam / 3.0, 1e-8)
                if loss < best_loss:
                    best_z, best_loss = z.copy(), loss
            else:
                lam = min(lam * 4.0, 1e3)
        return best_z, best_loss

    # --- основной цикл --------------------------------------------------
    def refine(self, X_cur: np.ndarray, s_in: np.ndarray, z0: np.ndarray,
               log: list | None = None) -> np.ndarray:
        feats_cur = self._features(X_cur)
        with torch.no_grad():
            z_cur = z0.copy()
        best_z, best_loss = z_cur, np.inf
        for t in range(self.max_iters):
            delta = self.delta / (2.0 ** t)
            zs = self._lhs(z_cur, delta)
            X_loc = self.x_to_input(self.denorm(zs))
            feats_loc = self._features(X_loc)
            head = copy.deepcopy(self.model.head)
            head = self._fit_head(zs, feats_loc, head, self.head_lr)
            with torch.no_grad():
                z_pred = head(feats_cur).float().cpu().numpy()[0]
            z_lm, loss = self._lm(z_pred.astype(np.float64), s_in)
            if log is not None:
                log.append((t + 1, float(loss)))
            if loss < best_loss:
                best_z, best_loss = z_lm, loss
            elif t >= 1 and log and len(log) >= 2 and loss > 0.9 * log[-2][1]:
                break  # early stop: невязка перестала убывать
            z_cur = z_lm
        return best_z
