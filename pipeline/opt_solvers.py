"""Бюджетные солверы сравнения оптимизаторов: единственная реализация.

Модуль используют оба потребителя — стенд ``pipeline/opt_compare.py`` и
обвязка серий ``pipeline/protocol_worker.py``, — поэтому набор методов, допуски
и правила расхода бюджета заданы в одном месте.

Бюджет — число фактических прямых расчётов отклика. Объектив (``obj``) должен
предоставлять интерфейс ``protocol_objective.Objective``:

    residual(z), jacobian(z), scalar(z), value_grad(z)
    budget, limit, calls, jac_calls, deadline, best_z, best_loss

Каждая точка считается один раз: повторный вызов на той же ``z`` берётся из
кэша объектива и в бюджет не входит.

Раскладка бюджета (совпадает с протоколом серии):

* одиночный метод — весь бюджет;
* мультистарт — ``budget // len(starts)`` на старт, остаток между стартами
  не перераспределяется;
* уточнение от регрессора — весь бюджет на единственный старт;
* L-SRTDE — ``max_eval = budget``, минимальная популяция 4, размер начальной
  популяции ограничен бюджетом.
"""
import numpy as np
from scipy.optimize import least_squares, minimize

from optimizers.LSRTDE import LSRTDE, OptProblem

from .protocol_objective import StopSearch

#: Локальные методы: один старт на вызов.
LOCAL_METHODS = ('trf', 'lbfgsb', 'powell')

#: Мультистарт от LHS: сколько стартов по умолчанию и что за солвер внутри.
MULTISTART_STARTS = 16
MULTISTART_METHODS = {'trf_ms': 'trf', 'lbfgs_ms': 'lbfgsb', 'powell_ms': 'powell'}

#: Уточнение от предсказания регрессора: единственный старт, весь бюджет.
REFINE_METHODS = {
    'regressor_trf': 'trf',
    'regressor_lbfgsb': 'lbfgsb',
    'regressor_powell': 'powell',
}

#: Допуски протокола: одинаковы для всех прогонов серии.
TRF_TOL = {'ftol': 1e-10, 'xtol': 1e-10, 'gtol': 1e-10}
LBFGSB_OPTIONS = {'ftol': 1e-12, 'gtol': 1e-8, 'maxls': 30}
POWELL_OPTIONS = {'ftol': 1e-10, 'xtol': 1e-8}


def solve_local(obj, method, z0, limit=None):
    """Один запуск локального метода из точки ``z0`` в пределах ``limit`` вызовов.

    ``obj.limit`` выставляется по правилу «не больше остатка бюджета», а после
    запуска возвращается к полному бюджету. Исчерпание бюджета не является
    ошибкой: лучшая найденная точка уже сохранена в объективе. Дедлайн
    пробрасывается наверх.
    """
    limit = obj.budget if limit is None else limit
    z0 = np.clip(np.asarray(z0, dtype=np.float64), -1.0, 1.0)
    obj.limit = min(obj.budget, obj.calls + max(1, int(limit)))
    try:
        if method == 'trf':
            least_squares(obj.residual, z0, jac=obj.jacobian, method='trf',
                          bounds=(-1.0, 1.0), max_nfev=obj.budget, **TRF_TOL)
        elif method == 'lbfgsb':
            minimize(obj.value_grad, z0, method='L-BFGS-B', jac=True,
                     bounds=[(-1.0, 1.0)] * 30,
                     options={'maxiter': obj.budget, **LBFGSB_OPTIONS})
        elif method == 'powell':
            minimize(obj.scalar, z0, method='Powell', bounds=[(-1.0, 1.0)] * 30,
                     options={'maxfev': obj.limit, **POWELL_OPTIONS})
        else:
            raise ValueError(f'unknown local method: {method}')
    except StopSearch as exc:
        if str(exc) == 'deadline':
            raise
    finally:
        obj.limit = obj.budget


def solve_starts(obj, method, starts, budget=None):
    """Мультистарт: бюджет делится поровну между стартами.

    Неиспользованная доля не перераспределяется; при исчерпании общего бюджета
    оставшиеся старты не запускаются.
    """
    starts = list(starts)
    if not starts:
        return
    total = obj.budget if budget is None else min(obj.budget, budget)
    per_start = max(1, total // len(starts))
    for z in starts:
        if obj.calls >= obj.budget:
            break
        solve_local(obj, method, z, per_start)


def lhs_starts(count, seed):
    """Детерминированные LHS-старты в кубе z ∈ [-1,1]^30."""
    from scipy.stats import qmc
    return qmc.LatinHypercube(30, seed=seed).random(count) * 2.0 - 1.0


def solve_lsrtde(obj, seed=None, population=200, budget=None):
    """L-SRTDE: ``max_eval`` равен бюджету, минимальная популяция — 4."""
    total = obj.budget if budget is None else min(obj.budget, budget)
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    solver = LSRTDE()
    try:
        solver.optimize(OptProblem(30, -np.ones(30), np.ones(30), obj.scalar),
                        rng, total, 4, min(population, total), total + 1)
    except StopSearch as exc:
        if str(exc) != 'budget':
            raise
    return solver


def solve(obj, method, prediction=None, budget=None, seed=None, starts=MULTISTART_STARTS,
          population=200):
    """Запустить сценарий по имени, вернуть описание расхода бюджета.

    Поддерживаемые имена: ``regressor``, ``LOCAL_METHODS``, ``MULTISTART_METHODS``,
    ``REFINE_METHODS`` и ``lsrtde``. Смысл ``prediction`` — предсказание
    регрессора в пространстве z (для ``regressor*``).
    """
    if method == 'regressor':
        return {'calls': 0, 'jacobian_calls': 0, 'starts': 0}
    if method == 'lsrtde':
        solve_lsrtde(obj, seed=seed, population=population, budget=budget)
        return {'calls': obj.calls, 'jacobian_calls': obj.jac_calls, 'starts': 0}
    if method in LOCAL_METHODS:
        solve_starts(obj, method, [prediction], budget)
        return {'calls': obj.calls, 'jacobian_calls': obj.jac_calls, 'starts': 1}
    if method in MULTISTART_METHODS:
        z = lhs_starts(starts, seed)
        solve_starts(obj, MULTISTART_METHODS[method], z, budget)
        return {'calls': obj.calls, 'jacobian_calls': obj.jac_calls, 'starts': len(z)}
    if method in REFINE_METHODS:
        solve_starts(obj, REFINE_METHODS[method], [prediction], budget)
        return {'calls': obj.calls, 'jacobian_calls': obj.jac_calls, 'starts': 1}
    raise ValueError(f'unknown method: {method}')
