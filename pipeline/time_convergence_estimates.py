"""Устаревший путь запуска: модуль переехал в `experiments.time_convergence_estimates`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.time_convergence_estimates import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.time_convergence_estimates переехал в experiments.time_convergence_estimates; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.time_convergence_estimates', run_name='__main__', alter_sys=True)
