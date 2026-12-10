"""Устаревший путь запуска: модуль переехал в `experiments.sensitivity_mean_comparison`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.sensitivity_mean_comparison import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.sensitivity_mean_comparison переехал в experiments.sensitivity_mean_comparison; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.sensitivity_mean_comparison', run_name='__main__', alter_sys=True)
