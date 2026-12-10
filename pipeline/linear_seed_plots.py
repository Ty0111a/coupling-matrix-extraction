"""Устаревший путь запуска: модуль переехал в `experiments.linear_seed_plots`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.linear_seed_plots import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.linear_seed_plots переехал в experiments.linear_seed_plots; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.linear_seed_plots', run_name='__main__', alter_sys=True)
