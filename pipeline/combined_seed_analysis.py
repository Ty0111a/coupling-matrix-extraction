"""Устаревший путь запуска: модуль переехал в `experiments.combined_seed_analysis`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.combined_seed_analysis import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.combined_seed_analysis переехал в experiments.combined_seed_analysis; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.combined_seed_analysis', run_name='__main__', alter_sys=True)
