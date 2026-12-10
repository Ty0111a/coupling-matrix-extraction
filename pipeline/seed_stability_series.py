"""Устаревший путь запуска: модуль переехал в `experiments.seed_stability_series`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.seed_stability_series import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.seed_stability_series переехал в experiments.seed_stability_series; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.seed_stability_series', run_name='__main__', alter_sys=True)
