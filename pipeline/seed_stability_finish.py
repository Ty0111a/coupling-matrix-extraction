"""Устаревший путь запуска: модуль переехал в `experiments.seed_stability_finish`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.seed_stability_finish import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.seed_stability_finish переехал в experiments.seed_stability_finish; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.seed_stability_finish', run_name='__main__', alter_sys=True)
