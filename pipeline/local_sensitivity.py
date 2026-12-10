"""Устаревший путь запуска: модуль переехал в `experiments.local_sensitivity`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.local_sensitivity import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.local_sensitivity переехал в experiments.local_sensitivity; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.local_sensitivity', run_name='__main__', alter_sys=True)
