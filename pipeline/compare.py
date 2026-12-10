"""Устаревший путь запуска: модуль переехал в `experiments.compare`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.compare import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.compare переехал в experiments.compare; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.compare', run_name='__main__', alter_sys=True)
