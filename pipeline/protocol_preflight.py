"""Устаревший путь запуска: модуль переехал в `experiments.protocol_preflight`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.protocol_preflight import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.protocol_preflight переехал в experiments.protocol_preflight; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.protocol_preflight', run_name='__main__', alter_sys=True)
