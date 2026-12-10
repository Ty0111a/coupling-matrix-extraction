"""Устаревший путь запуска: модуль переехал в `experiments.protocol_worker_cli`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.protocol_worker_cli import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.protocol_worker_cli переехал в experiments.protocol_worker_cli; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.protocol_worker_cli', run_name='__main__', alter_sys=True)
