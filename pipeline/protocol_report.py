"""Устаревший путь запуска: модуль переехал в `experiments.protocol_report`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.protocol_report import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.protocol_report переехал в experiments.protocol_report; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.protocol_report', run_name='__main__', alter_sys=True)
