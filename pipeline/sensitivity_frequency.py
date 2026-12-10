"""Устаревший путь запуска: модуль переехал в `experiments.sensitivity_frequency`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.sensitivity_frequency import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.sensitivity_frequency переехал в experiments.sensitivity_frequency; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.sensitivity_frequency', run_name='__main__', alter_sys=True)
