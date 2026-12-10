"""Устаревший путь запуска: модуль переехал в `experiments.diagnose_attn`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.diagnose_attn import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.diagnose_attn переехал в experiments.diagnose_attn; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.diagnose_attn', run_name='__main__', alter_sys=True)
