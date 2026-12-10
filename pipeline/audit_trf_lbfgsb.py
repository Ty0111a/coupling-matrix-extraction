"""Устаревший путь запуска: модуль переехал в `experiments.audit_trf_lbfgsb`.

Оставлено для совместимости с прежними командами и логами.
"""
import runpy
import warnings

from experiments.audit_trf_lbfgsb import *  # noqa: F401,F403

warnings.simplefilter('always', DeprecationWarning)

warnings.warn(
    'pipeline.audit_trf_lbfgsb переехал в experiments.audit_trf_lbfgsb; прежний путь будет удалён',
    DeprecationWarning, stacklevel=2)

if __name__ == '__main__':
    runpy.run_module('experiments.audit_trf_lbfgsb', run_name='__main__', alter_sys=True)
