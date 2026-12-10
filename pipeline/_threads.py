"""Ограничение потоков BLAS/OMP до загрузки NumPy и SciPy.

Импортируется первым в скриптах серии: библиотеки BLAS читают эти переменные
при инициализации, то есть настройка должна произойти раньше `import numpy`.
Модуль намеренно не импортирует ничего, кроме `os`, чтобы не тянуть NumPy.
"""
import os

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
