"""Общие мелочи для разовых прогонов: хеши файлов и запись JSON.

Держать их здесь, а не в `pipeline`, специально: это инфраструктура
экспериментов, а не библиотека модели.
"""
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    """SHA-256 файла, побайтово и по чанкам (файлы бывают по сотни МБ)."""
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    """Записать JSON атомарно: сначала .tmp, потом замена."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)
    return path


def describe(values, quartiles=False):
    """Сводка по числам: n, mean, min, median, std, max, p90 (+ квантили).

    Одна реализация на все отчёты. Набор ключей прежних отчётов сохранён:
    `quartiles=True` добавляет q25/q75/iqr там, где их печатали раньше,
    поэтому formат summary.json у protocol_report не меняется.
    """
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'n': 0}
    out = {'n': len(a), 'mean': float(np.mean(a)), 'min': float(np.min(a)),
           'median': float(np.median(a)),
           'std': float(np.std(a, ddof=1)) if len(a) > 1 else None,
           'max': float(np.max(a)), 'p90': float(np.quantile(a, .9))}
    if quartiles:
        q25, q75 = np.quantile(a, .25), np.quantile(a, .75)
        out.update({'q25': float(q25), 'q75': float(q75), 'iqr': float(q75 - q25)})
    return out


def mdval(x):
    """Число для markdown-таблицы: 6 значащих цифр, прочерк для None."""
    return '—' if x is None else f'{x:.6g}'
