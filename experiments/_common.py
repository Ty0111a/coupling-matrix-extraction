"""Общие мелочи для разовых прогонов: хеши файлов и запись JSON.

Держать их здесь, а не в `pipeline`, специально: это инфраструктура
экспериментов, а не библиотека модели.
"""
import hashlib
import json
from pathlib import Path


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
