#!/usr/bin/env bash
# Регрессия v1.2.1: каталог из одного .s2p не должен ронять run_inference.py.
#
#   bash tools/smoke_single_file.sh [файл.s2p]
#
# По умолчанию берётся файл демо-набора. Нужны установленные зависимости
# (см. README) и веса weights/cnn_attn_800k. Интерпретатор можно задать
# переменной PYTHON (по умолчанию `python`).
set -euo pipefail

cd "$(dirname "$0")/.."
py="${PYTHON:-python}"
src="${1:-data/demo/test/te_000009.s2p}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [ ! -f "$src" ]; then
    echo "нет файла: $src" >&2
    exit 2
fi

mkdir -p "$tmp/in"
cp "$src" "$tmp/in/"

if ! "$py" run_inference.py --input "$tmp/in" --out "$tmp/out" --plot-limit 0 \
        >"$tmp/log.txt" 2>&1; then
    cat "$tmp/log.txt" >&2
    echo "ОШИБКА: прогон на одном файле завершился с ненулевым кодом" >&2
    exit 1
fi

"$py" - "$tmp/out/params.json" "$tmp/out/params.csv" <<'PY'
import csv
import json
import sys

summary = json.load(open(sys.argv[1], encoding='utf-8'))['summary']
rows = list(csv.DictReader(open(sys.argv[2], encoding='utf-8'), delimiter=';'))
assert summary['n_files'] == 1, summary['n_files']
assert summary['n_ok'] == 1, summary['n_ok']
assert summary['r2'] is None, summary['r2']
assert summary.get('r2_note'), 'в params.json нет пояснения r2_note'
assert summary['magnitude_mae'] is not None, 'не посчитан |S|-MAE'
assert rows and 'M1_1' in rows[0] and 'Q' in rows[0], 'в params.csv нет M/Q'
print('single-file smoke: ок (r2=null, r2_note есть, M/Q записаны)')
PY
