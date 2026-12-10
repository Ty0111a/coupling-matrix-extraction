#!/usr/bin/env bash
# Сборка мини-кэша из демонстрационного набора data/demo/.
#
# Демо — 12 файлов .s2p из синтетического набора (по 6/3/3 на train/val/test).
# Этого достаточно, чтобы проверить установку и весь путь train -> evaluate
# без полного датасета. Результаты на демо не имеют физического смысла:
# выборка крошечная, метрики только подтверждают, что код работает.
#
# Запуск:  bash tools/prepare_demo.sh
# Итог:    data/demo_cache/{train,val,test}/{shard_*_s.npy,...,meta.json}
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
if [ -z "${PY:-}" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
WORKERS="${WORKERS:-2}"

for split in train val test; do
    echo "=== $split"
    "$PY" tools/build_cache.py \
        --root "data/demo/$split" \
        --out "data/demo_cache/$split" \
        --labels --workers "$WORKERS" --shard 1000
done

echo "=== готово"
du -sh data/demo_cache
