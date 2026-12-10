#!/usr/bin/env bash
# Подготовка данных: распаковка zip-архивов и сборка числового кэша.
#
# Данные в репозиторий не входят (см. docs/DATA.md). Скрипт рассчитан на
# поставку организатора: каталог с zip-архивами, внутри — синтетический набор
# (train/val/test) и шесть наборов ЭМ-моделирования (N0..N5 по 1000 файлов).
#
# Запуск:
#   bash tools/prepare_data.sh                  # DATA=$ROOT/data, RAW=$ROOT/raw
#   DATA=/path/to/zips RAW=/big/raw bash tools/prepare_data.sh
#
# Идемпотентно: unzip -o перезаписывает, кэш собирается заново.
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
DATA="${DATA:-$ROOT/data}"
RAW="${RAW:-$ROOT/raw}"
CACHE="${CACHE:-$ROOT/cache}"
if [ -z "${PY:-}" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
WORKERS="${WORKERS:-8}"
mkdir -p "$RAW" "$CACHE"

shopt -s nullglob
archives=("$DATA"/*.zip)
if [ ${#archives[@]} -eq 0 ]; then
    echo "нет zip-архивов в $DATA — укажите каталог через DATA=..."
    exit 1
fi

echo "=== 1/2 распаковка ($DATA)"
for z in "${archives[@]}"; do
    name="$(basename "$z" .zip)"
    case "$name" in
        bp12_assembly_synth_dataset*)
            # синтетика распаковывается без верхнего каталога: train/val/test
            unzip -q -o "$z" -d "$RAW"
            ;;
        *)
            mkdir -p "$RAW/$name"
            unzip -q -o "$z" -d "$RAW/$name"
            ;;
    esac
    echo "  ok $name"
done

echo "=== 2/2 кэш"
# если синтетика легла с префиксом каталога — берём вложенный путь
if [ -d "$RAW/train" ]; then
    SYNTH="$RAW"
else
    SYNTH="$RAW/bp12_assembly_synth_dataset_1000k_s2p"
fi
for split in train val test; do
    if [ -d "$SYNTH/$split" ]; then
        echo "  synth/$split"
        "$PY" "$ROOT/tools/build_cache.py" \
            --root "$SYNTH/$split" --out "$CACHE/synth/$split" \
            --labels --workers "$WORKERS" --shard 20000
    fi
done

for d in "$RAW"/asmbl_Ku_BP_12order_sim_pts_lhs_N*_1000; do
    [ -d "$d" ] || continue
    tag="$(basename "$d")"
    tag="${tag#asmbl_Ku_BP_12order_sim_pts_lhs_}"
    echo "  filter/$tag"
    "$PY" "$ROOT/tools/build_cache.py" \
        --root "$d" --out "$CACHE/filter/$tag" \
        --workers "$WORKERS" --shard 2000
done

echo "=== итог"
du -sh "$RAW" "$CACHE"
