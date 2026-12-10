#!/usr/bin/env bash
# Полная подготовка данных на GPU-станции: распаковка zip-ов + сборка числового кэша.
# Идемпотентно: unzip -o перезаписывает, кэш собирается заново.
set -euo pipefail

ROOT="${ROOT:-$HOME/ai2026}"
DATA="$ROOT/data"
RAW="$ROOT/raw"
CACHE="$ROOT/cache"
PY="$ROOT/.venv/bin/python"
mkdir -p "$RAW" "$CACHE"

echo "=== 1/2 распаковка"
for z in "$DATA"/*.zip; do
    name="$(basename "$z" .zip)"
    case "$name" in
        bp12_assembly_synth_dataset*)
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
# Синтетический zip распаковывается без верхнего каталога: train/ val/ test/
# лежат прямо в $RAW. Если же архив был с префиксом — берём вложенный путь.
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
            --labels --workers 24 --shard 20000
    fi
done

for d in "$RAW"/asmbl_Ku_BP_12order_sim_pts_lhs_N*_1000; do
    [ -d "$d" ] || continue
    tag="$(basename "$d" .zip)"
    tag="${tag#asmbl_Ku_BP_12order_sim_pts_lhs_}"
    echo "  filter/$tag"
    "$PY" "$ROOT/tools/build_cache.py" \
        --root "$d" --out "$CACHE/filter/$tag" \
        --workers 24 --shard 2000
done

echo "=== итог"
du -sh "$RAW" "$CACHE"
