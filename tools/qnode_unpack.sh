#!/usr/bin/env bash
# Распаковка переданных zip-ов на GPU-станции в raw.
# Синтетика кладётся в raw/bp12_.../ (внутри уже есть train/ val/ test/),
# каждый фильтровый набор — в свою папку, иначе плоские имена столкнутся.
set -euo pipefail

DATA="${1:-$HOME/ai2026/data}"
RAW="${2:-$HOME/ai2026/raw}"
mkdir -p "$RAW"

for z in "$DATA"/*.zip; do
    name="$(basename "$z" .zip)"
    if [[ "$name" == bp12_assembly_synth_dataset* ]]; then
        dest="$RAW"
        unzip -q -o "$z" -d "$dest"
    else
        dest="$RAW/$name"
        mkdir -p "$dest"
        unzip -q -o "$z" -d "$dest"
    fi
    echo "ok $name"
done

echo "--- итог:"
du -sh "$RAW"/*
find "$RAW" -name '*.s2p' | wc -l
