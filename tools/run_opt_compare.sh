#!/usr/bin/env bash
# Полный прогон сравнения post-hoc оптимизаторов после cnn_attn.
#
# Матрица:
#   synth test 600 (метки):   бюджет 100 и потолок 300 для trf/lbfgs/direct/lm,
#                             LM40 (контроль «столько же ЛМ-шагов, что у refine»),
#                             refine5 и refine12 (проверка бюджета), база;
#   ЭМ 6x100 (без меток):     100 шагов + refine5 на каждом наборе N0..N5.
#
# Запуск на qnode (из корня репозитория), лог в out/opt_compare.log:
#   nohup bash tools/run_opt_compare.sh > out/opt_compare.log 2>&1 &
#
# Скрипт идемпотентен: готовые <имя>.json пропускаются, можно догонять после
# обрыва. FORCE=1 пересчитывает всё.
set -uo pipefail

cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${OUT:-out/opt_compare}
WORKERS=${WORKERS:-24}
GPU_WORKERS=${GPU_WORKERS:-8}
FORCE=${FORCE:-0}
SYNTH_LIMIT=${SYNTH_LIMIT:-600}   # сколько примеров синтетики брать (ЭМ — по 100 на набор)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

mkdir -p "$OUT"
log() { echo "[$(date +%H:%M:%S)] $*"; }

run_one() {  # run_one <base.npz> <tag> <method> <steps>
    local base=$1 tag=$2 method=$3 steps=$4
    local name="${tag}_${method}${steps}"
    if [ -f "$OUT/$name.json" ] && [ "$FORCE" != "1" ]; then
        log "skip $name"; return 0
    fi
    local w=$WORKERS
    local extra=()
    if [ "$method" = "refine" ]; then
        w=$GPU_WORKERS
        extra=(--refine-iters "$steps")   # у refine бюджет задаётся числом внешних итераций
    fi
    log "run $name (workers=$w)"
    if $PY -m pipeline.opt_compare run --base "$base" --method "$method" \
            --steps "$steps" --workers "$w" "${extra[@]}" --out "$OUT/$name" \
            > "$OUT/log_${name}.txt" 2>&1; then
        log "ok   $name"
    else
        log "FAIL $name (см. $OUT/log_${name}.txt)"
    fi
}

run_budget() {  # run_budget <base.npz> <tag> <method> <budget_calls>
    local base=$1 tag=$2 method=$3 budget=$4
    local name="${tag}_${method}${budget}"
    if [ -f "$OUT/$name.json" ] && [ "$FORCE" != "1" ]; then
        log "skip $name"; return 0
    fi
    log "run $name (budget=$budget вызовов, workers=$WORKERS)"
    if $PY -m pipeline.opt_compare run --base "$base" --method "$method" \
            --budget "$budget" --workers "$WORKERS" --out "$OUT/$name" \
            > "$OUT/log_${name}.txt" 2>&1; then
        log "ok   $name"
    else
        log "FAIL $name (см. $OUT/log_${name}.txt)"
    fi
}

prepare_one() {  # prepare_one <split> <limit> <out.npz>
    local split=$1 limit=$2 out=$3
    if [ -f "$OUT/$out" ] && [ "$FORCE" != "1" ]; then
        log "skip $out"; return 0
    fi
    log "prepare $split (limit=$limit) -> $out"
    $PY -m pipeline.opt_compare prepare --run runs/cnn_attn_800k --split "$split" \
        --limit "$limit" --out "$OUT/$out" > "$OUT/log_prepare_${out%.npz}.txt" 2>&1 \
        || log "FAIL prepare $split"
}

# --- базы ---------------------------------------------------------------
prepare_one cache/synth/test "$SYNTH_LIMIT" base_synth.npz
for set in N0_1000 N1_1000 N2_1000 N3_1000 N4_1000 N5_1000; do
    prepare_one "cache/filter/$set" 100 "base_em_$set.npz"
done

# --- synth test 1000 -----------------------------------------------------
run_one "$OUT/base_synth.npz" synth base 0
for m in trf lbfgs direct lm; do
    run_one "$OUT/base_synth.npz" synth "$m" 100
    run_one "$OUT/base_synth.npz" synth "$m" 300
done
run_one "$OUT/base_synth.npz" synth lm 40          # контроль: столько же шагов, что у refine
run_one "$OUT/base_synth.npz" synth refine 5
run_one "$OUT/base_synth.npz" synth refine 12   # тот же бюджет ~100 шагов ЛМ

# Бюджет в прямых расчётах отклика (методы протокола серии)
for m in powell lsrtde trf_ms lbfgs_ms powell_ms; do
    run_budget "$OUT/base_synth.npz" synth "$m" 10000
done

# --- ЭМ 6x100 ------------------------------------------------------------
for set in N0_1000 N1_1000 N2_1000 N3_1000 N4_1000 N5_1000; do
    run_one "$OUT/base_em_$set.npz" "em_$set" base 0
    for m in trf lbfgs direct lm; do
        run_one "$OUT/base_em_$set.npz" "em_$set" "$m" 100
    done
    run_one "$OUT/base_em_$set.npz" "em_$set" refine 5
    for m in powell lsrtde trf_ms lbfgs_ms powell_ms; do
        run_budget "$OUT/base_em_$set.npz" "em_$set" "$m" 10000
    done
done

# --- отчёт --------------------------------------------------------------
log "отчёт"
$PY tools/opt_report.py --dir "$OUT" --fig slides/fig/opt_compare.png \
    --out-json results/opt_compare/summary.json \
    --out-md results/opt_compare/summary.md \
    || log "FAIL отчёт"

log "готово"
