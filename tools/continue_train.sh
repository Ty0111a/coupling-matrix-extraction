#!/usr/bin/env bash
# Дообучение готового чекпойнта: train --resume + та же оценка, что в бенче.
#
# Запуск: bash tools/continue_train.sh <модель> <конфиг> <чекпойнт> <каталог прогона>
# Пример: bash tools/continue_train.sh cnn_attn configs/cnn_attn_800k_cont.yaml \
#             runs/cnn_attn_800k/last.pt runs/cnn_attn_800k
#
# Метрики пишутся в <run>/eval_cont, eval_em_cont, eval_val20k_cont — исходные
# eval* не затираются, чтобы можно было сравнить «до и после» дообучения.
set -u

model="${1:?нужно имя модели}"
cfg="${2:?нужен конфиг}"
resume="${3:?нужен чекпойнт для продолжения}"
run="${4:?нужен каталог прогона}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
if [ -z "${PY:-}" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
OUT="$ROOT/out/finetune"
mkdir -p "$OUT"

say() {
    local line
    line="[$(date +%H:%M:%S)] $*"
    printf '%s\n' "$line"
    printf '%s\n' "$line" >> "$OUT/driver.log"
}

# страховочный timeout: бюджет из конфига + запас
budget=$(awk '/^[[:space:]]*max_minutes:/ {print int($2); exit}' "$cfg")
[ -z "$budget" ] && budget=90
tmo="$((budget + 12))m"

say "дообучение $model: конфиг $cfg, чекпойнт $resume, бюджет ${budget} мин (timeout $tmo)"
say "$model: GPU $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || echo '?')"

/usr/bin/time -f 'TIME %e s' -o "$OUT/${model}.time" \
    timeout "$tmo" "$PY" -m pipeline.train --config "$cfg" --resume "$resume" \
    > "$OUT/${model}.train.log" 2>&1
say "$model: train rc=$?, $(awk '/TIME/ {printf "%.1f мин", $2/60}' "$OUT/${model}.time" 2>/dev/null)"

if [ ! -f "$run/best.pt" ]; then
    say "$model: best.pt нет — оценку пропускаю"
    exit 1
fi

say "$model: оценка test 1000"
"$PY" -m pipeline.evaluate --run "$run" --split cache/synth/test --limit 1000 \
    --out "$run/eval_cont" > "$OUT/${model}.eval.log" 2>&1

say "$model: оценка ЭМ 6000"
"$PY" -m pipeline.evaluate_em --run "$run" --out "$run/eval_em_cont" \
    > "$OUT/${model}.eval_em.log" 2>&1

say "$model: оценка val 20k"
"$PY" -m pipeline.evaluate --run "$run" --split cache/synth/val --limit 20000 \
    --out "$run/eval_val20k_cont" > "$OUT/${model}.eval_val20k.log" 2>&1

if [ "$model" = "cnn_attn" ]; then
    say "$model: карта внимания после дообучения"
    "$PY" -m experiments.diagnose_attn --run "$run" --n 8 --out "$run/attn_cont.png" \
        > "$OUT/${model}.diagnose.log" 2>&1 || true
fi

"$PY" - "$model" "$run" <<'PY'
import json
import pathlib
import sys

model, run = sys.argv[1], pathlib.Path(sys.argv[2])


def load(rel):
    try:
        return json.loads((run / rel / 'metrics.json').read_text())
    except Exception:
        return {}


ev, em, val = load('eval_cont'), load('eval_em_cont'), load('eval_val20k_cont')
h = json.loads((run / 'history.json').read_text())
vs = [(e['val_loss'], e['epoch']) for e in h if e['val_loss'] is not None]
best = min(vs)
print(f'{model}: всего эпох {len(h)}, лучший val {best[0]:.6f} на эпохе {best[1]}')
print(f'  test 1k : R2 {ev.get("r2")}  NMAE {ev.get("nmae_percent")} %  '
      f'|S|-MAE {ev.get("magnitude_mae")}')
print(f'  ЭМ 6k   : R2 {em.get("r2")}  |S|-MAE {em.get("magnitude_mae")}')
print(f'  val 20k : R2 {val.get("r2")}')
PY

say "готово: $model"
