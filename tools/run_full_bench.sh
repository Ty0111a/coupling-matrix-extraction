#!/usr/bin/env bash
# Полный синтетический бенч: 800k train / 200k val, бюджет 90 мин на обучение.
#
# Запуск на GPU-станции (из корня репозитория с кэшем):
#   tmux new -d -s fullbench 'bash tools/run_full_bench.sh 2>&1 | tee -a out/full_bench/driver.log'
#
# Порядок: cnn_pool -> cnn_attn -> resnet -> mlp -> pidnn (cnn не обучается,
# у неё уже есть прогон cnn_800k). Для каждой модели: обучение, затем оценка
# на synth/test (1000), на ЭМ-наборе (6000) и на срезе val (20000).
# Модели с упавшим обучением не роняют цепочку: пишется строка в summary.tsv.
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
if [ -z "${PY:-}" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
OUT="$ROOT/out/full_bench"
MODELS="${MODELS:-cnn_pool cnn_attn resnet mlp pidnn}"
TRAIN_TIMEOUT="${TRAIN_TIMEOUT:-}"      # пусто = считать из train.max_minutes конфига
TIMEOUT_SLACK="${TIMEOUT_SLACK:-12}"    # запас к бюджету: данные + сохранение чекпойнта
MIN_FREE_GB="${MIN_FREE_GB:-15}"
SUMMARY="$OUT/summary.tsv"

mkdir -p "$OUT"
[ -f "$SUMMARY" ] || printf 'model\ttrain_rc\ttrain_min\tbest_val\teval_rc\tr2\tnmae_pct\tsmag_mae\tem_r2\tem_mae\tval20k_r2\n' > "$SUMMARY"

# say пишет и в stdout, и в собственный driver.log: цепочка не зависит от tee
say() {
    local line
    line="[$(date +%H:%M:%S)] $*"
    printf '%s\n' "$line"
    printf '%s\n' "$line" >> "$OUT/driver.log"
}

free_gb() { df -BG --output=avail / | tail -1 | tr -dc '0-9'; }

say "старт: модели=$MODELS, бюджеты из конфигов (+${TIMEOUT_SLACK} мин страховки), лог $OUT"
say "GPU: $(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader || echo '?')"

for m in $MODELS; do
    cfg="configs/${m}_800k.yaml"
    run="runs/${m}_800k"
    if [ ! -f "$cfg" ]; then
        say "$m: нет конфига $cfg — пропуск"
        continue
    fi
    if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then
        say "мало места ($(free_gb) ГБ < $MIN_FREE_GB) — останавливаюсь"
        break
    fi

    say "=== $m: обучение ($cfg)"
    # страховочный timeout: бюджет модели + запас, если не задан явно
    budget_min=$(awk '/^[[:space:]]*max_minutes:/ {print int($2); exit}' "$cfg")
    [ -z "$budget_min" ] && budget_min=90
    tmo="${TRAIN_TIMEOUT:-$((budget_min + TIMEOUT_SLACK))m}"
    say "$m: бюджет ${budget_min} мин, страховочный timeout $tmo"
    /usr/bin/time -f 'TIME %e s' -o "$OUT/${m}.train.time" \
        timeout "$tmo" "$PY" -m pipeline.train --config "$cfg" \
        > "$OUT/${m}.train.log" 2>&1
    rc=$?
    train_min=$(awk '/TIME/ {printf "%.1f", $2/60}' "$OUT/${m}.train.time" 2>/dev/null || echo '')
    best=$(grep -o '"best_val": [0-9.]*' "$OUT/${m}.train.log" | tail -1 | awk '{print $2}')
    say "$m: train rc=$rc, ${train_min} мин, best_val=${best:-—}"

    if [ ! -f "$run/best.pt" ]; then
        say "$m: best.pt нет — оценку пропускаю"
        printf '%s\t%s\t%s\t%s\t-\t\t\t\t\t\t\n' "$m" "$rc" "$train_min" "${best:-}" >> "$SUMMARY"
        continue
    fi

    erc=0
    say "$m: evaluate на cache/synth/test (1000)"
    "$PY" -m pipeline.evaluate --run "$run" --split cache/synth/test --limit 1000 \
        --out "$run/eval" > "$OUT/${m}.eval.log" 2>&1 || erc=1

    say "$m: evaluate_em (6000)"
    "$PY" -m pipeline.evaluate_em --run "$run" --out "$run/eval_em" \
        > "$OUT/${m}.eval_em.log" 2>&1 || erc=1

    say "$m: evaluate на срезе val (20000)"
    "$PY" -m pipeline.evaluate --run "$run" --split cache/synth/val --limit 20000 \
        --out "$run/eval_val20k" > "$OUT/${m}.eval_val20k.log" 2>&1 || erc=1

    if [ "$m" = "cnn_attn" ]; then
        say "$m: диагностика внимания"
        "$PY" -m experiments.diagnose_attn --run "$run" --n 8 \
            > "$OUT/${m}.diagnose.log" 2>&1 || true
    fi

    "$PY" - "$m" "$rc" "$train_min" "${best:-}" "$erc" "$SUMMARY" <<'PY'
import json, pathlib, sys
model, rc, tmin, best, erc, summary = sys.argv[1:7]
run = pathlib.Path('runs') / f'{model}_800k'

def load(rel):
    p = run / rel / 'metrics.json'
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}

ev, em, val = load('eval'), load('eval_em'), load('eval_val20k')

def fmt(v, f):
    return format(v, f) if isinstance(v, (int, float)) else ''

row = [model, rc, tmin, best, erc,
       fmt(ev.get('r2'), '.6f'), fmt(ev.get('nmae_percent'), '.3f'),
       fmt(ev.get('magnitude_mae'), '.3e'), fmt(em.get('r2'), '.6f'),
       fmt(em.get('magnitude_mae'), '.3e'), fmt(val.get('r2'), '.6f')]
with open(summary, 'a') as f:
    f.write('\t'.join(row) + '\n')
PY
done

say "готово; сводка:"
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
