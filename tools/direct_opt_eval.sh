#!/usr/bin/env bash
# Прямая оптимизация по отклику на готовом чекпойнте — после цепочки finetune.
#
# Скрипт ждёт, пока закончится дообучение (tmux-сессия `finetune` /
# tools/continue_train.sh), и только потом запускает дорогой inference-режим
# `--direct-opt`, чтобы не конкурировать с обучением и оценкой за CPU.
#
# Артефакты (исходные eval* не затираются):
#   <run>/eval_do200     — synth/test 1000, 200 эпох Adam
#   <run>/eval_em_do200  — ЭМ 6000 (6 наборов по 1000), 200 эпох Adam
#   out/do200/{driver,test,em,test.time,em.time}
#
# Запуск: tmux new -d -s do200 'bash tools/direct_opt_eval.sh'
# Смоук без ожидания: WAIT=0 LIMIT=3 EPOCHS=2 OUT_TAG=_smoke bash tools/direct_opt_eval.sh
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
if [ -z "${PY:-}" ]; then
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY=python3; fi
fi
RUN="${RUN:-runs/cnn_attn_800k}"
EPOCHS="${EPOCHS:-200}"
LIMIT="${LIMIT:-1000}"
WAIT="${WAIT:-1}"
TAG="${OUT_TAG:-_do${EPOCHS}}"
OUT="$ROOT/out/do200"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

mkdir -p "$OUT"
say() {
    local line
    line="[$(date +%H:%M:%S)] $*"
    printf '%s\n' "$line"
    printf '%s\n' "$line" >> "$OUT/driver.log"
}

best_epoch() {
    "$PY" - "$RUN" <<'PY' 2>/dev/null || echo '?'
import json, sys
h = json.load(open(f'{sys.argv[1]}/history.json'))
vs = [(e['val_loss'], e['epoch']) for e in h if e.get('val_loss') is not None]
loss, ep = min(vs)
print(f'эпох {len(h)}, лучший val {loss:.6f} на эпохе {ep}')
PY
}

if [ "$WAIT" = "1" ]; then
    say "жду завершения цепочки finetune (tmux: finetune / continue_train.sh)"
    waited=0
    while tmux has-session -t finetune 2>/dev/null \
          || pgrep -f '[c]ontinue_train\.sh' >/dev/null; do
        sleep 30
        waited=$((waited + 30))
        if [ $((waited % 600)) -eq 0 ]; then
            say "ещё жду: ${waited} с, train tail: $(tail -1 "$OUT/../finetune/cnn_attn.train.log" 2>/dev/null)"
        fi
    done
    say "цепочка finetune завершена (ждал ${waited} с)"
else
    say "WAIT=0: ожидание пропущено"
fi

if [ ! -f "$RUN/best.pt" ]; then
    say "нет $RUN/best.pt — выходим"
    exit 1
fi
say "чекпойнт: $RUN/best.pt ($(stat -c '%y' "$RUN/best.pt" | cut -d. -f1)); $(best_epoch)"

# --- 1. synth/test -------------------------------------------------------
say "test ${LIMIT}: direct-opt ${EPOCHS} эпох, lr 0.02, select best"
/usr/bin/time -f 'TIME %e s' -o "$OUT/test.time" \
    timeout 180m "$PY" -m pipeline.evaluate --run "$RUN" \
    --split cache/synth/test --limit "$LIMIT" --direct-opt "$EPOCHS" \
    --out "$RUN/eval${TAG}" > "$OUT/test.log" 2>&1
rc=$?
say "test: rc=$rc, $(awk '/TIME/ {printf "%.1f мин", $2/60}' "$OUT/test.time" 2>/dev/null)"

# --- 2. ЭМ-набор ---------------------------------------------------------
say "ЭМ (6 наборов): direct-opt ${EPOCHS} эпох"
/usr/bin/time -f 'TIME %e s' -o "$OUT/em.time" \
    timeout 360m "$PY" -m pipeline.evaluate_em --run "$RUN" \
    --direct-opt "$EPOCHS" --out "$RUN/eval_em${TAG}" > "$OUT/em.log" 2>&1
rc=$?
say "ЭМ: rc=$rc, $(awk '/TIME/ {printf "%.1f мин", $2/60}' "$OUT/em.time" 2>/dev/null)"

# --- 3. сводка -----------------------------------------------------------
"$PY" - "$RUN" "$TAG" <<'PY' 2>&1 | tee -a "$OUT/driver.log"
import json
import pathlib
import sys

run, tag = pathlib.Path(sys.argv[1]), sys.argv[2]


def load(rel):
    try:
        return json.loads((run / rel / 'metrics.json').read_text())
    except Exception:
        return {}


rows = [
    ('test 1000, CNN', load('eval_cont') or load('eval')),
    (f'test 1000, +direct-opt{tag}', load(f'eval{tag}')),
    ('ЭМ, CNN', load('eval_em_cont') or load('eval_em')),
    (f'ЭМ, +direct-opt{tag}', load(f'eval_em{tag}')),
]
print(f'\n{"режим":26s} {"R2":>10s} {"|S|-MAE":>10s} {"NMAE,%":>8s} {"фаза,°":>7s}')
for name, m in rows:
    if not m:
        print(f'{name:26s}  нет metrics.json')
        continue
    nmae = m.get('nmae_percent')
    print(f'{name:26s} {m.get("r2", float("nan")):10.6f} '
          f'{m.get("magnitude_mae", float("nan")):10.3e} '
          f'{(f"{nmae:.3f}" if nmae is not None else "—"):>8s} '
          f'{m.get("phase_mae_deg", float("nan")):7.3f}')
for name, m in rows[1::2]:
    if m.get('nmae_groups'):
        print(f'  {name}: ' + ', '.join(f'{k.replace("_percent","")}={v:.3f}'
                                        for k, v in m['nmae_groups'].items()))
    print(f'  время direct-opt: {m.get("direct_opt_sec")} с, '
          f'эпох {m.get("direct_opt_epochs")}, select {m.get("direct_opt_select")}')
PY

say "готово: $RUN"
