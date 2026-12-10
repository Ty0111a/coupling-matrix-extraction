#!/usr/bin/env bash
# Остановить цепочку tools/run_full_bench.sh и её дочерние процессы.
#
# Отдельный файл нужен потому, что pgrep -f сверяет шаблон с командной строкой
# вызывающего: если писать `pgrep -f "run_full_bench"` в шелле, который сам
# содержит это слово (например, в команде запуска), он убивает и себя.
# Здесь шаблоны лежат в файле, а cmdline процесса — просто `bash tools/stop_full_bench.sh`.
set -u
cd "$(dirname "$0")/.." || exit 1

collect() { pgrep -f 'run_full[_]bench[.]sh|pipeline[.]train|pipeline[.]evaluate' || true; }

pids=$(collect)
if [ -n "$pids" ]; then
    # shellcheck disable=SC2086
    kill $pids 2>/dev/null
    echo "SIGTERM: $(echo "$pids" | tr '\n' ' ')"
else
    echo "нечего останавливать"
fi
sleep 3
left=$(pgrep -f 'pipeline[.]train|pipeline[.]evaluate' || true)
if [ -n "$left" ]; then
    # shellcheck disable=SC2086
    kill -9 $left 2>/dev/null
    echo "SIGKILL: $(echo "$left" | tr '\n' ' ')"
fi
tmux kill-session -t fullbench 2>/dev/null && echo "tmux-сессия fullbench закрыта"
sleep 1
echo "осталось процессов: $(pgrep -cf 'pipeline[.]train|pipeline[.]evaluate' || echo 0)"
