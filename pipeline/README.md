# Пайплайн обучения и оценки обратной модели

Сквозной конвейер: числовой кэш `.npy` → нормировка → обучение → восстановление S
через `tools/case02_reference.py` → метрики разделов 5.2 и 6 приложения.
`tools/case02_reference.py` — **эталонный файл организатора, менять нельзя**:
он используется как есть (`ref.forward_s`, `ref.response_metrics`,
`ref.parameter_metrics`, согласование знаков в `ref.matrix_group_errors`).

## Запуск

```bash
cd coupling-matrix-extraction                      # на GPU-станции; локально — корень репозитория

# обучение (конфиг задаёт бюджет времени, модель, объём данных)
.venv/bin/python -m pipeline.train --config configs/cnn_article.yaml

# оценка на открытом test: R², magnitude MAE, MAE 4 групп M, EQ, NMAE, графики
.venv/bin/python -m pipeline.evaluate --run runs/cnn_article \
    --split cache/synth/test --limit 1000

# сводная таблица по всем прогонам (для сравнения моделей)
.venv/bin/python -m pipeline.compare

# ЭМ-набор (6000 примеров без эталонов): вход интерполируется 2001 -> 256,
# S и метрики считаются на исходной сетке 2001
.venv/bin/python -m pipeline.evaluate_em --run runs/cnn_800k

# inference-time local refinement (вариант 2 статьи): 5 итераций,
# результаты лягут в runs/<имя>/eval_refine5
.venv/bin/python -m pipeline.evaluate --run runs/cnn_800k --refine 5

# прямая оптимизация по отклику (третий режим статьи): Adam 100 эпох, lr 0.02,
# результаты лягут в runs/<имя>/eval_do100
.venv/bin/python -m pipeline.evaluate --run runs/cnn_800k --direct-opt
```

## Refinement (вариант 2 статьи)

`pipeline/refine.py` для каждого примера: LHS-выборка в боксе `ẑ ± Δ`
(`Δ = μ + 5σ` по ошибкам на val) → дообучение только головы → LM-уточнение
по S примера (аналитический якобиан из `pipeline/forward.py`) → итерации с
early stopping. Важно: вместо Adam с фиксированным числом шагов мы используем
ЛМ с аналитическим якобианом, поэтому на синтетике (прямая модель точна)
сходимость существенно точнее, чем в статье; числа нельзя сравнивать напрямую
как «метод лучше».

## Direct optimization (третий режим статьи)

`pipeline/direct_opt.py` — вариант сравнения из статьи: CNN-предсказание
`ẑ⁽⁰⁾` служит стартом, дальше параметры подбираются прямым минимумом невязки
отклика, без LHS-выборки и без дообучения головы:

```
ẑ* = argmin_z Huber(S_rec(z) − S_in),   Adam, 100 эпох, lr = 0.02
```

`z = g(x) ∈ [-1, 1]^30` — та же нормировка, что при обучении; `S_rec` считается
`pipeline/forward.py`; градиент — аналитический (якобиан из `forward.jacobian`),
поэтому Adam получает точный градиент, а не конечные разности. По умолчанию
(`--do-select best`) возвращается точка траектории с минимальной невязкой —
как выбирает лучшую итерацию refinement; `--do-select last` берёт финальный
итерат, воспроизводя протокол статьи буквально (100 шагов, последняя точка).

Смысл режима — воспроизвести строку «direct optimization» из Table I статьи
(NMAE 1.200 % против 2.547 % у чистой CNN и 0.377 % у refinement). Важная
оговорка статьи: прямая оптимизация подгоняет один отклик, поэтому ошибки
разных параметров компенсируют друг друга — отклик улучшается, а точность
самих M/Q может не расти (у нас в локальных проверках заметно ухудшался Q).
Это не баг, а свойство метода; для интерпретируемых параметров нужен refinement.

Флаги: `--direct-opt [N]` (эпох; без значения 100), `--do-lr` (0.02),
`--do-huber-delta` (по умолчанию `train.huber_delta`), `--do-patience` (20),
`--do-select {best,last}`, `--do-chunk` (32 примера в пачке). Режимы
совместимы: при `--refine 5 --direct-opt` сначала идёт refinement, затем
прямая оптимизация. ЭМ-набор — те же флаги у `evaluate_em.py`.

Результаты: `runs/<имя>/{config.yaml,train.log,history.json,stats.npz,best.pt}`,
оценка — `runs/<имя>/eval{,_<split>}/{metrics.json,predictions.npz,best.png,worst.png}`,
каталог оценки называется `eval_refine<N>`, `eval_do<N>` или
`eval_refine<N>_do<M>` в зависимости от включённых режимов,
ЭМ — `runs/<имя>/eval_em/metrics.json`.

## Что подаётся и что предсказывается

- вход: `(6, 256)` — Re/Im `S11`, `S21`, `S22`; по флагу `data.deembed: true`
  сырые S делятся на известный `d² = exp(-2(η_aΩ+η_b) - 2j(φ_aΩ+φ_b))`;
- цели: 30 значений — 29 элементов M в порядке `ref.POSITIONS` + `Q`;
  мин-макс нормировка в `[-1, 1]` по статистикам train;
- вход стандартизуется по среднему/СКО train (статистики лежат в `stats.npz`).

## Метрики

| Метрика | Функция | Смысл |
|---|---|---|
| `r2` | `ref.response_metrics` | R² по комплексным S11, S21, S22 (раздел 6.1) |
| `magnitude_mae` | `ref.response_metrics` | MAE модулей S (раздел 6.2) |
| `diagonal/near/cross/ports` | `ref.parameter_metrics` | MAE групп M после согласования знаков 2¹² (раздел 5.2) |
| `q_mape_percent` | `ref.parameter_metrics` | относительная ошибка Q, % |
| `nmae_percent` | `pipeline.metrics.nmae_percent` | как в статье: \|ошибка\| / полуширина диапазона |
| `n_ok/n_fail` | `pipeline.metrics.reconstruct` | сбои: NaN/Inf, Q ≤ 0, битая матрица |

Восстановление S всегда идёт через `ref.forward_s` по **найденным** M и Q, поэтому
`r2`/`magnitude_mae` — честная проверка метода, а не подстановка эталона.

## Как добавить свою модель

```python
# pipeline/models.py
@register('mynet')
class MyNet(nn.Module):
    def __init__(self, n_out=30, n_freq=256, **kw): ...
    def forward(self, x):   # x: (B, 6, F) -> (B, 30) в [-1, 1]
        ...
```

и в конфиге: `model: {name: mynet, ...}`.

Готовые модели в registry: `cnn` (5×64 свёрток + голова 512×512, как в статье),
`resnet` (1-D ResNet: stem + 3 стадии остаточных блоков + та же голова, ~9.6 M
параметров), `mlp` (полносвязная базовая линия), `pidnn` (physics-informed DNN
из Sci. Rep. 16:17192, 2026 — см. раздел ниже) и варианты головы для CNN:
`cnn_pool` (вариант A, attention-pooling вместо flatten) и `cnn_attn` (вариант B,
self-attention по частотной оси + PE + pooling). Примеры конфигов —
`configs/resnet_200k.yaml`, `configs/cnn_pool_200k.yaml`, `configs/cnn_attn_200k.yaml`.
Всё остальное (данные, метрики, графики, логи) переиспользуется без изменений.
Базовая линия — `name: mlp`.

## PIDNN: физика в функции потерь

`pidnn` — физически-информированная сеть из статьи
[Fast and accurate extraction of microwave filter coupling matrix via
physics-informed deep learning](https://doi.org/10.1038/s41598-026-46255-w)
(Sallam & Attiya, Sci. Rep. 16:17192, 2026). Архитектура — как в статье:
вход `|S11|, |S21|` (можно `|S22|` или полные Re/Im), пять скрытых слоёв по
50 нейронов с `tanh`, выход — 30 значений z. Физика живёт не в слоях, а в
потере: `pipeline/physics.py` дифференцируемо считает `S(M, Q)` по тем же
формулам, что `case02_reference.forward_s`, и сравнивает с откликом из входа.
Метки M и Q для такой потери не нужны — поэтому `pidnn` можно обучать без них
(`label_weight: 0`), как в статье.

```bash
# гибрид: регрессия на метки + невязка отклика (практичный вариант)
.venv/bin/python -m pipeline.train --config configs/pidnn_200k.yaml

# как в статье: только физика, сравнение модулей |S|
.venv/bin/python -m pipeline.train --config configs/pidnn_physics_200k.yaml

# проверка физического расчёта против эталона (нужен torch)
.venv/bin/python -m pipeline.physics --self-check
```

Ключи конфига: `model.input` (`mag` | `mag3` | `complex`), `model.hidden`,
`model.out_act`; `train.label_weight` (вес регрессии на метки),
`train.physics_weight` (вес невязки отклика), `train.physics_kind`
(`complex` — Re/Im и фаза, `mag` — только модули, `both`), `train.physics_chunk`
(размер пачки в прямом расчёте, память). Физическую потерю можно включить и
для других моделей registry: достаточно `physics_weight > 0`.

Отличие от статьи: там PIDNN оптимизирует **один** отклик за запуск
(сеть как оптимизатор, 11–15 с на пример), здесь та же физика амортизируется
на всю выборку — сеть один раз учится предсказывать M и Q, а невязка отклика
служит регуляризатором. Пер-примерный вариант по духу ближе к
`pipeline/refine.py` (LM-уточнение по S), а не к обучению. Подробности и
оговорки — в [docs/PIDNN.md](../docs/PIDNN.md).

## Варианты головы CNN: attention (A) и self-attention (B)

`cnn_pool` (вариант A) оставляет ствол как у `cnn`, но вместо flatten в голове
ставит `n_queries` обучаемых слотов, читающих карту признаков через
cross-attention: параметров ~0.9 M против 8.75 M, т.к. исчезает первая линейная
голова `64·256 -> 512`. `cnn_attn` (вариант B) идёт дальше: последний свёрточный
блок уменьшает ось частот вдвое, к токенам добавляется синусоидальное
позиционное кодирование, затем `attn_layers` pre-LN transformer-блоков
(self-attention по частоте) и та же голова attention-pooling. Абляции:
`n_queries: 0` у A вырождает голову в flatten; `attn_layers: 0` у B отключает
self-attention, `attn_stride: 1` возвращает длину F.

```bash
.venv/bin/python -m pipeline.train    --config configs/cnn_pool_200k.yaml
.venv/bin/python -m pipeline.train    --config configs/cnn_attn_200k.yaml
# стоимость шага обучения и карта внимания (нужен CUDA)
.venv/bin/python tools/bench_step.py cnn_pool
.venv/bin/python -m pipeline.diagnose_attn --run runs/cnn_attn_200k --n 8
```

Результаты и выводы — в [docs/ATTENTION_RESULTS.md](../docs/ATTENTION_RESULTS.md).

## Конфиг (`configs/cnn_article.yaml`)

Ключевое: `data.n_train/n_val/n_test`, `data.deembed`, `model.*`,
`train.max_minutes` (жёсткий бюджет), `batch_size`, `lr`, `lr_step/lr_gamma`,
`amp: bf16`, `out`.

## Продолжение обучения

`train.py` после каждой эпохи пишет `runs/<имя>/last.pt` — веса, состояние Adam,
scheduler, номер эпохи, историю и RNG. Продолжить:

```bash
# полное состояние (все моменты Adam, lr-расписание, номер эпохи)
.venv/bin/python -m pipeline.train --config configs/cnn_800k.yaml \
    --resume runs/cnn_800k/last.pt
```

Дообучение только с весов (без оптимизатора — Adam стартует заново, эпохи
нумеруются с 1):

```bash
.venv/bin/python -m pipeline.train --config configs/my_finetune.yaml \
    --out runs/cnn_800k_ft --resume weights/cnn_800k/best.pt
```

Замечания: `last.pt` ≈ 105 МБ (35 МБ весов + 70 МБ Adam); `best.pt` намеренно
остаётся лёгким (веса + конфиг) и годится только для инференса. В torch 2.14
восстановление RNG может не сработать — тогда печатается предупреждение, и порядок
батчей после продолжения будет новым (на качество это не влияет: dropout нет).
`last.pt` существует только у прогонов, обученных после появления этой функции;
для более ранних используйте `--resume weights/<имя>/best.pt`.

## Где лежат веса

Обученные чекпойнты скопированы на ноутбук: `weights/<имя>/{best.pt,stats.npz,config.yaml}`
(≈35 МБ на прогон, контрольные суммы — `weights/SHA256SUMS`). На GPU-станции оригиналы
остаются в `runs/<имя>/`.

`best.pt` — `{'model': state_dict, 'cfg': {...}}`, сохраняется только лучший по val
чекпойнт, состояния оптимизатора нет (обучение продолжить нельзя, только инференс).
Для загрузки нужен torch: локальный venv его не содержит, поэтому запуск —
на GPU-станции или в отдельном окружении.

```python
ckpt = torch.load('weights/cnn_800k/best.pt', map_location='cuda', weights_only=True)
model = models.build(ckpt['cfg']['model'], n_out=30, n_freq=256).to('cuda')
model.load_state_dict(ckpt['model'])
# mean/std входа и lo/hi нормировки — из weights/cnn_800k/stats.npz
```

## Воспроизводимость

`seed` из конфига фиксирует `random`, `numpy`, `torch` (и CUDA);
состав выборок — первые `n_*` примеров из отсортированных шардов;
`stats.npz` и `config.yaml` копируются в каталог прогона.
