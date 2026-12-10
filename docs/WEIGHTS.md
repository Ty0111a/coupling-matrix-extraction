# Обученные модели

Чекпойнты не лежат в репозитории: 10 моделей — это ~200 МБ, что раздувает
клонирование. Они опубликованы отдельным архивом в GitHub Releases.

## Что в наборе

Каталог `weights/<прогон>/` — это полный набор для инференса, ровно то, что
нужно `pipeline/evaluate.py`:

| Файл | Содержимое |
|---|---|
| `best.pt` | `{'model': state_dict, 'cfg': {...}}` — лучший по val чекпойнт |
| `stats.npz` | среднее/СКО входа и границы нормировки целей |
| `config.yaml` | конфиг прогона (модель, данные, обучение) |

## Список чекпойнтов

| Прогон | Модель | Параметров | Лучший val | R² test | Размер |
|---|---|---|---|---|---|
| `cnn_attn_800k` | `cnn_attn` (вариант B) | 1.005 M | 0.002943 | **0.99655** | 3.9 МБ |
| `resnet_800k` | `resnet` | 9.625 M | 0.004268 | 0.99392 | 36.8 МБ |
| `cnn_pool_800k` | `cnn_pool` (вариант A) | 0.905 M | 0.008828 | 0.98768 | 3.5 МБ |
| `cnn_800k` | `cnn` (базовая) | 8.752 M | 0.0150 | 0.97451 | 33.4 МБ |
| `mlp_800k` | `mlp` | 3.704 M | 0.025001 | 0.96623 | 14.1 МБ |
| `pidnn_800k` | `pidnn` | 0.037 M | 0.124233 | 0.68229 | 0.1 МБ |
| `cnn_200k` | `cnn` | 8.752 M | 0.02458 | 0.9511 | 33.4 МБ |
| `resnet_200k` | `resnet` | 9.625 M | — | 0.9870 | 36.8 МБ |
| `cnn_attn_200k` | `cnn_attn` | 1.005 M | — | 0.9916 | 3.9 МБ |
| `cnn_article` | `cnn` (100k, как в статье) | 8.752 M | 0.03035 | 0.942 | 33.4 МБ |

Метрики — из [FULL_SYNTH_RESULTS.md](FULL_SYNTH_RESULTS.md) (для прогонов 800k)
и [CNN_RESULTS.md](CNN_RESULTS.md) / [ATTENTION_RESULTS.md](ATTENTION_RESULTS.md)
(для 200k и 100k). В `cnn_attn_800k/` дополнительно лежит `best_e200.pt` —
чекпойнт на 200-й эпохе, до дообучения; рабочий — `best.pt`. Поэтому R² в
таблице для `cnn_attn_800k` относится к 200-й эпохе, а рабочий чекпойнт после
дообучения чуть лучше (в релизе v1.1 измерено R² 0.99740).

## Скачать и проверить

Архив: **Releases → тег `v1.0` → `weights-2026-12-10.tar.gz`**.

```bash
# из корня репозитория
tar -xzf weights-2026-12-10.tar.gz    # развернёт weights/
cd weights && sha256sum -c SHA256SUMS      # все файлы должны быть OK
```

Контрольные суммы пофайлово лежат в `weights/SHA256SUMS` (он же в репозитории).

## Релиз v1.1 — только `cnn_attn` и тестовые наборы

Если нужна не вся коллекция, а проверка лучшей модели: **Releases → тег `v1.1`
→ `cnn_attn-v1.1.tar.gz`** (36 МБ). Внутри чекпойнт `cnn_attn_800k`, 1000
синтетических примеров с метками, 6 × 100 ЭМ-примеров, эталонные метрики и
`reproduce.sh`, который прогоняет оба набора и сверяет результат.

```bash
# распаковать в корень репозитория — развернётся в подкаталог cnn_attn-v1.1/
tar -xzf cnn_attn-v1.1.tar.gz -C .
(cd cnn_attn-v1.1 && sha256sum -c SHA256SUMS)
bash cnn_attn-v1.1/reproduce.sh
```

Замер на CPU в float32: R² 0.99740 и NMAE 1.711 % на синтетике, R² 0.99774 на
ЭМ. Цифры в таблице выше (R² 0.99655) — чекпойнт 200-й эпохи и инференс на GPU
с `bf16`; bf16 грубее float32 (на контрольных 200 примерах NMAE 2.369 % против
1.723 % в float32), поэтому расхождение объясняется режимом вычислений и
версией чекпойнта, а не разными данными.

Пост-обработка предсказания (refine, TRF, L-BFGS-B, `direct`) в v1.1 не
входит — она в v1.2, где свой архив со скриптом `run_inference.py` для прогона
на своих данных ([INFERENCE.md](INFERENCE.md)).

## Как воспользоваться

`pipeline/evaluate.py` принимает готовый каталог прогона, поэтому `weights/<имя>`
подходит напрямую — переобучение не нужно:

```bash
# метрики на синтетическом test (1000 примеров)
python -m pipeline.evaluate --run weights/cnn_attn_800k \
    --split cache/synth/test --limit 1000 --out results/reproduce_attn800k

# то же с LM-уточнением на этапе инференса (вариант 2 статьи)
python -m pipeline.evaluate --run weights/cnn_attn_800k \
    --split cache/synth/test --limit 1000 --refine 5 \
    --out results/reproduce_attn800k_refine5

# электродинамический набор (метки M/Q неизвестны, считаются только S-метрики)
python -m pipeline.evaluate_em --run weights/cnn_attn_800k
```

Из Python:

```python
import numpy as np
import torch
from pipeline import models

ckpt = torch.load('weights/cnn_attn_800k/best.pt', map_location='cpu', weights_only=True)
model = models.build(ckpt['cfg']['model'], n_out=30, n_freq=256)
model.load_state_dict(ckpt['model'])
model.eval()

stats = np.load('weights/cnn_attn_800k/stats.npz')
# norm(z) = (x - input_mean) / input_std; денормировка целей — по target_lo/target_hi
```

`pipeline/evaluate.py` восстанавливает S через эталонный `ref.forward_s` по
найденным M и Q, поэтому метрики R² и |S|-MAE — честная проверка метода,
а не подстановка эталона.
