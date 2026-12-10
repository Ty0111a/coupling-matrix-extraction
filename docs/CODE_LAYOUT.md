# Устройство кода: где что лежит

Короткое правило: **`pipeline` — библиотека и продуктовые команды,
`experiments` — разовые прогоны и разбор их результатов.**

## Каталоги

| Каталог | Что внутри | Кто вызывает |
|---|---|---|
| `pipeline/` | библиотека модели, данных, метрик, стенда + CLI продукта | пользователь, CI, скрипты |
| `experiments/` | серии, отчёты, графики, разведочные скрипты | исследователь вручную |
| `tools/` | утилиты подготовки данных и отчётов по прогонам | скрипты и вручную |
| `optimizers/` | сторонние реализации (L-SRTDE) и материалы к ним | `pipeline/opt_solvers.py` |

## `pipeline`: библиотека

| Модуль | Роль |
|---|---|
| `data.py`, `forward.py`, `metrics.py` | данные, прямая модель, метрики |
| `problem.py` | **одна** реализация S(z), dS/dz и SSE по z |
| `models.py`, `physics.py`, `train.py` | архитектуры, физическая потеря, обучение |
| `evaluate.py`, `evaluate_em.py` | оценка чекпойнта: синтетика и ЭМ |
| `refine.py`, `direct_opt.py` | уточнение головы и Adam по отклику |
| `opt_solvers.py` | **одни** солверы: TRF, L-BFGS-B, Powell, L-SRTDE, мультистарт |
| `opt_compare.py` | стенд сравнения (CLI `prepare`/`run`) |
| `protocol_objective.py` | бюджетный слой: лимит вызовов, дедлайн, срезы |
| `protocol_worker.py` | одно задание серии (библиотека для контроллеров) |
| `_threads.py` | ограничение потоков BLAS до импорта NumPy |

Продуктовые команды: `python -m pipeline.train`, `pipeline.evaluate`,
`pipeline.evaluate_em`, `pipeline.opt_compare`.

## `experiments`: разовые прогоны

- **Серии:** `protocol_series` (основная, 90 минут), `seed_stability_series`,
  `seed_stability_finish`; `protocol_worker_cli` — приватная точка входа задания.
- **Отчёты:** `protocol_report`, `seed_stability_report`,
  `combined_seed_analysis`; общее ядро — `experiments/_common.py`
  (`sha`, `atomic_json`, `describe`, `mdval`).
- **Анализ:** `local_sensitivity`, `sensitivity_frequency`,
  `sensitivity_mean_comparison`, `linear_seed_plots`, `time_convergence_estimates`,
  `audit_trf_lbfgsb`; `compare`, `diagnose_attn`.

Новый разовый скрипт кладём сюда, а не в `pipeline`.

## Что было сведено и почему

| Было | Стало |
|---|---|
| `Problem` в стенде и отдельная математика в `Objective` | `pipeline/problem.py`; `Objective` — только учёт бюджета и времени |
| `data.omega_of` и `forward.omega_of` | одна функция в `forward.py` |
| `sha` в трёх модулях | `experiments/_common.sha` |
| `load_run` в `evaluate.py` и `diagnose_attn.py` | одна реализация в `evaluate.py` |
| `predict` в `evaluate.py` и `evaluate_em.py` | одна реализация в `evaluate.py` |
| `describe`/`stats`/`mdval` в трёх отчётах | `experiments/_common` |
| 16 скриптов внутри `pipeline` | `experiments/` |

Кэши в `Problem` намеренно два: библиотечный путь ждёт один forward на пару
«функция + якобиан» (так считает scipy), бюджетный слой считает forward и
якобиан раздельно (так считает протокол серии). Совмещение изменило бы
счётчики прогонов, поэтому они независимы.

## Совместимость старых путей

Прежние команды `python -m pipeline.<имя>` для перенесённых скриптов пока
работают: в `pipeline/` лежат тонкие обёртки, которые печатают
`DeprecationWarning` и запускают модуль из `experiments`. Импорт
`pipeline.opt_compare.Problem` тоже сохранён (`run_inference.py`).

Когда внешние ссылки на старые пути исчезнут, обёртки можно удалить — тогда
`pipeline` сократится ещё на 16 файлов.
