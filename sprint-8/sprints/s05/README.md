## Sprint 8 — Alpha factory

### Что сделано
- **Stat 110 HW9 + stopping-time drills**: `stat110_hw9.ipynb` с симуляционной проверкой всех формул в пределах 1%.
- **10 альф**: `src/qr/alphas.py` содержит операторы `rank`, `delay`, `delta`, `ts_rank`, `ts_corr`, `decay_linear` и 10 фиксированных WorldQuant-альф:
  - `alpha002`, `alpha003`, `alpha004`, `alpha006`, `alpha012`,
  - `alpha013`, `alpha014`, `alpha015`, `alpha016`, `alpha017`.
- **Фабрика оценки**: `src/qr/evaluation.py` считает `IC`, `ICIR`, `IC decay`, rank turnover, нейтрализацию по intercept + rolling beta, корреляции альф и quintile-spread Sharpe.
- **Отчёт**: `factory.ipynb` и артефакты в `figures/`.

### Данные
- Источник OHLCV: статические daily CSV из `pubmarks` (GitHub Pages), чтобы избежать rate-limit live API.
- Итоговая панель: **17 тикеров** с полной историей `2013-01-01` — `2024-12-31`.
- Сигналы считаются без look-ahead; forward return для IC — доходность следующего дня.

### Таблица фабрики — до нейтрализации

| alpha | mean daily IC | ICIR | rank turnover | IC obs |
|---|---:|---:|---:|---:|
| `alpha004` | 0.0145 | 0.0585 | 0.0275 | 2746 |
| `alpha017` | 0.0106 | 0.0393 | 0.1642 | 2996 |
| `alpha002` | 0.0073 | 0.0293 | 0.0746 | 3012 |
| `alpha012` | 0.0067 | 0.0260 | 0.1558 | 3018 |
| `alpha014` | 0.0033 | 0.0124 | 0.0905 | 3010 |
| `alpha006` | 0.0025 | 0.0097 | 0.0609 | 3010 |
| `alpha013` | 0.0014 | 0.0057 | 0.0967 | 3015 |
| `alpha016` | 0.0007 | 0.0029 | 0.0968 | 3015 |
| `alpha015` | -0.0135 | -0.0415 | 0.0591 | 151 |
| `alpha003` | -0.0564 | -0.1841 | 0.0550 | 46 |

### Таблица фабрики — после нейтрализации

| alpha | mean daily IC | ICIR | rank turnover | IC obs |
|---|---:|---:|---:|---:|
| `alpha017` | 0.0112 | 0.0435 | 0.1645 | 2767 |
| `alpha002` | 0.0060 | 0.0248 | 0.0748 | 2767 |
| `alpha012` | 0.0050 | 0.0196 | 0.1570 | 2767 |
| `alpha014` | 0.0037 | 0.0144 | 0.0931 | 2767 |
| `alpha006` | 0.0032 | 0.0124 | 0.0612 | 2767 |
| `alpha004` | 0.0001 | 0.0003 | 0.0641 | 2654 |
| `alpha016` | -0.0016 | -0.0063 | 0.1146 | 2767 |
| `alpha013` | -0.0022 | -0.0091 | 0.1147 | 2767 |
| `alpha015` | -0.0128 | -0.0426 | 0.0582 | 151 |
| `alpha003` | -0.0571 | -0.2096 | 0.0544 | 38 |

### Ключевые выводы
- Реалистичные дневные IC здесь действительно маленькие: устойчивые сигналы живут в диапазоне примерно **0.003–0.011**.
- До нейтрализации лучшим по среднему IC был `alpha004`, но почти весь эффект исчез после удаления market/beta-компоненты.
- После нейтрализации наиболее устойчивой стала `alpha017`.
- `alpha003` и `alpha015` на этой узкой тех-панели оказались слишком разреженными по валидным наблюдениям; поэтому в выборе «лучшей альфы» они не использовались.

### IC decay и корреляции
- Полные таблицы:
  - `figures/ic_decay_raw.csv`
  - `figures/ic_decay_neutralized.csv`
  - `figures/alpha_corr_raw.csv`
  - `figures/alpha_corr_neutralized.csv`
- Основные графики:
  - `figures/mean_ic_before_after.png`
  - `figures/ic_decay_neutralized.png`
  - `figures/alpha_corr_raw.png`
  - `figures/best_alpha_spread.png`

### Фундаментальный закон на своих числах

Лучшая устойчивая альфа: `alpha017`.

| alpha | mean daily IC | rank turnover | breadth (turnover proxy) | expected IR | actual spread Sharpe |
|---|---:|---:|---:|---:|---:|
| `alpha017` | 0.0112 | 0.1645 | 41.46 | 0.0723 | 0.1349 |

Дополнительно, если брать грубую daily-breadth proxy `252`, то прогнозный IR равен `0.1781`.

Почему прогноз и факт расходятся:
- `IR ≈ IC * sqrt(BR)` — это модель верхнего уровня, а не точная цена реализации;
- turnover-based breadth — консервативная прокси, она может недооценивать число независимых ставок;
- quintile spread — это не оптимальный mean-variance portfolio из сигнала;
- малый и тематически узкий universe усиливает шум и зависимость ставок.

### Как запустить

```bash
cd sprint-8
python -m pip install -e ".[dev]"
python scripts/download_stooq_data.py
python scripts/build_factory_outputs.py
python -m pytest
```

### Структура
```text
sprint-8/
├─ pyproject.toml
├─ src/qr/
│  ├─ alphas.py
│  └─ evaluation.py
├─ tests/
│  ├─ test_alphas.py
│  ├─ test_evaluation.py
├─ data/                  # в .gitignore
├─ notes/
└─ sprints/s05/
   ├─ README.md
   ├─ figures/
   ├─ factory.ipynb
   └─ stat110_hw9.ipynb
```
