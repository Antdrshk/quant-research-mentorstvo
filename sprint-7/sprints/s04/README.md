## Sprint 7 — Portfolio covariance + factors

### Что сделано
- **Часть 1 (Stat 110 HW 7–8)**: симуляции границ корреляции трёх величин, дисперсии суммы, \(E[\max]\) коррелированных нормальных, парадокса инспекции и разрежения Пуассона. Все проверки в пределах **1%** (`stat110_hw78.ipynb`).
- **Часть 2 (выводы)**: веса портфеля минимальной дисперсии \(w=\Sigma^{-1}\mathbf{1}/(\mathbf{1}^\top\Sigma^{-1}\mathbf{1})\) и касательного портфеля. Проверка: веса суммируются в 1 (`derivations.pdf`, тесты).
- **Часть 3 (Ledoit–Wolf)**:
  - `sample_covariance`, `ledoit_wolf_identity` (сверка со `sklearn.covariance.LedoitWolf`) и `ledoit_wolf_constant_correlation` (формулы статьи) в `src/qr/covariance.py`.
  - Rolling MV (lookback **252**, ребаланс **раз в месяц**, **2015–2024**) на 49 industry portfolios: sample vs LW.
- **Часть 4 (факторы + PCA)**:
  - Квинтильные спреды momentum / short-term reversal → регрессия на **FF3 + Mom**, альфа и t с **Newey–West**.
  - PCA корреляционной матрицы панели: собственные значения и доли 1/5/15 компонент.

### Результаты вне выборки (min-variance)

| estimator | annualized vol | avg monthly turnover |
|---|---:|---:|
| sample covariance | 0.1360 | 0.7416 |
| Ledoit–Wolf (const corr) | **0.1320** | **0.5224** |

У LW ниже реализованная волатильность и ниже turnover (веса стабильнее).

Графики: `figures/mv_cum_returns.png`, `figures/mv_weight_variability.png`.

### Таблица альф (FF3 + Mom, daily, NW HAC)

| strategy | alpha_daily | t_alpha_NW | beta_Mom | R² |
|---|---:|---:|---:|---:|
| momentum | -0.000043 | -0.34 | **0.76** | **0.64** |
| reversal | -0.000191 | -1.12 | -0.19 | 0.09 |

Спред моментума в основном объясняется фактором **Mom** (большая beta и R²; альфа незначима).

### PCA (корреляционная матрица 49 industries, 2015–2024)

| k | explained variance |
|---|---:|
| 1 | 0.599 |
| 1–5 | 0.739 |
| 1–15 | 0.856 |

Для **индустрий** первая компонента обычно выше, чем типичные 25–40% для отдельных акций (идiosyncratic шум уже усреднён).

График: `figures/pca_eigenvalues.png`.

### Как запустить

```bash
cd sprint-7
python -m pip install -e ".[dev]"
python scripts/download_kf_data.py
python -m pytest
# затем открыть ноутбуки в sprints/s04/
```

### Структура
```
sprint-7/
├─ pyproject.toml
├─ src/qr/covariance.py
├─ tests/test_covariance.py
├─ scripts/download_kf_data.py
├─ data/                 # в .gitignore
├─ notes/
└─ sprints/s04/
   ├─ README.md
   ├─ figures/
   ├─ min_variance.ipynb
   ├─ factors.ipynb
   ├─ stat110_hw78.ipynb
   └─ derivations.pdf
```
