# Error journal — sprint-8

## Live market data rate limits
- Symptom: Stooq returned non-CSV anti-bot pages; Yahoo Finance started returning `Too Many Requests`.
- Fix: switched to static GitHub Pages OHLCV files from `pubmarks`, which are public and reproducible.
- Check: `scripts/download_stooq_data.py` now downloads 17 long-history tickers into `data/us_largecap_ohlcv.parquet`.

## Degenerate alpha observations
- Symptom: `alpha003` and `alpha015` produced very few valid IC dates on the narrow universe.
- Cause: repeated ranks / nearly constant rolling relationships in a small cross-section.
- Fix: keep them in the sprint (the task asks for 10 alphas), but report `ic_obs` explicitly and exclude sparse signals from the “best alpha” selection.

## Slow all-in-one evaluation
- Symptom: one-shot evaluation with all summaries, decays, spreads, and correlation matrices took several minutes.
- Fix: split the workflow:
  - reusable library code in `src/qr/evaluation.py`,
  - report artifact generation in `scripts/build_factory_outputs.py`.
