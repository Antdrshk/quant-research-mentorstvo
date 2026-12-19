# Sprint 9 Research Notes

- Goal: stress-test alpha results after accounting for multiple testing and selection bias.
- Real panel reused from sprint-8: daily OHLCV for a compact US large-cap universe downloaded by `scripts/download_stooq_data.py`.
- DSR is evaluated on neutralized quintile spreads because this is the most conservative version of the alpha factory output.
- Trial count for DSR is defined as 20 candidate strategies: 10 raw alpha spreads plus 10 neutralized alpha spreads.
