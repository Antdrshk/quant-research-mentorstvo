from __future__ import annotations

import math

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from qr.rigor import (
    benjamini_hochberg,
    bonferroni,
    deflated_sharpe,
    expected_max_sharpe,
    holm,
    pvalues_from_tstats,
    probabilistic_sharpe_ratio,
    sharpe_tstat,
)


def test_sharpe_tstat_matches_manual_formula():
    x = np.array([0.01, 0.02, -0.01, 0.03, 0.00])
    manual = np.sqrt(len(x)) * x.mean() / x.std(ddof=1)
    assert sharpe_tstat(x) == pytest.approx(manual)


def test_multiple_testing_matches_statsmodels():
    p = np.array([0.001, 0.008, 0.02, 0.04, 0.20])

    ours_bonf = bonferroni(p, alpha=0.05)
    sm_bonf = multipletests(p, alpha=0.05, method="bonferroni")
    assert np.array_equal(ours_bonf.reject, sm_bonf[0])
    assert np.allclose(ours_bonf.adjusted_pvalues, sm_bonf[1])

    ours_holm = holm(p, alpha=0.05)
    sm_holm = multipletests(p, alpha=0.05, method="holm")
    assert np.array_equal(ours_holm.reject, sm_holm[0])
    assert np.allclose(ours_holm.adjusted_pvalues, sm_holm[1])

    ours_bh = benjamini_hochberg(p, alpha=0.05)
    sm_bh = multipletests(p, alpha=0.05, method="fdr_bh")
    assert np.array_equal(ours_bh.reject, sm_bh[0])
    assert np.allclose(ours_bh.adjusted_pvalues, sm_bh[1])


def test_pvalues_from_tstats_two_sided():
    tstats = np.array([0.0, 2.0, -2.0])
    pvals = pvalues_from_tstats(tstats, df=100)
    assert pvals[0] == pytest.approx(1.0)
    assert pvals[1] == pytest.approx(pvals[2])


def test_dsr_matches_paper_example():
    var_trials = 1.0 / (2.0 * 250.0)
    sr_daily = 2.5 / math.sqrt(250.0)
    T = 1250

    sr0 = expected_max_sharpe(var_trials, 100)
    assert sr0 == pytest.approx(0.1132, abs=5e-5)

    dsr = probabilistic_sharpe_ratio(sr_daily, sr0, T, -3.0, 10.0)
    assert dsr == pytest.approx(0.9004, abs=5e-5)
    assert dsr < 0.95

    dsr2 = deflated_sharpe(sr_daily, 100, -3.0, 10.0, T, var_trials=var_trials)
    assert dsr2 == pytest.approx(dsr, abs=1e-12)


def test_dsr_secondary_claim_from_paper():
    var_trials = 1.0 / (2.0 * 250.0)
    sr_daily = 2.5 / math.sqrt(250.0)
    T = 1250

    dsr_46 = deflated_sharpe(sr_daily, 46, -3.0, 10.0, T, var_trials=var_trials)
    assert dsr_46 == pytest.approx(0.9505, abs=5e-5)
