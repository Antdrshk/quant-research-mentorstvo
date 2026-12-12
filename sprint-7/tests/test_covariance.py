import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from qr.covariance import (
    ledoit_wolf_constant_correlation,
    ledoit_wolf_identity,
    sample_covariance,
    tangency_weights,
    min_variance_weights,
)


def test_sample_covariance_matches_numpy_cov_ddof1():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 7))
    S = sample_covariance(X, ddof=1)
    S_np = np.cov(X, rowvar=False, ddof=1)
    assert np.allclose(S, S_np, atol=1e-12, rtol=1e-12)


def test_ledoit_wolf_identity_matches_sklearn():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 10))
    ours = ledoit_wolf_identity(X)
    sk = LedoitWolf(assume_centered=False).fit(X)
    assert np.allclose(ours.cov, sk.covariance_, atol=1e-10, rtol=1e-10)
    assert np.isclose(ours.shrinkage, sk.shrinkage_, atol=1e-12, rtol=1e-12)


def test_ledoit_wolf_constant_correlation_sane_properties():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 15))
    res = ledoit_wolf_constant_correlation(X)
    assert 0.0 <= res.shrinkage <= 1.0
    assert res.cov.shape == (15, 15)
    assert np.allclose(res.cov, res.cov.T, atol=1e-12)
    eig = np.linalg.eigvalsh(res.cov)
    assert eig.min() > -1e-8


def test_portfolio_weights_sum_to_one():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 6))
    S = sample_covariance(X, ddof=1)
    w_mv = min_variance_weights(S)
    assert np.isclose(w_mv.sum(), 1.0, atol=1e-12)

    mu = rng.normal(size=6)
    w_tan = tangency_weights(mu, S, rf=0.01)
    assert np.isclose(w_tan.sum(), 1.0, atol=1e-12)

