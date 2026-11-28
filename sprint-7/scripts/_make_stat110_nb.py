import json
from pathlib import Path

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
    },
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Stat 110 · HW 7–8 (simulation checks)\n",
                "\n",
                "Verify the assigned identities / bounds by Monte Carlo to within **1%** relative error.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from __future__ import annotations\n",
                "\n",
                "import numpy as np\n",
                "\n",
                "rng = np.random.default_rng(11078)\n",
                "N = 2_000_000\n",
                "\n",
                "def rel_err(est, truth):\n",
                "    return abs(est - truth) / max(abs(truth), 1e-12)\n",
                "\n",
                "def check(name, est, truth, tol=0.01):\n",
                "    e = rel_err(est, truth)\n",
                "    ok = e <= tol\n",
                "    status = 'OK' if ok else 'FAIL'\n",
                "    print(f'{name}: est={est:.6g} truth={truth:.6g} rel_err={e:.4%} {status}')\n",
                "    assert ok, name\n",
                "    return e\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 1) Correlation bounds for three variables\n",
                "\n",
                "If Corr(X,Y)=a and Corr(X,Z)=b, then Corr(Y,Z) lies between\n",
                "`ab ± sqrt((1-a^2)(1-b^2))`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "a, b = 0.6, 0.4\n",
                "lo = a*b - np.sqrt((1-a*a)*(1-b*b))\n",
                "hi = a*b + np.sqrt((1-a*a)*(1-b*b))\n",
                "c = hi - 1e-6\n",
                "R = np.array([[1.0, a, b], [a, 1.0, c], [b, c, 1.0]])\n",
                "assert np.min(np.linalg.eigvalsh(R)) > 0\n",
                "X = rng.multivariate_normal(np.zeros(3), R, size=N)\n",
                "rho_hat = np.corrcoef(X, rowvar=False)\n",
                "print('bounds:', lo, hi)\n",
                "print('sample corr YZ:', rho_hat[1, 2])\n",
                "assert lo - 0.02 <= rho_hat[1, 2] <= hi + 0.02\n",
                "check('corr(X,Y)', rho_hat[0, 1], a)\n",
                "check('corr(X,Z)', rho_hat[0, 2], b)\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2) Variance of a sum\n",
                "\n",
                "`Var(X+Y)=Var(X)+Var(Y)+2Cov(X,Y)`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "sx, sy, rho = 2.0, 3.0, 0.3\n",
                "cov = rho * sx * sy\n",
                "Sigma = np.array([[sx**2, cov], [cov, sy**2]])\n",
                "Z = rng.multivariate_normal([0.0, 0.0], Sigma, size=N)\n",
                "S = Z[:, 0] + Z[:, 1]\n",
                "check('Var(X+Y)', S.var(ddof=1), sx**2 + sy**2 + 2*cov)\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3) Expected maximum of correlated normals\n",
                "\n",
                "For two standard normals with correlation rho: `E[max(X,Y)] = sqrt((1-rho)/pi)`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "rho = 0.5\n",
                "Sigma = np.array([[1.0, rho], [rho, 1.0]])\n",
                "Z = rng.multivariate_normal([0.0, 0.0], Sigma, size=N)\n",
                "est = np.maximum(Z[:, 0], Z[:, 1]).mean()\n",
                "check('E[max(X,Y)]', est, np.sqrt((1 - rho) / np.pi))\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 4) Inspection paradox\n",
                "\n",
                "For Exp(lambda) interarrivals, a random arrival lands in an interval with mean `2/lambda` "
                "(length bias), while ordinary mean is `1/lambda`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "lam = 0.5\n",
                "gaps = rng.exponential(1 / lam, size=200_000)\n",
                "starts = np.concatenate([[0.0], np.cumsum(gaps)[:-1]])\n",
                "T = starts[-1] + gaps[-1]\n",
                "arrival = rng.uniform(0, T, size=200_000)\n",
                "i = np.searchsorted(starts, arrival, side='right') - 1\n",
                "inspected = gaps[i]\n",
                "check('ordinary E[gap]', gaps.mean(), 1 / lam)\n",
                "check('inspected E[gap]', inspected.mean(), 2 / lam)\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 5) Thinning a Poisson process\n",
                "\n",
                "Independent thinning with probability p of Poisson(lambda t) yields Poisson(p lambda t).\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "lam, t, p = 4.0, 3.0, 0.25\n",
                "Ntot = rng.poisson(lam * t, size=500_000)\n",
                "kept = rng.binomial(Ntot, p)\n",
                "check('thinned mean', kept.mean(), p * lam * t)\n",
                "check('thinned var', kept.var(ddof=1), p * lam * t)\n",
                "print('All Stat 110 HW 7-8 simulation checks passed within 1%.')\n",
            ],
        },
    ],
}

out = Path(__file__).resolve().parents[1] / "sprints" / "s04" / "stat110_hw78.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
