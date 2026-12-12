from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sprints" / "s05" / "stat110_hw9.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    code(
        """from __future__ import annotations

import numpy as np

rng = np.random.default_rng(11009)
N = 1_500_000


def rel_err(est, truth):
    return abs(est - truth) / max(abs(truth), 1e-12)


def check(name, est, truth, tol=0.01):
    if abs(truth) < 1e-12:
        err = abs(est - truth)
        print(f"{name}: est={est:.6g} truth={truth:.6g} abs_err={err:.6g}")
        assert err <= tol, name
    else:
        err = rel_err(est, truth)
        print(f"{name}: est={est:.6g} truth={truth:.6g} rel_err={err:.4%}")
        assert err <= tol, name
"""
    ),
    code(
        """a, b = 2.0, 5.0
B = rng.beta(a, b, size=N)
Y = 1.0 - B
mean_truth = b / (a + b)
var_truth = (a * b) / ((a + b) ** 2 * (a + b + 1))
check("beta transform mean", Y.mean(), mean_truth)
check("beta transform var", Y.var(ddof=1), var_truth)
"""
    ),
    code(
        """a, b, lam = 3.0, 5.0, 2.0
X = rng.gamma(shape=a, scale=1 / lam, size=N)
Y = rng.gamma(shape=b, scale=1 / lam, size=N)
S = X + Y
check("gamma sum mean", S.mean(), (a + b) / lam)
check("gamma sum var", S.var(ddof=1), (a + b) / (lam ** 2))
"""
    ),
    code(
        """a, b, lam = 4.0, 7.0, 1.5
X = rng.gamma(shape=a, scale=1 / lam, size=N)
Y = rng.gamma(shape=b, scale=1 / lam, size=N)
U = X / (X + Y)
T = X + Y
check("beta ratio mean", U.mean(), a / (a + b))
check("beta ratio var", U.var(ddof=1), (a * b) / ((a + b) ** 2 * (a + b + 1)))
check("independence corr~0", np.corrcoef(U, T)[0, 1], 0.0, tol=0.01)
"""
    ),
    code(
        """m, n = 6.0, 10.0
V = rng.f(m, n, size=N)
Z = m * V / (n + m * V)
a, b = m / 2.0, n / 2.0
check("F->Beta mean", Z.mean(), a / (a + b))
check("F->Beta var", Z.var(ddof=1), (a * b) / ((a + b) ** 2 * (a + b + 1)))
"""
    ),
    code(
        """n, j = 10, 3
U = rng.uniform(size=(N // 10, n))
Uj = np.sort(U, axis=1)[:, j - 1]
mean_truth = j / (n + 1)
var_truth = j * (n - j + 1) / ((n + 1) ** 2 * (n + 2))
check("order stat mean", Uj.mean(), mean_truth)
check("order stat var", Uj.var(ddof=1), var_truth)
"""
    ),
    code(
        """lam = 1.5
X = rng.exponential(scale=1 / lam, size=N)
Y = rng.exponential(scale=1 / lam, size=N)
M = np.maximum(X, Y)
R = X + 0.5 * Y
check("max expo mean", M.mean(), 3 / (2 * lam))
check("max expo var", M.var(ddof=1), 5 / (4 * lam ** 2))
check("equiv mean", R.mean(), 3 / (2 * lam))
check("equiv var", R.var(ddof=1), 5 / (4 * lam ** 2))
"""
    ),
    code(
        """# 1) Tosses until first head, p=0.4
p = 0.4
G = rng.geometric(p, size=N)
check("geom mean", G.mean(), 1 / p)
check("geom var", G.var(ddof=1), (1 - p) / (p ** 2))

# 2) Tosses until HH
M = 300_000
hh = np.empty(M, dtype=int)
for i in range(M):
    state = 0
    t = 0
    while state != 2:
        toss = rng.integers(0, 2)
        t += 1
        if state == 0:
            state = 1 if toss == 1 else 0
        else:
            state = 2 if toss == 1 else 0
    hh[i] = t
check("HH mean", hh.mean(), 6.0)
check("HH var", hh.var(ddof=1), 22.0)

# 3) Miner doors
M = 400_000
miner = np.empty(M)
for i in range(M):
    s = 0.0
    while True:
        d = rng.integers(0, 3)
        if d == 0:
            s += 3.0
            break
        if d == 1:
            s += 5.0
        else:
            s += 7.0
    miner[i] = s
check("miner mean", miner.mean(), 15.0)

# 4) Time to first important email
lam, p = 2.0, 0.3
X = rng.exponential(scale=1 / (lam * p), size=N)
check("important email mean", X.mean(), 1 / (lam * p))
check("important email var", X.var(ddof=1), 1 / (lam ** 2 * p ** 2))

# 5) Re-roll 4 fair coins if first result has <= 2 heads
X = rng.binomial(4, 0.5, size=N)
Y = rng.binomial(4, 0.5, size=N)
payoff = np.where(X <= 2, Y, X)
check("reroll EV", payoff.mean(), 19 / 8)

# 6) Random coin: p in {0.25, 0.75} equally likely, then toss until first head
choose = rng.integers(0, 2, size=N)
pvals = np.where(choose == 0, 0.25, 0.75)
mix = np.array([rng.geometric(pv) for pv in pvals])
check("mixture geom mean", mix.mean(), 8 / 3)
check("mixture geom var", mix.var(ddof=1), 8.0)

print("All HW9 + interview checks passed within 1%.")
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"wrote {OUT}")
