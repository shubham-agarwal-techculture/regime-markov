import sys
import warnings
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_prices(path: str) -> pd.Series:
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    return df["Close"].dropna()


def synthetic_prices(n=4000, seed=7) -> tuple[pd.Series, pd.Series]:
    """Prices from a known 3-regime Markov chain (bull / chop / crisis)."""
    rng = np.random.default_rng(seed)
    A = np.array([[0.985, 0.012, 0.003], [0.020, 0.970, 0.010], [0.030, 0.050, 0.920]])
    mu = np.array([0.0007, 0.0000, -0.0015])
    sd = np.array([0.006, 0.010, 0.025])
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.choice(3, p=A[s[t - 1]])
    r = rng.normal(mu[s], sd[s])
    idx = pd.bdate_range("2005-01-03", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(r)), idx, name="Close"), pd.Series(
        s, idx, name="true"
    )
