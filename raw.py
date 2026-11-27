"""
Markov (HMM) market regime prediction system.

Pipeline
  1. Features      : log return, realized volatility, (optional) drawdown
  2. Model         : Gaussian HMM, number of states chosen by BIC
  3. Inference     : FORWARD-FILTERED probabilities only (no look-ahead).
                     hmmlearn's predict()/predict_proba() use the full sample
                     (Viterbi / forward-backward), which leaks the future.
  4. Prediction    : P(regime at t+h | data up to t) = alpha_t @ A^h
  5. Walk-forward  : periodic refit on past data only, filter forward between refits
  6. Evaluation    : regime stats, forecast accuracy vs persistence baseline,
                     simple regime-based exposure backtest

Usage
  python regime_system.py                  # synthetic demo
  python regime_system.py prices.csv       # CSV with Date index + 'Close' column
"""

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


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def make_features(prices: pd.Series, use_logabs=False, vol_win=None) -> pd.DataFrame:
    """
    Default: daily log return only. HMM emissions are assumed conditionally
    independent given the state, so smoothed/rolling features (e.g. 20d vol)
    are autocorrelated and tend to produce spurious extra states. If you want
    a second channel, log|ret| is a noisy-but-roughly-independent vol proxy.
    vol_win adds rolling vol anyway (use with care).
    """
    r = np.log(prices).diff()
    f = pd.DataFrame({"ret": r})
    if use_logabs:
        f["logabs"] = np.log(r.abs() + 1e-5)
    if vol_win:
        f["vol"] = r.rolling(vol_win).std()
    return f.dropna()


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class RegimeHMM:
    def __init__(self, n_states=3, n_restarts=5, seed=0):
        self.n_states, self.n_restarts, self.seed = n_states, n_restarts, seed
        self.model = None
        self.mean_ = self.std_ = None
        self.order_ = None  # raw state -> sorted label

    def fit(self, X: np.ndarray):
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-12
        Z = (X - self.mean_) / self.std_
        best, best_ll = None, -np.inf
        for k in range(self.n_restarts):
            m = GaussianHMM(
                self.n_states,
                covariance_type="full",
                n_iter=300,
                tol=1e-4,
                random_state=self.seed + k,
                min_covar=1e-4,
            )
            try:
                m.fit(Z)
                ll = m.score(Z)
            except Exception:
                continue
            if ll > best_ll:
                best, best_ll = m, ll
        if best is None:
            raise RuntimeError("HMM fit failed")
        self.model = best
        # label states by emission volatility of the return channel (col 0):
        # R0 = calmest ... R(K-1) = most turbulent
        ret_sd = np.array(
            [np.sqrt(best.covars_[k][0, 0]) for k in range(self.n_states)]
        )
        self.order_ = np.argsort(ret_sd)
        self.ll_ = best_ll
        self.n_obs_ = len(Z)
        return self

    def bic(self):
        k, d = self.n_states, self.model.means_.shape[1]
        n_params = k * (k - 1) + (k - 1) + k * d + k * d * (d + 1) / 2
        return -2 * self.ll_ + n_params * np.log(self.n_obs_)

    # sorted parameters ------------------------------------------------------
    @property
    def transmat(self):
        o = self.order_
        return self.model.transmat_[np.ix_(o, o)]

    def regime_params(self):
        o = self.order_
        mu = self.model.means_[o] * self.std_ + self.mean_
        sd = np.array([np.sqrt(self.model.covars_[k][0, 0]) for k in o]) * self.std_[0]
        return pd.DataFrame(
            {"mean_ret": mu[:, 0], "ret_sd": sd, "ann_vol": sd * np.sqrt(252)},
            index=[f"R{i}" for i in range(self.n_states)],
        )

    def expected_duration(self):
        return pd.Series(
            1 / (1 - np.diag(self.transmat)),
            index=[f"R{i}" for i in range(self.n_states)],
            name="exp_days",
        )

    def stationary(self):
        w, v = np.linalg.eig(self.transmat.T)
        p = np.real(v[:, np.argmin(np.abs(w - 1))])
        return p / p.sum()

    # inference --------------------------------------------------------------
    def filter(self, X: np.ndarray, prior=None) -> np.ndarray:
        """Forward algorithm: P(state_t | x_1..x_t). Returns (T, K), sorted labels."""
        Z = (X - self.mean_) / self.std_
        logB = self.model._compute_log_likelihood(Z)
        logA = np.log(self.model.transmat_ + 1e-300)
        a = (
            np.log(self.model.startprob_ + 1e-300)
            if prior is None
            else np.log(prior + 1e-300)
        )
        out = np.empty_like(logB)
        for t in range(len(Z)):
            if t > 0 or prior is not None:
                a = logsumexp(a[:, None] + logA, axis=0) if t > 0 else a
            a = a + logB[t]
            a -= logsumexp(a)
            out[t] = np.exp(a)
        return out[:, self.order_]

    def forecast(self, alpha_t: np.ndarray, h=1) -> np.ndarray:
        """P(regime at t+h | info up to t), in sorted labels."""
        return alpha_t @ np.linalg.matrix_power(self.transmat, h)


def select_n_states(X, candidates=(2, 3, 4), **kw):
    scores = {}
    for k in candidates:
        scores[k] = RegimeHMM(k, **kw).fit(X).bic()
    return min(scores, key=scores.get), scores


# --------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------
def walk_forward(
    feats: pd.DataFrame,
    n_states=3,
    min_train=750,
    refit_every=63,
    max_train=None,
    verbose=True,
):
    """
    Returns DataFrame with filtered probs p0..pK-1 (regime now) and
    f0..fK-1 (1-step-ahead forecast), using only past data at every step.
    Regime labels are volatility-sorted so they're comparable across refits.
    """
    X = feats.values
    T, K = len(X), n_states
    P = np.full((T, K), np.nan)
    F = np.full((T, K), np.nan)
    prev_trans = []
    for start in range(min_train, T, refit_every):
        lo = 0 if max_train is None else max(0, start - max_train)
        m = RegimeHMM(K).fit(X[lo:start])
        end = min(start + refit_every, T)
        # filter from the start of the training window so the filter is warmed up
        a = m.filter(X[lo:end])
        a = a[start - lo :]
        P[start:end] = a
        F[start:end] = a @ m.transmat
        prev_trans.append(m.transmat)
        if verbose:
            print(
                f"  refit @ {feats.index[start].date()}  train={start - lo}  LL={m.ll_:.3f}"
            )
    cols = lambda p: [f"{p}{i}" for i in range(K)]
    out = pd.DataFrame(
        np.hstack([P, F]), index=feats.index, columns=cols("p") + cols("f")
    )
    out["regime"] = np.nanargmax(np.where(np.isnan(P), -1, P), axis=1)
    out.loc[np.isnan(P).any(axis=1), "regime"] = np.nan
    out["next_regime"] = np.nanargmax(np.where(np.isnan(F), -1, F), axis=1)
    out.loc[np.isnan(F).any(axis=1), "next_regime"] = np.nan
    return out, np.array(prev_trans)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate_forecast(res: pd.DataFrame) -> pd.Series:
    d = res.dropna(subset=["regime", "next_regime"]).copy()
    realized = d["regime"].shift(-1)  # regime actually filtered at t+1
    d = d[realized.notna()]
    realized = realized.loc[d.index]
    acc_model = (d["next_regime"] == realized).mean()
    acc_persist = (d["regime"] == realized).mean()
    K = len([c for c in res.columns if c.startswith("f")])
    probs = d[[f"f{i}" for i in range(K)]].values
    nll = -np.log(probs[np.arange(len(d)), realized.astype(int).values] + 1e-12).mean()
    return pd.Series(
        {
            "acc_markov": acc_model,
            "acc_persistence": acc_persist,
            "log_loss_next_regime": nll,
            "n": len(d),
        }
    )


def regime_exposure_backtest(
    prices: pd.Series, res: pd.DataFrame, exposure=(1.0, 0.5, 0.0), cost_bps=2.0
) -> pd.DataFrame:
    """
    Probability-weighted exposure using the 1-step-ahead regime forecast.
    Position at close t is applied to return t+1  (no look-ahead).
    exposure: leverage per regime, ordered calm -> turbulent.
    """
    r = np.log(prices).diff().reindex(res.index)
    K = len(exposure)
    F = res[[f"f{i}" for i in range(K)]]
    w = (F * np.array(exposure)).sum(axis=1)
    pos = w.shift(1)  # decided at t-1 close, earns r_t
    turnover = pos.diff().abs().fillna(0)
    strat = pos * r - turnover * cost_bps / 1e4
    df = pd.DataFrame({"strategy": strat, "buy_hold": r}).dropna()
    return df


def perf(r: pd.Series, ann=252) -> dict:
    eq = np.exp(r.cumsum())
    dd = (eq / eq.cummax() - 1).min()
    return {
        "ann_ret": r.mean() * ann,
        "ann_vol": r.std() * np.sqrt(ann),
        "sharpe": r.mean() / r.std() * np.sqrt(ann) if r.std() > 0 else np.nan,
        "max_dd": dd,
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(path=None):
    truth = None
    if path:
        prices = load_prices(path)
    else:
        prices, truth = synthetic_prices()
        print("Using synthetic 3-regime data (true chain known).\n")

    feats = make_features(prices)

    k, bic = select_n_states(feats.values)
    print(f"BIC by #states: { {a: round(b, 1) for a, b in bic.items()} }  -> K={k}\n")

    full = RegimeHMM(k).fit(feats.values)
    print("Regime parameters (daily):\n", full.regime_params().round(5), "\n")
    print("Transition matrix:\n", pd.DataFrame(full.transmat).round(3), "\n")
    print("Expected durations:\n", full.expected_duration().round(1), "\n")
    print("Stationary dist:", full.stationary().round(3), "\n")

    print("Walk-forward:")
    res, _ = walk_forward(feats, n_states=k, verbose=False)
    print(evaluate_forecast(res).round(4), "\n")

    if truth is not None:
        t = truth.reindex(res.index)
        ok = res["regime"].notna()
        print(
            "Recovered vs true regime accuracy (live, filtered):",
            round((res.loc[ok, "regime"] == t[ok]).mean(), 3),
            "\n",
        )

    expo = tuple(np.linspace(1.0, 0.0, k))
    bt = regime_exposure_backtest(prices, res, exposure=expo)
    print("Backtest (exposure by regime, 2bp cost):")
    print(pd.DataFrame({c: perf(bt[c]) for c in bt}).round(3))

    latest = res.dropna().iloc[-1]
    print("\nLatest signal:", feats.index[-1].date())
    print(
        "  current regime probs:",
        latest[[f"p{i}" for i in range(k)]].round(3).to_dict(),
    )
    print(
        "  next-day forecast   :",
        latest[[f"f{i}" for i in range(k)]].round(3).to_dict(),
    )
    return res


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
