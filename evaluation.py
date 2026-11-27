# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

import numpy as np
import pandas as pd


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
