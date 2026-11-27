# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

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
  python main.py                  # synthetic demo
  python main.py prices.csv       # CSV with Date index + 'Close' column
"""

import sys
import numpy as np
import pandas as pd
from data import load_prices, synthetic_prices
from features import make_features
from model import select_n_states, RegimeHMM
from walk_forward import walk_forward
from evaluation import evaluate_forecast, regime_exposure_backtest, perf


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
