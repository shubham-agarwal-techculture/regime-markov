# --------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------

import numpy as np
import pandas as pd
from model import RegimeHMM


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
