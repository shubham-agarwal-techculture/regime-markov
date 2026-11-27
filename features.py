# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------

import numpy as np
import pandas as pd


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
