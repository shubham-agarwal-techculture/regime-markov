# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp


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
