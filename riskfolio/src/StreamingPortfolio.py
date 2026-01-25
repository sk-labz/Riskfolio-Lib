""""""  #

"""
Copyright (c) 2020-2026, Dany Cajas
All rights reserved.
This work is licensed under BSD 3-Clause "New" or "Revised" License.
License available at https://github.com/dcajasn/Riskfolio-Lib/blob/master/LICENSE.txt
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List

from riskfolio.src.StreamingRiskFunctions import (
    StreamingRiskBase,
    StreamingMAD,
    StreamingSemiDeviation,
    StreamingVaR_Hist,
    StreamingCVaR_Hist,
    StreamingMDD_Abs,
    create_streaming_risk,
)
from riskfolio.src.StreamingCovariance import (
    StreamingCovBase,
    streaming_covar_matrix,
)

__all__ = [
    "StreamingPortfolioAnalytics",
]


class StreamingPortfolioAnalytics:
    r"""
    Streaming portfolio analytics wrapper.

    Combines streaming risk measures and streaming covariance estimation
    into a single object that processes multi-asset return observations
    and tracks portfolio-level metrics in real time.

    Parameters
    ----------
    weights : array_like of shape (n_assets,)
        Portfolio weights. Must sum to approximately 1.0 for a
        fully-invested portfolio.
    risk_measures : list of str, optional
        Risk measures to track. Available: ``'MAD'``, ``'MSV'``,
        ``'VaR'``, ``'CVaR'``, ``'MDD'``. The default is all five.
    cov_method : str, optional
        Covariance estimation method. See ``streaming_covar_matrix``.
        The default is ``'hist'``.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    alpha : float, optional
        Significance level for VaR/CVaR. The default is 0.05.
    rf : float, optional
        Risk-free rate for Sharpe ratio. The default is 0.0.
    cov_params : dict, optional
        Additional parameters for the covariance estimator (e.g., ``d``
        for EWMA). The default is ``{}``.
    """

    def __init__(
        self,
        weights,
        risk_measures=None,
        cov_method="hist",
        window_mode="expanding",
        window_size=252,
        alpha=0.05,
        rf=0.0,
        cov_params=None,
    ):
        self._weights = np.asarray(weights, dtype=np.float64).ravel()
        self._n_assets = len(self._weights)
        self._alpha = alpha
        self._rf = rf
        self._window_mode = window_mode
        self._window_size = window_size
        self._initialized = False

        # Running portfolio return accumulator
        self._return_sum = 0.0
        self._return_count = 0

        # Risk measures
        if risk_measures is None:
            risk_measures = ["MAD", "MSV", "VaR", "CVaR", "MDD"]
        self._risk_names = list(risk_measures)
        self._risk_measures: Dict[str, StreamingRiskBase] = {}
        for name in self._risk_names:
            kwargs = {}
            if name in ("VaR", "CVaR"):
                kwargs["alpha"] = alpha
            self._risk_measures[name] = create_streaming_risk(
                name,
                window_mode=window_mode,
                window_size=window_size,
                **kwargs,
            )

        # Covariance estimator
        cov_params = cov_params or {}
        self._cov_estimator: StreamingCovBase = streaming_covar_matrix(
            self._n_assets,
            method=cov_method,
            window_mode=window_mode,
            window_size=window_size,
            **cov_params,
        )

    @property
    def weights(self) -> np.ndarray:
        """Current portfolio weights."""
        return self._weights.copy()

    @property
    def n_assets(self) -> int:
        """Number of assets."""
        return self._n_assets

    @property
    def is_initialized(self) -> bool:
        """Whether init() has been called."""
        return self._initialized

    def init(self, returns) -> dict:
        r"""
        Warm-start from historical multi-asset returns.

        Parameters
        ----------
        returns : DataFrame or ndarray of shape (T, n_assets)
            Historical asset returns.

        Returns
        -------
        risks : dict
            Current values of all risk measures.
        """
        if isinstance(returns, pd.DataFrame):
            X = returns.values
        else:
            X = np.asarray(returns, dtype=np.float64)

        if X.ndim != 2 or X.shape[1] != self._n_assets:
            raise ValueError(
                f"returns must have shape (T, {self._n_assets})"
            )

        # Compute portfolio returns for each period
        port_returns = X @ self._weights

        # Initialize all risk measures with portfolio returns
        for rm in self._risk_measures.values():
            rm.init(port_returns)

        # Initialize covariance estimator with multi-asset returns
        self._cov_estimator.init(X)

        # Accumulate return stats
        self._return_sum = np.sum(port_returns)
        self._return_count = len(port_returns)

        self._initialized = True
        return self.get_all_risks()

    def update(self, returns_vec) -> dict:
        r"""
        Add one new multi-asset return observation.

        Parameters
        ----------
        returns_vec : array_like of shape (n_assets,)
            Return for each asset for this period.

        Returns
        -------
        risks : dict
            Updated values of all risk measures.
        """
        if not self._initialized:
            raise RuntimeError("Must call init() before update()")

        x = np.asarray(returns_vec, dtype=np.float64).ravel()
        if len(x) != self._n_assets:
            raise ValueError(f"returns_vec must have length {self._n_assets}")

        # Portfolio return for this period
        port_return = float(x @ self._weights)

        # Update all risk measures
        for rm in self._risk_measures.values():
            rm.update(port_return)

        # Update covariance
        self._cov_estimator.update(x)

        # Running mean
        self._return_sum += port_return
        self._return_count += 1

        return self.get_all_risks()

    def get_risk(self, measure: str) -> float:
        r"""
        Get current value of a specific risk measure.

        Parameters
        ----------
        measure : str
            Risk measure name.

        Returns
        -------
        value : float
        """
        if measure not in self._risk_measures:
            raise ValueError(
                f"Unknown measure: {measure}. "
                f"Available: {list(self._risk_measures.keys())}"
            )
        return self._risk_measures[measure].current_value

    def get_all_risks(self) -> dict:
        r"""
        Get current values of all risk measures.

        Returns
        -------
        risks : dict
            ``{measure_name: value}`` for all configured measures.
        """
        return {
            name: rm.current_value
            for name, rm in self._risk_measures.items()
        }

    def get_sharpe(self, measure: str = "MAD", rf: Optional[float] = None) -> float:
        r"""
        Compute risk-adjusted return ratio.

        .. math::
            \text{Sharpe}(X) = \frac{\mathbb{E}(R_p) - r_f}{\text{Risk}(R_p)}

        Parameters
        ----------
        measure : str, optional
            Risk measure to use as denominator. The default is ``'MAD'``.
        rf : float, optional
            Risk-free rate. Uses the value from __init__ if not provided.

        Returns
        -------
        sharpe : float
        """
        if rf is None:
            rf = self._rf
        risk = self.get_risk(measure)
        if risk == 0:
            return 0.0
        mean_return = self._return_sum / max(self._return_count, 1)
        return (mean_return - rf) / risk

    def get_portfolio_variance(self) -> float:
        r"""
        Portfolio variance from streaming covariance.

        .. math::
            \sigma_p^2 = w^T \Sigma w

        Returns
        -------
        variance : float
        """
        cov = self._cov_estimator.current_cov
        return float(self._weights @ cov @ self._weights)

    def get_portfolio_volatility(self) -> float:
        r"""
        Portfolio volatility (standard deviation).

        Returns
        -------
        volatility : float
        """
        return np.sqrt(max(self.get_portfolio_variance(), 0.0))

    def get_covariance_matrix(self) -> np.ndarray:
        r"""
        Current covariance matrix.

        Returns
        -------
        cov : ndarray of shape (n_assets, n_assets)
        """
        return self._cov_estimator.current_cov

    def get_correlation_matrix(self) -> np.ndarray:
        r"""
        Current correlation matrix derived from streaming covariance.

        Returns
        -------
        corr : ndarray of shape (n_assets, n_assets)
        """
        cov = self._cov_estimator.current_cov
        std = np.sqrt(np.diag(cov))
        # Avoid division by zero
        std = np.where(std == 0, 1.0, std)
        corr = cov / np.outer(std, std)
        np.fill_diagonal(corr, 1.0)
        return corr

    def get_mean_return(self) -> float:
        r"""
        Mean portfolio return.

        Returns
        -------
        mean : float
        """
        if self._return_count == 0:
            return 0.0
        return self._return_sum / self._return_count

    def set_weights(self, weights) -> dict:
        r"""
        Update portfolio weights. Triggers recomputation of portfolio-level
        metrics on the next update. Does NOT re-initialize risk measures
        since historical portfolio returns would change.

        For a clean re-start with new weights, call ``init()`` again after
        ``set_weights()``.

        Parameters
        ----------
        weights : array_like of shape (n_assets,)
            New portfolio weights.

        Returns
        -------
        risks : dict
            Current risk values (unchanged until next update).
        """
        w = np.asarray(weights, dtype=np.float64).ravel()
        if len(w) != self._n_assets:
            raise ValueError(f"weights must have length {self._n_assets}")
        self._weights = w
        return self.get_all_risks()

    def get_snapshot(self) -> dict:
        r"""
        Get a complete snapshot of current portfolio analytics state.

        Returns
        -------
        snapshot : dict
            Contains risks, volatility, sharpe, mean return, and more.
        """
        risks = self.get_all_risks()
        return {
            "risks": risks,
            "portfolio_volatility": self.get_portfolio_volatility(),
            "portfolio_variance": self.get_portfolio_variance(),
            "mean_return": self.get_mean_return(),
            "sharpe_MAD": self.get_sharpe("MAD") if "MAD" in risks else None,
            "sharpe_CVaR": self.get_sharpe("CVaR") if "CVaR" in risks else None,
            "observation_count": self._return_count,
            "weights": self._weights.tolist(),
        }
