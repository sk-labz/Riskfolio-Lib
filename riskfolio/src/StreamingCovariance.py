""""""  #

"""
Copyright (c) 2020-2026, Dany Cajas
All rights reserved.
This work is licensed under BSD 3-Clause "New" or "Revised" License.
License available at https://github.com/dcajasn/Riskfolio-Lib/blob/master/LICENSE.txt
"""

import numpy as np
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Literal

__all__ = [
    "StreamingCovBase",
    "StreamingCovHist",
    "StreamingCovEWMA",
    "StreamingCovSemi",
    "StreamingCovShrinkage",
    "streaming_covar_matrix",
    "streaming_mean_vector",
]


class StreamingCovBase(ABC):
    r"""
    Abstract base class for streaming covariance estimation.

    Unlike scalar risk measures, covariance estimators work on
    multivariate data: each observation is a vector of n_assets returns.

    Parameters
    ----------
    n_assets : int
        Number of assets.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(
        self,
        n_assets: int,
        window_mode: Literal["rolling", "expanding"] = "expanding",
        window_size: int = 252,
    ):
        if n_assets < 1:
            raise ValueError("n_assets must be >= 1")
        if window_mode not in ("rolling", "expanding"):
            raise ValueError("window_mode must be 'rolling' or 'expanding'")
        if window_mode == "rolling" and window_size < 2:
            raise ValueError("window_size must be >= 2 for rolling mode")

        self._n_assets = n_assets
        self._window_mode = window_mode
        self._window_size = window_size
        self._count = 0
        self._initialized = False

        if window_mode == "rolling":
            self._buffer = deque(maxlen=window_size)
        else:
            self._buffer = None

    @property
    def n_assets(self) -> int:
        """Number of assets."""
        return self._n_assets

    @property
    def window_mode(self) -> str:
        """Current window mode."""
        return self._window_mode

    @property
    def window_size(self) -> int:
        """Window size for rolling mode."""
        return self._window_size

    @property
    def count(self) -> int:
        """Total observations processed."""
        return self._count

    @property
    def is_initialized(self) -> bool:
        """Whether init() has been called."""
        return self._initialized

    # --- Public API ---

    def init(self, X: np.ndarray) -> np.ndarray:
        r"""
        Initialize from batch data.

        Parameters
        ----------
        X : ndarray of shape (T, n_assets)
            Returns matrix.

        Returns
        -------
        cov : ndarray of shape (n_assets, n_assets)
            Covariance matrix.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self._n_assets:
            raise ValueError(f"X must have shape (T, {self._n_assets})")
        if X.shape[0] < 2:
            raise ValueError("Need at least 2 observations to initialize")
        self._reset()
        self._batch_init(X)
        self._initialized = True
        return self.current_cov

    def update(self, x: np.ndarray) -> np.ndarray:
        r"""
        Add one new observation vector.

        Parameters
        ----------
        x : ndarray of shape (n_assets,)
            New return observation for all assets.

        Returns
        -------
        cov : ndarray of shape (n_assets, n_assets)
            Updated covariance matrix.
        """
        if not self._initialized:
            raise RuntimeError("Must call init() before update()")
        x = np.asarray(x, dtype=np.float64).ravel()
        if len(x) != self._n_assets:
            raise ValueError(f"x must have length {self._n_assets}")
        evicted = self._push_vec(x)
        self._incremental_update(x, evicted)
        return self.current_cov

    @property
    @abstractmethod
    def current_cov(self) -> np.ndarray:
        """Current covariance matrix of shape (n_assets, n_assets)."""
        ...

    @property
    @abstractmethod
    def current_mean(self) -> np.ndarray:
        """Current mean vector of shape (n_assets,)."""
        ...

    @abstractmethod
    def _reset(self):
        ...

    @abstractmethod
    def _batch_init(self, X: np.ndarray):
        ...

    @abstractmethod
    def _incremental_update(self, x_new: np.ndarray,
                             x_evicted: Optional[np.ndarray]):
        ...

    def _push_vec(self, x: np.ndarray) -> Optional[np.ndarray]:
        """Add x to the buffer. Returns evicted array for rolling, None otherwise."""
        evicted = None
        if self._window_mode == "rolling":
            if len(self._buffer) == self._buffer.maxlen:
                evicted = self._buffer[0].copy()
            self._buffer.append(x.copy())
        self._count += 1
        return evicted

    def _effective_count(self) -> int:
        if self._window_mode == "rolling":
            return len(self._buffer)
        return self._count


class StreamingCovHist(StreamingCovBase):
    r"""
    Streaming sample covariance via Welford's multivariate algorithm.

    Matches ``ParamsEstimation.covar_matrix(method='hist')``, which uses
    ``np.cov(X, rowvar=False)`` = (1/(T-1)) * X_centered.T @ X_centered.

    Expanding mode: O(n_assets^2) per update (truly online via Welford).
    Rolling mode:  O(window_size * n_assets^2) per update (recompute).

    Parameters
    ----------
    n_assets : int
        Number of assets.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, n_assets, window_mode="expanding", window_size=252):
        super().__init__(n_assets, window_mode, window_size)
        self._n = 0
        self._mean = np.zeros(n_assets)
        self._C = np.zeros((n_assets, n_assets))

    def _reset(self):
        self._n = 0
        self._mean = np.zeros(self._n_assets)
        self._C = np.zeros((self._n_assets, self._n_assets))
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, X: np.ndarray):
        if self._window_mode == "rolling":
            tail = X[-self._window_size:] if len(X) > self._window_size else X
            self._buffer = deque(
                [tail[i] for i in range(len(tail))], maxlen=self._window_size
            )
            self._count = len(X)
            self._recompute_from_buffer()
        else:
            self._count = len(X)
            # Batch Welford
            for row in X:
                self._n += 1
                delta = row - self._mean
                self._mean = self._mean + delta / self._n
                delta2 = row - self._mean
                self._C += np.outer(delta, delta2)

    def _recompute_from_buffer(self):
        buf = np.array(list(self._buffer))
        self._n = len(buf)
        if self._n < 2:
            self._mean = (
                np.mean(buf, axis=0) if self._n > 0 else np.zeros(self._n_assets)
            )
            self._C = np.zeros((self._n_assets, self._n_assets))
            return
        self._mean = np.zeros(self._n_assets)
        self._C = np.zeros((self._n_assets, self._n_assets))
        self._n = 0
        for row in buf:
            self._n += 1
            delta = row - self._mean
            self._mean = self._mean + delta / self._n
            delta2 = row - self._mean
            self._C += np.outer(delta, delta2)

    def _incremental_update(self, x_new, x_evicted):
        if self._window_mode == "rolling":
            self._recompute_from_buffer()
        else:
            # Welford step
            self._n += 1
            delta = x_new - self._mean
            self._mean = self._mean + delta / self._n
            delta2 = x_new - self._mean
            self._C += np.outer(delta, delta2)

    @property
    def current_cov(self) -> np.ndarray:
        if self._n < 2:
            return np.zeros((self._n_assets, self._n_assets))
        return self._C / (self._n - 1)

    @property
    def current_mean(self) -> np.ndarray:
        return self._mean.copy()


class StreamingCovEWMA(StreamingCovBase):
    r"""
    Streaming EWMA covariance estimation.

    O(n_assets^2) per update. No buffer needed -- exponential decay
    handles old observations implicitly.

    Matches ``ParamsEstimation.covar_matrix(method='ewma1'|'ewma2')``.

    Parameters
    ----------
    n_assets : int
        Number of assets.
    d : float, optional
        Smoothing/decay factor. The default is 0.94.
    adjust : bool, optional
        If True, matches ``'ewma1'`` (pandas adjust=True).
        If False, matches ``'ewma2'`` (pandas adjust=False).
        The default is True.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, n_assets, d=0.94, adjust=True,
                 window_mode="expanding", window_size=252):
        super().__init__(n_assets, window_mode, window_size)
        self._d = d
        self._alpha = 1.0 - d
        self._adjust = adjust
        self._mu = np.zeros(n_assets)
        self._cov = np.zeros((n_assets, n_assets))
        self._sum_weights = 0.0
        self._t = 0

    def _reset(self):
        self._mu = np.zeros(self._n_assets)
        self._cov = np.zeros((self._n_assets, self._n_assets))
        self._sum_weights = 0.0
        self._t = 0
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, X: np.ndarray):
        self._count = len(X)
        if self._window_mode == "rolling":
            tail = X[-self._window_size:] if len(X) > self._window_size else X
            self._buffer = deque(
                [tail[i] for i in range(len(tail))], maxlen=self._window_size
            )
            # Process full sequence to build EWMA state
            for row in X:
                self._ewma_step(row)
        else:
            for row in X:
                self._ewma_step(row)

    def _ewma_step(self, x):
        self._t += 1
        if self._t == 1:
            self._mu = x.copy()
            self._cov = np.zeros((self._n_assets, self._n_assets))
            self._sum_weights = 1.0
        else:
            old_mu = self._mu.copy()
            if self._adjust:
                self._sum_weights = self._sum_weights * self._d + 1.0
                w = 1.0 / self._sum_weights
                self._mu = (1.0 - w) * self._mu + w * x
                delta = x - old_mu
                delta2 = x - self._mu
                self._cov = (1.0 - w) * self._cov + w * np.outer(delta, delta2)
            else:
                self._mu = self._d * self._mu + self._alpha * x
                delta = x - old_mu
                delta2 = x - self._mu
                self._cov = self._d * self._cov + self._alpha * np.outer(delta, delta2)

    def _incremental_update(self, x_new, x_evicted):
        # EWMA ignores eviction -- exponential decay handles it
        self._ewma_step(x_new)

    @property
    def current_cov(self) -> np.ndarray:
        return self._cov.copy()

    @property
    def current_mean(self) -> np.ndarray:
        return self._mu.copy()


class StreamingCovSemi(StreamingCovBase):
    r"""
    Streaming semi-covariance (downside covariance).

    Matches ``ParamsEstimation.covar_matrix(method='semi')``::

        mu = X.mean()
        a = X - mu
        a = minimum(a, 0)
        cov = (1/(T-1)) * a.T @ a

    Both modes use buffer-based recompute due to the mean-shift problem.

    Parameters
    ----------
    n_assets : int
        Number of assets.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, n_assets, window_mode="expanding", window_size=252):
        super().__init__(n_assets, window_mode, window_size)
        self._expanding_buffer = []
        self._cov = np.zeros((n_assets, n_assets))
        self._mean = np.zeros(n_assets)

    def _reset(self):
        self._expanding_buffer = []
        self._cov = np.zeros((self._n_assets, self._n_assets))
        self._mean = np.zeros(self._n_assets)
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, X: np.ndarray):
        if self._window_mode == "rolling":
            tail = X[-self._window_size:] if len(X) > self._window_size else X
            self._buffer = deque(
                [tail[i] for i in range(len(tail))], maxlen=self._window_size
            )
            self._count = len(X)
        else:
            self._expanding_buffer = [X[i] for i in range(len(X))]
            self._count = len(X)
        self._recompute()

    def _recompute(self):
        if self._window_mode == "rolling":
            buf = np.array(list(self._buffer))
        else:
            buf = np.array(self._expanding_buffer)
        T = len(buf)
        if T < 2:
            self._cov = np.zeros((self._n_assets, self._n_assets))
            self._mean = (
                np.mean(buf, axis=0) if T > 0 else np.zeros(self._n_assets)
            )
            return
        self._mean = np.mean(buf, axis=0)
        a = buf - self._mean
        a = np.minimum(a, np.zeros_like(a))
        self._cov = (1.0 / (T - 1)) * a.T @ a

    def _incremental_update(self, x_new, x_evicted):
        if self._window_mode == "expanding":
            self._expanding_buffer.append(x_new.copy())
        self._recompute()

    @property
    def current_cov(self) -> np.ndarray:
        return self._cov.copy()

    @property
    def current_mean(self) -> np.ndarray:
        return self._mean.copy()


class StreamingCovShrinkage(StreamingCovBase):
    r"""
    Streaming shrinkage covariance (Ledoit-Wolf, OAS, or basic shrinkage).

    Re-runs the sklearn estimator every ``recompute_interval`` observations.
    Between re-estimations, returns the cached covariance.

    Parameters
    ----------
    n_assets : int
        Number of assets.
    method : str, optional
        ``'ledoit'``, ``'oas'``, or ``'shrunk'``. The default is ``'ledoit'``.
    alpha : float, optional
        Shrinkage parameter for ``'shrunk'`` method. The default is 0.1.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    recompute_interval : int, optional
        Re-estimate every N observations. The default is 50.
    """

    def __init__(self, n_assets, method="ledoit", alpha=0.1,
                 window_mode="expanding", window_size=252,
                 recompute_interval=50):
        super().__init__(n_assets, window_mode, window_size)
        if method not in ("ledoit", "oas", "shrunk"):
            raise ValueError("method must be 'ledoit', 'oas', or 'shrunk'")
        self._method = method
        self._shrinkage_alpha = alpha
        self._recompute_interval = recompute_interval
        self._steps_since_recompute = 0
        self._cov = np.zeros((n_assets, n_assets))
        self._mean = np.zeros(n_assets)
        self._expanding_buffer = []

    def _reset(self):
        self._cov = np.zeros((self._n_assets, self._n_assets))
        self._mean = np.zeros(self._n_assets)
        self._expanding_buffer = []
        self._steps_since_recompute = 0
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, X: np.ndarray):
        if self._window_mode == "rolling":
            tail = X[-self._window_size:] if len(X) > self._window_size else X
            self._buffer = deque(
                [tail[i] for i in range(len(tail))], maxlen=self._window_size
            )
            self._count = len(X)
        else:
            self._expanding_buffer = [X[i] for i in range(len(X))]
            self._count = len(X)
        self._run_estimator()

    def _run_estimator(self):
        from sklearn import covariance as skcov

        if self._window_mode == "rolling":
            buf = np.array(list(self._buffer))
        else:
            buf = np.array(self._expanding_buffer)

        if len(buf) < 2:
            self._cov = np.zeros((self._n_assets, self._n_assets))
            self._mean = np.zeros(self._n_assets)
            return

        self._mean = np.mean(buf, axis=0)

        if self._method == "ledoit":
            est = skcov.LedoitWolf()
            est.fit(buf)
            self._cov = est.covariance_
        elif self._method == "oas":
            est = skcov.OAS()
            est.fit(buf)
            self._cov = est.covariance_
        elif self._method == "shrunk":
            est = skcov.ShrunkCovariance(shrinkage=self._shrinkage_alpha)
            est.fit(buf)
            self._cov = est.covariance_

        self._steps_since_recompute = 0

    def _incremental_update(self, x_new, x_evicted):
        if self._window_mode == "expanding":
            self._expanding_buffer.append(x_new.copy())
        self._steps_since_recompute += 1
        if self._steps_since_recompute >= self._recompute_interval:
            self._run_estimator()

    @property
    def current_cov(self) -> np.ndarray:
        return self._cov.copy()

    @property
    def current_mean(self) -> np.ndarray:
        return self._mean.copy()


def streaming_covar_matrix(
    n_assets,
    method="hist",
    d=0.94,
    alpha=0.1,
    window_mode="expanding",
    window_size=252,
    **kwargs,
) -> StreamingCovBase:
    r"""
    Factory matching the interface of ``ParamsEstimation.covar_matrix()``
    but returning a streaming estimator.

    Parameters
    ----------
    n_assets : int
        Number of assets.
    method : str, optional
        Estimation method. Supported: ``'hist'``, ``'ewma1'``, ``'ewma2'``,
        ``'semi'``, ``'ledoit'``, ``'oas'``, ``'shrunk'``.
        The default is ``'hist'``.
    d : float, optional
        Smoothing factor for EWMA. The default is 0.94.
    alpha : float, optional
        Shrinkage parameter. The default is 0.1.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.

    Returns
    -------
    StreamingCovBase
        A streaming covariance estimator.
    """
    if method == "hist":
        return StreamingCovHist(n_assets, window_mode, window_size)
    elif method in ("ewma1", "ewma2"):
        adjust = method == "ewma1"
        return StreamingCovEWMA(
            n_assets, d=d, adjust=adjust,
            window_mode=window_mode, window_size=window_size,
        )
    elif method == "semi":
        return StreamingCovSemi(n_assets, window_mode, window_size)
    elif method in ("ledoit", "oas", "shrunk"):
        return StreamingCovShrinkage(
            n_assets, method=method, alpha=alpha,
            window_mode=window_mode, window_size=window_size,
            **kwargs,
        )
    else:
        raise ValueError(
            f"Streaming not supported for method '{method}'. "
            f"Supported: hist, ewma1, ewma2, semi, ledoit, oas, shrunk"
        )


def streaming_mean_vector(
    n_assets,
    method="hist",
    d=0.94,
    window_mode="expanding",
    window_size=252,
) -> StreamingCovBase:
    r"""
    Returns a streaming covariance estimator that also tracks
    the mean vector. The mean is accessible via ``current_mean``.

    Parameters
    ----------
    n_assets : int
        Number of assets.
    method : str, optional
        Estimation method. The default is ``'hist'``.
    d : float, optional
        EWMA smoothing factor. The default is 0.94.
    window_mode : str, optional
        Window mode. The default is ``'expanding'``.
    window_size : int, optional
        Window size. The default is 252.

    Returns
    -------
    StreamingCovBase
        The covariance estimator whose ``current_mean`` property
        provides the streaming mean vector.
    """
    return streaming_covar_matrix(
        n_assets, method=method, d=d,
        window_mode=window_mode, window_size=window_size,
    )
