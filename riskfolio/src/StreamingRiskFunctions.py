""""""  #

"""
Copyright (c) 2020-2026, Dany Cajas
All rights reserved.
This work is licensed under BSD 3-Clause "New" or "Revised" License.
License available at https://github.com/dcajasn/Riskfolio-Lib/blob/master/LICENSE.txt
"""

import bisect
import numpy as np
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Literal

__all__ = [
    "StreamingRiskBase",
    "StreamingMAD",
    "StreamingSemiDeviation",
    "StreamingVaR_Hist",
    "StreamingCVaR_Hist",
    "StreamingMDD_Abs",
    "StreamingDaR",
    "StreamingCDaR",
    "create_streaming_risk",
]


class StreamingRiskBase(ABC):
    r"""
    Abstract base class for streaming risk measure calculators.

    Supports three operational modes:

    - ``init(X)``: Warm-start from historical batch data.
    - ``update(x)``: Permanently add a new observation.
    - ``recalculate(x)``: Temporary what-if evaluation without altering state.

    Supports two window modes:

    - ``'rolling'``: Fixed-size sliding window (deque of ``window_size``).
    - ``'expanding'``: Uses all data ever seen (no window bound).

    Parameters
    ----------
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(
        self,
        window_mode: Literal["rolling", "expanding"] = "expanding",
        window_size: int = 252,
    ):
        if window_mode not in ("rolling", "expanding"):
            raise ValueError("window_mode must be 'rolling' or 'expanding'")
        if window_mode == "rolling" and window_size < 2:
            raise ValueError("window_size must be >= 2 for rolling mode")

        self._window_mode = window_mode
        self._window_size = window_size
        self._count = 0
        self._initialized = False

        if window_mode == "rolling":
            self._buffer = deque(maxlen=window_size)
        else:
            self._buffer = None

    @property
    def window_mode(self) -> str:
        """Current window mode ('rolling' or 'expanding')."""
        return self._window_mode

    @property
    def window_size(self) -> int:
        """Window size for rolling mode."""
        return self._window_size

    @property
    def count(self) -> int:
        """Total observations processed since initialization."""
        return self._count

    @property
    def is_initialized(self) -> bool:
        """Whether init() has been called."""
        return self._initialized

    # --- Public API ---

    def init(self, X) -> float:
        r"""
        Warm-start from a batch of historical observations.

        Parameters
        ----------
        X : array_like
            Returns series. Will be flattened to 1D.

        Returns
        -------
        value : float
            Current risk measure value after initialization.

        Raises
        ------
        ValueError
            If fewer than 2 observations are provided.
        """
        a = np.asarray(X, dtype=np.float64).ravel()
        if len(a) < 2:
            raise ValueError("Need at least 2 observations to initialize")
        self._reset_state()
        self._batch_init(a)
        self._initialized = True
        return self.current_value

    def update(self, x: float) -> float:
        r"""
        Permanently add one new observation and return updated risk.

        Parameters
        ----------
        x : float
            New return observation.

        Returns
        -------
        value : float
            Updated risk measure value.

        Raises
        ------
        RuntimeError
            If ``init()`` has not been called.
        """
        if not self._initialized:
            raise RuntimeError("Must call init() before update()")
        x_val = float(x)
        evicted = self._push(x_val)
        self._incremental_update(x_val, evicted)
        return self.current_value

    def recalculate(self, x: float) -> float:
        r"""
        What-if: compute risk as if ``x`` were added, without modifying state.

        Parameters
        ----------
        x : float
            Hypothetical return observation.

        Returns
        -------
        value : float
            Risk measure value that would result from adding ``x``.

        Raises
        ------
        RuntimeError
            If ``init()`` has not been called.
        """
        if not self._initialized:
            raise RuntimeError("Must call init() before recalculate()")
        snapshot = self._snapshot()
        x_val = float(x)
        evicted = self._push(x_val)
        self._incremental_update(x_val, evicted)
        result = self.current_value
        self._restore(snapshot)
        return result

    @property
    @abstractmethod
    def current_value(self) -> float:
        """Return the current risk measure value from internal state."""
        ...

    # --- Internal hooks for subclasses ---

    @abstractmethod
    def _reset_state(self):
        """Reset all internal accumulators. Called at start of init()."""
        ...

    @abstractmethod
    def _batch_init(self, a: np.ndarray):
        """Initialize internal state from a flat 1D array. Called by init()."""
        ...

    @abstractmethod
    def _incremental_update(self, x_new: float, x_evicted: Optional[float]):
        r"""
        Update internal accumulators.

        Parameters
        ----------
        x_new : float
            The newly added observation.
        x_evicted : float or None
            The observation that fell off the rolling window, or None
            if expanding mode or window not yet full.
        """
        ...

    @abstractmethod
    def _snapshot(self) -> dict:
        """Return a snapshot of all mutable state for recalculate rollback."""
        ...

    @abstractmethod
    def _restore(self, snapshot: dict):
        """Restore state from a snapshot."""
        ...

    # --- Shared helpers ---

    def _push(self, x: float) -> Optional[float]:
        """Add x to the buffer. Returns evicted value for rolling, None otherwise."""
        evicted = None
        if self._window_mode == "rolling":
            if len(self._buffer) == self._buffer.maxlen:
                evicted = self._buffer[0]
            self._buffer.append(x)
        self._count += 1
        return evicted

    def _effective_count(self) -> int:
        """Number of observations currently in the effective window."""
        if self._window_mode == "rolling":
            return len(self._buffer)
        return self._count


class StreamingMAD(StreamingRiskBase):
    r"""
    Streaming Mean Absolute Deviation.

    .. math::
        \text{MAD}(X) = \frac{1}{T}\sum_{t=1}^{T}
        | X_{t} - \mathbb{E}(X_{t}) |

    Rolling mode:  O(window_size) per update.
    Expanding mode: O(n) per update (buffer-based recompute).

    Parameters
    ----------
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, window_mode="expanding", window_size=252):
        super().__init__(window_mode=window_mode, window_size=window_size)
        self._expanding_buffer = []
        self._cached_value = 0.0

    def _reset_state(self):
        self._expanding_buffer = []
        self._cached_value = 0.0
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, a: np.ndarray):
        if self._window_mode == "rolling":
            tail = a[-self._window_size:] if len(a) > self._window_size else a
            self._buffer = deque(tail, maxlen=self._window_size)
            self._count = len(a)
        else:
            self._expanding_buffer = list(a)
            self._count = len(a)
        self._recompute_from_buffer()

    def _recompute_from_buffer(self):
        if self._window_mode == "rolling":
            buf = np.array(self._buffer)
        else:
            buf = np.array(self._expanding_buffer)
        if len(buf) < 2:
            self._cached_value = 0.0
            return
        mu = np.mean(buf)
        self._cached_value = np.mean(np.absolute(buf - mu))

    def _incremental_update(self, x_new, x_evicted):
        if self._window_mode == "expanding":
            self._expanding_buffer.append(x_new)
        self._recompute_from_buffer()

    @property
    def current_value(self) -> float:
        return self._cached_value

    def _snapshot(self) -> dict:
        return {
            "cached_value": self._cached_value,
            "count": self._count,
            "buffer": list(self._buffer) if self._window_mode == "rolling" else None,
            "expanding_buffer": (
                list(self._expanding_buffer)
                if self._window_mode == "expanding"
                else None
            ),
        }

    def _restore(self, snap: dict):
        self._cached_value = snap["cached_value"]
        self._count = snap["count"]
        if self._window_mode == "rolling" and snap["buffer"] is not None:
            self._buffer = deque(snap["buffer"], maxlen=self._window_size)
        if self._window_mode == "expanding" and snap["expanding_buffer"] is not None:
            self._expanding_buffer = list(snap["expanding_buffer"])


class StreamingSemiDeviation(StreamingRiskBase):
    r"""
    Streaming Semi Deviation.

    .. math::
        \text{SemiDev}(X) = \left [ \frac{1}{T-1}\sum_{t=1}^{T}
        \min (X_{t} - \mathbb{E}(X_{t}), 0)^2 \right ]^{1/2}

    Rolling mode:  O(window_size) per update.
    Expanding mode: O(n) per update (buffer-based recompute).

    Parameters
    ----------
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, window_mode="expanding", window_size=252):
        super().__init__(window_mode=window_mode, window_size=window_size)
        self._expanding_buffer = []
        self._cached_value = 0.0

    def _reset_state(self):
        self._expanding_buffer = []
        self._cached_value = 0.0
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, a: np.ndarray):
        if self._window_mode == "rolling":
            tail = a[-self._window_size:] if len(a) > self._window_size else a
            self._buffer = deque(tail, maxlen=self._window_size)
            self._count = len(a)
        else:
            self._expanding_buffer = list(a)
            self._count = len(a)
        self._recompute_from_buffer()

    def _recompute_from_buffer(self):
        if self._window_mode == "rolling":
            buf = np.array(self._buffer)
        else:
            buf = np.array(self._expanding_buffer)
        T = len(buf)
        if T < 2:
            self._cached_value = 0.0
            return
        mu = np.mean(buf)
        # Replicate exact formula from RiskFunctions.py:139-141
        # value = mu - a; then take entries where value >= 0 (returns <= mean)
        diff = mu - buf
        downside = diff[diff >= 0]
        if len(downside) == 0:
            self._cached_value = 0.0
        else:
            self._cached_value = np.sqrt(np.sum(np.power(downside, 2)) / (T - 1))

    def _incremental_update(self, x_new, x_evicted):
        if self._window_mode == "expanding":
            self._expanding_buffer.append(x_new)
        self._recompute_from_buffer()

    @property
    def current_value(self) -> float:
        return self._cached_value

    def _snapshot(self) -> dict:
        return {
            "cached_value": self._cached_value,
            "count": self._count,
            "buffer": list(self._buffer) if self._window_mode == "rolling" else None,
            "expanding_buffer": (
                list(self._expanding_buffer)
                if self._window_mode == "expanding"
                else None
            ),
        }

    def _restore(self, snap: dict):
        self._cached_value = snap["cached_value"]
        self._count = snap["count"]
        if self._window_mode == "rolling" and snap["buffer"] is not None:
            self._buffer = deque(snap["buffer"], maxlen=self._window_size)
        if self._window_mode == "expanding" and snap["expanding_buffer"] is not None:
            self._expanding_buffer = list(snap["expanding_buffer"])


class StreamingVaR_Hist(StreamingRiskBase):
    r"""
    Streaming Historical Value at Risk.

    .. math::
        \text{VaR}_{\alpha}(X) = -\inf_{t \in (0,T)} \left \{ X_{t} \in
        \mathbb{R}: F_{X}(X_{t})>\alpha \right \}

    Maintains a sorted list for O(n) insert/remove where n = window_size.

    Parameters
    ----------
    alpha : float, optional
        Significance level of VaR. The default is 0.05.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, alpha=0.05, window_mode="expanding", window_size=252):
        super().__init__(window_mode=window_mode, window_size=window_size)
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        self._alpha = alpha
        self._sorted = []
        self._cached_value = 0.0

    @property
    def alpha(self):
        """Significance level."""
        return self._alpha

    def _reset_state(self):
        self._sorted = []
        self._cached_value = 0.0
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, a: np.ndarray):
        if self._window_mode == "rolling":
            tail = a[-self._window_size:] if len(a) > self._window_size else a
            self._buffer = deque(tail, maxlen=self._window_size)
            self._sorted = sorted(tail.tolist())
            self._count = len(a)
        else:
            self._sorted = sorted(a.tolist())
            self._count = len(a)
        self._update_var()

    def _update_var(self):
        T = len(self._sorted)
        if T < 1:
            self._cached_value = 0.0
            return
        index = int(np.ceil(self._alpha * T)) - 1
        index = max(0, min(index, T - 1))
        self._cached_value = -self._sorted[index]

    def _remove_from_sorted(self, val):
        """Remove one occurrence of val from the sorted list."""
        idx = bisect.bisect_left(self._sorted, val)
        # Scan forward for exact match (float precision)
        while idx < len(self._sorted):
            if self._sorted[idx] == val:
                self._sorted.pop(idx)
                return
            if self._sorted[idx] > val:
                break
            idx += 1
        # Fallback: linear scan for near-match
        for i, v in enumerate(self._sorted):
            if v == val:
                self._sorted.pop(i)
                return

    def _incremental_update(self, x_new, x_evicted):
        if x_evicted is not None:
            self._remove_from_sorted(x_evicted)
        bisect.insort(self._sorted, x_new)
        self._update_var()

    @property
    def current_value(self) -> float:
        return self._cached_value

    def _snapshot(self) -> dict:
        return {
            "sorted": list(self._sorted),
            "cached_value": self._cached_value,
            "count": self._count,
            "buffer": list(self._buffer) if self._window_mode == "rolling" else None,
        }

    def _restore(self, snap: dict):
        self._sorted = list(snap["sorted"])
        self._cached_value = snap["cached_value"]
        self._count = snap["count"]
        if self._window_mode == "rolling" and snap["buffer"] is not None:
            self._buffer = deque(snap["buffer"], maxlen=self._window_size)


class StreamingCVaR_Hist(StreamingRiskBase):
    r"""
    Streaming Historical Conditional Value at Risk.

    .. math::
        \text{CVaR}_{\alpha}(X) = \text{VaR}_{\alpha}(X) +
        \frac{1}{\alpha T} \sum_{t=1}^{T} \max(-X_{t} -
        \text{VaR}_{\alpha}(X), 0)

    Shares the sorted-list approach with VaR.

    Parameters
    ----------
    alpha : float, optional
        Significance level of CVaR. The default is 0.05.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, alpha=0.05, window_mode="expanding", window_size=252):
        super().__init__(window_mode=window_mode, window_size=window_size)
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        self._alpha = alpha
        self._sorted = []
        self._cached_value = 0.0

    @property
    def alpha(self):
        """Significance level."""
        return self._alpha

    def _reset_state(self):
        self._sorted = []
        self._cached_value = 0.0
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, a: np.ndarray):
        if self._window_mode == "rolling":
            tail = a[-self._window_size:] if len(a) > self._window_size else a
            self._buffer = deque(tail, maxlen=self._window_size)
            self._sorted = sorted(tail.tolist())
            self._count = len(a)
        else:
            self._sorted = sorted(a.tolist())
            self._count = len(a)
        self._update_cvar()

    def _update_cvar(self):
        T = len(self._sorted)
        if T < 1:
            self._cached_value = 0.0
            return
        index = int(np.ceil(self._alpha * T)) - 1
        index = max(0, min(index, T - 1))
        # Replicate exact formula from RiskFunctions.py:300-304
        threshold = self._sorted[index]
        sum_var = 0.0
        for i in range(index + 1):
            sum_var += self._sorted[i] - threshold
        self._cached_value = -threshold - sum_var / (self._alpha * T)

    def _remove_from_sorted(self, val):
        """Remove one occurrence of val from the sorted list."""
        idx = bisect.bisect_left(self._sorted, val)
        while idx < len(self._sorted):
            if self._sorted[idx] == val:
                self._sorted.pop(idx)
                return
            if self._sorted[idx] > val:
                break
            idx += 1
        for i, v in enumerate(self._sorted):
            if v == val:
                self._sorted.pop(i)
                return

    def _incremental_update(self, x_new, x_evicted):
        if x_evicted is not None:
            self._remove_from_sorted(x_evicted)
        bisect.insort(self._sorted, x_new)
        self._update_cvar()

    @property
    def current_value(self) -> float:
        return self._cached_value

    def _snapshot(self) -> dict:
        return {
            "sorted": list(self._sorted),
            "cached_value": self._cached_value,
            "count": self._count,
            "buffer": list(self._buffer) if self._window_mode == "rolling" else None,
        }

    def _restore(self, snap: dict):
        self._sorted = list(snap["sorted"])
        self._cached_value = snap["cached_value"]
        self._count = snap["count"]
        if self._window_mode == "rolling" and snap["buffer"] is not None:
            self._buffer = deque(snap["buffer"], maxlen=self._window_size)


class StreamingMDD_Abs(StreamingRiskBase):
    r"""
    Streaming Maximum Drawdown using uncompounded cumulative returns.

    .. math::
        \text{MDD}(X) = \max_{j \in (0,T)} \left [\max_{t \in (0,j)}
        \left ( \sum_{i=0}^{t}X_{i} \right ) - \sum_{i=0}^{j}X_{i}  \right ]

    Expanding mode: O(1) per update (naturally streaming).
    Rolling mode:  O(window_size) per update (recompute on eviction).

    Parameters
    ----------
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, window_mode="expanding", window_size=252):
        super().__init__(window_mode=window_mode, window_size=window_size)
        self._nav = 1.0
        self._peak = -99999.0
        self._max_dd = 0.0

    def _reset_state(self):
        self._nav = 1.0
        self._peak = -99999.0
        self._max_dd = 0.0
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _batch_init(self, a: np.ndarray):
        if self._window_mode == "rolling":
            tail = a[-self._window_size:] if len(a) > self._window_size else a
            self._buffer = deque(tail, maxlen=self._window_size)
            self._count = len(a)
            self._recompute_from_buffer()
        else:
            self._count = len(a)
            # Replicate exact logic from RiskFunctions.py:728-737
            prices = np.insert(a, 0, 1.0)
            nav_series = np.cumsum(prices)
            self._nav = nav_series[-1]
            self._peak = -99999.0
            self._max_dd = 0.0
            for v in nav_series:
                if v > self._peak:
                    self._peak = v
                dd = self._peak - v
                if dd > self._max_dd:
                    self._max_dd = dd

    def _recompute_from_buffer(self):
        buf = np.array(self._buffer)
        if len(buf) == 0:
            self._nav = 1.0
            self._peak = -99999.0
            self._max_dd = 0.0
            return
        prices = np.insert(buf, 0, 1.0)
        nav_series = np.cumsum(prices)
        self._nav = nav_series[-1]
        self._peak = -99999.0
        self._max_dd = 0.0
        for v in nav_series:
            if v > self._peak:
                self._peak = v
            dd = self._peak - v
            if dd > self._max_dd:
                self._max_dd = dd

    def _incremental_update(self, x_new, x_evicted):
        if self._window_mode == "rolling":
            self._recompute_from_buffer()
        else:
            # O(1) expanding update
            self._nav += x_new
            if self._nav > self._peak:
                self._peak = self._nav
            dd = self._peak - self._nav
            if dd > self._max_dd:
                self._max_dd = dd

    @property
    def current_value(self) -> float:
        return self._max_dd

    def _snapshot(self) -> dict:
        return {
            "nav": self._nav,
            "peak": self._peak,
            "max_dd": self._max_dd,
            "count": self._count,
            "buffer": list(self._buffer) if self._window_mode == "rolling" else None,
        }

    def _restore(self, snap: dict):
        self._nav = snap["nav"]
        self._peak = snap["peak"]
        self._max_dd = snap["max_dd"]
        self._count = snap["count"]
        if self._window_mode == "rolling" and snap["buffer"] is not None:
            self._buffer = deque(snap["buffer"], maxlen=self._window_size)


class StreamingDaR(StreamingRiskBase):
    r"""
    Streaming Drawdown at Risk using uncompounded cumulative returns.

    .. math::
        \text{DaR}_{\alpha}(X) = \max_{j \in (0,T)} \left \{ \text{DD}(X,j)
        \in \mathbb{R}: F_{\text{DD}} \left ( \text{DD}(X,j) \right )< 1-\alpha
        \right \}

    Builds the drawdown path from returns, then extracts the alpha-quantile
    of the drawdown distribution (analogous to VaR on returns).

    Expanding mode: O(n) per update (sorted insert of new drawdown value).
    Rolling mode:   O(window_size * log(window_size)) per update (full recompute).

    Parameters
    ----------
    alpha : float, optional
        Significance level of DaR. The default is 0.05.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, alpha=0.05, window_mode="expanding", window_size=252):
        super().__init__(window_mode=window_mode, window_size=window_size)
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        self._alpha = alpha
        # NAV / peak tracking for expanding mode
        self._nav = 1.0
        self._peak = -99999.0
        # Sorted drawdown values (negative convention: DD[i] = -(peak - nav_i))
        self._sorted_dd = []
        self._cached_value = 0.0
        # Expanding mode: store raw returns so we can snapshot/restore
        self._expanding_buffer = []

    @property
    def alpha(self):
        """Significance level."""
        return self._alpha

    def _reset_state(self):
        self._nav = 1.0
        self._peak = -99999.0
        self._sorted_dd = []
        self._cached_value = 0.0
        self._expanding_buffer = []
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _build_drawdown_path(self, returns_array):
        """Build drawdown path from returns, matching RiskFunctions.DaR_Abs."""
        prices = np.insert(returns_array, 0, 1.0)
        nav_series = np.cumsum(prices)
        dd_values = []
        peak = -99999.0
        for v in nav_series:
            if v > peak:
                peak = v
            dd_values.append(-(peak - v))  # negative convention
        del dd_values[0]  # remove entry from prepended 1
        return dd_values, nav_series

    def _batch_init(self, a: np.ndarray):
        if self._window_mode == "rolling":
            tail = a[-self._window_size:] if len(a) > self._window_size else a
            self._buffer = deque(tail, maxlen=self._window_size)
            self._count = len(a)
            self._recompute_from_buffer()
        else:
            self._expanding_buffer = list(a)
            self._count = len(a)
            dd_values, nav_series = self._build_drawdown_path(a)
            self._sorted_dd = sorted(dd_values)
            self._nav = nav_series[-1]
            # Recompute peak from final state
            self._peak = -99999.0
            for v in nav_series:
                if v > self._peak:
                    self._peak = v
            self._update_dar()

    def _recompute_from_buffer(self):
        """Recompute from raw returns buffer (rolling mode or restore)."""
        if self._window_mode == "rolling":
            buf = np.array(self._buffer)
        else:
            buf = np.array(self._expanding_buffer)
        if len(buf) < 1:
            self._sorted_dd = []
            self._cached_value = 0.0
            self._nav = 1.0
            self._peak = -99999.0
            return
        dd_values, nav_series = self._build_drawdown_path(buf)
        self._sorted_dd = sorted(dd_values)
        self._nav = nav_series[-1]
        self._peak = -99999.0
        for v in nav_series:
            if v > self._peak:
                self._peak = v
        self._update_dar()

    def _update_dar(self):
        T = len(self._sorted_dd)
        if T < 1:
            self._cached_value = 0.0
            return
        index = int(np.ceil(self._alpha * T)) - 1
        index = max(0, min(index, T - 1))
        self._cached_value = -self._sorted_dd[index]

    def _incremental_update(self, x_new, x_evicted):
        if self._window_mode == "rolling":
            self._recompute_from_buffer()
        else:
            # Expanding: O(n) sorted insert of one new drawdown value
            self._expanding_buffer.append(x_new)
            self._nav += x_new
            if self._nav > self._peak:
                self._peak = self._nav
            new_dd = -(self._peak - self._nav)  # negative convention
            bisect.insort(self._sorted_dd, new_dd)
            self._update_dar()

    @property
    def current_value(self) -> float:
        return self._cached_value

    def _snapshot(self) -> dict:
        return {
            "nav": self._nav,
            "peak": self._peak,
            "sorted_dd": list(self._sorted_dd),
            "cached_value": self._cached_value,
            "count": self._count,
            "buffer": list(self._buffer) if self._window_mode == "rolling" else None,
            "expanding_buffer": (
                list(self._expanding_buffer)
                if self._window_mode == "expanding"
                else None
            ),
        }

    def _restore(self, snap: dict):
        self._nav = snap["nav"]
        self._peak = snap["peak"]
        self._sorted_dd = list(snap["sorted_dd"])
        self._cached_value = snap["cached_value"]
        self._count = snap["count"]
        if self._window_mode == "rolling" and snap["buffer"] is not None:
            self._buffer = deque(snap["buffer"], maxlen=self._window_size)
        if self._window_mode == "expanding" and snap["expanding_buffer"] is not None:
            self._expanding_buffer = list(snap["expanding_buffer"])


class StreamingCDaR(StreamingRiskBase):
    r"""
    Streaming Conditional Drawdown at Risk using uncompounded cumulative returns.

    .. math::
        \text{CDaR}_{\alpha}(X) = \text{DaR}_{\alpha}(X) + \frac{1}{\alpha T}
        \sum_{j=0}^{T} \max \left [ \text{DD}(X,j)
        - \text{DaR}_{\alpha}(X), 0 \right ]

    Builds the drawdown path from returns, then computes the conditional
    tail expectation beyond the DaR threshold (analogous to CVaR on returns).

    Expanding mode: O(n) per update (sorted insert of new drawdown value).
    Rolling mode:   O(window_size * log(window_size)) per update (full recompute).

    Parameters
    ----------
    alpha : float, optional
        Significance level of CDaR. The default is 0.05.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    """

    def __init__(self, alpha=0.05, window_mode="expanding", window_size=252):
        super().__init__(window_mode=window_mode, window_size=window_size)
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        self._alpha = alpha
        self._nav = 1.0
        self._peak = -99999.0
        self._sorted_dd = []
        self._cached_value = 0.0
        self._expanding_buffer = []

    @property
    def alpha(self):
        """Significance level."""
        return self._alpha

    def _reset_state(self):
        self._nav = 1.0
        self._peak = -99999.0
        self._sorted_dd = []
        self._cached_value = 0.0
        self._expanding_buffer = []
        self._count = 0
        if self._window_mode == "rolling":
            self._buffer = deque(maxlen=self._window_size)

    def _build_drawdown_path(self, returns_array):
        """Build drawdown path from returns, matching RiskFunctions.CDaR_Abs."""
        prices = np.insert(returns_array, 0, 1.0)
        nav_series = np.cumsum(prices)
        dd_values = []
        peak = -99999.0
        for v in nav_series:
            if v > peak:
                peak = v
            dd_values.append(-(peak - v))  # negative convention
        del dd_values[0]
        return dd_values, nav_series

    def _batch_init(self, a: np.ndarray):
        if self._window_mode == "rolling":
            tail = a[-self._window_size:] if len(a) > self._window_size else a
            self._buffer = deque(tail, maxlen=self._window_size)
            self._count = len(a)
            self._recompute_from_buffer()
        else:
            self._expanding_buffer = list(a)
            self._count = len(a)
            dd_values, nav_series = self._build_drawdown_path(a)
            self._sorted_dd = sorted(dd_values)
            self._nav = nav_series[-1]
            self._peak = -99999.0
            for v in nav_series:
                if v > self._peak:
                    self._peak = v
            self._update_cdar()

    def _recompute_from_buffer(self):
        if self._window_mode == "rolling":
            buf = np.array(self._buffer)
        else:
            buf = np.array(self._expanding_buffer)
        if len(buf) < 1:
            self._sorted_dd = []
            self._cached_value = 0.0
            self._nav = 1.0
            self._peak = -99999.0
            return
        dd_values, nav_series = self._build_drawdown_path(buf)
        self._sorted_dd = sorted(dd_values)
        self._nav = nav_series[-1]
        self._peak = -99999.0
        for v in nav_series:
            if v > self._peak:
                self._peak = v
        self._update_cdar()

    def _update_cdar(self):
        T = len(self._sorted_dd)
        if T < 1:
            self._cached_value = 0.0
            return
        index = int(np.ceil(self._alpha * T)) - 1
        index = max(0, min(index, T - 1))
        # Replicate exact formula from RiskFunctions.py:904-907
        threshold = self._sorted_dd[index]
        sum_var = 0.0
        for i in range(index + 1):
            sum_var += self._sorted_dd[i] - threshold
        self._cached_value = -threshold - sum_var / (self._alpha * T)

    def _incremental_update(self, x_new, x_evicted):
        if self._window_mode == "rolling":
            self._recompute_from_buffer()
        else:
            self._expanding_buffer.append(x_new)
            self._nav += x_new
            if self._nav > self._peak:
                self._peak = self._nav
            new_dd = -(self._peak - self._nav)
            bisect.insort(self._sorted_dd, new_dd)
            self._update_cdar()

    @property
    def current_value(self) -> float:
        return self._cached_value

    def _snapshot(self) -> dict:
        return {
            "nav": self._nav,
            "peak": self._peak,
            "sorted_dd": list(self._sorted_dd),
            "cached_value": self._cached_value,
            "count": self._count,
            "buffer": list(self._buffer) if self._window_mode == "rolling" else None,
            "expanding_buffer": (
                list(self._expanding_buffer)
                if self._window_mode == "expanding"
                else None
            ),
        }

    def _restore(self, snap: dict):
        self._nav = snap["nav"]
        self._peak = snap["peak"]
        self._sorted_dd = list(snap["sorted_dd"])
        self._cached_value = snap["cached_value"]
        self._count = snap["count"]
        if self._window_mode == "rolling" and snap["buffer"] is not None:
            self._buffer = deque(snap["buffer"], maxlen=self._window_size)
        if self._window_mode == "expanding" and snap["expanding_buffer"] is not None:
            self._expanding_buffer = list(snap["expanding_buffer"])


def create_streaming_risk(measure, window_mode="expanding", window_size=252, **kwargs):
    r"""
    Factory function mapping risk measure names to streaming classes.

    Parameters
    ----------
    measure : str
        One of: ``'MAD'``, ``'MSV'``, ``'VaR'``, ``'CVaR'``, ``'MDD'``,
        ``'DaR'``, ``'CDaR_DD'``.
    window_mode : str, optional
        ``'rolling'`` or ``'expanding'``. The default is ``'expanding'``.
    window_size : int, optional
        Window size for rolling mode. The default is 252.
    **kwargs
        Additional arguments passed to the streaming class constructor
        (e.g., ``alpha`` for VaR/CVaR).

    Returns
    -------
    StreamingRiskBase
        A streaming risk measure instance.

    Raises
    ------
    ValueError
        If ``measure`` is not recognized.
    """
    mapping = {
        "MAD": StreamingMAD,
        "MSV": StreamingSemiDeviation,
        "VaR": StreamingVaR_Hist,
        "CVaR": StreamingCVaR_Hist,
        "MDD": StreamingMDD_Abs,
        "DaR": StreamingDaR,
        "CDaR_DD": StreamingCDaR,
    }
    if measure not in mapping:
        raise ValueError(
            f"Unknown streaming measure: {measure}. "
            f"Available: {list(mapping.keys())}"
        )
    cls = mapping[measure]
    return cls(window_mode=window_mode, window_size=window_size, **kwargs)
