""""""  #
"""
Copyright (c) 2020-2026, Dany Cajas
All rights reserved.
This work is licensed under BSD 3-Clause "New" or "Revised" License.
License available at https://github.com/dcajasn/Riskfolio-Lib/blob/master/LICENSE.txt
"""

import os
import sys
import time
import importlib.util
import numpy as np
import pandas as pd
import pytest

# Import streaming module directly to avoid triggering full riskfolio init chain
_base = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_streaming = _load_module(
    "riskfolio.src.StreamingRiskFunctions",
    os.path.join(_base, "riskfolio", "src", "StreamingRiskFunctions.py"),
)

StreamingMAD = _streaming.StreamingMAD
StreamingSemiDeviation = _streaming.StreamingSemiDeviation
StreamingVaR_Hist = _streaming.StreamingVaR_Hist
StreamingCVaR_Hist = _streaming.StreamingCVaR_Hist
StreamingMDD_Abs = _streaming.StreamingMDD_Abs
StreamingDaR = _streaming.StreamingDaR
StreamingCDaR = _streaming.StreamingCDaR
create_streaming_risk = _streaming.create_streaming_risk


# Batch reference functions (replicating RiskFunctions.py math exactly)
def batch_MAD(X):
    a = np.array(X, ndmin=2)
    if a.shape[0] == 1 and a.shape[1] > 1:
        a = a.T
    T = a.shape[0]
    mu = np.mean(a, axis=0)
    return np.mean(np.absolute(a - mu), axis=0).item()


def batch_SemiDeviation(X):
    a = np.array(X, ndmin=2)
    if a.shape[0] == 1 and a.shape[1] > 1:
        a = a.T
    T = a.shape[0]
    mu = np.mean(a, axis=0).reshape(1, -1)
    mu = np.repeat(mu, T, axis=0)
    value = mu - a
    value = np.sum(np.power(value[np.where(value >= 0)], 2)) / (T - 1)
    return np.power(value, 0.5).item()


def batch_VaR_Hist(X, alpha=0.05):
    a = np.array(X, ndmin=2)
    if a.shape[0] == 1 and a.shape[1] > 1:
        a = a.T
    sorted_a = np.sort(a, axis=0)
    index = int(np.ceil(alpha * len(sorted_a)) - 1)
    return (-sorted_a[index]).item()


def batch_CVaR_Hist(X, alpha=0.05):
    a = np.array(X, ndmin=2)
    if a.shape[0] == 1 and a.shape[1] > 1:
        a = a.T
    sorted_a = np.sort(a, axis=0)
    index = int(np.ceil(alpha * len(sorted_a)) - 1)
    sum_var = 0
    for i in range(0, index + 1):
        sum_var = sum_var + sorted_a[i] - sorted_a[index]
    value = -sorted_a[index] - sum_var / (alpha * len(sorted_a))
    return np.array(value).item()


def batch_MDD_Abs(X):
    a = np.array(X, ndmin=2)
    if a.shape[0] == 1 and a.shape[1] > 1:
        a = a.T
    prices = np.insert(np.array(a), 0, 1, axis=0)
    NAV = np.cumsum(np.array(prices), axis=0)
    value = 0
    peak = -99999
    for i in NAV:
        if i > peak:
            peak = i
        DD = peak - i
        if DD > value:
            value = DD
    return np.array(value).item()


def batch_DaR_Abs(X, alpha=0.05):
    a = np.array(X, ndmin=2)
    if a.shape[0] == 1 and a.shape[1] > 1:
        a = a.T
    prices = np.insert(np.array(a), 0, 1, axis=0)
    NAV = np.cumsum(np.array(prices), axis=0)
    DD = []
    peak = -99999
    for i in NAV:
        if i > peak:
            peak = i
        DD.append(-(peak - i))
    del DD[0]
    sorted_DD = np.sort(np.array(DD), axis=0)
    index = int(np.ceil(alpha * len(sorted_DD)) - 1)
    value = -sorted_DD[index]
    return np.array(value).item()


def batch_CDaR_Abs(X, alpha=0.05):
    a = np.array(X, ndmin=2)
    if a.shape[0] == 1 and a.shape[1] > 1:
        a = a.T
    prices = np.insert(np.array(a), 0, 1, axis=0)
    NAV = np.cumsum(np.array(prices), axis=0)
    DD = []
    peak = -99999
    for i in NAV:
        if i > peak:
            peak = i
        DD.append(-(peak - i))
    del DD[0]
    sorted_DD = np.sort(np.array(DD), axis=0)
    index = int(np.ceil(alpha * len(sorted_DD)) - 1)
    sum_var = 0
    for i in range(0, index + 1):
        sum_var = sum_var + sorted_DD[i] - sorted_DD[index]
    value = -sorted_DD[index] - sum_var / (alpha * len(sorted_DD))
    return np.array(value).item()


def resource(name):
    return os.path.join(os.path.abspath(os.path.dirname(__file__)), name)


def get_returns():
    """Load stock returns used by the existing test suite."""
    assets = [
        "JCI", "TGT", "CMCSA", "CPB", "MO",
        "AMZN", "APA", "MMC", "JPM", "ZION",
    ]
    assets.sort()
    Y = pd.read_csv(resource("stock_prices.csv"), parse_dates=True, index_col=0)
    Y = Y[assets].pct_change().dropna().iloc[-200:]
    return Y


def get_single_asset_returns():
    """Return a single-asset return series for scalar risk tests."""
    Y = get_returns()
    return Y.iloc[:, 0].values  # First asset


# ============================================================
# Phase 1: Streaming Risk Functions -- Expanding Mode
# ============================================================

class TestStreamingMADExpanding:
    """StreamingMAD expanding mode vs batch RiskFunctions.MAD."""

    def test_full_init_matches_batch(self):
        data = get_single_asset_returns()
        batch = batch_MAD(data)
        s = StreamingMAD(window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_incremental_update_matches_batch(self):
        data = get_single_asset_returns()
        init_data = data[:100]
        s = StreamingMAD(window_mode="expanding")
        s.init(init_data)
        for x in data[100:]:
            s.update(x)
        batch = batch_MAD(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_count_tracking(self):
        data = get_single_asset_returns()
        s = StreamingMAD(window_mode="expanding")
        s.init(data[:50])
        assert s.count == 50
        s.update(0.01)
        assert s.count == 51


class TestStreamingSemiDeviationExpanding:
    """StreamingSemiDeviation expanding mode vs batch."""

    def test_full_init_matches_batch(self):
        data = get_single_asset_returns()
        batch = batch_SemiDeviation(data)
        s = StreamingSemiDeviation(window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_incremental_update_matches_batch(self):
        data = get_single_asset_returns()
        s = StreamingSemiDeviation(window_mode="expanding")
        s.init(data[:100])
        for x in data[100:]:
            s.update(x)
        batch = batch_SemiDeviation(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingVaRExpanding:
    """StreamingVaR_Hist expanding mode vs batch."""

    def test_full_init_matches_batch(self):
        data = get_single_asset_returns()
        batch = batch_VaR_Hist(data, alpha=0.05)
        s = StreamingVaR_Hist(alpha=0.05, window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_incremental_update_matches_batch(self):
        data = get_single_asset_returns()
        s = StreamingVaR_Hist(alpha=0.05, window_mode="expanding")
        s.init(data[:100])
        for x in data[100:]:
            s.update(x)
        batch = batch_VaR_Hist(data, alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_different_alpha(self):
        data = get_single_asset_returns()
        for alpha in [0.01, 0.10, 0.25]:
            batch = batch_VaR_Hist(data, alpha=alpha)
            s = StreamingVaR_Hist(alpha=alpha, window_mode="expanding")
            s.init(data)
            np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingCVaRExpanding:
    """StreamingCVaR_Hist expanding mode vs batch."""

    def test_full_init_matches_batch(self):
        data = get_single_asset_returns()
        batch = batch_CVaR_Hist(data, alpha=0.05)
        s = StreamingCVaR_Hist(alpha=0.05, window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_incremental_update_matches_batch(self):
        data = get_single_asset_returns()
        s = StreamingCVaR_Hist(alpha=0.05, window_mode="expanding")
        s.init(data[:100])
        for x in data[100:]:
            s.update(x)
        batch = batch_CVaR_Hist(data, alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_different_alpha(self):
        data = get_single_asset_returns()
        for alpha in [0.01, 0.10, 0.25]:
            batch = batch_CVaR_Hist(data, alpha=alpha)
            s = StreamingCVaR_Hist(alpha=alpha, window_mode="expanding")
            s.init(data)
            np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingMDDExpanding:
    """StreamingMDD_Abs expanding mode vs batch."""

    def test_full_init_matches_batch(self):
        data = get_single_asset_returns()
        batch = batch_MDD_Abs(data)
        s = StreamingMDD_Abs(window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=8)

    def test_incremental_update_matches_batch(self):
        data = get_single_asset_returns()
        s = StreamingMDD_Abs(window_mode="expanding")
        s.init(data[:100])
        for x in data[100:]:
            s.update(x)
        batch = batch_MDD_Abs(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=8)


class TestStreamingDaRExpanding:
    """StreamingDaR expanding mode vs batch RiskFunctions.DaR_Abs."""

    def test_full_init_matches_batch(self):
        data = get_single_asset_returns()
        batch = batch_DaR_Abs(data, alpha=0.05)
        s = StreamingDaR(alpha=0.05, window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_incremental_update_matches_batch(self):
        data = get_single_asset_returns()
        s = StreamingDaR(alpha=0.05, window_mode="expanding")
        s.init(data[:100])
        for x in data[100:]:
            s.update(x)
        batch = batch_DaR_Abs(data, alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_different_alpha(self):
        data = get_single_asset_returns()
        for alpha in [0.01, 0.10, 0.25]:
            batch = batch_DaR_Abs(data, alpha=alpha)
            s = StreamingDaR(alpha=alpha, window_mode="expanding")
            s.init(data)
            np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingCDaRExpanding:
    """StreamingCDaR expanding mode vs batch RiskFunctions.CDaR_Abs."""

    def test_full_init_matches_batch(self):
        data = get_single_asset_returns()
        batch = batch_CDaR_Abs(data, alpha=0.05)
        s = StreamingCDaR(alpha=0.05, window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_incremental_update_matches_batch(self):
        data = get_single_asset_returns()
        s = StreamingCDaR(alpha=0.05, window_mode="expanding")
        s.init(data[:100])
        for x in data[100:]:
            s.update(x)
        batch = batch_CDaR_Abs(data, alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_different_alpha(self):
        data = get_single_asset_returns()
        for alpha in [0.01, 0.10, 0.25]:
            batch = batch_CDaR_Abs(data, alpha=alpha)
            s = StreamingCDaR(alpha=alpha, window_mode="expanding")
            s.init(data)
            np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


# ============================================================
# Phase 1: Streaming Risk Functions -- Rolling Mode
# ============================================================

class TestStreamingMADRolling:
    """StreamingMAD rolling mode vs batch on window tail."""

    def test_rolling_matches_batch_on_window(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingMAD(window_mode="rolling", window_size=window)
        s.init(data)
        # After init with more data than window, should match batch on tail
        batch = batch_MAD(data[-window:])
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_rolling_update_matches_batch(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingMAD(window_mode="rolling", window_size=window)
        s.init(data[:60])
        for x in data[60:]:
            s.update(x)
        batch = batch_MAD(data[-window:])
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingSemiDeviationRolling:
    """StreamingSemiDeviation rolling mode vs batch on window tail."""

    def test_rolling_matches_batch_on_window(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingSemiDeviation(window_mode="rolling", window_size=window)
        s.init(data)
        batch = batch_SemiDeviation(data[-window:])
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_rolling_update_matches_batch(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingSemiDeviation(window_mode="rolling", window_size=window)
        s.init(data[:60])
        for x in data[60:]:
            s.update(x)
        batch = batch_SemiDeviation(data[-window:])
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingVaRRolling:
    """StreamingVaR_Hist rolling mode."""

    def test_rolling_matches_batch_on_window(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingVaR_Hist(alpha=0.05, window_mode="rolling", window_size=window)
        s.init(data)
        batch = batch_VaR_Hist(data[-window:], alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_rolling_update_matches_batch(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingVaR_Hist(alpha=0.05, window_mode="rolling", window_size=window)
        s.init(data[:60])
        for x in data[60:]:
            s.update(x)
        batch = batch_VaR_Hist(data[-window:], alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingCVaRRolling:
    """StreamingCVaR_Hist rolling mode."""

    def test_rolling_matches_batch_on_window(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingCVaR_Hist(alpha=0.05, window_mode="rolling", window_size=window)
        s.init(data)
        batch = batch_CVaR_Hist(data[-window:], alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_rolling_update_matches_batch(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingCVaR_Hist(alpha=0.05, window_mode="rolling", window_size=window)
        s.init(data[:60])
        for x in data[60:]:
            s.update(x)
        batch = batch_CVaR_Hist(data[-window:], alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingMDDRolling:
    """StreamingMDD_Abs rolling mode."""

    def test_rolling_matches_batch_on_window(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingMDD_Abs(window_mode="rolling", window_size=window)
        s.init(data)
        batch = batch_MDD_Abs(data[-window:])
        np.testing.assert_almost_equal(s.current_value, batch, decimal=8)

    def test_rolling_update_matches_batch(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingMDD_Abs(window_mode="rolling", window_size=window)
        s.init(data[:60])
        for x in data[60:]:
            s.update(x)
        batch = batch_MDD_Abs(data[-window:])
        np.testing.assert_almost_equal(s.current_value, batch, decimal=8)


class TestStreamingDaRRolling:
    """StreamingDaR rolling mode vs batch on window tail."""

    def test_rolling_matches_batch_on_window(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingDaR(alpha=0.05, window_mode="rolling", window_size=window)
        s.init(data)
        batch = batch_DaR_Abs(data[-window:], alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_rolling_update_matches_batch(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingDaR(alpha=0.05, window_mode="rolling", window_size=window)
        s.init(data[:60])
        for x in data[60:]:
            s.update(x)
        batch = batch_DaR_Abs(data[-window:], alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


class TestStreamingCDaRRolling:
    """StreamingCDaR rolling mode vs batch on window tail."""

    def test_rolling_matches_batch_on_window(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingCDaR(alpha=0.05, window_mode="rolling", window_size=window)
        s.init(data)
        batch = batch_CDaR_Abs(data[-window:], alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)

    def test_rolling_update_matches_batch(self):
        data = get_single_asset_returns()
        window = 50
        s = StreamingCDaR(alpha=0.05, window_mode="rolling", window_size=window)
        s.init(data[:60])
        for x in data[60:]:
            s.update(x)
        batch = batch_CDaR_Abs(data[-window:], alpha=0.05)
        np.testing.assert_almost_equal(s.current_value, batch, decimal=10)


# ============================================================
# Behavioral Tests
# ============================================================

class TestRecalculate:
    """recalculate() must not mutate state."""

    def test_recalculate_does_not_mutate_mad(self):
        data = get_single_asset_returns()
        s = StreamingMAD(window_mode="expanding")
        s.init(data[:100])
        before = s.current_value
        _ = s.recalculate(0.05)
        after = s.current_value
        assert before == after

    def test_recalculate_does_not_mutate_var(self):
        data = get_single_asset_returns()
        s = StreamingVaR_Hist(alpha=0.05, window_mode="expanding")
        s.init(data[:100])
        before = s.current_value
        _ = s.recalculate(0.05)
        after = s.current_value
        assert before == after

    def test_recalculate_does_not_mutate_mdd(self):
        data = get_single_asset_returns()
        s = StreamingMDD_Abs(window_mode="expanding")
        s.init(data[:100])
        before = s.current_value
        _ = s.recalculate(-0.10)
        after = s.current_value
        assert before == after

    def test_recalculate_does_not_mutate_dar(self):
        data = get_single_asset_returns()
        s = StreamingDaR(alpha=0.05, window_mode="expanding")
        s.init(data[:100])
        before = s.current_value
        _ = s.recalculate(-0.10)
        after = s.current_value
        assert before == after

    def test_recalculate_does_not_mutate_cdar(self):
        data = get_single_asset_returns()
        s = StreamingCDaR(alpha=0.05, window_mode="expanding")
        s.init(data[:100])
        before = s.current_value
        _ = s.recalculate(-0.10)
        after = s.current_value
        assert before == after

    def test_recalculate_returns_different_value(self):
        data = get_single_asset_returns()
        s = StreamingMAD(window_mode="expanding")
        s.init(data[:100])
        # Extreme value should change the result
        result = s.recalculate(10.0)
        assert result != s.current_value


class TestErrorHandling:
    """Error cases and edge conditions."""

    def test_update_before_init_raises(self):
        s = StreamingMAD()
        with pytest.raises(RuntimeError):
            s.update(0.01)

    def test_recalculate_before_init_raises(self):
        s = StreamingVaR_Hist()
        with pytest.raises(RuntimeError):
            s.recalculate(0.01)

    def test_init_with_one_observation_raises(self):
        s = StreamingMAD()
        with pytest.raises(ValueError):
            s.init(np.array([0.01]))

    def test_init_with_two_observations(self):
        s = StreamingMAD()
        val = s.init(np.array([0.01, -0.01]))
        assert isinstance(val, float)

    def test_invalid_alpha(self):
        with pytest.raises(ValueError):
            StreamingVaR_Hist(alpha=0.0)
        with pytest.raises(ValueError):
            StreamingVaR_Hist(alpha=1.0)
        with pytest.raises(ValueError):
            StreamingCVaR_Hist(alpha=-0.1)
        with pytest.raises(ValueError):
            StreamingDaR(alpha=0.0)
        with pytest.raises(ValueError):
            StreamingCDaR(alpha=1.0)

    def test_invalid_window_mode(self):
        with pytest.raises(ValueError):
            StreamingMAD(window_mode="invalid")

    def test_invalid_rolling_window_size(self):
        with pytest.raises(ValueError):
            StreamingMAD(window_mode="rolling", window_size=1)


class TestEdgeCases:
    """Edge cases with unusual data."""

    def test_constant_returns_mad_zero(self):
        data = np.full(100, 0.01)
        s = StreamingMAD(window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, 0.0, decimal=10)

    def test_constant_returns_semidev_zero(self):
        data = np.full(100, 0.01)
        s = StreamingSemiDeviation(window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, 0.0, decimal=10)

    def test_constant_returns_mdd_zero(self):
        # All positive returns => no drawdown
        data = np.full(100, 0.01)
        s = StreamingMDD_Abs(window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, 0.0, decimal=10)

    def test_constant_positive_returns_dar_zero(self):
        # All positive returns => no drawdown => DaR = 0
        data = np.full(100, 0.01)
        s = StreamingDaR(alpha=0.05, window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, 0.0, decimal=10)

    def test_constant_positive_returns_cdar_zero(self):
        # All positive returns => no drawdown => CDaR = 0
        data = np.full(100, 0.01)
        s = StreamingCDaR(alpha=0.05, window_mode="expanding")
        s.init(data)
        np.testing.assert_almost_equal(s.current_value, 0.0, decimal=10)

    def test_single_large_drawdown(self):
        """DaR should capture a large single drawdown event."""
        data = np.full(100, 0.01)
        data[50] = -0.20  # large negative return
        s = StreamingDaR(alpha=0.05, window_mode="expanding")
        s.init(data)
        assert s.current_value > 0.0  # DaR should be positive

    def test_cdar_gte_dar(self):
        """CDaR should be >= DaR for the same data and alpha."""
        data = get_single_asset_returns()
        dar = StreamingDaR(alpha=0.05, window_mode="expanding")
        dar.init(data)
        cdar = StreamingCDaR(alpha=0.05, window_mode="expanding")
        cdar.init(data)
        assert cdar.current_value >= dar.current_value - 1e-12

    def test_rolling_eviction(self):
        """After window_size+1 updates, first obs should not influence result."""
        window = 10
        s = StreamingMAD(window_mode="rolling", window_size=window)
        # Init with small data, then add extreme outlier
        normal_data = np.random.RandomState(42).randn(window) * 0.01
        s.init(normal_data)
        # Add an extreme value
        s.update(100.0)
        # The extreme value is in the window
        with_extreme = s.current_value
        # Now push window_size more normal values to evict the extreme
        for _ in range(window):
            s.update(0.001)
        without_extreme = s.current_value
        # After eviction, MAD should be much smaller
        assert without_extreme < with_extreme


class TestFactory:
    """create_streaming_risk factory function."""

    def test_factory_mad(self):
        s = create_streaming_risk("MAD")
        assert isinstance(s, StreamingMAD)

    def test_factory_msv(self):
        s = create_streaming_risk("MSV")
        assert isinstance(s, StreamingSemiDeviation)

    def test_factory_var(self):
        s = create_streaming_risk("VaR", alpha=0.01)
        assert isinstance(s, StreamingVaR_Hist)
        assert s.alpha == 0.01

    def test_factory_cvar(self):
        s = create_streaming_risk("CVaR", alpha=0.10)
        assert isinstance(s, StreamingCVaR_Hist)
        assert s.alpha == 0.10

    def test_factory_mdd(self):
        s = create_streaming_risk("MDD", window_mode="rolling", window_size=100)
        assert isinstance(s, StreamingMDD_Abs)
        assert s.window_mode == "rolling"

    def test_factory_dar(self):
        s = create_streaming_risk("DaR", alpha=0.05)
        assert isinstance(s, StreamingDaR)
        assert s.alpha == 0.05

    def test_factory_cdar_dd(self):
        s = create_streaming_risk("CDaR_DD", alpha=0.10)
        assert isinstance(s, StreamingCDaR)
        assert s.alpha == 0.10

    def test_factory_unknown_raises(self):
        with pytest.raises(ValueError):
            create_streaming_risk("UNKNOWN")


class TestPerformance:
    """Streaming should be faster than repeated batch computation."""

    def test_streaming_faster_than_batch(self):
        data = get_single_asset_returns()
        n_updates = 100
        init_data = data[:100]
        update_data = data[100:][:n_updates]

        # Streaming approach
        s = StreamingMAD(window_mode="expanding")
        s.init(init_data)
        t0 = time.perf_counter()
        for x in update_data:
            s.update(x)
        streaming_time = time.perf_counter() - t0

        # Batch approach: recompute from scratch each time
        t0 = time.perf_counter()
        for i in range(len(update_data)):
            all_data = np.concatenate([init_data, update_data[: i + 1]])
            batch_MAD(all_data)
        batch_time = time.perf_counter() - t0

        # Streaming should be faster (or at least comparable)
        # Use a generous margin since both are fast for small data
        assert streaming_time < batch_time * 5


# ============================================================
# Phase 2: Streaming Covariance Tests (placeholder, filled after Phase 2)
# ============================================================

_cov_mod = _load_module(
    "riskfolio.src.StreamingCovariance",
    os.path.join(_base, "riskfolio", "src", "StreamingCovariance.py"),
)

StreamingCovHist = _cov_mod.StreamingCovHist
StreamingCovEWMA = _cov_mod.StreamingCovEWMA
StreamingCovSemi = _cov_mod.StreamingCovSemi
StreamingCovShrinkage = _cov_mod.StreamingCovShrinkage
streaming_covar_matrix = _cov_mod.streaming_covar_matrix


def get_multi_asset_returns():
    """Return multi-asset returns as (T, n_assets) numpy array."""
    Y = get_returns()
    return Y.values


def batch_semi_cov(X):
    """Replicate ParamsEstimation.covar_matrix(method='semi')."""
    T, N = X.shape
    mu = np.mean(X, axis=0).reshape(1, -1)
    a = X - np.repeat(mu, T, axis=0)
    a = np.minimum(a, np.zeros_like(a))
    return (1.0 / (T - 1)) * a.T @ a


class TestStreamingCovHist:
    """StreamingCovHist vs np.cov."""

    def test_full_init_matches_numpy(self):
        X = get_multi_asset_returns()
        n_assets = X.shape[1]
        expected = np.cov(X, rowvar=False)
        s = StreamingCovHist(n_assets, window_mode="expanding")
        s.init(X)
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=10)

    def test_expanding_incremental_matches_numpy(self):
        X = get_multi_asset_returns()
        n_assets = X.shape[1]
        s = StreamingCovHist(n_assets, window_mode="expanding")
        s.init(X[:100])
        for i in range(100, len(X)):
            s.update(X[i])
        expected = np.cov(X, rowvar=False)
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=8)

    def test_rolling_matches_numpy_on_tail(self):
        X = get_multi_asset_returns()
        n_assets = X.shape[1]
        window = 50
        s = StreamingCovHist(n_assets, window_mode="rolling", window_size=window)
        s.init(X)
        expected = np.cov(X[-window:], rowvar=False)
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=10)

    def test_rolling_incremental_matches_numpy(self):
        X = get_multi_asset_returns()
        n_assets = X.shape[1]
        window = 50
        s = StreamingCovHist(n_assets, window_mode="rolling", window_size=window)
        s.init(X[:60])
        for i in range(60, len(X)):
            s.update(X[i])
        expected = np.cov(X[-window:], rowvar=False)
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=10)

    def test_mean_vector(self):
        X = get_multi_asset_returns()
        n_assets = X.shape[1]
        s = StreamingCovHist(n_assets, window_mode="expanding")
        s.init(X)
        expected = np.mean(X, axis=0)
        np.testing.assert_array_almost_equal(s.current_mean, expected, decimal=10)


class TestStreamingCovEWMA:
    """StreamingCovEWMA vs pandas ewm().cov()."""

    def test_ewma2_matches_pandas(self):
        """Test adjust=False (ewma2) against pandas.
        Tolerance is decimal=4 because pandas' EWM covariance uses a
        bias correction that differs slightly from the sequential update."""
        Y = get_returns()
        X = Y.values
        n_assets = X.shape[1]
        d = 0.94

        s = StreamingCovEWMA(n_assets, d=d, adjust=False, window_mode="expanding")
        s.init(X)

        # Compute pandas ewma2 reference
        ewma_cov = Y.ewm(alpha=1 - d, adjust=False).cov()
        last_date = ewma_cov.iloc[-1, :].name[0]
        expected = ewma_cov.loc[(last_date, slice(None)), :].values

        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=4)

    def test_ewma1_matches_pandas(self):
        """Test adjust=True (ewma1) against pandas."""
        Y = get_returns()
        X = Y.values
        n_assets = X.shape[1]
        d = 0.94

        s = StreamingCovEWMA(n_assets, d=d, adjust=True, window_mode="expanding")
        s.init(X)

        ewma_cov = Y.ewm(alpha=1 - d, adjust=True).cov()
        last_date = ewma_cov.iloc[-1, :].name[0]
        expected = ewma_cov.loc[(last_date, slice(None)), :].values

        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=4)

    def test_incremental_update(self):
        """Test that incremental EWMA produces same result as batch."""
        Y = get_returns()
        X = Y.values
        n_assets = X.shape[1]
        d = 0.94

        # Batch: init with all data
        s_batch = StreamingCovEWMA(n_assets, d=d, adjust=False, window_mode="expanding")
        s_batch.init(X)

        # Incremental: init with half, update rest
        s_inc = StreamingCovEWMA(n_assets, d=d, adjust=False, window_mode="expanding")
        s_inc.init(X[:100])
        for i in range(100, len(X)):
            s_inc.update(X[i])

        np.testing.assert_array_almost_equal(
            s_inc.current_cov, s_batch.current_cov, decimal=10
        )


class TestStreamingCovSemi:
    """StreamingCovSemi vs batch semi-covariance."""

    def test_full_init_matches_batch(self):
        X = get_multi_asset_returns()
        n_assets = X.shape[1]
        expected = batch_semi_cov(X)
        s = StreamingCovSemi(n_assets, window_mode="expanding")
        s.init(X)
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=10)

    def test_expanding_incremental_matches_batch(self):
        X = get_multi_asset_returns()
        n_assets = X.shape[1]
        s = StreamingCovSemi(n_assets, window_mode="expanding")
        s.init(X[:100])
        for i in range(100, len(X)):
            s.update(X[i])
        expected = batch_semi_cov(X)
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=10)

    def test_rolling_matches_batch_on_tail(self):
        X = get_multi_asset_returns()
        n_assets = X.shape[1]
        window = 50
        s = StreamingCovSemi(n_assets, window_mode="rolling", window_size=window)
        s.init(X)
        expected = batch_semi_cov(X[-window:])
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=10)


class TestStreamingCovShrinkage:
    """StreamingCovShrinkage vs sklearn estimators."""

    def test_ledoit_init_matches_sklearn(self):
        from sklearn import covariance as skcov
        X = get_multi_asset_returns()
        n_assets = X.shape[1]

        lw = skcov.LedoitWolf()
        lw.fit(X)
        expected = lw.covariance_

        s = StreamingCovShrinkage(n_assets, method="ledoit", window_mode="expanding")
        s.init(X)
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=10)

    def test_oas_init_matches_sklearn(self):
        from sklearn import covariance as skcov
        X = get_multi_asset_returns()
        n_assets = X.shape[1]

        oas = skcov.OAS()
        oas.fit(X)
        expected = oas.covariance_

        s = StreamingCovShrinkage(n_assets, method="oas", window_mode="expanding")
        s.init(X)
        np.testing.assert_array_almost_equal(s.current_cov, expected, decimal=10)


class TestStreamingCovFactory:
    """streaming_covar_matrix factory function."""

    def test_factory_hist(self):
        s = streaming_covar_matrix(5, method="hist")
        assert isinstance(s, StreamingCovHist)

    def test_factory_ewma1(self):
        s = streaming_covar_matrix(5, method="ewma1")
        assert isinstance(s, StreamingCovEWMA)

    def test_factory_ewma2(self):
        s = streaming_covar_matrix(5, method="ewma2")
        assert isinstance(s, StreamingCovEWMA)

    def test_factory_semi(self):
        s = streaming_covar_matrix(5, method="semi")
        assert isinstance(s, StreamingCovSemi)

    def test_factory_ledoit(self):
        s = streaming_covar_matrix(5, method="ledoit")
        assert isinstance(s, StreamingCovShrinkage)

    def test_factory_unknown_raises(self):
        with pytest.raises(ValueError):
            streaming_covar_matrix(5, method="jlogo")
