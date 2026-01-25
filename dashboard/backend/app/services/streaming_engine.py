import sys
import os
import asyncio
import json
import importlib.util
import numpy as np
from typing import Dict, Set, Optional
from fastapi import WebSocket

# ---------------------------------------------------------------------------
# Load streaming modules directly to avoid triggering the full riskfolio
# package __init__ chain (which pulls in arch -> numba -> coverage and may
# crash in certain environments).
# ---------------------------------------------------------------------------
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)
_src_dir = os.path.join(_project_root, "riskfolio", "src")


def _load_module(name, file_path):
    """Load a Python module by file path and register it in sys.modules."""
    spec = importlib.util.spec_from_file_location(name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load in dependency order: RiskFunctions -> Covariance -> Portfolio
_rf_mod = _load_module(
    "riskfolio.src.StreamingRiskFunctions",
    os.path.join(_src_dir, "StreamingRiskFunctions.py"),
)
_cov_mod = _load_module(
    "riskfolio.src.StreamingCovariance",
    os.path.join(_src_dir, "StreamingCovariance.py"),
)
_port_mod = _load_module(
    "riskfolio.src.StreamingPortfolio",
    os.path.join(_src_dir, "StreamingPortfolio.py"),
)
StreamingPortfolioAnalytics = _port_mod.StreamingPortfolioAnalytics

from dashboard.backend.app.services.data_feed import CSVReplayFeed
from dashboard.backend.app.config import settings


class StreamingEngine:
    """Manages streaming portfolio analytics and broadcasts to WebSocket clients."""

    def __init__(self):
        self._analytics: Optional[StreamingPortfolioAnalytics] = None
        self._feed: Optional[CSVReplayFeed] = None
        self._clients: Set[WebSocket] = set()
        self._streaming = False
        self._paused = False
        self._observation_index = 0
        self._nav = 1.0
        self._peak = 1.0
        self._assets = []
        self._history = []

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    @property
    def total_observations(self) -> int:
        return self._observation_index

    @property
    def assets(self) -> list:
        return self._assets

    def configure(self, assets, weights, risk_measures=None,
                  cov_method="hist", window_mode="expanding",
                  window_size=252, alpha=0.05):
        """Configure the streaming engine with portfolio parameters."""
        self._assets = sorted(assets)
        self._feed = CSVReplayFeed(
            csv_path=settings.data_csv_path,
            assets=self._assets,
            warmup=settings.warmup_periods,
            interval_ms=settings.replay_interval_ms,
        )
        self._feed.load()

        self._analytics = StreamingPortfolioAnalytics(
            weights=weights,
            risk_measures=risk_measures,
            cov_method=cov_method,
            window_mode=window_mode,
            window_size=window_size,
            alpha=alpha,
        )

        # Warm start with historical data
        warmup_data = self._feed.warmup_data
        self._analytics.init(warmup_data)

        # Initialize NAV tracking
        port_returns = warmup_data @ np.array(weights)
        self._nav = float(np.prod(1 + port_returns))
        self._peak = self._nav
        self._observation_index = len(warmup_data)
        self._history = []

    def register_client(self, ws: WebSocket):
        self._clients.add(ws)

    def unregister_client(self, ws: WebSocket):
        self._clients.discard(ws)

    async def broadcast(self, message: dict):
        """Send message to all connected WebSocket clients."""
        data = json.dumps(message, default=str)
        disconnected = set()
        for ws in self._clients:
            try:
                await ws.send_text(data)
            except Exception:
                disconnected.add(ws)
        self._clients -= disconnected

    async def start_streaming(self):
        """Start replaying data and broadcasting updates."""
        if self._analytics is None or self._feed is None:
            raise RuntimeError("Must call configure() before start_streaming()")

        self._streaming = True
        self._paused = False

        async for timestamp, returns_vec in self._feed.replay():
            if not self._streaming:
                break
            while self._paused:
                await asyncio.sleep(0.1)
                if not self._streaming:
                    return

            # Update analytics
            risks = self._analytics.update(returns_vec)
            self._observation_index += 1

            # Track NAV and drawdown
            port_ret = float(returns_vec @ np.array(self._analytics.weights))
            self._nav *= (1 + port_ret)
            if self._nav > self._peak:
                self._peak = self._nav
            drawdown = (self._peak - self._nav) / self._peak if self._peak > 0 else 0

            snapshot = {
                "timestamp": str(timestamp),
                "observation_index": self._observation_index,
                "risks": {k: round(v, 8) for k, v in risks.items()},
                "portfolio_volatility": round(
                    self._analytics.get_portfolio_volatility(), 8
                ),
                "portfolio_variance": round(
                    self._analytics.get_portfolio_variance(), 10
                ),
                "mean_return": round(self._analytics.get_mean_return(), 8),
                "sharpe_MAD": round(self._analytics.get_sharpe("MAD"), 4)
                if "MAD" in risks
                else None,
                "sharpe_CVaR": round(self._analytics.get_sharpe("CVaR"), 4)
                if "CVaR" in risks
                else None,
                "nav": round(self._nav, 6),
                "drawdown": round(drawdown, 6),
                "weights": self._analytics.weights.tolist(),
            }

            self._history.append(snapshot)
            await self.broadcast(snapshot)

        self._streaming = False

    def stop_streaming(self):
        self._streaming = False

    def pause_streaming(self):
        self._paused = True

    def resume_streaming(self):
        self._paused = False

    def get_current_risks(self) -> dict:
        if self._analytics is None:
            return {}
        return self._analytics.get_all_risks()

    def get_history(self) -> list:
        return self._history


# Singleton engine instance
engine = StreamingEngine()
