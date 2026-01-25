import os
import asyncio
import numpy as np
import pandas as pd
from typing import AsyncGenerator, List, Optional


class CSVReplayFeed:
    """Replays historical CSV data as a streaming data feed."""

    def __init__(self, csv_path: str, assets: List[str],
                 warmup: int = 100, interval_ms: int = 500):
        self._csv_path = os.path.abspath(csv_path)
        self._assets = sorted(assets)
        self._warmup = warmup
        self._interval_ms = interval_ms
        self._prices = None
        self._returns = None
        self._loaded = False

    def load(self):
        if self._loaded:
            return
        df = pd.read_csv(self._csv_path, parse_dates=True, index_col=0)
        df = df[self._assets]
        self._prices = df
        self._returns = df.pct_change().dropna()
        self._loaded = True

    @property
    def returns_df(self) -> pd.DataFrame:
        self.load()
        return self._returns

    @property
    def warmup_data(self) -> np.ndarray:
        """Return the first `warmup` rows for initialization."""
        self.load()
        return self._returns.iloc[:self._warmup].values

    @property
    def stream_data(self) -> np.ndarray:
        """Return rows after warmup for streaming."""
        self.load()
        return self._returns.iloc[self._warmup:].values

    @property
    def stream_timestamps(self) -> list:
        """Return timestamps for the stream portion."""
        self.load()
        return self._returns.index[self._warmup:].tolist()

    @property
    def assets(self) -> List[str]:
        return self._assets

    @property
    def n_assets(self) -> int:
        return len(self._assets)

    async def replay(self) -> AsyncGenerator:
        """Async generator yielding (timestamp, returns_vector) tuples."""
        self.load()
        data = self.stream_data
        timestamps = self.stream_timestamps

        for i in range(len(data)):
            ts = str(timestamps[i]) if i < len(timestamps) else str(i)
            yield ts, data[i]
            await asyncio.sleep(self._interval_ms / 1000.0)
