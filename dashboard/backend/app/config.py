import os
from pydantic import BaseModel


class Settings(BaseModel):
    data_csv_path: str = os.environ.get(
        "DATA_CSV_PATH",
        os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "tests", "stock_prices.csv"
        ),
    )
    replay_interval_ms: int = int(os.environ.get("REPLAY_INTERVAL_MS", "100"))
    default_window_mode: str = os.environ.get("WINDOW_MODE", "expanding")
    default_window_size: int = int(os.environ.get("WINDOW_SIZE", "252"))
    default_alpha: float = float(os.environ.get("ALPHA", "0.05"))
    warmup_periods: int = int(os.environ.get("WARMUP_PERIODS", "100"))
    cors_origins: list = [
        "http://localhost:3000", "http://localhost:5173", "http://localhost:5122",
        "http://127.0.0.1:3000", "http://127.0.0.1:5173", "http://127.0.0.1:5122",
    ]


settings = Settings()
