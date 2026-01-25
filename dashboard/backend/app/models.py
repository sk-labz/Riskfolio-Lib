from pydantic import BaseModel
from typing import Dict, List, Optional


class PortfolioConfig(BaseModel):
    assets: List[str]
    weights: List[float]
    risk_measures: List[str] = ["MAD", "MSV", "VaR", "CVaR", "MDD"]
    cov_method: str = "hist"
    window_mode: str = "expanding"
    window_size: int = 252
    alpha: float = 0.05


class RiskSnapshot(BaseModel):
    timestamp: str
    observation_index: int
    risks: Dict[str, float]
    portfolio_volatility: float
    portfolio_variance: float
    mean_return: float
    sharpe_MAD: Optional[float] = None
    sharpe_CVaR: Optional[float] = None
    nav: float
    drawdown: float
    weights: List[float]


class PortfolioStatus(BaseModel):
    portfolio_id: str
    assets: List[str]
    is_streaming: bool
    total_observations: int
    current_risks: Dict[str, float]


class WhatIfRequest(BaseModel):
    returns: List[float]
