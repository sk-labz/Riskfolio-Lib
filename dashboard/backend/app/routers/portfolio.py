import asyncio
import pandas as pd
from fastapi import APIRouter, HTTPException, BackgroundTasks

from dashboard.backend.app.models import (
    PortfolioConfig,
    PortfolioStatus,
    WhatIfRequest,
)
from dashboard.backend.app.services.streaming_engine import engine
from dashboard.backend.app.config import settings

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])


@router.get("/assets")
async def get_available_assets():
    """Return the list of available asset symbols from the CSV data file."""
    try:
        df = pd.read_csv(settings.data_csv_path, nrows=0)
        # First column is typically the date index; return remaining column names
        columns = list(df.columns)
        # Filter out date/index-like columns
        assets = [c for c in columns if c.upper() not in ("DATE", "DATES", "INDEX")]
        return {"assets": sorted(assets)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read data file: {e}")


@router.post("/configure")
async def configure_portfolio(
    config: PortfolioConfig, background_tasks: BackgroundTasks
):
    """Configure the portfolio and warm-start from historical data."""
    try:
        engine.configure(
            assets=config.assets,
            weights=config.weights,
            risk_measures=config.risk_measures,
            cov_method=config.cov_method,
            window_mode=config.window_mode,
            window_size=config.window_size,
            alpha=config.alpha,
        )
        return {
            "status": "configured",
            "assets": config.assets,
            "initial_risks": engine.get_current_risks(),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/start")
async def start_streaming(background_tasks: BackgroundTasks):
    """Start streaming data replay."""
    if engine.is_streaming:
        raise HTTPException(status_code=409, detail="Already streaming")
    background_tasks.add_task(engine.start_streaming)
    return {"status": "streaming_started"}


@router.post("/stop")
async def stop_streaming():
    """Stop streaming."""
    engine.stop_streaming()
    return {"status": "streaming_stopped"}


@router.post("/pause")
async def pause_streaming():
    """Pause streaming."""
    engine.pause_streaming()
    return {"status": "paused"}


@router.post("/resume")
async def resume_streaming():
    """Resume streaming."""
    engine.resume_streaming()
    return {"status": "resumed"}


@router.get("/status")
async def get_status():
    """Get current portfolio status."""
    return PortfolioStatus(
        portfolio_id="default",
        assets=engine.assets,
        is_streaming=engine.is_streaming,
        total_observations=engine.total_observations,
        current_risks=engine.get_current_risks(),
    )


@router.get("/risks")
async def get_current_risks():
    """Get current risk measure values."""
    return engine.get_current_risks()


@router.get("/history")
async def get_history():
    """Get history of all streamed snapshots."""
    return engine.get_history()
