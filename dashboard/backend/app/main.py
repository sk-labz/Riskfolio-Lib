import sys
import os

# Ensure project root is in sys.path for riskfolio imports
_project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from dashboard.backend.app.config import settings
from dashboard.backend.app.routers import portfolio, streaming

app = FastAPI(
    title="Riskfolio Streaming Analytics Dashboard",
    description="Real-time portfolio risk analytics powered by Riskfolio-Lib",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(portfolio.router)
app.include_router(streaming.router)


@app.get("/")
async def root():
    return {
        "service": "Riskfolio Streaming Analytics",
        "version": "0.1.0",
        "endpoints": {
            "assets": "GET /api/portfolio/assets",
            "configure": "POST /api/portfolio/configure",
            "start": "POST /api/portfolio/start",
            "stop": "POST /api/portfolio/stop",
            "status": "GET /api/portfolio/status",
            "risks": "GET /api/portfolio/risks",
            "history": "GET /api/portfolio/history",
            "websocket": "ws://host/ws/stream",
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "dashboard.backend.app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
