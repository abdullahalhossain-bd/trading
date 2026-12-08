from fastapi import FastAPI

from trading_intelligence.core.logging import configure_logging
from trading_intelligence.core.settings import get_settings

configure_logging()
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Foundation API for the Trading Intelligence Platform.",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return basic process health; dependency health checks will be added later."""
    return {"status": "ok", "service": "trading-intelligence-platform"}
