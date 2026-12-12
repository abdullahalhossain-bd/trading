from fastapi import FastAPI

from trading_intelligence.api.candlestick_pattern_routes import router as candlestick_pattern_router
from trading_intelligence.api.chart_price_axis_routes import router as chart_price_axis_router
from trading_intelligence.api.chart_structure_routes import router as chart_structure_router
from trading_intelligence.api.definition_routes import router as definition_learning_router
from trading_intelligence.api.exness_market_data_routes import router as exness_market_data_router
from trading_intelligence.api.market_clock_routes import router as market_clock_router
from trading_intelligence.api.market_data_routes import router as market_data_router
from trading_intelligence.api.market_structure_routes import router as market_structure_router
from trading_intelligence.api.routes import router as platform_data_router
from trading_intelligence.api.speaker_routes import router as speaker_learning_router
from trading_intelligence.api.transcript_analysis_routes import router as transcript_analysis_router
from trading_intelligence.api.unified_market_analysis_routes import (
    router as unified_market_analysis_router,
)
from trading_intelligence.api.video_processing_routes import router as video_processing_router
from trading_intelligence.api.youtube_routes import router as youtube_router
from trading_intelligence.core.logging import configure_logging
from trading_intelligence.core.settings import get_settings

configure_logging()
settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.2.0",
    description="Local-first API for the Trading Intelligence Platform.",
)
app.include_router(platform_data_router)
app.include_router(speaker_learning_router)
app.include_router(definition_learning_router)
app.include_router(youtube_router)
app.include_router(video_processing_router)
app.include_router(candlestick_pattern_router)
app.include_router(chart_structure_router)
app.include_router(chart_price_axis_router)
app.include_router(market_structure_router)
app.include_router(market_data_router)
app.include_router(exness_market_data_router)
app.include_router(market_clock_router)
app.include_router(transcript_analysis_router)
app.include_router(unified_market_analysis_router)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return basic process health; dependency health checks will be added later."""
    return {"status": "ok", "service": "trading-intelligence-platform"}
