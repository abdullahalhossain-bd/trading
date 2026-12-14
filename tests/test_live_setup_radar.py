from pathlib import Path
from trading_intelligence.learning.live_setup_radar import (
    evaluate_live_setup_radar,
    render_setup_chart_png,
)
from trading_intelligence.learning.trader_behavior_profile import TraderBehaviorProfile


def test_setup_radar_and_chart_png(tmp_path: Path):
    candles = [
        {"open": 2650 + i * 1.5, "high": 2652 + i * 1.5, "low": 2649 + i * 1.5, "close": 2651 + i * 1.5}
        for i in range(20)
    ]
    profile = TraderBehaviorProfile(trader_id="goat_nfx", dominant_styles=["smc"])
    radar = evaluate_live_setup_radar(
        profile=profile,
        symbol="XAUUSDm",
        timeframe="1h",
        candles=candles,
        detected_structures=["mss", "inducement"],
        structure_calibration={"preferred_concepts": ["MSS", "INDUCEMENT"], "requires_inducement": True},
    )
    assert radar.setup_status in {"READY_NOW", "APPROACHING_TRIGGER"}
    assert radar.points_to_trigger >= 0
    out_png = render_setup_chart_png(candles, radar, tmp_path / "radar.png")
    assert out_png.exists() and out_png.stat().st_size > 1000
