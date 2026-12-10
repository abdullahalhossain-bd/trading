from trading_intelligence.video.transcript_refinement import (
    normalize_trading_terms,
    refine_segments,
)


def test_normalize_known_hindi_trading_terms() -> None:
    assert normalize_trading_terms("गोल्ड बुलिश है, फेक मूव नहीं") == (
        "gold bullish है, fake move नहीं"
    )


def test_trading_term_normalization_preserves_unknown_words() -> None:
    source = "अनजान शब्द और स्ट्रक्चर मैपिंग"
    assert normalize_trading_terms(source) == "अनजान शब्द और structure mapping"


def test_refine_segments_keeps_raw_text_and_adds_display_text() -> None:
    segments = [{"text": "गोल्ड बुलिश है", "start_ms": 0, "end_ms": 1000}]
    result = refine_segments(segments, trading_terms=True)
    assert result[0]["text"] == "गोल्ड बुलिश है"
    assert result[0]["display_text"] == "gold bullish है"

def test_normalize_variants_observed_in_indicconformer_output() -> None:
    source = "स्केलपिंग और स्ट्रक्शन मापिंग में फके मूव"
    assert normalize_trading_terms(source) == (
        "scalping और structure mapping में fake move"
    )
