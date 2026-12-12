import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class SpeechRecognitionUnavailableError(RuntimeError):
    """Raised when the optional faster-whisper package is unavailable."""


class SpeechRecognitionError(RuntimeError):
    """Raised when speech recognition fails."""


class SpeechRecognitionBusyError(SpeechRecognitionError):
    """Raised when another process already owns the local ASR slot."""


class InsufficientMemoryError(SpeechRecognitionError):
    """Raised when available RAM is below the configured ASR safety floor."""


SUPPORTED_MODELS = {
    "tiny",
    "base",
    "small",
    "medium",
    "large-v2",
    "large-v3",
    "large-v3-turbo",
}
# Models that are known to be unreliable for Bengali / Hindi / Urdu speech.
WEAK_MODELS_FOR_NON_ENGLISH = {"tiny", "base", "small"}

# Bump whenever ASR behaviour changes so stale checkpoints are never reused.
ASR_PIPELINE_VERSION = "asr-v5-word-alignment"
DEFAULT_CHUNK_SECONDS = 60
DEFAULT_PARALLEL_WORKERS = 1
# Languages the recognizer is allowed to choose from when none is forced.
# Restricting the set stops Hindi speech from being labelled Urdu (and similar confusions).
# Pass an empty tuple to disable the restriction (full Whisper auto-detect).
DEFAULT_LANGUAGE_HINTS: tuple[str, ...] = ("bn", "hi", "ur", "en")
DEFAULT_DETECTION_SAMPLE_CHUNKS = 6
DEFAULT_CHUNK_OVERRIDE_THRESHOLD = 0.85
# Adaptive mode: language is re-detected every N seconds (cut at quiet points) and
# each run of same-language audio is transcribed in its own language.
# 0 disables it (one language per chunk).
DEFAULT_LANGUAGE_WINDOW_SECONDS = 20
DEFAULT_LANGUAGE_SWITCH_THRESHOLD = 0.7

_DETECTION_SAMPLE_RATE = 16000
_DETECTION_WINDOW_SECONDS = 30
_FILE_DETECTION_WINDOWS_PER_CHUNK = 2
_CHUNK_DETECTION_WINDOWS = 2
_SILENCE_RMS_FLOOR = 1e-3
_LANGUAGE_CODE_PATTERN = re.compile(r"^[a-z]{2,3}$")

_TRADING_TERMS = (
    "XAUUSD, BTCUSD, USOIL, gold, forex, buy, sell, long, short, entry, exit, "
    "stop loss, SL, take profit, TP, break even, risk reward, lot size, leverage, "
    "support, resistance, liquidity, order block, fair value gap, BOS, CHoCH, "
    "market structure, swing high, swing low, bullish, bearish, timeframe, "
    "M1, M5, M15, M30, H1, H4, daily"
)
# Kept for backward compatibility with importers of the original constant.
TRADING_TERMINOLOGY_PROMPT = (
    "Trading discussion vocabulary: XAUUSD, gold, BTCUSD, Bitcoin, USOIL, crude oil, "
    "forex, buy, sell, long, short, entry, exit, stop loss, SL, take profit, TP, "
    "break even, BE, trailing stop, risk reward, lot size, leverage, support, "
    "resistance, liquidity, order block, fair value gap, BOS, CHoCH, market structure, "
    "swing high, swing low, higher high, higher low, lower high, lower low, "
    "bullish, bearish, timeframe, M1, M5, M15, M30, H1, H4, daily."
)
# The prompt must be written in the language being transcribed. An English
# prompt pushes Whisper toward English/Latin output on Bengali audio.
_TRADING_PROMPTS: dict[str, str] = {
    "en": TRADING_TERMINOLOGY_PROMPT,
    "bn": f"এটি একটি ট্রেডিং আলোচনা। এখানে {_TRADING_TERMS} ইত্যাদি শব্দ ব্যবহার করা হয়।",
    "hi": f"यह एक ट्रेडिंग चर्चा है। इसमें {_TRADING_TERMS} जैसे शब्द इस्तेमाल होते हैं।",
    "ur": f"یہ ایک ٹریڈنگ گفتگو ہے۔ اس میں {_TRADING_TERMS} جیسے الفاظ استعمال ہوتے ہیں۔",
}

_LANGUAGE_SCRIPT = {
    "bn": "bengali",
    "as": "bengali",
    "hi": "devanagari",
    "mr": "devanagari",
    "ne": "devanagari",
    "ur": "arabic",
    "ar": "arabic",
    "fa": "arabic",
    "en": "latin",
}
_SCRIPT_RANGES = {
    "bengali": ((0x0980, 0x09FF),),
    "devanagari": ((0x0900, 0x097F),),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
}


class _AudioChunkPaths(list[Path]):
    """Path-compatible chunk list carrying each chunk's source timeline offset."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        super().__init__(Path(item["path"]) for item in records)
        self.start_seconds = [float(item.get("start_seconds", 0.0)) for item in records]


# --------------------------------------------------------------------------- #
# Language helpers
# --------------------------------------------------------------------------- #
def _normalize_language(value: Any) -> str | None:
    """Return a lowercase two/three-letter Whisper language code, or None for auto."""
    if value is None:
        return None
    text = str(value).strip().lower().replace("_", "-").split("-")[0]
    if not text or text in {"auto", "none", "unknown", "null"}:
        return None
    if not _LANGUAGE_CODE_PATTERN.fullmatch(text):
        raise ValueError(f"Invalid language code: {value!r}")
    return text


def parse_language_hints(value: Any) -> tuple[str, ...]:
    """Parse the allowed-language list. None -> defaults, empty/'auto' -> unrestricted."""
    if value is None:
        return DEFAULT_LANGUAGE_HINTS
    items: Iterable[Any]
    if isinstance(value, str):
        items = re.split(r"[,\s;]+", value)
    else:
        items = value
    hints: list[str] = []
    for item in items:
        code = _normalize_language(item)
        if code and code not in hints:
            hints.append(code)
    return tuple(hints)


def _initial_prompt(language: str | None, prompt_mode: str) -> str | None:
    if prompt_mode != "trading" or language is None:
        return None
    return _TRADING_PROMPTS.get(language)


def _decode_audio(path: Path) -> Any:
    try:
        from faster_whisper.audio import decode_audio
    except ImportError as exc:
        raise SpeechRecognitionUnavailableError(
            "faster-whisper is not installed; install it to enable speech recognition."
        ) from exc
    try:
        return decode_audio(str(path), sampling_rate=_DETECTION_SAMPLE_RATE)
    except Exception as exc:  # PyAV raises many exception types for bad media
        raise SpeechRecognitionError(
            f"Could not decode audio for language detection: {exc}"
        ) from exc


def _loudest_windows(audio: Any, count: int) -> list[Any]:
    """Pick up to `count` non-overlapping 30 s windows that most likely contain speech."""
    import numpy as np

    size = int(audio.size)
    window = _DETECTION_WINDOW_SECONDS * _DETECTION_SAMPLE_RATE
    if size == 0 or count < 1:
        return []
    if size <= window:
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        return [audio] if rms > _SILENCE_RMS_FLOOR else []
    starts = np.linspace(0, size - window, num=max(count * 4, 4)).astype(int)
    scored: list[tuple[float, int]] = []
    for start in starts:
        segment = audio[start : start + window]
        rms = float(np.sqrt(np.mean(np.square(segment, dtype=np.float64))))
        if rms > _SILENCE_RMS_FLOOR:
            scored.append((rms, int(start)))
    scored.sort(reverse=True)
    picked: list[int] = []
    for _, start in scored:
        if all(abs(start - other) >= window for other in picked):
            picked.append(start)
        if len(picked) == count:
            break
    return [audio[start : start + window] for start in sorted(picked)]


def _to_probability_map(language: Any, probability: Any, all_probs: Any) -> dict[str, float]:
    result: dict[str, float] = {}
    pairs: Iterable[Any] = ()
    if isinstance(all_probs, dict):
        pairs = all_probs.items()
    elif isinstance(all_probs, (list, tuple)):
        pairs = all_probs
    for pair in pairs:
        try:
            code, value = pair
            normalized = _normalize_language(code)
            if normalized is not None:
                result[normalized] = result.get(normalized, 0.0) + float(value)
        except (TypeError, ValueError):
            continue
    if not result:
        normalized = _normalize_language(language)
        if normalized is not None:
            result[normalized] = float(probability or 0.0)
    return result


def _window_probabilities(model: Any, window: Any) -> dict[str, float]:
    detector = getattr(model, "detect_language", None)
    if callable(detector):
        try:
            language, probability, all_probs = detector(
                audio=window,
                vad_filter=False,
                language_detection_segments=1,
                language_detection_threshold=0.0,
            )
        except TypeError:  # older faster-whisper signature
            language, probability, all_probs = detector(window)
    else:
        _, info = model.transcribe(
            window, language=None, beam_size=1, vad_filter=False, without_timestamps=True
        )
        language, probability = info.language, info.language_probability
        all_probs = getattr(info, "all_language_probs", None)
    return _to_probability_map(language, probability, all_probs)


def _restrict_and_normalize(probs: dict[str, float], hints: tuple[str, ...]) -> dict[str, float]:
    if hints:
        probs = {code: value for code, value in probs.items() if code in hints}
    total = sum(probs.values())
    if total <= 0:
        return {}
    return {code: value / total for code, value in probs.items()}


def _mean_window_probabilities(
    model: Any, audio: Any, hints: tuple[str, ...], windows: int
) -> tuple[dict[str, float], int]:
    totals: Counter[str] = Counter()
    analysed = 0
    for window in _loudest_windows(audio, windows):
        probs = _restrict_and_normalize(_window_probabilities(model, window), hints)
        if not probs:
            continue
        analysed += 1
        for code, value in probs.items():
            totals[code] += value
    if analysed == 0:
        return {}, 0
    return {code: value / analysed for code, value in totals.items()}, analysed


def _detect_dominant_language(
    model: Any,
    chunks: list[Path],
    hints: tuple[str, ...],
    *,
    sample_chunks: int,
    min_available_ram_mb: int,
) -> dict[str, Any]:
    """Vote across speech-rich windows spread over the whole file, not the first 30 s."""
    from trading_intelligence.video.speech_runtime import ensure_available_ram

    total = len(chunks)
    count = min(max(sample_chunks, 1), total)
    indices = sorted({round(i * (total - 1) / max(count - 1, 1)) for i in range(count)})
    totals: Counter[str] = Counter()
    windows_analysed = 0
    for index in indices:
        ensure_available_ram(min_available_ram_mb)
        audio = _decode_audio(chunks[index])
        probs, analysed = _mean_window_probabilities(
            model, audio, hints, _FILE_DETECTION_WINDOWS_PER_CHUNK
        )
        del audio
        for code, value in probs.items():
            totals[code] += value * analysed
        windows_analysed += analysed
    if windows_analysed == 0:
        return {"language": None, "probability": 0.0, "distribution": {}, "windows_analyzed": 0}
    distribution = {code: round(value / windows_analysed, 4) for code, value in totals.items()}
    language = max(distribution, key=lambda code: distribution[code])
    return {
        "language": language,
        "probability": distribution[language],
        "distribution": dict(sorted(distribution.items(), key=lambda kv: -kv[1])),
        "windows_analyzed": windows_analysed,
    }


def _resolve_chunk_language(
    model: Any,
    chunk_path: Path,
    *,
    explicit_language: str | None,
    file_language: str | None,
    file_language_probability: float,
    hints: tuple[str, ...],
    override_threshold: float,
    min_available_ram_mb: int,
) -> tuple[str | None, float, str]:
    """Decide the language for one chunk: explicit > hint > file-dominant (+strong override)."""
    from trading_intelligence.video.speech_runtime import ensure_available_ram

    if explicit_language:
        return explicit_language, 1.0, "explicit"
    if len(hints) == 1:
        return hints[0], 1.0, "hint"
    if file_language is None:
        return None, 0.0, "auto"
    try:
        ensure_available_ram(min_available_ram_mb)
        audio = _decode_audio(chunk_path)
        probs, _ = _mean_window_probabilities(model, audio, hints, _CHUNK_DETECTION_WINDOWS)
        del audio
    except (SpeechRecognitionUnavailableError, InsufficientMemoryError):
        raise
    except (OSError, RuntimeError, ValueError):
        # Chunk-level detection is advisory; the file-level language is a safe default.
        logger.warning("Chunk language check failed for %s", chunk_path, exc_info=True)
        probs = {}
    if not probs:
        return file_language, file_language_probability, "file_dominant"
    best = max(probs, key=lambda code: probs[code])
    if best != file_language and probs[best] >= override_threshold:
        return best, probs[best], "chunk_override"
    return file_language, probs.get(file_language, file_language_probability), "file_dominant"


# --------------------------------------------------------------------------- #
# Audio chunking / checkpoints
# --------------------------------------------------------------------------- #
def _split_audio(audio_path: Path, output_dir: Path, chunk_seconds: int) -> list[Path]:
    """Create overlapping, silence-aware chunks while retaining source offsets."""
    from trading_intelligence.video.audio import extract_audio_chunks

    try:
        manifest = extract_audio_chunks(
            audio_path,
            output_dir,
            chunk_seconds=chunk_seconds,
            overlap_seconds=0.5,
            silence_aware=True,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise SpeechRecognitionError(f"FFmpeg audio chunking failed: {exc}") from exc
    return _AudioChunkPaths(manifest["chunks"])


def _audio_fingerprint(audio_path: Path) -> str:
    """Hash the source audio so checkpoints cannot be reused for different media."""
    digest = hashlib.sha256()
    with audio_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_chunk_checkpoint(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        return None
    language = data.get("language")
    probability = data.get("language_probability")
    if not isinstance(language, str) or not isinstance(probability, (int, float)):
        return None
    if not all(isinstance(segment, dict) for segment in data["segments"]):
        return None
    return data


def _write_chunk_checkpoint(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(path)


def _window_ranges(audio: Any, window_seconds: int) -> list[tuple[int, int]]:
    """Split audio into ~window_seconds pieces, cutting at the quietest 100 ms nearby."""
    import numpy as np

    rate = _DETECTION_SAMPLE_RATE
    size = int(audio.size)
    target = window_seconds * rate
    frame = rate // 10
    ranges: list[tuple[int, int]] = []
    start = 0
    while size - start > int(target * 1.5):
        low = start + target - 3 * rate
        high = min(start + target + 3 * rate, size)
        usable = (high - low) // frame
        if usable < 1:
            break
        energy = (
            np.square(audio[low : low + usable * frame], dtype=np.float64)
            .reshape(usable, frame)
            .mean(axis=1)
        )
        cut = low + int(np.argmin(energy)) * frame + frame // 2
        ranges.append((start, cut))
        start = cut
    ranges.append((start, size))
    return ranges


def _assign_window_languages(
    window_probs: list[dict[str, float]],
    *,
    initial_language: str | None,
    switch_threshold: float,
) -> tuple[list[str | None], list[float]]:
    """Per-window language with hysteresis: switch only on a confident, different vote."""
    current = initial_language
    languages: list[str | None] = []
    probabilities: list[float] = []
    for probs in window_probs:
        if probs:
            best = max(probs, key=lambda code: probs[code])
            if current is None or (best != current and probs[best] >= switch_threshold):
                current = best
        languages.append(current)
        probabilities.append(probs.get(current, 0.0) if (probs and current) else 0.0)
    # Leading silent windows inherit the first resolved language.
    first = next((lang for lang in languages if lang is not None), None)
    languages = [lang or first for lang in languages]
    return languages, probabilities


def _serialize_word_timestamps(
    segment: Any,
    *,
    offset_ms: int,
    language: str,
    chunk_index: int,
) -> list[dict[str, Any]]:
    """Convert faster-whisper word alignment into source-video milliseconds."""
    words = getattr(segment, "words", None) or []
    result: list[dict[str, Any]] = []
    for word in words:
        try:
            start = float(word.start)
            end = float(word.end)
        except (AttributeError, TypeError, ValueError, OverflowError):
            continue
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            continue
        probability = getattr(word, "probability", None)
        try:
            probability = float(probability) if probability is not None else None
        except (TypeError, ValueError, OverflowError):
            probability = None
        if probability is not None and not math.isfinite(probability):
            probability = None
        result.append(
            {
                "start_ms": max(0, offset_ms + round(start * 1000)),
                "end_ms": max(0, offset_ms + round(end * 1000)),
                "text": str(getattr(word, "word", "")).strip(),
                "probability": round(probability, 4) if probability is not None else None,
                "language": language,
                "chunk_index": chunk_index,
                "timestamp_basis": "video_playback_time",
            }
        )
    return result


def _transcribe_chunk_adaptive(
    model: Any,
    chunk_path: Path,
    chunk_index: int,
    chunk_seconds: int,
    *,
    beam_size: int,
    vad_filter: bool,
    prompt_mode: str,
    min_available_ram_mb: int,
    chunk_start_seconds: float | None,
    file_language: str | None,
    file_language_probability: float,
    hints: tuple[str, ...],
    window_seconds: int,
    switch_threshold: float,
    word_timestamps: bool,
) -> dict[str, Any]:
    """Transcribe a chunk, following the spoken language as it changes inside the chunk."""
    from trading_intelligence.video.speech_runtime import ensure_available_ram

    ensure_available_ram(min_available_ram_mb)
    audio = _decode_audio(chunk_path)
    rate = _DETECTION_SAMPLE_RATE
    ranges = _window_ranges(audio, window_seconds)
    window_probs: list[dict[str, float]] = []
    for start, end in ranges:
        windows = _loudest_windows(audio[start:end], 1) if end - start > 0 else []
        if not windows:
            window_probs.append({})
            continue
        ensure_available_ram(min_available_ram_mb)
        window_probs.append(
            _restrict_and_normalize(_window_probabilities(model, windows[0]), hints)
        )
    initial = file_language or (hints[0] if hints else None)
    languages, probabilities = _assign_window_languages(
        window_probs, initial_language=initial, switch_threshold=switch_threshold
    )

    # Merge consecutive windows of the same language into runs.
    runs: list[list[Any]] = []  # [language, start_sample, end_sample, prob_sum, windows]
    for (start, end), language, probability in zip(ranges, languages, probabilities, strict=True):
        if runs and runs[-1][0] == language:
            runs[-1][2] = end
            runs[-1][3] += probability
            runs[-1][4] += 1
        else:
            runs.append([language, start, end, probability, 1])

    chunk_offset_ms = round(
        (chunk_start_seconds if chunk_start_seconds is not None else chunk_index * chunk_seconds)
        * 1000
    )
    segments: list[dict[str, Any]] = []
    durations: Counter[str] = Counter()
    probability_total = 0.0
    window_total = 0
    for language, start, end, probability_sum, window_count in runs:
        ensure_available_ram(min_available_ram_mb)
        iterator, info = model.transcribe(
            audio[start:end],
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            word_timestamps=word_timestamps,
            initial_prompt=_initial_prompt(language, prompt_mode),
            condition_on_previous_text=False,
        )
        raw_segments = list(iterator)
        resolved = language or _normalize_language(info.language) or "unknown"
        run_probability = (
            probability_sum / window_count if language else float(info.language_probability)
        )
        run_offset_ms = chunk_offset_ms + round(start * 1000 / rate)
        durations[resolved] += end - start
        probability_total += run_probability * window_count
        window_total += window_count
        for segment in raw_segments:
            segments.append(
                {
                    "start_ms": max(0, run_offset_ms + round(segment.start * 1000)),
                    "end_ms": max(0, run_offset_ms + round(segment.end * 1000)),
                    "timestamp_basis": "video_playback_time",
                    "text": segment.text.strip(),
                    "chunk_index": chunk_index,
                    "language": resolved,
                    "language_probability": run_probability,
                    "avg_logprob": segment.avg_logprob,
                    "no_speech_prob": segment.no_speech_prob,
                    "words": _serialize_word_timestamps(
                        segment,
                        offset_ms=run_offset_ms,
                        language=resolved,
                        chunk_index=chunk_index,
                    ),
                }
            )
    del audio
    dominant = durations.most_common(1)[0][0] if durations else (initial or "unknown")
    switches = max(0, len(runs) - 1)
    return {
        "language": dominant,
        "language_probability": (
            probability_total / window_total if window_total else file_language_probability
        ),
        "language_source": "adaptive",
        "language_fallback": switches > 0,
        "language_switches": switches,
        "languages_in_chunk": sorted(durations),
        "segments": segments,
    }


def _transcribe_chunk(
    model: Any,
    chunk_path: Path,
    chunk_index: int,
    chunk_seconds: int,
    *,
    language: str | None,
    beam_size: int,
    vad_filter: bool = True,
    prompt_mode: str = "trading",
    min_available_ram_mb: int = 512,
    chunk_start_seconds: float | None = None,
    file_language: str | None = None,
    file_language_probability: float = 0.0,
    language_hints: tuple[str, ...] = (),
    chunk_override_threshold: float = DEFAULT_CHUNK_OVERRIDE_THRESHOLD,
    language_window_seconds: int = DEFAULT_LANGUAGE_WINDOW_SECONDS,
    language_switch_threshold: float = DEFAULT_LANGUAGE_SWITCH_THRESHOLD,
    word_timestamps: bool = True,
) -> dict[str, Any]:
    """Run one independent chunk; CTranslate2 worker slots handle concurrent inference."""
    from trading_intelligence.video.speech_runtime import ensure_available_ram

    if not language and len(language_hints) != 1 and language_window_seconds > 0:
        return _transcribe_chunk_adaptive(
            model,
            chunk_path,
            chunk_index,
            chunk_seconds,
            beam_size=beam_size,
            vad_filter=vad_filter,
            prompt_mode=prompt_mode,
            min_available_ram_mb=min_available_ram_mb,
            chunk_start_seconds=chunk_start_seconds,
            file_language=file_language,
            file_language_probability=file_language_probability,
            hints=language_hints,
            window_seconds=language_window_seconds,
            switch_threshold=language_switch_threshold,
            word_timestamps=word_timestamps,
        )
    resolved, probability, source = _resolve_chunk_language(
        model,
        chunk_path,
        explicit_language=language,
        file_language=file_language,
        file_language_probability=file_language_probability,
        hints=language_hints,
        override_threshold=chunk_override_threshold,
        min_available_ram_mb=min_available_ram_mb,
    )
    ensure_available_ram(min_available_ram_mb)
    iterator, info = model.transcribe(
        str(chunk_path),
        language=resolved,
        beam_size=beam_size,
        vad_filter=vad_filter,
        word_timestamps=word_timestamps,
        initial_prompt=_initial_prompt(resolved, prompt_mode),
        condition_on_previous_text=False,
    )
    raw_segments = list(iterator)
    if resolved is None:  # unrestricted auto-detect fallback
        resolved = _normalize_language(info.language) or "unknown"
        probability = float(info.language_probability)
    offset_ms = round(
        (chunk_start_seconds if chunk_start_seconds is not None else chunk_index * chunk_seconds)
        * 1000
    )
    segments = [
        {
            "start_ms": max(0, offset_ms + round(segment.start * 1000)),
            "end_ms": max(0, offset_ms + round(segment.end * 1000)),
            "timestamp_basis": "video_playback_time",
            "text": segment.text.strip(),
            "chunk_index": chunk_index,
            "language": resolved,
            "language_probability": probability,
            "avg_logprob": segment.avg_logprob,
            "no_speech_prob": segment.no_speech_prob,
            "words": _serialize_word_timestamps(
                segment,
                offset_ms=offset_ms,
                language=resolved,
                chunk_index=chunk_index,
            ),
        }
        for segment in raw_segments
    ]
    return {
        "language": resolved,
        "language_probability": probability,
        "language_source": source,
        "language_fallback": source == "chunk_override",
        "segments": segments,
    }


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def _detect_audio_silence(audio_path: Path) -> tuple[float | None, list[dict[str, float]]]:
    """Return source duration and FFmpeg silence intervals without changing audio."""
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        return None, []
    try:
        probe = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        duration = float(probe.stdout.strip()) if probe.returncode == 0 else None
        result = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-i",
                str(audio_path),
                "-af",
                "silencedetect=noise=-40dB:d=2",
                "-f",
                "null",
                "-",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=3600,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, []
    if result.returncode != 0:
        return duration, []
    starts = [float(v) for v in re.findall(r"silence_start: ([0-9.]+)", result.stderr)]
    ends = [float(v) for v in re.findall(r"silence_end: ([0-9.]+)", result.stderr)]
    intervals = []
    for i, start in enumerate(starts):
        end = ends[i] if i < len(ends) else duration
        if end is not None and end > start:
            intervals.append({"start_seconds": start, "end_seconds": min(end, duration or end)})
    return duration, intervals


def _speech_coverage_diagnostics(
    segments: list[dict[str, Any]], duration: float | None, silences: list[dict[str, float]]
) -> dict[str, Any]:
    """Flag long transcript gaps not substantially explained by detected silence."""
    if not duration or duration <= 0:
        return {"available": False, "unexplained_gap_count": 0, "unexplained_gaps": []}
    valid = [
        x
        for x in segments
        if isinstance(x.get("start_ms"), (int, float)) and isinstance(x.get("end_ms"), (int, float))
    ]
    valid.sort(key=lambda x: x["start_ms"])
    gaps, cursor = [], 0.0
    for item in valid:
        start = max(0.0, min(duration, float(item["start_ms"]) / 1000))
        end = max(start, min(duration, float(item["end_ms"]) / 1000))
        if start - cursor >= 20.0:
            gaps.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= 20.0:
        gaps.append((cursor, duration))
    unexplained = []
    for start, end in gaps:
        span = end - start
        silent = sum(
            max(0.0, min(end, x["end_seconds"]) - max(start, x["start_seconds"])) for x in silences
        )
        ratio = silent / span
        if ratio < 0.5:
            unexplained.append(
                {
                    "start_seconds": round(start, 3),
                    "end_seconds": round(end, 3),
                    "duration_seconds": round(span, 3),
                    "detected_silence_ratio": round(ratio, 3),
                }
            )
    return {
        "available": True,
        "long_gap_threshold_seconds": 20,
        "silence_threshold": "-40dB for at least 2 seconds",
        "unexplained_gap_count": len(unexplained),
        "unexplained_gaps": unexplained,
        "review_required": bool(unexplained),
        "policy": "flag_only_never_auto_fill_or_delete",
    }


def _merge_overlapping_segments(
    segments: list[dict[str, Any]], *, boundary_tolerance_ms: int = 750
) -> tuple[list[dict[str, Any]], int]:
    """Remove only near-identical transcript duplicates created at chunk boundaries.

    A candidate must have normalized identical text and temporally overlap (or
    begin within the configured boundary tolerance). Distinct wording is retained.
    """
    ordered = sorted(segments, key=lambda item: (item.get("start_ms", 0), item.get("end_ms", 0)))
    merged: list[dict[str, Any]] = []
    duplicate_count = 0
    for candidate in ordered:
        text = " ".join(str(candidate.get("text", "")).casefold().split())
        match_index = None
        for index in range(max(0, len(merged) - 8), len(merged)):
            previous = merged[index]
            previous_text = " ".join(str(previous.get("text", "")).casefold().split())
            if not text or text != previous_text:
                continue
            previous_end = int(previous.get("end_ms", 0))
            candidate_start = int(candidate.get("start_ms", 0))
            if candidate_start <= previous_end + boundary_tolerance_ms:
                match_index = index
                break
        if match_index is None:
            merged.append(dict(candidate))
            continue
        duplicate_count += 1
        previous = merged[match_index]
        # Keep the higher-confidence representation; never concatenate duplicate text.
        old_score = float(previous.get("avg_logprob", -999.0))
        new_score = float(candidate.get("avg_logprob", -999.0))
        if new_score > old_score:
            merged[match_index] = dict(candidate)
    return merged, duplicate_count


def _script_of(character: str) -> str:
    code = ord(character)
    if code < 0x250:
        return "latin"
    for name, ranges in _SCRIPT_RANGES.items():
        if any(low <= code <= high for low, high in ranges):
            return name
    return "other"


def _script_mismatch(segment: dict[str, Any]) -> bool:
    """True when a segment's letters do not fit the script of its labelled language."""
    expected = _LANGUAGE_SCRIPT.get(str(segment.get("language") or ""))
    if expected is None:
        return False
    letters = [ch for ch in str(segment.get("text", "")) if ch.isalpha()]
    if len(letters) < 4:
        return False
    allowed = sum(1 for ch in letters if _script_of(ch) in {expected, "latin"})
    return allowed / len(letters) < 0.7


def _speech_quality_diagnostics(segments: list[dict[str, Any]]) -> dict[str, Any]:
    """Flag suspicious ASR output for review without deleting potentially valid speech."""
    flagged_indices: set[int] = set()
    low_confidence_count = 0
    high_no_speech_count = 0
    repeated_text_count = 0
    script_mismatch_count = 0
    previous_text = ""

    for index, segment in enumerate(segments):
        text = " ".join(str(segment.get("text", "")).casefold().split())
        avg_logprob = segment.get("avg_logprob")
        no_speech_prob = segment.get("no_speech_prob")

        if isinstance(avg_logprob, (int, float)) and avg_logprob < -1.0:
            low_confidence_count += 1
            flagged_indices.add(index)
        if isinstance(no_speech_prob, (int, float)) and no_speech_prob >= 0.6:
            high_no_speech_count += 1
            flagged_indices.add(index)

        tokens = text.split()
        repeated_single_token = len(tokens) >= 3 and len(set(tokens)) == 1
        repeated_adjacent_text = bool(text) and text == previous_text
        if repeated_single_token or repeated_adjacent_text:
            repeated_text_count += 1
            flagged_indices.add(index)
        if _script_mismatch(segment):
            script_mismatch_count += 1
            flagged_indices.add(index)
        previous_text = text

    return {
        "segment_count": len(segments),
        "low_confidence_segment_count": low_confidence_count,
        "high_no_speech_probability_segment_count": high_no_speech_count,
        "repeated_text_candidate_count": repeated_text_count,
        "script_mismatch_segment_count": script_mismatch_count,
        "flagged_segment_indices": sorted(flagged_indices),
        "review_required": bool(flagged_indices),
        "policy": "flag_only_never_auto_delete",
    }


def _dominant_language(chunk_results: dict[int, dict[str, Any]], total_chunks: int) -> str | None:
    """Language that covers the most transcribed speech time (falls back to chunk count)."""
    by_duration: Counter[str] = Counter()
    by_count: Counter[str] = Counter()
    for index in range(total_chunks):
        result = chunk_results[index]
        language = str(result["language"])
        by_count[language] += 1
        by_duration[language] += sum(
            max(0, int(s.get("end_ms", 0)) - int(s.get("start_ms", 0)))
            for s in result["segments"]
            if isinstance(s.get("start_ms"), (int, float))
            and isinstance(s.get("end_ms"), (int, float))
        )
    source = by_duration if sum(by_duration.values()) > 0 else by_count
    return source.most_common(1)[0][0] if source else None


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def transcribe_audio(
    audio_path: Path,
    *,
    model_size: str = "large-v3",
    language: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
    chunk_seconds: int = DEFAULT_CHUNK_SECONDS,
    checkpoint_dir: Path | None = None,
    beam_size: int = 5,
    cpu_threads: int = 6,
    parallel_workers: int = DEFAULT_PARALLEL_WORKERS,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    vad_filter: bool = True,
    prompt_mode: str = "trading",
    min_available_ram_mb: int = 1536,
    language_hints: Iterable[str] | str | None = None,
    detection_sample_chunks: int = DEFAULT_DETECTION_SAMPLE_CHUNKS,
    chunk_override_threshold: float = DEFAULT_CHUNK_OVERRIDE_THRESHOLD,
    language_window_seconds: int = DEFAULT_LANGUAGE_WINDOW_SECONDS,
    language_switch_threshold: float = DEFAULT_LANGUAGE_SWITCH_THRESHOLD,
    word_timestamps: bool = True,
) -> dict[str, Any]:
    """Transcribe chunks concurrently, checkpoint each result, and resume safely.

    Language handling:
      * ``language`` set  -> forced for every chunk.
      * one hint          -> that language is forced.
      * several hints (default) -> adaptive: the language is re-detected every
        ``language_window_seconds`` (cut at quiet points, restricted to the hints) and each
        run of same-language audio is transcribed in its own language. A switch needs a
        vote >= ``language_switch_threshold``; weaker votes keep the current language.
        The file-wide vote only seeds the starting language.
      * ``language_window_seconds=0`` -> one language per chunk (file vote, with a chunk
        override at >= ``chunk_override_threshold``).
      * no hints (empty)  -> same, but unrestricted over all Whisper languages.

    parallel_workers controls both the CTranslate2 worker pool and the number of
    concurrent chunk requests. Increase it only after benchmarking the target
    machine; GPU memory and CPU thread contention can make larger values slower.
    """
    if model_size not in SUPPORTED_MODELS:
        raise ValueError(f"model_size must be one of: {', '.join(sorted(SUPPORTED_MODELS))}")
    if not 30 <= chunk_seconds <= 900:
        raise ValueError("chunk_seconds must be between 30 and 900.")
    if not 1 <= beam_size <= 10:
        raise ValueError("beam_size must be between 1 and 10.")
    if not 1 <= cpu_threads <= 8:
        raise ValueError("cpu_threads must be between 1 and 8.")
    if not 1 <= parallel_workers <= 12:
        raise ValueError("parallel_workers must be between 1 and 12.")
    if prompt_mode not in {"trading", "none"}:
        raise ValueError("prompt_mode must be 'trading' or 'none'.")
    if min_available_ram_mb < 256:
        raise ValueError("min_available_ram_mb must be at least 256.")
    if not 1 <= detection_sample_chunks <= 30:
        raise ValueError("detection_sample_chunks must be between 1 and 30.")
    if not 0.5 <= chunk_override_threshold <= 1.0:
        raise ValueError("chunk_override_threshold must be between 0.5 and 1.0.")
    if language_window_seconds != 0 and not 10 <= language_window_seconds <= 30:
        raise ValueError("language_window_seconds must be 0 or between 10 and 30.")
    if not 0.5 <= language_switch_threshold <= 1.0:
        raise ValueError("language_switch_threshold must be between 0.5 and 1.0.")
    explicit_language = _normalize_language(language)
    hints = parse_language_hints(language_hints)
    from trading_intelligence.video.speech_runtime import (
        acquire_asr_slot,
        clear_whisper_model_cache,
        effective_model_ram_floor,
        get_whisper_model,
        release_asr_slot,
        release_whisper_model_cache_if_memory_low,
    )

    min_available_ram_mb = effective_model_ram_floor(model_size, min_available_ram_mb)
    started_at = time.perf_counter()
    model_load_seconds = 0.0
    inference_seconds = 0.0
    chunking_seconds = 0.0
    language_detection: dict[str, Any] = {"mode": "checkpoint_resumed"}
    language_switch_count = 0
    acquire_asr_slot()
    try:
        chunking_started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="tip_audio_chunks_") as temporary_dir:
            if checkpoint_dir is not None:
                from trading_intelligence.video.audio import extract_audio_chunks

                # Same chunking policy as _split_audio so checkpoints match their config.
                chunk_manifest = extract_audio_chunks(
                    audio_path,
                    Path(checkpoint_dir) / "audio_chunks",
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=0.5,
                    silence_aware=True,
                )
                chunk_records = chunk_manifest["chunks"]
                chunks = [Path(item["path"]) for item in chunk_records]
                chunk_offsets = [
                    float(item.get("start_seconds", index * chunk_seconds))
                    for index, item in enumerate(chunk_records)
                ]
            else:
                chunks = _split_audio(audio_path, Path(temporary_dir), chunk_seconds)
                chunk_offsets = getattr(
                    chunks,
                    "start_seconds",
                    [index * chunk_seconds for index in range(len(chunks))],
                )
            if not chunks:
                raise SpeechRecognitionError("Audio chunking produced no chunks.")
            chunking_seconds = time.perf_counter() - chunking_started
            active_checkpoint_dir = None
            if checkpoint_dir is not None:
                fingerprint = _audio_fingerprint(audio_path)
                config = json.dumps(
                    {
                        "asr_pipeline_version": ASR_PIPELINE_VERSION,
                        "audio_sha256": fingerprint,
                        "model_size": model_size,
                        "language": explicit_language,
                        "language_hints": list(hints),
                        "detection_sample_chunks": detection_sample_chunks,
                        "chunk_override_threshold": chunk_override_threshold,
                        "language_window_seconds": language_window_seconds,
                        "language_switch_threshold": language_switch_threshold,
                        "device": device,
                        "compute_type": compute_type,
                        "chunk_seconds": chunk_seconds,
                        "chunk_overlap_seconds": 0.5,
                        "silence_aware_chunking": True,
                        "beam_size": beam_size,
                        "cpu_threads": cpu_threads,
                        "parallel_workers": parallel_workers,
                        "vad_filter": vad_filter,
                        "word_timestamps": word_timestamps,
                        "prompt_mode": prompt_mode,
                        "prompt_version": (
                            "trading_terminology_prompt_v2_multilingual"
                            if prompt_mode == "trading"
                            else "none"
                        ),
                    },
                    sort_keys=True,
                ).encode("utf-8")
                config_id = hashlib.sha256(config).hexdigest()
                active_checkpoint_dir = Path(checkpoint_dir) / config_id

            chunk_results: dict[int, dict[str, Any]] = {}
            pending: dict[int, tuple[Path, Path | None, float]] = {}
            for chunk_index, chunk_path in enumerate(chunks):
                checkpoint_path = (
                    active_checkpoint_dir / f"chunk_{chunk_index:05d}.json"
                    if active_checkpoint_dir is not None
                    else None
                )
                checkpoint = (
                    _read_chunk_checkpoint(checkpoint_path) if checkpoint_path is not None else None
                )
                if checkpoint is not None and checkpoint.get("chunk_sha256") != _audio_fingerprint(
                    chunk_path
                ):
                    checkpoint = None
                if checkpoint is not None:
                    chunk_results[chunk_index] = checkpoint
                else:
                    pending[chunk_index] = (chunk_path, checkpoint_path, chunk_offsets[chunk_index])

            if progress_callback is not None:
                progress_callback(
                    {
                        "status": "running" if pending else "completed",
                        "total_chunks": len(chunks),
                        "completed_chunks": len(chunk_results),
                        "completed_chunk_indices": sorted(chunk_results),
                        "parallel_workers": parallel_workers,
                        "chunk_seconds": chunk_seconds,
                        "progress_percent": round(100 * len(chunk_results) / len(chunks)),
                    }
                )

            if pending:
                model_load_started = time.perf_counter()
                model = get_whisper_model(
                    model_size,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=cpu_threads,
                    parallel_workers=parallel_workers,
                    min_available_ram_mb=min_available_ram_mb,
                )
                model_load_seconds = time.perf_counter() - model_load_started

                # ---- file-level language decision (once, before any chunk runs) ----
                file_language: str | None
                file_language_probability = 0.0
                if explicit_language:
                    file_language = explicit_language
                    file_language_probability = 1.0
                    language_detection = {"mode": "explicit", "language": file_language}
                elif len(hints) == 1:
                    file_language = hints[0]
                    file_language_probability = 1.0
                    language_detection = {"mode": "hint", "language": file_language}
                else:
                    detection = _detect_dominant_language(
                        model,
                        list(chunks),
                        hints,
                        sample_chunks=detection_sample_chunks,
                        min_available_ram_mb=min_available_ram_mb,
                    )
                    file_language = detection["language"]
                    file_language_probability = float(detection["probability"])
                    mode = "detected"
                    if file_language is None and hints:
                        file_language, mode = hints[0], "hint_fallback"
                    elif file_language is None:
                        mode = "auto"
                    language_detection = {
                        "mode": mode,
                        "language": file_language,
                        "hints": list(hints),
                        "distribution": detection["distribution"],
                        "windows_analyzed": detection["windows_analyzed"],
                    }

                inference_started = time.perf_counter()
                with ThreadPoolExecutor(max_workers=parallel_workers) as executor:
                    pending_items = iter(pending.items())
                    futures = {}

                    def submit_available() -> None:
                        while len(futures) < parallel_workers:
                            try:
                                work_item = next(pending_items)
                                (
                                    chunk_index,
                                    (
                                        chunk_path,
                                        checkpoint_path,
                                        chunk_start_seconds,
                                    ),
                                ) = work_item
                            except StopIteration:
                                return
                            future = executor.submit(
                                _transcribe_chunk,
                                model,
                                chunk_path,
                                chunk_index,
                                chunk_seconds,
                                language=explicit_language,
                                beam_size=beam_size,
                                vad_filter=vad_filter,
                                prompt_mode=prompt_mode,
                                min_available_ram_mb=min_available_ram_mb,
                                chunk_start_seconds=chunk_start_seconds,
                                file_language=file_language,
                                file_language_probability=file_language_probability,
                                language_hints=hints,
                                chunk_override_threshold=chunk_override_threshold,
                                language_window_seconds=language_window_seconds,
                                language_switch_threshold=language_switch_threshold,
                                word_timestamps=word_timestamps,
                            )
                            futures[future] = (chunk_index, checkpoint_path)

                    submit_available()
                    while futures:
                        completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                        for future in completed:
                            chunk_index, checkpoint_path = futures.pop(future)
                            result = future.result()
                            if checkpoint_path is not None:
                                result["chunk_sha256"] = _audio_fingerprint(pending[chunk_index][0])
                                _write_chunk_checkpoint(checkpoint_path, result)
                            chunk_results[chunk_index] = result
                            if progress_callback is not None:
                                progress_callback(
                                    {
                                        "status": (
                                            "completed"
                                            if len(chunk_results) == len(chunks)
                                            else "running"
                                        ),
                                        "total_chunks": len(chunks),
                                        "completed_chunks": len(chunk_results),
                                        "completed_chunk_indices": sorted(chunk_results),
                                        "parallel_workers": parallel_workers,
                                        "chunk_seconds": chunk_seconds,
                                        "progress_percent": round(
                                            100 * len(chunk_results) / len(chunks)
                                        ),
                                    }
                                )
                        submit_available()
                inference_seconds = time.perf_counter() - inference_started

            all_segments: list[dict[str, Any]] = []
            language_observations: list[dict[str, Any]] = []
            for chunk_index in range(len(chunks)):
                result = chunk_results[chunk_index]
                language_observations.append(
                    {
                        "chunk_index": chunk_index,
                        "language": result["language"],
                        "language_probability": float(result["language_probability"]),
                        "language_source": result.get("language_source", "checkpoint"),
                        "language_fallback": bool(result.get("language_fallback")),
                    }
                )
                all_segments.extend(result["segments"])
            language_probability = sum(
                item["language_probability"] for item in language_observations
            ) / len(language_observations)
            detected_language = explicit_language or _dominant_language(chunk_results, len(chunks))
            language_switch_count = sum(
                int(chunk_results[i].get("language_switches", 0)) for i in range(len(chunks))
            )
    except SpeechRecognitionUnavailableError:
        raise
    except (SpeechRecognitionBusyError, InsufficientMemoryError):
        clear_whisper_model_cache()
        raise
    except MemoryError as exc:
        clear_whisper_model_cache()
        raise InsufficientMemoryError(
            "ASR stopped safely after a memory allocation failure. Completed chunk "
            "checkpoints are preserved; retry when more RAM is available."
        ) from exc
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        clear_whisper_model_cache()
        message = str(exc)
        memory_error_tokens = ("mkl_malloc", "out of memory", "bad_alloc")
        if any(token in message.casefold() for token in memory_error_tokens):
            raise InsufficientMemoryError(
                "ASR stopped safely because the native runtime could not allocate enough "
                "memory. Completed chunk checkpoints are preserved; retry when more RAM "
                "is available."
            ) from exc
        raise SpeechRecognitionError(f"Local speech recognition failed: {exc}") from exc
    finally:
        # Drop references held by the completed futures and submit closure before
        # checking the cache. Otherwise the local model reference can keep the
        # native CTranslate2 allocation alive after the cache is cleared.
        try:
            futures.clear()
        except UnboundLocalError:
            pass
        submit_available = None
        model = None
        try:
            release_whisper_model_cache_if_memory_low(min_available_ram_mb)
        finally:
            release_asr_slot()

    all_segments, boundary_duplicates_removed = _merge_overlapping_segments(all_segments)
    languages_detected = sorted(
        {item["language"] for item in language_observations}
        | {str(s["language"]) for s in all_segments if s.get("language")}
    )
    asr_warnings: list[str] = []
    if model_size in WEAK_MODELS_FOR_NON_ENGLISH and set(languages_detected) - {"en"}:
        asr_warnings.append("small_asr_model_for_non_english_speech")
        logger.warning(
            "Model %r is unreliable for %s speech; use large-v3.", model_size, languages_detected
        )
    audio_duration_seconds, silence_intervals = _detect_audio_silence(audio_path)
    return {
        "language": detected_language or "unknown",
        "language_probability": language_probability,
        "chunk_languages": language_observations,
        "language_detection": language_detection,
        "recognition_guidance": (
            "trading_terminology_prompt_v2_multilingual" if prompt_mode == "trading" else "none"
        ),
        "asr_pipeline_version": ASR_PIPELINE_VERSION,
        "asr_warnings": asr_warnings,
        "parallel_workers": parallel_workers,
        "vad_filter": vad_filter,
        "word_timestamps": word_timestamps,
        "performance": {
            "chunking_seconds": round(chunking_seconds, 3),
            "model_load_seconds": round(model_load_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "total_seconds": round(time.perf_counter() - started_at, 3),
        },
        "language_switch_count": language_switch_count,
        "language_fallback_count": sum(
            1 for item in language_observations if item["language_fallback"]
        ),
        "languages_detected": languages_detected,
        "boundary_duplicates_removed": boundary_duplicates_removed,
        "timeline": {"origin": "source_video_start", "unit": "milliseconds"},
        "segments": all_segments,
        "quality_diagnostics": _speech_quality_diagnostics(all_segments),
        "coverage_diagnostics": _speech_coverage_diagnostics(
            all_segments, audio_duration_seconds, silence_intervals
        ),
    }
