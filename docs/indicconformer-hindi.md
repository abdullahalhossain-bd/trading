# Hindi ASR with AI4Bharat IndicConformer

The project can run two local ASR engines sequentially:

- Faster-Whisper remains the primary multilingual pass and handles English,
  Bengali, and language switching.
- AI4Bharat IndicConformer is a second Hindi-focused pass. It runs only on
  audio windows where Whisper found Hindi/Devanagari candidates.

The engines are deliberately not loaded at the same time. This keeps peak RAM
lower on 8 GB machines. Whisper remains the canonical timestamped transcript;
IndicConformer output is saved separately as a Hindi candidate because its
timestamps are window-level and it does not expose confidence scores. The
system does not silently replace one engine's words with another's.

## Install

```powershell
pip install -e ".[speech,speech-indic]"
```

The first Hindi pass downloads the INT8 model and token vocabulary into the
Hugging Face cache. Subsequent runs use the cached files and can work offline.

## Dual-engine settings

Dual-engine Hindi review is enabled by default when the optional dependencies
are installed. To disable it:

```powershell
$env:SPEECH_INDIC_ENABLED="false"
```

The Hindi pass uses 30-second windows by default. You can set a value between
5 and 60 seconds:

```powershell
$env:SPEECH_INDIC_WINDOW_SECONDS="30"
```

Only windows intersecting Whisper's Hindi/Devanagari candidate regions are
decoded. The IndicConformer pass uses RAM-aware automatic thread selection:
3 threads at 1792 MiB or more available RAM, 2 threads at 1280–1791 MiB, and
skips the second pass below 1280 MiB. A memory/dependency issue is recorded as
an ASR warning; it does not discard the completed Whisper transcript.

## Standalone Hindi benchmark

The input must be a 16 kHz, mono, 16-bit PCM WAV file.

```powershell
python scripts/benchmark_indicconformer.py ".\data\videos\processed\video_3\audio\speech_16khz_mono.wav" --window-seconds 30 --num-threads auto --transcript-output ".\indicconformer-hi.txt" --json-output ".\indicconformer-hi.json"
```

The default INT8 export is a community sherpa-onnx conversion derived from
AI4Bharat's official Hindi IndicConformer checkpoint. The original model is MIT
licensed. The conversion is CPU-oriented and approximately 138 MB for weights.

## Important limitations

- IndicConformer timestamps identify the whole audio window, not individual
  words. Its output is stored separately under `hindi_engine` in the transcript
  JSON/API response; the primary `segments` and `transcript_text` remain
  Faster-Whisper output.
- Two-engine agreement is a review signal, not proof of correctness. Human
  reference transcripts and WER/CER are still required to measure accuracy.
- The second pass is targeted to Hindi candidates; it does not run over every
  second of a long English-only video.
