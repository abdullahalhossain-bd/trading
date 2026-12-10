# Hindi ASR with AI4Bharat IndicConformer

The optional IndicConformer backend runs locally on CPU and does not replace or
change the existing Faster-Whisper pipeline.

## Install

```powershell
pip install -e ".[speech-indic]"
```

The first run downloads the INT8 Hindi model and token vocabulary into the
Hugging Face cache. Subsequent runs use the cached files and work offline.

## Run a Hindi benchmark

The input must be a 16 kHz, mono, 16-bit PCM WAV file (the same format produced
by the project's speech audio extraction stage).

```powershell
python scripts/benchmark_indicconformer.py ".\data\videos\processed\video_3\audio\speech_16khz_mono.wav" --window-seconds 15 --num-threads 2 --transcript-output ".\indicconformer-hi.txt" --json-output ".\indicconformer-hi.json"
```

For a RAM-aware thread choice, pass `--num-threads auto`. The current policy
selects 3 threads at 1792 MiB or more available RAM, 2 threads at 1280–1791 MiB,
and fails closed below 1280 MiB rather than risking an unsafe low-memory run.
These thresholds are conservative starting points based on measured 8 GB
machine runs; fixed values (`1`–`4`) remain available for controlled benchmarks.
The benchmark JSON records the effective thread count and whether it was chosen
automatically or explicitly.

The default INT8 export is a community sherpa-onnx conversion derived from
AI4Bharat's official Hindi IndicConformer checkpoint. The original model is MIT
licensed. The conversion is CPU-oriented and approximately 138 MB for weights.
Its timestamps are window-level, not word-level, and it does not expose
Whisper-style confidence values.

## Important limitations

- This is an additional Hindi engine, not a replacement for Whisper.
- Do not compare its transcript with Whisper's English translation as if they
  were the same-language hypotheses. Compare Hindi-to-Hindi output.
- Agreement between two ASR systems is a useful review signal, not proof of
  correctness or a human-verified reference transcript.
- The backend is currently invoked explicitly through the benchmark script;
  automatic dual-engine orchestration and consensus selection are a follow-up
  integration phase after local speed, RAM, and transcript-quality evaluation.
