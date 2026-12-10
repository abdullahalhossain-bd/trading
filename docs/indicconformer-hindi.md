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
python scripts/benchmark_indicconformer.py ".\data\videos\processed\video_3\audio\speech_16khz_mono.wav" --window-seconds 30 --num-threads 2 --min-available-ram-mb 512 --transcript-output ".\indicconformer-hi.txt" --json-output ".\indicconformer-hi.json"
```

The default INT8 export is a community sherpa-onnx conversion derived from
AI4Bharat's official Hindi IndicConformer checkpoint. The original model is MIT
licensed. The conversion is CPU-oriented and approximately 138 MB for weights.
Its timestamps are window-level, not word-level, and it does not expose
Whisper-style confidence values. The benchmark reports setup and inference time,
RSS memory snapshots, available-RAM admission checks, and empty-window statistics.
The reported peak RSS is sampled at inference checkpoints, not a continuous OS-level peak.

## Important limitations

- This is an additional Hindi engine, not a replacement for Whisper.
- Do not compare its transcript with Whisper's English translation as if they
  were the same-language hypotheses. Compare Hindi-to-Hindi output.
- Agreement between two ASR systems is a useful review signal, not proof of
  correctness or a human-verified reference transcript.
- The backend checks a configurable minimum available-RAM reserve before model setup and each window.
- The backend is currently invoked explicitly through the benchmark script;
  automatic dual-engine orchestration and consensus selection are a follow-up
  integration phase after local speed, RAM, and transcript-quality evaluation.
