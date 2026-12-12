# Local ASR performance tuning

This project uses local speech recognition. The default workstation profile targets a CPU-only
Windows machine with limited memory; no paid transcription API is required.

## Current profile

The application settings now expose:

| Environment variable | Default | Purpose |
|---|---:|---|
| `SPEECH_MODEL_SIZE` | `base` | Whisper model size |
| `SPEECH_DEVICE` | `cpu` | Local inference device |
| `SPEECH_COMPUTE_TYPE` | `int8` | Quantized CPU inference |
| `SPEECH_BEAM_SIZE` | `1` | Greedy decoding for faster first pass |
| `SPEECH_CPU_THREADS` | `6` | Leave CPU headroom for Windows and other pipeline work |
| `SPEECH_CHUNK_SECONDS` | `300` | Bounded-memory audio chunk length |
| `SPEECH_WORD_TIMESTAMPS` | `true` | Store word-level timestamps and confidence when available |

Beam size 1 is a speed-oriented first-pass default, not a claim that it is always the most
accurate setting. Use beam size 3 or 5 when evaluating difficult speech or producing a
quality-focused final transcript. Six CPU threads are used by default on the target 8-thread
machine so the operating system and other work retain some headroom. Changing model, language, beam size, CPU thread count, chunk length, device,
or compute type changes the checkpoint configuration, so old checkpoints are retained but
will not be mixed into a new run.

## Benchmark the actual workstation

Use the same source section for every run. Start with a 2-minute sample; do not benchmark
the full two-hour recording first.

```powershell
python scripts/benchmark_speech.py `
  ".\data\videos\processed\video_3\audio\speech_16khz_mono.wav" `
  --start-seconds 432 --duration-seconds 120 --model base --language hi --beam-size 1
```

Repeat with `--beam-size 3` and `--beam-size 5`. Compare `real_time_factor`, `elapsed_seconds`, detected language, and the text preview. A
real-time factor below 1.0 means the sample was transcribed faster than its playback duration.
Word alignment is enabled by default and contributes to inference time. Compare the same
sample with `--no-word-timestamps` to quantify its latency cost; keep alignment enabled in
the application when downstream speech-to-frame synchronization needs word boundaries.
The benchmark also accepts `--device cuda --compute-type float16` on a compatible CUDA
workstation; use `--device cpu --compute-type int8` for the default CPU profile.
The benchmark includes model loading time; each invocation starts a fresh process, so compare
like-for-like runs and do not interpret the result as a warm in-memory inference speed.

The benchmark also reports average segment log probability, average no-speech probability,
the number of segments flagged by a conservative diagnostic heuristic, and the longest segment.
These values are review signals only: flagged segments are never deleted automatically.
The timestamped text export uses one line per segment. Use `--prompt-mode none` to compare
the trading terminology prompt against an unprompted baseline; keep the sample, language,
beam size, and CPU thread count identical when comparing runs.

For example, run a prompt-free baseline with:

```powershell
python scripts/benchmark_speech.py `.\data\videos\processed\video_3\audio\speech_16khz_mono.wav` --start-seconds 432 --duration-seconds 120 --model base --language hi --beam-size 1 --prompt-mode none
```

To compare a quantized whisper.cpp build, use the same extracted WAV and model family. Build
and benchmark whisper.cpp from <https://github.com/ggml-org/whisper.cpp>; record the exact
quantization (for example Q5) and command-line options alongside the result. Do not compare
different sample ranges or languages.

## Historical and live processing strategy

- Historical recordings: fast timestamped first pass, then spend extra compute on low-confidence,
  speech-dense, or trading-event windows. Keep the full transcript and original checkpoints.
- Visual analysis: extract frames independently from audio transcription so the two jobs can
  overlap; preserve original timestamps before joining speech and chart observations.
- Live mode: use a separate streaming service (WhisperLive is the initial reference) rather
  than forcing the offline chunk/checkpoint worker to behave like a streaming server.
- Market evidence: transcript claims must be joined to chart frames and MT5 candles by
  timestamps. A transcript alone is not a verified trade signal.

## Reference implementations

- [whisper.cpp](https://github.com/ggml-org/whisper.cpp): quantized CPU inference and Windows support.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper): current Python baseline, CPU INT8,
  VAD and batched inference.
- [WhisperLive](https://github.com/collabora/WhisperLive): live transcription server, including
  an OpenVINO backend for supported Intel hardware.
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): alternative offline and streaming ASR stack.

The reference projects are candidates to benchmark, not proof of speed on this specific
Intel N305 / 8 GB RAM machine. The benchmark on the target machine decides the backend.
