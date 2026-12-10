# Audio extraction, ASR and live synchronization reliability

## Goal and measurable acceptance

For every video, the pipeline must either produce an integrity-verified transcript tied to the source timeline or an explicit retry/review/failure state. It must never silently accept missing, truncated, silent, misaligned or low-quality audio.

Performance targets are measured on the actual target Windows PC, with the exact model, language, CPU, RAM and source-video properties recorded. A 60-minute video completed in 5–10 minutes requires end-to-end RTF <= 0.083–0.167. This is a target, not a promise; the previously observed 120-second Hindi sample at RTF 0.359 does not meet it.

## Phase 1 — Audio extraction reliability

- Probe and persist original container/audio stream codec, sample rate, channels, layout, bitrate, language and duration.
- Decode directly from the source into the final 16 kHz mono PCM WAV; avoid lossy intermediate transcodes.
- Reject missing audio streams, invalid/empty WAV, completely silent output and duration mismatch.
- Persist output SHA-256 and extraction metadata sidecar.
- Provide independently extracted persistent chunks and an atomic manifest; only reuse chunks whose source fingerprint, configuration, duration and checksum still match.
- Retry transient FFmpeg errors at the job/worker boundary; preserve diagnostic stderr and stage error details.

Acceptance: generated media tests cover audio present, missing, silent, invalid and mismatched duration; chunk manifests resume verified outputs. Long-video acceptance must compare source audio duration and extracted PCM duration and inspect chunk coverage for the entire recording.

## Phase 2 — Whisper ASR performance

- Keep CPU INT8 as the default CPU profile and benchmark model, chunk size, beam, VAD, CPU threads and parallel workers on representative local audio.
- Reuse one model per worker process; never create a model per chunk.
- Bound concurrent ASR jobs and check available RAM before model admission.
- Record model load time separately from inference, per-chunk latency, RTF, RSS and CPU utilization.
- Use bounded extraction/ASR handoff; do not queue all decoded chunks or transcripts in memory.
- Tune only from benchmark evidence; a lower RTF is not acceptable if transcript accuracy degrades materially.

Acceptance: reproducible benchmark output includes the complete configuration, hardware, language, duration, RTF, model-load/inference timings, memory and transcript-quality metrics. A 60-minute representative Hindi/mixed-language recording must be benchmarked on target hardware.

## Phase 3 — Multilingual accuracy

- Keep per-chunk language observations; do not infer a whole video's language from chunk zero.
- Evaluate Hindi, Urdu, English and code-switched speech against human-reviewed reference transcripts.
- For low-confidence chunks, compare forced-language and auto-detect candidates using language probability and transcript-quality signals.
- Preserve original-language transcript separately from optional translation.
- Avoid silently forcing Hindi for an entire video because one sample favored it.

Acceptance: report per-language WER/CER and chunk-level language confusion on a labeled validation set. Automatic fallback must be gated by measured confidence and must not overwrite the original candidate.

## Phase 4 — Transcript quality validation

- Validate finite, ordered timestamps against extracted audio duration.
- Record duplicate, overlap, empty-segment, low-confidence and no-speech diagnostics.
- Preserve word/segment timestamps and confidence fields.
- Add WER/CER evaluation against reference text; report normalization rules.
- Route empty, malformed or low-confidence output to completed_needs_review rather than completed.

Acceptance: deterministic malformed transcript tests plus a versioned reference corpus and WER/CER report. Heuristic confidence is a review signal, not proof of correctness.

## Phase 5 — Recovery and memory safety

- Persist chunk outputs/checkpoints atomically and fingerprint source audio plus ASR settings/model.
- Resume only verified chunks and prevent duplicate final transcript records.
- Admit work only within configured RAM and worker limits; fail or pause safely when memory is insufficient.
- Retain per-chunk timing, retry count, error details, CPU/RAM and model configuration.
- Clean temporary/intermediate files only after verifying final artifacts and checkpoint state.

Acceptance: injected process termination resumes at the first missing/invalid chunk; memory pressure does not start an unsafe additional model; repeated processing is idempotent.

## Phase 6 — Live video synchronization

- Establish one source-relative monotonic timeline for audio chunks, ASR segments, frames and OCR.
- Preserve source PTS/time-base and discontinuity information; do not assume wall-clock arrival order equals media time.
- Emit partial transcript events with stable chunk IDs and revision/final markers.
- Reconcile late audio chunks by source timestamps and bounded reorder windows.
- Use independent bounded queues and explicit backpressure/drop policies for each layer.
- Track per-layer queue delay and synchronization error.

Acceptance: deterministic delayed/reordered chunk tests prove alignment by source PTS, bounded queue behavior and no indefinite blocking. True live capture and real-time end-to-end latency require a live source test, not offline file tests.

## Current implementation notes

- Phase 1: implementation added for FFprobe metadata, direct final-format decode, PCM format/silence/duration checks, output checksum/sidecar, and resumable persistent chunks. FFmpeg-backed tests cover missing/silent audio, duration mismatch and chunk reuse.
- Phase 2: one cached model per worker process, a single host-wide ASR admission lock (thread + OS file lock), a 1536 MiB default available-RAM gate rechecked before each chunk, a bounded in-flight chunk scheduler, configurable VAD, and a configuration-matrix benchmark with model-load/inference timing and sampled peak RSS are implemented. The safe default is one ASR worker; higher concurrency must be explicitly benchmarked. Target-PC benchmark results are still required.
- Phase 3: per-chunk language observations and low-confidence forced-language auto-detection fallback are implemented. A labeled Hindi/Urdu/English corpus and measured WER/CER acceptance are still required.
- Phase 4: timestamp bounds, overlap, duplicate, empty-output and confidence diagnostics are persisted; warnings produce `completed_needs_review`. The WER/CER evaluator is available, but reference-corpus results are not yet established.
- Phase 5: persistent verified audio chunks and per-chunk ASR checkpoint checksums allow resume after a chunk failure; host-wide ASR admission is process-safe and its OS lock is released after a crash. Actual process-kill/restart against target persistent storage and memory-pressure soak tests remain.
- Phase 6: transcript timestamps explicitly use the source-video-start millisecond timeline so offline frames and speech can be joined. Live capture, partial transcript streaming, late-chunk PTS reconciliation and cross-layer backpressure are not implemented yet.
- The latest CI runs exposed and resolved test-fixture, transcript-resume, and lint issues; the current head still requires a final full CI pass before this branch is considered green. Do not claim the 5–10 minute target, multilingual accuracy or live synchronization complete until their acceptance tests pass.

## Reference implementation guidance

Use Faster-Whisper/CTranslate2 for CPU INT8 inference and per-worker model reuse; FFmpeg/FFprobe for media decoding and stream metadata; and durable, fingerprinted per-chunk outputs for recovery. Treat vendor documentation and benchmark claims as implementation guidance only; validate on the project's target hardware and labeled audio.

Selected public references:
- Faster-Whisper: https://github.com/SYSTRAN/faster-whisper — CTranslate2 inference, CPU INT8 usage, VAD filtering and generator-based segment iteration.
- CTranslate2: https://github.com/OpenNMT/CTranslate2 — supported compute types and quantization/runtime controls.
- WhisperX: https://github.com/m-bain/whisperX — VAD-based chunking, timestamp alignment and batching architecture. Its high-throughput GPU benchmark is not assumed to apply to this CPU-only 7.6 GB target.
- whisper.cpp: https://github.com/ggml-org/whisper.cpp — alternative quantized CPU backend to benchmark only if Faster-Whisper cannot meet the measured latency target.



## Low-memory target profile (2026-12-10)

- Default ASR concurrency is one worker on the 7.6 GB RAM target; two workers are an opt-in benchmark experiment, not a production default.
- Default available-RAM admission floor is 1536 MiB. The value is configurable with `SPEECH_MIN_AVAILABLE_RAM_MB`; it is a conservative guard, not a guarantee that model allocation cannot fail.
- A host-wide OS file lock prevents multiple local Python processes from loading/running ASR concurrently. The OS releases the lock on process exit.
- Available RAM is checked before model initialization and before each chunk. The scheduler submits no more than the configured worker count and stops scheduling after a failed chunk.
- The benchmark reports model-load time, inference time, end-to-end RTF, process RSS samples, minimum system-available RAM, CPU time, and optional WER/CER.
- Do not claim the one-hour 5–10 minute target until a representative Windows run reaches RTF <= 0.167 with accepted WER/CER and no memory-pressure failures.


## Windows target-PC acceptance commands

Run these only after the branch is pulled locally. They create a separate 120-second benchmark sample and do not overwrite the existing transcript or checkpoint:

```powershell
$audio = ".\data\videos\processed\video_3\audio\speech_16khz_mono.wav"
$sample = ".\data\videos\processed\video_3\audio\fast_eval\asr_benchmark_120s.wav"
New-Item -ItemType Directory -Force (Split-Path $sample) | Out-Null
ffmpeg -nostdin -hide_banner -loglevel error -ss 432 -i $audio -t 120 -vn -ac 1 -ar 16000 -c:a pcm_s16le -y $sample

$env:SPEECH_PARALLEL_WORKERS = "1"
$env:SPEECH_MIN_AVAILABLE_RAM_MB = "1536"
python scripts/benchmark_speech_matrix.py $sample --language hi --model base --chunk-seconds 120 --beam-sizes 1 --cpu-threads 4,6,8 --parallel-workers 1 --vad on,off --output ".\data\videos\processed\video_3\audio\fast_eval\asr_matrix_120s.json"
```

After selecting a configuration using both speed and a human-reviewed WER/CER reference, run one 60-minute audio sample with a single configuration (not the full matrix) to validate the 5–10 minute/hour target. Do not run a full video pipeline replay for this benchmark.
