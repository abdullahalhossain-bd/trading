# ASR performance tuning

The local faster-whisper adapter now supports bounded concurrent chunk inference.
It uses one loaded WhisperModel instance with CTranslate2 worker slots and submits
independent audio chunks through a small thread pool. Completed chunks are
checkpointed as soon as they finish; final segments are reassembled in chunk
order with their original audio timestamps.

## Configuration

Set these values in the local .env file and restart the API:

    SPEECH_PARALLEL_WORKERS=2
    SPEECH_CPU_THREADS=6
    SPEECH_CHUNK_SECONDS=300

The supported worker range is 1-4. Start with 1 and 2 on CPU; benchmark 3 or 4
only if the machine has sufficient CPU capacity and RAM. On GPU, do not increase
workers until VRAM headroom has been measured. More workers are not guaranteed
to be faster: CPU oversubscription, disk contention, model size, language,
audio silence, and thermal throttling affect throughput.

Changing only the worker count does not invalidate completed checkpoints;
model, language, audio fingerprint, chunk size, and decoding settings still do.

## Benchmark

Run equivalent samples on the same machine, model, language, and audio interval:

    python scripts/benchmark_speech.py .\data\sample.wav --duration-seconds 120 --model base --language hi --parallel-workers 1

    python scripts/benchmark_speech.py .\data\sample.wav --duration-seconds 120 --model base --language hi --parallel-workers 2

Compare elapsed_seconds, inference_seconds, real_time_factor, language
probability, transcript text, and segment quality. Keep a copy of each JSON
output. Compare transcript quality against a human-labelled reference before
choosing the faster configuration.

The benchmark currently measures a single extracted sample and model worker
configuration; it is not proof that a one-hour recording will finish in 5-10
minutes. Acceptance requires a full-duration benchmark on the target PC,
including audio extraction, chunking, ASR, merge time, peak RAM/VRAM, and
human-checked word error rate (including Bengali/Hindi/English code-switching).

## Safety and correctness

- VAD is enabled and no-speech segments are not silently deleted from stored
  output based only on confidence heuristics.
- Each chunk retains its language and timestamp provenance.
- Failed chunks fail the ASR stage; a partial transcript must not be presented
  as complete.
- Parallel execution is bounded to four workers to avoid unbounded resource
  use. Tune per machine rather than assuming cloud/GPU capacity.
