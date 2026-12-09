# Local ASR memory safety

The speech worker checks currently available physical RAM immediately before loading
Faster-Whisper. The default admission threshold is 1024 MiB and can be changed with
`SPEECH_MIN_AVAILABLE_MEMORY_MB`. Set it to `0` to disable the check.

This is an admission-control safeguard, not a model-fit guarantee. Available memory
can change after the check, Windows memory fragmentation and commit limits can still
cause allocation failures, and the required memory depends on the model, runtime,
audio and other running processes. When the operating system does not expose a
supported memory metric, the check is skipped rather than blocking inference.

The worker loads one Whisper model per transcription invocation and reuses it across
audio chunks. Completed chunks continue to use the existing fingerprinted checkpoints,
so a retry can skip already completed chunks. Do not start concurrent ASR jobs on
low-memory machines.

On Windows, inspect available RAM before a job and close memory-heavy applications
when the admission check rejects the job. Do not terminate Windows system processes.
