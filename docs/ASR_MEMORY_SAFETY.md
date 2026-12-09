# Local ASR memory safety

The speech worker checks available physical RAM immediately before loading Faster-Whisper.
The default admission threshold is **1536 MiB** and can be changed with
`SPEECH_MIN_AVAILABLE_MEMORY_MB`. Set it to `0` only if you intentionally want to
disable the check.

This is a preflight safeguard, not a model-fit guarantee. Available memory can change
after the check, Windows commit limits and allocator fragmentation can still cause
allocation failures, and model memory requirements vary by model/runtime/audio.

The worker admits only one ASR model job at a time across threads and processes on the
same host. An in-process mutex is combined with a non-blocking OS file lock in the system
temporary directory; the operating system releases the lock if the process exits. A
concurrent request is rejected with HTTP 409 rather than loading another copy of Whisper.
The lock is intended for local host filesystems; network filesystems may have different
locking semantics. Low-memory admission is
rejected with HTTP 503 before model initialization. The worker still reuses one model
across chunks and preserves the existing fingerprinted per-chunk checkpoints.

On Windows, close memory-heavy applications and retry after available RAM recovers.
Do not terminate Windows system processes. Do not rerun a full multi-hour video just
to validate this guard; use unit tests or a short sample after memory has recovered.
