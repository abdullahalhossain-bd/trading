# Running the local audio and ASR benchmark on Windows

Run this on the actual target PC with the original recording and the same power plan/background load expected in production.

## Install speech dependencies

```powershell
python -m pip install -e ".[speech,dev]"
```

FFmpeg and FFprobe must also be installed and available on PATH.

## Benchmark extraction and ASR settings

Use a representative 5–10 minute section first. For the previously used local WAV:

```powershell
python scripts/benchmark_speech_matrix.py ".\data\videos\processed\video_3\audio\speech_16khz_mono.wav" --language auto --model base --chunk-seconds 300 --beam-sizes 1,3 --cpu-threads 6 --parallel-workers 1,2 --vad on,off --output ".\reports\asr-matrix.json"
```

The script reports RTF, elapsed time, CPU time, RSS before/after, detected language, per-chunk language fallback count and segment count. It includes extraction and chunking overhead, and model caching means the first configuration may include model-load cost.

To measure transcription quality, supply a human-reviewed reference transcript:

```powershell
python scripts/benchmark_speech_matrix.py ".\data\videos\processed\video_3\audio\speech_16khz_mono.wav" --language auto --model base --chunk-seconds 300 --beam-sizes 1,3 --cpu-threads 6 --parallel-workers 1,2 --vad on,off --reference ".\data\references\video_3.txt" --output ".\reports\asr-matrix-with-wer-cer.json"
```

Compare Hindi forced mode with auto detection by running the same input again with `--language hi`. For mixed Hindi/Urdu/English, keep a separate reference per language or manually annotate language spans before interpreting aggregate WER/CER.

## Interpreting the target

- RTF = elapsed processing seconds / audio seconds.
- A 60-minute recording in 10 minutes requires end-to-end RTF <= 0.167.
- A 60-minute recording in 5 minutes requires end-to-end RTF <= 0.083.
- Choose configurations by WER/CER first when references exist; do not select the fastest configuration if it materially worsens accuracy.
- Repeat the selected configuration on a full 1–2 hour recording and retain the JSON report, source checksum, CPU/RAM and FFmpeg/Faster-Whisper versions.

No CI fixture or synthetic audio test proves the target PC can meet the 5–10 minute target.
