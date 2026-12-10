# Running the local audio and ASR benchmark on Windows

Run this on the actual target PC with the same power plan and background workload expected in production. The benchmark writes reports and temporary audio only; it does not call the video-processing API or overwrite the existing transcript/checkpoints.

## Install dependencies

```powershell
python -m pip install -e ".[speech,dev]"
```

FFmpeg and FFprobe must also be installed and available on PATH.

## Use the safe low-memory defaults

```powershell
$env:SPEECH_PARALLEL_WORKERS = "1"
$env:SPEECH_MIN_AVAILABLE_RAM_MB = "1536"
$env:SPEECH_VAD_FILTER = "true"
```

Do not opt into two workers until the one-worker run completes without memory pressure and its accuracy is acceptable.

## Short representative benchmark

Create a separate 120-second sample from the existing extracted audio:

```powershell
$audio = ".\data\videos\processed\video_3\audio\speech_16khz_mono.wav"
$sample = ".\data\videos\processed\video_3\audio\fast_eval\asr_benchmark_120s.wav"
New-Item -ItemType Directory -Force (Split-Path $sample) | Out-Null
ffmpeg -nostdin -hide_banner -loglevel error -ss 432 -i $audio -t 120 -vn -ac 1 -ar 16000 -c:a pcm_s16le -y $sample

python scripts/benchmark_speech_matrix.py $sample --language hi --model base --chunk-seconds 120 --beam-sizes 1 --cpu-threads 4,6,8 --parallel-workers 1 --vad on,off --output ".\data\videos\processed\video_3\audio\fast_eval\asr-matrix-120s.json"
```

This compares thread count and VAD without creating concurrent ASR jobs. It reports audio extraction, chunking, model-load, inference and total time; RTF; CPU time; RSS before/after and sampled peak RSS; minimum system-available RAM; detected language and segment counts.

## Measure transcription quality

Use a human-reviewed reference transcript for the exact sample:

```powershell
python scripts/benchmark_speech_matrix.py $sample --language hi --model base --chunk-seconds 120 --beam-sizes 1 --cpu-threads 6 --parallel-workers 1 --vad on --reference ".\data\references\video_3_120s_hi.txt" --output ".\data\videos\processed\video_3\audio\fast_eval\asr-matrix-wer-cer.json"
```

The evaluator reports normalized WER and CER. Do not select the fastest configuration if it materially worsens transcription quality. Compare forced Hindi with auto detection on the same reference; mixed Hindi/Urdu/English audio needs language-specific references or manually annotated language spans.

## One-hour acceptance run

After choosing a configuration, extract a separate 60-minute sample and run one configuration only:

```powershell
$hour = ".\data\videos\processed\video_3\audio\fast_eval\asr_benchmark_60m.wav"
ffmpeg -nostdin -hide_banner -loglevel error -i $audio -t 3600 -vn -ac 1 -ar 16000 -c:a pcm_s16le -y $hour
python scripts/benchmark_speech_matrix.py $hour --language hi --model base --chunk-seconds 300 --beam-sizes 1 --cpu-threads 6 --parallel-workers 1 --vad on --output ".\reports\asr-60m-acceptance.json"
```

- RTF = end-to-end elapsed processing seconds / audio seconds.
- 60 minutes in 10 minutes requires RTF <= 0.167.
- 60 minutes in 5 minutes requires RTF <= 0.083.
- Keep the report, source checksum, Windows version, CPU/RAM and FFmpeg/Faster-Whisper versions.
- If memory admission fails, do not lower the RAM floor merely to force the run. Close memory-heavy applications and retry; if allocation still fails, compare a smaller model or an alternative quantized backend.
- CI and synthetic fixtures do not prove the target PC can meet the 5–10 minute target. No such performance claim is made until this Windows run passes.
