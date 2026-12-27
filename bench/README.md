# Benchmark

The same audio through four voice detectors: this library, the official Silero model on ONNX Runtime, WebRTC VAD, and a volume threshold. Measured on 2026-12-27 with library v0.2.0, ONNX Runtime 1.32.0 and py-webrtcvad (the `webrtcvad-wheels` package).

![Accuracy in noise and speed on a phone](../docs/benchmark.png)

## What it shows

- **Same output as ONNX Runtime.** Over 470,866 frames the largest difference in probability is 0.00003, and the speech / not-speech decision at 0.5 never differs. The optional native library was checked the same way on the phone over 9,375 frames: largest difference 0.000004, no decision differs.
- **Far fewer false alarms than WebRTC VAD.** In noise, at the same share of missed speech as WebRTC mode 2 (5.3%), WebRTC takes 27.3% of the noise for speech and Silero 5.8%.
- **A simple volume threshold does poorly in noise.** Even with the best threshold picked after the fact, it misses 27% of the speech and lets 30% of the noise through. At 20 dB it is still usable (14% missed, 5% false alarms); at 10 dB and below it is not.
- **Speed depends on which path you use.** Pure Kotlin is slower than ONNX Runtime (0.57 ms against 0.24–0.30 ms per frame on a Galaxy A73). With the optional 20 KB C + NEON library it is faster (0.12 ms). Every one of them is far below the 32 ms a frame lasts.
- **It loads faster and is much smaller.** It loads in about 29 ms against about 105 ms on the phone, and adds 1.1 MB against 36 MB of native code per ABI.

## Accuracy

All 16 noisy recordings together (14.8 minutes each). "Missed" is the share of speech frames called not-speech; "false alarm" is the share of noise frames called speech.

| Detector | Missed | False alarm |
|---|---|---|
| **Silero, threshold 0.5** | **4.1%** | **8.4%** |
| WebRTC VAD mode 0 | 1.5% | 44.5% |
| WebRTC VAD mode 1 | 2.1% | 37.7% |
| WebRTC VAD mode 2 | 5.3% | 27.3% |
| WebRTC VAD mode 3 | 13.2% | 14.0% |
| Volume threshold, best one | 27.0% | 30.3% |
| Volume above the noise floor, best one | 34.0% | 20.7% |

Silero set to miss as much speech as each WebRTC mode:

| Missed speech | WebRTC false alarm | Silero false alarm |
|---|---|---|
| 1.5% (mode 0) | 44.5% | 26.5% |
| 2.1% (mode 1) | 37.7% | 18.9% |
| 5.3% (mode 2) | 27.3% | 5.8% |
| 13.2% (mode 3) | 14.0% | 1.3% |

By noise level, Silero at 0.5 against WebRTC mode 3 (its strictest):

| Speech over noise | Silero missed | Silero false alarm | WebRTC missed | WebRTC false alarm |
|---|---|---|---|---|
| no noise | 2.2% | 3.5% | 3.0% | 9.6% |
| 20 dB | 2.9% | 2.8% | 6.3% | 5.3% |
| 10 dB | 3.8% | 5.2% | 13.2% | 6.9% |
| 5 dB | 4.3% | 9.7% | 16.1% | 14.1% |
| 0 dB | 5.5% | 16.0% | 17.1% | 29.6% |

The cafeteria is the hardest noise for Silero and for WebRTC VAD, because it is made of other people talking. Silero's false alarms are 20.5% there, 9.6% in the metro, 2.2% in the kitchen and 1.4% in traffic. It hears every voice, not only the one you want.

**WebRTC VAD's hold-over is not what decides this.** WebRTC VAD stays on for a moment after speech ends, and those frames count as false alarms above. Scored again with the first 0.5 s after speech left out, WebRTC mode 2 goes from 27.3% to 26.2% false alarms, and Silero at the same missed speech from 5.8% to 4.8%.

The per-noise and per-level numbers for every detector are in [results/quality.txt](results/quality.txt) and [results/quality.json](results/quality.json).

## Speed

Median time per 32 ms frame once warm, median of three runs. Each run is its own process, so nothing is shared between engines.

**Galaxy A73 (Snapdragon 778G, Android 16)**

| Engine | Per frame | Load | First second of audio |
|---|---|---|---|
| This library + optional C/NEON JNI | 0.12 ms | 26 ms | 4 ms |
| ONNX Runtime, default threads | 0.24 ms | 105 ms | 15 ms |
| ONNX Runtime, 1 thread | 0.30 ms | 104 ms | 13 ms |
| This library, pure Kotlin | 0.57 ms | 29 ms | 46 ms |

**Desktop (Intel i5-10500H, JDK 17)**

| Engine | Per frame | Load | First second of audio |
|---|---|---|---|
| ONNX Runtime, default threads | 0.09 ms | 252 ms | 8 ms |
| ONNX Runtime, 1 thread | 0.10 ms | 252 ms | 7 ms |
| This library, pure Kotlin | 0.38 ms | 31 ms | 39 ms |

"First second of audio" is the time to process the first 32 frames right after loading, before the JIT has warmed up.

The phone numbers were taken from the adb shell (`app_process`) on the first 5 minutes of the cafeteria recording at 5 dB, with every core free. Inside an app on a busy phone all engines take longer. The raw runs are in [results/](results/).

## Size

| | Installed | Download |
|---|---|---|
| ONNX Runtime 1.32.0, arm64-v8a (`libonnxruntime.so`) + model | 36.3 MB + 2.2 MB | 13.7 MB + model |
| This library (jar with the weights) | 1.1 MB | 1.1 MB |
| Optional JNI, arm64-v8a | 20 KB | |

The ONNX Runtime sizes are those of the files inside `onnxruntime-android-1.32.0.aar`.

## How it was measured

- **Speech:** 80 utterances from [LibriSpeech](https://www.openslr.org/12) test-clean, 2 from each of the 40 speakers, with 1–3 s of silence between them: 14.8 minutes.
- **What counts as speech:** the word timings of the [Montreal Forced Aligner](https://zenodo.org/records/2619474), so no voice detector made the labels. A 32 ms frame is speech when it lies fully inside words, and not speech when it lies fully inside a silence of 0.25 s or longer. Frames on an edge or in a shorter pause are not scored (4% of them).
- **Noise:** [DEMAND](https://zenodo.org/records/1227121), channel 1 of the cafeteria, metro, traffic and kitchen recordings, mixed in at 20, 10, 5 and 0 dB below the speech level. With the clean recording that makes 17 recordings.
- **WebRTC VAD** runs on 30 ms frames; its answers are put on the 32 ms grid by majority.
- **Volume threshold:** the level of each frame in dBFS. "Above the noise floor" subtracts the lowest level of the last 3 s. For both, the threshold shown is the best one for that set of recordings, which a real app cannot know in advance.
- **ONNX Runtime** is set up for speed: one session, and input and state tensors made once over direct buffers and refilled for each frame.

## Limits of this benchmark

- The speech is read English from audiobooks. Other languages, shouting, whispering and far-away voices are not covered.
- The noise is added in software. A real room also has echo, and people raise their voice in noise.
- One phone and one desktop. No Wear OS numbers here; those are in the main README.
- Frames are processed back to back, not one every 32 ms as in a live recording, and the phone was otherwise idle. In an app the times will be longer for every engine.
- Only two plain volume rules were tried, with no smoothing.

## Run it yourself

Needs JDK 17 and [uv](https://docs.astral.sh/uv/); the phone run also needs adb and the Android SDK with the NDK. Download LibriSpeech test-clean, the alignments, the four DEMAND `_16k.zip` sets and `silero_vad.onnx` (v6.3, the version the bundled weights were exported from), then:

```sh
bench/run.sh <LibriSpeech/test-clean> <alignments/test-clean> <DEMAND dir> <silero_vad.onnx> <work dir>
ANDROID_HOME=~/Android/Sdk bench/phone.sh <work dir>/data/PCAFETER_snr5.pcm <silero_vad.onnx> <work dir>   # a phone on adb
uv run --with matplotlib python3 bench/chart.py bench/results docs/benchmark.png
```
