# silero-vad-kotlin

![A cat with headphones perks up at a voice and ignores a fan and a car](docs/hero.jpg)

**Voice activity detection for Android and the JVM in one small Kotlin file.** It tells you, every 32 ms, whether someone is talking. It runs the [Silero VAD](https://github.com/snakers4/silero-vad) v5 model without ONNX Runtime and without native code.

```kotlin
val vad = SileroVad()                      // loads the bundled model weights
val p = vad.process(frame)                 // 512 samples of 16 kHz mono → chance of speech, 0..1
if (p >= 0.5f) { /* someone is talking */ }
```

## Why you might want it

Most apps decide "is the user still talking?" by volume. That breaks in two common cases:

- **A loud room.** A fan, traffic or a TV is as loud as the voice, so the app never sees silence and never stops recording.
- **A quiet voice.** Someone talks softly, or drops their voice mid-sentence, and the app thinks they finished and cuts them off.

![Volume: a fan never lets it stop, a whisper gets cut off. Voice: the fan is ignored, the whisper is heard.](docs/volume-vs-voice.jpg)

Silero VAD is a small neural network that recognises the *sound* of a human voice, not its loudness. In [our benchmark](bench/README.md) it lets through about a fifth of the noise that the widely used WebRTC VAD does, and it is MIT licensed.

The usual way to run it on Android is ONNX Runtime. That adds about **36 MB per ABI** to the installed app (about 14 MB to the download; ONNX Runtime 1.32.0, arm64) to run a model that is only 2.2 MB. This library computes the same network in plain Kotlin instead.

## How it compares

|  | Volume threshold | WebRTC VAD | Silero + ONNX Runtime | **this library** |
|---|---|---|---|---|
| Hears a voice, not just loudness | no | partly | yes | yes |
| Accuracy in noise | poor | lower than Silero | good | same as Silero (see below) |
| Added to your app | nothing | a small native library | ~36 MB native per ABI + 2.2 MB model | **1.1 MB jar, no native code** (+ optional ~10–18 KB C/NEON JNI for watches) |
| Runs on | anywhere | needs JNI | needs JNI per ABI | any JVM: Android, desktop, server (Wear OS: use the optional JNI below) |

**Same results as the official model.** The tests feed 188 frames of real speech and noise through this code and through ONNX Runtime running the official `silero_vad.onnx`. Every frame agrees to within 0.001. The benchmark repeats this on 470,866 frames: the largest difference is 0.00003 and the speech / not-speech decision never differs.

## Benchmark

![Accuracy in noise against WebRTC VAD and a volume threshold, and time per frame on a Galaxy A73 against ONNX Runtime](docs/benchmark.png)

14.8 minutes of read speech with known word timings, mixed with cafeteria, metro, traffic and kitchen noise at four levels, through this library, ONNX Runtime, WebRTC VAD and a volume threshold:

- **Accuracy.** In noise, at the same share of missed speech (5.3%), WebRTC VAD takes 27.3% of the noise for speech and Silero 5.8%.
- **Speed on a phone.** Pure Kotlin takes 0.57 ms per frame on a Galaxy A73, slower than ONNX Runtime (0.24–0.30 ms). With the optional 20 KB native library it takes 0.12 ms, faster than ONNX Runtime. A frame lasts 32 ms, so all of them are far inside real time.
- **Loading.** About 29 ms against about 105 ms for ONNX Runtime on the same phone.

The method, every number and the scripts to run it again are in [bench/](bench/README.md).

**Fast on phones and desktops; use the optional JNI on Wear OS.** On a Galaxy A73 a 32 ms frame takes about 1.5 ms (~5% of one core, ~15% with power saving on). The STFT is done as an FFT (the model's STFT is exactly a Hann-windowed DFT), and nothing is allocated per frame.

On a real 32-bit Wear OS watch (Galaxy Watch6, Exynos W930 Cortex-A55), however, plain Kotlin is too slow: 51–72 ms per 100 ms of audio once warm, up to 170–514 ms when throttled, and ~1.7 s on the first cold chunk before JIT warms up. For Wear OS or low-end 32-bit Android, see the optional `android-jni/` C + NEON backend below — it adds ~9.4 KB (`armeabi-v7a`) / ~18 KB (`arm64-v8a`) and drops 100 ms of audio to **4–5 ms** on a Cortex-A55 little core with no cold-start stall.

What it did in a real app: we tested 16 recordings, a sentence that drops 8 dB halfway, mixed with steady noise or a crowd at −5 to +10 dB SNR.

| | Sentences cut off before the end |
|---|---|
| fixed volume threshold | 4 of 16 |
| threshold that follows the noise floor | 6 of 16 |
| **Silero (this library)** | **0 of 16** |

With steady noise it also stopped 1.9–2.0 s after the speaker finished, every time.

## Limits

Know these before you use it:

- **16 kHz only.** The model's 8 kHz branch is not included. Resample first.
- **One stream per instance.** The model keeps memory between frames, and an instance is not thread-safe. For another stream use `vad.fresh()`, which shares the weights and has its own memory.
- **It hears every voice.** In a crowd, other people count as speech too. It tells you *someone* is talking, not *who*.
- **CPU only.** There is no GPU or NNAPI path. For one stream that is plenty. For hundreds of streams on a server, ONNX Runtime will be faster.
- **Close, not bit-identical.** The numbers match ONNX Runtime to within 0.001, not exactly.
- **Silero v5 weights only.** Another model version would need a new export (see below).
- **Soft voices.** Silero hears a soft voice better if you raise its level first. We boost each 100 ms chunk up to 4×, keeping the peak under 30000, before the frames go in.

## Install

Through [JitPack](https://jitpack.io/#Junhui20/silero-vad-kotlin):

```kotlin
// settings.gradle.kts
dependencyResolutionManagement { repositories { maven("https://jitpack.io") } }

// build.gradle.kts
dependencies { implementation("com.github.Junhui20:silero-vad-kotlin:v0.2.0") }
```

Or copy `SileroVad.kt` and `silero_vad_v5_16k.bin` into your project. That is the whole library.

### Optional C + NEON JNI (for Wear OS / 32-bit Android)

The main jar stays pure Kotlin with no native binaries. If you run on a Wear OS watch or slow 32-bit ARM device, copy `android-jni/silero_vad_jni.c` and `android-jni/CMakeLists.txt` into your Android module's `src/main/cpp/` and hook it up in `build.gradle.kts`:

```kotlin
android {
    externalNativeBuild {
        cmake { path = file("src/main/cpp/CMakeLists.txt") }
    }
}
```

`SileroVad` tries `System.loadLibrary("silero_vad_jni")` at startup and uses it automatically when present (falling back to plain Kotlin in JVM unit tests). The compiled `.so` is ~9.4 KB on `armeabi-v7a` and ~18 KB on `arm64-v8a`, 16 KB ELF page-aligned for Android 15+, and agrees with ONNX Runtime to within `7e-7` across all 188 golden frames.

## Use

```kotlin
val vad = SileroVad()

// 16 kHz mono, 512 samples (32 ms) at a time
fun onAudio(frame: ShortArray) {                // or FloatArray scaled to -1..1
    val speaking = vad.process(frame) >= 0.5f
}

vad.reset()                                     // before a new recording
val second = vad.fresh()                        // a second, independent stream
```

A simple "stop when they finish" rule: remember when `speaking` was last true, and stop once that was 2 seconds ago.

## How the weights were made

`tools/export_silero.py` reads the official `silero_vad.onnx` (v5) and writes `silero_vad_v5_16k.bin`. The file is an 8-byte tag followed by the float32 tensors in a fixed order. The same script writes the audio and the ONNX Runtime outputs that the tests compare against. Run `./gradlew test` to check.

## License

MIT. The model and weights are © Silero Team, also under MIT. See [LICENSE](LICENSE).
