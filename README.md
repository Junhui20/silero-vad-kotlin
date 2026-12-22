# silero-vad-kotlin

[Silero VAD](https://github.com/snakers4/silero-vad) v5 in plain Kotlin. It has no ONNX Runtime, no native code and no Android dependency.

Silero VAD tells you whether 32 ms of audio is someone talking. It works from the sound of a voice, not from how loud the audio is. A fan or traffic as loud as the speaker is not counted as speech, and a soft voice still is.

On Android, the usual way to run it is ONNX Runtime. That adds about 18 MB per ABI to the installed app (about 6.5 MB to the download) to run a 1.2 MB model. The network is small, so this library computes it directly: the STFT as a Hann-windowed 256-point FFT (the model's STFT basis is exactly that, to 8e-8), four 1-D convolutions and one LSTM cell, with no allocation per frame.

|  | ONNX Runtime + model | this library |
|---|---|---|
| Added to the app | ~18 MB native lib per ABI + 2.2 MB model | 1.1 MB jar (weights included) |
| Native code | yes | none (JVM, Android, Wear OS) |
| CPU on a phone | — | Galaxy A73: ~1.5 ms per 32 ms frame (~5% of one core); ~15% with power saving on |

The output is checked against ONNX Runtime running the official model, frame by frame: 188 frames of speech and noise, max difference < 0.001 (`SileroVadTest`).

## Use

```kotlin
val vad = SileroVad()                    // loads the bundled weights
// 16 kHz mono, 512 samples (32 ms) at a time
val p: Float = vad.process(frame)        // ShortArray (16-bit PCM) or FloatArray in -1..1
val speech = p >= 0.5f
vad.reset()                              // between recordings
val other = vad.fresh()                  // a second stream: shares the weights, own state
```

- The model keeps state from frame to frame. Use one instance per audio stream. An instance is not thread-safe.
- Input must be 16 kHz. The 8 kHz branch of the model is not included.
- Quiet input: Silero hears a soft voice better if you raise it first. In our app we boost each 100 ms chunk up to 4×, keeping the peak under 30000, before the frames go in.

## How the weights were made

`tools/export_silero.py` reads `silero_vad.onnx` (v5) and writes `silero_vad_v5_16k.bin`. The file is an 8-byte tag followed by the float32 tensors in a fixed order. The script also writes the golden audio and the ONNX Runtime outputs that the tests compare against.

## Where it came from

It was written for [Voicecat](https://play.google.com/store/apps/details?id=com.ccat.voicecat), a voice-typing app, to decide when the speaker has finished talking. On 16 test clips (speech that drops 8 dB halfway, mixed with steady noise or a crowd at -5 to +10 dB SNR), it compared with the volume rules we used before:

- volume threshold: 4 of 16 sentences cut off before the end;
- threshold that follows the noise floor: 6 of 16 cut off;
- Silero: 0 cut off, and with steady noise it stopped 1.9–2.0 s after the speaker finished.

In a crowd, Silero hears the other people too, so it does not stop on its own there.

## License

MIT. The model and weights are © Silero Team (MIT). See [LICENSE](LICENSE).
