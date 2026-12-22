# Writes Silero VAD v5 16 kHz weights as little-endian float32 in a fixed order, plus golden outputs for the tests.
# Usage: uv run --with onnx --with numpy --with soundfile --with onnxruntime python3 tools/export_silero.py \
#            silero_vad.onnx speech.wav noise.wav
# silero_vad.onnx: https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
# speech.wav / noise.wav: any 16 kHz mono 16-bit clips, at least 4.5 s each (the golden audio is cut from them)
import onnx, numpy as np, soundfile as sf, onnxruntime as ort, sys, struct
from onnx import numpy_helper
model_path, speech_wav, noise_wav = sys.argv[1:4]
m = onnx.load(model_path)
b = [a.g for n in m.graph.node if n.op_type == "If" for a in n.attribute if a.name == "then_branch"][0]
W = {i.name.replace("16k/", ""): numpy_helper.to_array(i).astype(np.float32) for i in b.initializer}
ORDER = ["stft.forward_basis_buffer"] + [f"encoder.{k}.reparam_conv.{p}" for k in range(4) for p in ("weight", "bias")] + \
    ["decoder.rnn.weight_ih", "decoder.rnn.weight_hh", "decoder.rnn.bias_ih", "decoder.rnn.bias_hh", "decoder.decoder.2.weight", "decoder.decoder.2.bias"]
with open("src/main/resources/io/github/junhui20/silerovad/silero_vad_v5_16k.bin", "wb") as f:
    f.write(b"SVAD5\0\0\0")
    for k in ORDER:
        a = W[k]; print(k, a.shape); f.write(np.ascontiguousarray(a).astype("<f4").tobytes())
# golden: 2 s of speech in a crowd, then 4 s with steady noise where the voice ends, frame by frame with context
a, _ = sf.read(speech_wav, dtype="int16"); c, _ = sf.read(noise_wav, dtype="int16")
x = np.concatenate([a[8000:40000], c[160000:224000], np.zeros(512, np.int16)])
s = ort.InferenceSession(model_path); st = np.zeros((2, 1, 128), np.float32); ctx = np.zeros(64, np.float32); probs = []
xf = x.astype(np.float32) / 32768
for i in range(0, len(xf) - 511, 512):
    p, st = s.run(None, {"input": np.concatenate([ctx, xf[i:i + 512]])[None], "state": st, "sr": np.array(16000, np.int64)})
    probs.append(float(p[0][0])); ctx = xf[i + 448:i + 512]
x.astype("<i2").tofile("src/test/resources/silero_golden.pcm")
open("src/test/resources/silero_golden.txt", "w").write("\n".join(f"{p:.7f}" for p in probs))
print(len(probs), "frames, speech frames", sum(p >= .5 for p in probs))
