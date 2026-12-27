"""Builds the test audio: read speech with known word timings, mixed with real background noise.

Speech: 80 utterances from LibriSpeech test-clean (2 per speaker, 40 speakers), with 1-3 s of silence between them.
Labels: the word timings of the Montreal Forced Aligner (zenodo.org/records/2619474), so no voice detector decided
        what counts as speech. A 32 ms frame is "speech" when it lies fully inside words, "not speech" when it lies
        fully inside a silence of 0.25 s or more, and is left out of the score otherwise (edges, short pauses).
Noise:  DEMAND (zenodo.org/records/1227121), channel 1 of cafeteria, metro, traffic and kitchen, at 20/10/5/0 dB SNR
        measured over the speech parts.

Usage: prepare.py <LibriSpeech/test-clean> <alignments/test-clean> <DEMAND dir> <out dir>
"""
import sys, os, re, json, random, collections
import numpy as np, soundfile as sf

SR, FRAME = 16000, 512
NOISES = ["PCAFETER", "TMETRO", "STRAFFIC", "DKITCHEN"]
SNRS = [20, 10, 5, 0]
MIN_SILENCE = 0.25     # seconds; shorter pauses between words are not scored either way
SPEECH_DBFS = -26.0    # level of the speech parts after scaling

def pick(ids):
    """2 utterances per speaker, the same ones every run"""
    by = collections.defaultdict(list)
    for i in sorted(ids): by[i.split("-")[0]].append(i)
    r = random.Random(0)
    return [x for s in sorted(by) for x in sorted(r.sample(by[s], 2))]

def words(textgrid):
    """[(start, end, text)] of the words tier"""
    t = open(textgrid).read()
    tier = t.split('name = "words"')[1].split('name = "phones"')[0]
    return [(float(a), float(b), w) for a, b, w in re.findall(r'xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "([^"]*)"', tier)]

def main(libri, align, demand, out):
    os.makedirs(out, exist_ok=True)
    utts = {f[:-5]: os.path.join(d, f) for d, _, fs in os.walk(libri) for f in fs if f.endswith(".flac")}
    rng = random.Random(1)
    audio, mask = [], []          # mask per sample: 1 speech, 0 silence, -1 not scored
    def gap():
        n = int(rng.uniform(1.0, 3.0) * SR)
        audio.append(np.zeros(n, np.float32)); mask.append(np.zeros(n, np.int8))
    for u in pick(utts):
        gap()
        x, sr = sf.read(utts[u], dtype="float32"); assert sr == SR
        m = np.full(len(x), -1, np.int8)
        spk, chap, _ = u.split("-")
        for a, b, w in words(os.path.join(align, spk, chap, u + ".TextGrid")):
            i, j = int(a * SR), min(int(b * SR), len(x))
            if w not in ("", "sp", "sil"): m[i:j] = 1
            elif b - a >= MIN_SILENCE: m[i:j] = 0
        audio.append(x); mask.append(m)
    gap()
    x = np.concatenate(audio); m = np.concatenate(mask)
    n = len(x) // FRAME * FRAME; x, m = x[:n], m[:n]
    x *= 10 ** (SPEECH_DBFS / 20) / np.sqrt(np.mean(x[m == 1] ** 2))
    fm = m.reshape(-1, FRAME)
    labels = np.where((fm == 1).all(1), 1, np.where((fm == 0).all(1), 0, -1)).astype(np.int8)
    np.save(os.path.join(out, "labels.npy"), labels)

    def write(name, y):
        clipped = float(np.mean(np.abs(y) > 1.0))
        (np.clip(y, -1, 1) * 32767).astype("<i2").tofile(os.path.join(out, name + ".pcm"))
        return clipped
    conds = {"clean": {"noise": None, "snr": None, "clipped": write("clean", x)}}
    speech_rms = np.sqrt(np.mean(x[m == 1] ** 2))
    for k, name in enumerate(NOISES):
        nz, sr = sf.read(os.path.join(demand, name, "ch01.wav"), dtype="float32"); assert sr == SR
        nz = np.roll(np.tile(nz, n // len(nz) + 2), -k * 7 * SR)[:n]
        nz_rms = np.sqrt(np.mean(nz ** 2))
        for snr in SNRS:
            c = f"{name}_snr{snr}"
            conds[c] = {"noise": name, "snr": snr, "clipped": write(c, x + nz * speech_rms / nz_rms / 10 ** (snr / 20))}
    meta = {"minutes": n / SR / 60, "frames": int(len(labels)), "speech_frames": int((labels == 1).sum()),
            "silence_frames": int((labels == 0).sum()), "unscored_frames": int((labels == -1).sum()),
            "utterances": len(pick(utts)), "conditions": conds}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print({k: v for k, v in meta.items() if k != "conditions"}, "max clipped share", max(c["clipped"] for c in conds.values()))

if __name__ == "__main__":
    main(*sys.argv[1:5])
