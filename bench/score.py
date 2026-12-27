"""Scores four voice detectors on the audio made by prepare.py and writes results.json.

  silero-kotlin   this library            (probabilities from: bench probs kotlin)
  silero-onnx     official model on ORT   (probabilities from: bench probs ort1)
  webrtc          WebRTC VAD, modes 0-3   (py-webrtcvad, 30 ms frames, mapped onto the 32 ms grid by majority)
  volume          frame level in dBFS, and the same minus the lowest level of the last 3 s ("follows the noise floor")

Usage: score.py <data dir> <probs dir> <results.json>     (probs dir holds kotlin/<cond>.txt and ort/<cond>.txt)
"""
import sys, os, json
import numpy as np, webrtcvad

FRAME = 512

def auc(score, y):
    """area under the ROC curve: the chance a speech frame scores above a non-speech frame (ties count half)"""
    order = np.argsort(score, kind="stable"); s = score[order]
    rank = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        rank[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    p = y.sum(); n = len(y) - p
    return float((rank[y == 1].sum() - p * (p + 1) / 2) / (p * n))

def rates(decision, y):
    """(share of speech frames missed, share of non-speech frames called speech)"""
    return float(1 - decision[y == 1].mean()), float(decision[y == 0].mean())

def fa_at_miss(score, y, miss):
    """false alarm rate when the threshold is set so that `miss` of the speech frames are missed"""
    thr = np.quantile(score[y == 1], miss)
    return float((score[y == 0] >= thr).mean())

def webrtc(pcm, mode):
    v = webrtcvad.Vad(mode); b = pcm.tobytes(); n = len(pcm) // 480
    d = np.array([v.is_speech(b[i * 960:(i + 1) * 960], 16000) for i in range(n)], np.float32)
    s = np.zeros(len(pcm), np.float32); s[:n * 480] = np.repeat(d, 480)
    return (s.reshape(-1, FRAME).mean(1) >= 0.5).astype(np.float32)

def volume(pcm):
    x = pcm.astype(np.float32).reshape(-1, FRAME) / 32768
    db = 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-7)
    w = 94                                              # 3 s of 32 ms frames
    pad = np.concatenate([np.full(w - 1, db[0]), db])
    floor = np.lib.stride_tricks.sliding_window_view(pad, w).min(1)
    return db, db - floor

HOLD = 16      # frames (0.5 s) after speech that the second scoring leaves out

def without_hold(labels):
    """the same labels with the first 0.5 s after speech not scored: WebRTC VAD stays on there by design"""
    out = labels.copy(); since = HOLD
    for i, l in enumerate(labels):
        if l != 0: since = 0
        else:
            since += 1
            if since <= HOLD: out[i] = -1
    return out

def main(data, probs, out):
    meta = json.load(open(os.path.join(data, "meta.json")))
    labels = np.load(os.path.join(data, "labels.npy"))
    S = {}                                              # system -> condition -> score of every frame
    parity = {"max_abs_diff": 0.0, "frames": 0, "decisions_differ_at_0.5": 0}
    for c in meta["conditions"]:
        pcm = np.fromfile(os.path.join(data, c + ".pcm"), "<i2")
        k = np.loadtxt(os.path.join(probs, "kotlin", c + ".txt"), dtype=np.float32)
        o = np.loadtxt(os.path.join(probs, "ort", c + ".txt"), dtype=np.float32)
        parity["max_abs_diff"] = max(parity["max_abs_diff"], float(np.abs(k - o).max()))
        parity["frames"] += len(k); parity["decisions_differ_at_0.5"] += int(((k >= .5) != (o >= .5)).sum())
        db, rel = volume(pcm)
        for name, s in [("silero-kotlin", k), ("silero-onnx", o), ("volume", db), ("volume-above-floor", rel)] + \
                       [(f"webrtc-{m}", webrtc(pcm, m)) for m in range(4)]:
            S.setdefault(name, {})[c] = s
    groups = {"clean": ["clean"]}
    for c, v in meta["conditions"].items():
        if v["snr"] is not None:
            groups.setdefault(f"snr{v['snr']}", []).append(c); groups.setdefault("noise:" + v["noise"], []).append(c)
            groups.setdefault("all-noisy", []).append(c)
    res = {"data": {k: v for k, v in meta.items() if k != "conditions"}, "parity": parity}

    def evaluate(labels, with_roc):
        keep = labels >= 0; y = labels[keep]; G = {}
        for g, cs in groups.items():
            yy = np.tile(y, len(cs)); cat = lambda n: np.concatenate([S[n][c][keep] for c in cs])
            r = {}
            for n in ("silero-kotlin", "silero-onnx", "volume", "volume-above-floor"):
                s = cat(n); r[n] = {"auc": auc(s, yy)}
                # the best single threshold for this group: lowest (miss + false alarm) / 2. For volume this is
                # generous: a real app cannot know it in advance.
                ts = np.unique(np.quantile(s, np.linspace(0, 1, 400)))
                best = min(((sum(rates(s >= t, yy)) / 2, float(t)) for t in ts))
                r[n]["best_threshold"] = best[1]; r[n]["best_miss"], r[n]["best_false_alarm"] = rates(s >= best[1], yy)
            for n in ("silero-kotlin", "silero-onnx"):
                r[n]["miss@0.5"], r[n]["false_alarm@0.5"] = rates(cat(n) >= 0.5, yy)
            for m in range(4):
                miss, fa = rates(cat(f"webrtc-{m}") >= 0.5, yy)
                r[f"webrtc-{m}"] = {"miss": miss, "false_alarm": fa,
                                    "silero_false_alarm_at_same_miss": fa_at_miss(cat("silero-kotlin"), yy, miss),
                                    "volume_false_alarm_at_same_miss": fa_at_miss(cat("volume"), yy, miss)}
            if g == "all-noisy" and with_roc:                # the curve for the chart
                roc = {}
                for n in ("silero-kotlin", "volume", "volume-above-floor"):
                    s = cat(n); ts = np.quantile(s, np.linspace(0, 1, 300))
                    roc[n] = [[float((s[yy == 0] >= t).mean()), float((s[yy == 1] >= t).mean())] for t in ts]
                res["roc_all_noisy"] = roc
            G[g] = r
        return G

    res["groups"] = evaluate(labels, True)
    held = without_hold(labels)
    res["groups_without_0.5s_after_speech"] = evaluate(held, False)
    res["data"]["silence_frames_without_0.5s_after_speech"] = int((held == 0).sum())
    json.dump(res, open(out, "w"), indent=1)
    pct = lambda v: f"{100 * v:5.1f}%"
    print("parity kotlin vs onnx:", parity)
    for title, G in (("EVERY SCORED FRAME", res["groups"]), ("FIRST 0.5 s AFTER SPEECH NOT SCORED", res["groups_without_0.5s_after_speech"])):
        print(f"\n===== {title} =====")
        for g, r in G.items():
            print(f"\n{g}\n  silero   auc {r['silero-kotlin']['auc']:.4f}  @0.5: miss {pct(r['silero-kotlin']['miss@0.5'])} false alarm {pct(r['silero-kotlin']['false_alarm@0.5'])}")
            for n in ("volume", "volume-above-floor"):
                print(f"  {n:18s} auc {r[n]['auc']:.4f}  best: miss {pct(r[n]['best_miss'])} false alarm {pct(r[n]['best_false_alarm'])}")
            for m in range(4):
                w = r[f"webrtc-{m}"]
                print(f"  webrtc mode {m}: miss {pct(w['miss'])} false alarm {pct(w['false_alarm'])}   silero at that miss: false alarm {pct(w['silero_false_alarm_at_same_miss'])}")

if __name__ == "__main__":
    main(*sys.argv[1:4])
