"""Draws docs/benchmark.png from bench/results. Usage: chart.py <results dir> <out.png>"""
import sys, json, glob, os, statistics
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, out = sys.argv[1:3]
q = json.load(open(os.path.join(res, "quality.json")))
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.05, 1]})

# left: how much noise each detector lets through, against how much speech it catches (all noisy recordings)
g = q["groups"]["all-noisy"]
for name, color, label, at in (("silero-kotlin", BLUE, "Silero (this library)", (0.47, 0.97)),
                               ("volume", AQUA, "Volume threshold", (0.48, 0.78))):
    xs, ys = zip(*q["roc_all_noisy"][name])
    a.plot([100 * x for x in xs], [100 * y for y in ys], color=color, lw=2)
    a.annotate(label, (100 * at[0], 100 * at[1]), color=INK, fontsize=11, va="center")
wx = [100 * g[f"webrtc-{m}"]["false_alarm"] for m in range(4)]; wy = [100 * (1 - g[f"webrtc-{m}"]["miss"]) for m in range(4)]
a.plot(wx, wy, color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2)
a.annotate("WebRTC VAD", (20, 86), color=INK, fontsize=11, va="center")
a.plot([100 * g["silero-kotlin"]["false_alarm@0.5"]], [100 * (1 - g["silero-kotlin"]["miss@0.5"])], "o", color=BLUE, ms=8, mec="white", mew=2)
a.annotate("threshold 0.5", (10.5, 93.6), color=MUTED, fontsize=10)
a.set_xlim(0, 70); a.set_ylim(50, 100.5)
a.set_xlabel("Background noise taken for speech (% of frames)"); a.set_ylabel("Speech caught (% of frames)")
a.set_title("Accuracy in noise: up and to the left is better", loc="left", fontsize=12.5, color=INK, pad=12)
a.grid(color=GRID, lw=1); a.set_axisbelow(True)

# right: time per 32 ms frame on a phone
def med(path):
    by = {}
    for l in open(path):
        d = json.loads(l); by.setdefault(d["engine"], []).append(d["median_us"])
    return {k: statistics.median(v) / 1000 for k, v in by.items()}
p = med(os.path.join(res, "speed-galaxy-a73.jsonl"))
rows = [("This library + optional\n20 KB native code", p["kotlin+jni"], BLUE), ("ONNX Runtime", p["ort"], ORANGE),
        ("ONNX Runtime, 1 thread", p["ort1"], ORANGE), ("This library, pure Kotlin", p["kotlin"], BLUE)]
ys = range(len(rows))[::-1]
b.barh(list(ys), [r[1] for r in rows], color=[r[2] for r in rows], height=0.55)
for y, r in zip(ys, rows):
    b.text(r[1] + 0.012, y, f"{r[1]:.2f} ms", va="center", color=INK, fontsize=11)
b.set_yticks(list(ys)); b.set_yticklabels([r[0] for r in rows], color=INK)
b.set_xlim(0, max(r[1] for r in rows) * 1.25); b.set_xlabel("ms per 32 ms frame on a Galaxy A73 (shorter is better)")
b.set_title("Speed on a phone", loc="left", fontsize=12.5, color=INK, pad=12)
b.grid(axis="x", color=GRID, lw=1); b.set_axisbelow(True); b.tick_params(axis="y", length=0)
for ax in (a, b):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(w_pad=3)
fig.savefig(out, dpi=160, facecolor="white")
