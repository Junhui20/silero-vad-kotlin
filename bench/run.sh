#!/usr/bin/env bash
# Runs the whole comparison. Needs: JDK 17, uv, and the downloads named in prepare.py.
# Usage: bench/run.sh <LibriSpeech/test-clean> <alignments/test-clean> <DEMAND dir> <silero_vad.onnx> <work dir>
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; libri=$1; align=$2; demand=$3; model=$4; work=$5
py() { uv run -q --python 3.12 --with numpy --with soundfile --with webrtcvad-wheels --with matplotlib python3 "$@"; }
"$here/../gradlew" -p "$here" installDist -q
bench="$here/build/install/bench/bin/bench"
py "$here/prepare.py" "$libri" "$align" "$demand" "$work/data"
mkdir -p "$work/probs/kotlin" "$work/probs/ort" "$here/results"
for f in "$work"/data/*.pcm; do
  c=$(basename "$f" .pcm)
  "$bench" probs kotlin "$f" "$work/probs/kotlin/$c.txt"
  "$bench" probs ort1 "$f" "$work/probs/ort/$c.txt" "$model"
done
py "$here/score.py" "$work/data" "$work/probs" "$here/results/quality.json" | tee "$here/results/quality.txt"
# speed: each engine in its own JVM, three runs each, on the cafeteria recording at 5 dB
for e in kotlin ort1 ort; do for i in 1 2 3; do "$bench" speed $e "$work/data/PCAFETER_snr5.pcm" "$model"; done; done | tee "$here/results/speed-desktop.jsonl"
