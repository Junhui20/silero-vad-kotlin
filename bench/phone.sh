#!/usr/bin/env bash
# Speed on an Android phone over adb, without installing an app: the benchmark runs as a dex jar under app_process.
# Needs: adb, the Android SDK build-tools (d8) and NDK, and `gradlew -p bench installDist` done first.
# Usage: bench/phone.sh <audio.pcm from prepare.py> <silero_vad.onnx> <work dir> [adb serial]
#   ANDROID_HOME must point at the SDK. The first 5 minutes of the audio are used.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; audio=$1; model=$2; work=$3/phone; serial=${4:-}
adb="adb ${serial:+-s $serial}"; ort=1.32.0; lib="$here/build/install/bench/lib"
d8=$(ls "$ANDROID_HOME"/build-tools/*/d8 | sort -V | tail -1)
cc=$(ls "$ANDROID_HOME"/ndk/*/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android26-clang | sort -V | tail -1)
mkdir -p "$work/aar" "$work/res" "$work/push/jni"; cd "$work"
[ -f ort.aar ] || curl -sSL -o ort.aar "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$ort/onnxruntime-android-$ort.aar"
unzip -q -o ort.aar -d aar
"$d8" --min-api 26 --output push/bench.jar "$lib"/bench.jar "$lib"/silero-vad-kotlin-*.jar "$lib"/kotlin-stdlib-*.jar "$lib"/annotations-*.jar aar/classes.jar
(cd res && unzip -q -o "$lib"/silero-vad-kotlin-*.jar 'io/*.bin' && zip -q -r ../push/bench.jar io)     # the weights
cp aar/jni/arm64-v8a/*.so push/
# the optional native backend, with the flags of android-jni/CMakeLists.txt; kept in its own folder so that only
# the "+jni" runs find it
"$cc" -O3 -fno-math-errno -shared -fPIC -Wl,-z,max-page-size=16384 -o push/jni/libsilero_vad_jni.so "$here/../android-jni/silero_vad_jni.c" -lm
head -c $((9375 * 1024)) "$audio" > push/audio.pcm; cp "$model" push/silero_vad.onnx
dir=/data/local/tmp/vadbench
$adb shell "rm -rf $dir; mkdir -p $dir"; $adb push push/. $dir/ > /dev/null
run() { $adb shell "cd $dir && CLASSPATH=$dir/bench.jar LD_LIBRARY_PATH=$dir$1 app_process /system/bin BenchKt $2" | tail -1; }
for i in 1 2 3; do
  for e in kotlin ort1 ort; do run "" "speed $e audio.pcm silero_vad.onnx"; done
  run ":$dir/jni" "speed kotlin audio.pcm"
done | tee "$here/results/speed-phone.jsonl"
# the native backend against ONNX Runtime, frame by frame
run ":$dir/jni" "probs kotlin audio.pcm jni.txt" > /dev/null; run "" "probs ort1 audio.pcm ort.txt silero_vad.onnx" > /dev/null
$adb shell "paste $dir/jni.txt $dir/ort.txt" | awk '{d=$1-$2; if(d<0)d=-d; if(d>m)m=d; if(($1>=.5)!=($2>=.5))n++} END{printf "{\"jni_vs_onnx_frames\":%d,\"max_abs_diff\":%.7f,\"decisions_differ\":%d}\n", NR, m, n}' | tee "$here/results/parity-phone.json"
$adb shell "rm -rf $dir"
