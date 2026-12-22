package io.github.junhui20.silerovad

import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Silero VAD v5 (16 kHz) in plain Kotlin: no ONNX Runtime, no native code, no Android dependency.
 *
 * Feed 512-sample frames (32 ms) scaled to -1..1 to [process]; it returns the chance (0..1) that the frame is speech.
 * The model keeps state between frames, so use one instance per audio stream, and [reset] it between streams.
 * Not thread-safe.
 *
 * The network (STFT, four 1-D convolutions, one LSTM cell, about 0.7 M multiply-adds per frame) is computed directly
 * from the official weights; the test suite checks every frame against ONNX Runtime on the official ONNX model.
 *
 * Model and weights: Silero VAD, Copyright (c) Silero Team, MIT License, https://github.com/snakers4/silero-vad
 */
class SileroVad(weights: InputStream = bundledWeights()) {
    private val basis: FloatArray          // [258][256]: 129 real then 129 imaginary filters
    private val convW: Array<FloatArray>
    private val convB: Array<FloatArray>
    private val wIh: FloatArray            // [512][128]
    private val wHh: FloatArray
    private val bIh: FloatArray
    private val bHh: FloatArray
    private val outW: FloatArray           // [128]
    private val outB: Float

    private val h = FloatArray(HIDDEN)
    private val c = FloatArray(HIDDEN)
    private val context = FloatArray(CONTEXT)

    init {
        val all = DataInputStream(weights).use { it.readBytes() }
        val buf = ByteBuffer.wrap(all).order(ByteOrder.LITTLE_ENDIAN)
        val tag = ByteArray(8).also { buf.get(it) }
        require(String(tag, 0, 5) == "SVAD5") { "not a Silero v5 weight file" }
        fun take(n: Int) = FloatArray(n).also { buf.asFloatBuffer().get(it); buf.position(buf.position() + n * 4) }
        basis = take(2 * BINS * WINDOW)
        convW = Array(4) { FloatArray(0) }
        convB = Array(4) { FloatArray(0) }
        for (k in 0 until 4) {
            convW[k] = take(CONV_OUT[k] * CONV_IN[k] * 3)
            convB[k] = take(CONV_OUT[k])
        }
        wIh = take(4 * HIDDEN * HIDDEN)
        wHh = take(4 * HIDDEN * HIDDEN)
        bIh = take(4 * HIDDEN)
        bHh = take(4 * HIDDEN)
        outW = take(HIDDEN)
        outB = take(1)[0]
        require(!buf.hasRemaining()) { "weight file has ${buf.remaining()} extra bytes" }
    }

    /** a new recording: forget the last one */
    fun reset() {
        h.fill(0f); c.fill(0f); context.fill(0f)
    }

    /** [frame]: [FRAME] 16-bit samples */
    fun process(frame: ShortArray): Float {
        require(frame.size == FRAME)
        return process(FloatArray(FRAME) { frame[it] / 32768f })
    }

    /** [frame]: [FRAME] samples scaled to -1..1. Returns the chance (0..1) that it is voice. */
    fun process(frame: FloatArray): Float {
        require(frame.size == FRAME)
        // context + frame, then 64 samples reflected on the right: 640 samples
        val x = FloatArray(CONTEXT + FRAME + PAD)
        context.copyInto(x)
        frame.copyInto(x, CONTEXT)
        val n = CONTEXT + FRAME
        for (i in 0 until PAD) x[n + i] = x[n - 2 - i]
        frame.copyInto(context, 0, FRAME - CONTEXT, FRAME)

        // STFT magnitude: [129][4]
        val frames = (x.size - WINDOW) / HOP + 1
        var feat = Array(BINS) { FloatArray(frames) }
        for (t in 0 until frames) {
            val off = t * HOP
            for (b in 0 until BINS) {
                var re = 0f; var im = 0f
                val rb = b * WINDOW; val ib = (b + BINS) * WINDOW
                for (j in 0 until WINDOW) {
                    val s = x[off + j]
                    re += basis[rb + j] * s
                    im += basis[ib + j] * s
                }
                feat[b][t] = sqrt(re * re + im * im)
            }
        }
        for (k in 0 until 4) feat = conv(feat, convW[k], convB[k], CONV_OUT[k], STRIDE[k])

        // LSTM cell on time step 0 (gates i, f, g, o)
        val gates = FloatArray(4 * HIDDEN)
        for (g in 0 until 4 * HIDDEN) {
            var s = bIh[g] + bHh[g]
            val row = g * HIDDEN
            for (j in 0 until HIDDEN) s += wIh[row + j] * feat[j][0] + wHh[row + j] * h[j]
            gates[g] = s
        }
        var out = outB
        for (j in 0 until HIDDEN) {
            val i = sigmoid(gates[j])
            val f = sigmoid(gates[HIDDEN + j])
            val g = tanh(gates[2 * HIDDEN + j])
            val o = sigmoid(gates[3 * HIDDEN + j])
            c[j] = f * c[j] + i * g
            h[j] = o * tanh(c[j])
            out += outW[j] * maxOf(0f, h[j])
        }
        return sigmoid(out)
    }

    /** 1-D convolution, kernel 3, padding 1, then ReLU */
    private fun conv(inp: Array<FloatArray>, w: FloatArray, b: FloatArray, outCh: Int, stride: Int): Array<FloatArray> {
        val inCh = inp.size
        val len = inp[0].size
        val outLen = (len + 2 - 3) / stride + 1
        return Array(outCh) { o ->
            FloatArray(outLen) { t ->
                var s = b[o]
                for (ic in 0 until inCh) {
                    val wb = (o * inCh + ic) * 3
                    val row = inp[ic]
                    for (k in 0 until 3) {
                        val p = t * stride + k - 1
                        if (p in 0 until len) s += w[wb + k] * row[p]
                    }
                }
                maxOf(0f, s)
            }
        }
    }

    private fun sigmoid(v: Float) = 1f / (1f + exp(-v))

    companion object {
        /** the weight file bundled in this library's resources */
        const val WEIGHTS = "silero_vad_v5_16k.bin"
        const val SAMPLE_RATE = 16_000
        const val FRAME = 512
        private const val CONTEXT = 64
        private const val PAD = 64
        private const val WINDOW = 256
        private const val HOP = 128
        private const val BINS = 129
        private const val HIDDEN = 128
        private val CONV_IN = intArrayOf(129, 128, 64, 64)
        private val CONV_OUT = intArrayOf(128, 64, 64, 128)
        private val STRIDE = intArrayOf(1, 2, 2, 1)
    }
}

/** the official weights bundled in this library */
fun bundledWeights(): InputStream =
    SileroVad::class.java.getResourceAsStream(SileroVad.WEIGHTS) ?: error("silero weights missing from resources")
