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
 * Not thread-safe. [fresh] gives another instance that shares the (read-only) weights, for a second stream.
 *
 * The network is computed directly from the official weights: the STFT as a Hann-windowed 256-point FFT (the model's
 * basis is exactly that), four 1-D convolutions and one LSTM cell, with no allocation per frame; the test suite checks every frame against ONNX Runtime on the official ONNX model.
 *
 * Model and weights: Silero VAD, Copyright (c) Silero Team, MIT License, https://github.com/snakers4/silero-vad
 */
class SileroVad private constructor(private val w: Weights) {
    constructor(weights: InputStream = bundledWeights()) : this(Weights(weights))

    /** true when the optional native C + NEON library (`libsilero_vad_jni.so`) is loaded and in use */
    val usingNative: Boolean get() = w.nativeHandle != 0L

    /** a new instance for another recording: the same weights (read only), fresh memory */
    fun fresh(): SileroVad = SileroVad(w)


    private val h = FloatArray(HIDDEN)
    private val c = FloatArray(HIDDEN)
    private val context = FloatArray(CONTEXT)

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
        if (w.nativeHandle != 0L) {
            return nativeProcess(w.nativeHandle, frame, context, h, c)
        }
        // context + frame, then 64 samples reflected on the right: 640 samples
        context.copyInto(x)
        frame.copyInto(x, CONTEXT)
        val n = CONTEXT + FRAME
        for (i in 0 until PAD) x[n + i] = x[n - 2 - i]
        frame.copyInto(context, 0, FRAME - CONTEXT, FRAME)

        // STFT magnitude [129][4]: the model's basis is a periodic-Hann-windowed DFT (checked against the weights,
        // max difference 8e-8), so a 256-point FFT gives the same numbers for ~1/15 of the work
        for (t in 0 until FRAMES) {
            val off = t * HOP
            for (j in 0 until WINDOW) {
                val r = BITREV[j]
                re[r] = x[off + j] * HANN[j]
                im[r] = 0f
            }
            fft(re, im)
            for (b in 0 until BINS) feat0[b * FRAMES + t] = sqrt(re[b] * re[b] + im[b] * im[b])
        }
        val convW = w.convW; val convB = w.convB
        conv(feat0, BINS, FRAMES, convW[0], convB[0], CONV_OUT[0], STRIDE[0], f1)
        val l1 = (FRAMES - 1) / STRIDE[0] + 1
        conv(f1, CONV_OUT[0], l1, convW[1], convB[1], CONV_OUT[1], STRIDE[1], f2)
        val l2 = (l1 - 1) / STRIDE[1] + 1
        conv(f2, CONV_OUT[1], l2, convW[2], convB[2], CONV_OUT[2], STRIDE[2], f3)
        val l3 = (l2 - 1) / STRIDE[2] + 1
        conv(f3, CONV_OUT[2], l3, convW[3], convB[3], CONV_OUT[3], STRIDE[3], f4)
        val l4 = (l3 - 1) / STRIDE[3] + 1

        // LSTM cell on time step 0 (gates i, f, g, o); the weights in locals so the inner loop reads plain arrays
        val wIh = w.wIh; val wHh = w.wHh; val bIh = w.bIh; val bHh = w.bHh; val outW = w.outW
        val h = h; val f4 = f4; val gates = gates
        for (g in 0 until 4 * HIDDEN) {
            var s = bIh[g] + bHh[g]
            val row = g * HIDDEN
            for (j in 0 until HIDDEN) s += wIh[row + j] * f4[j * l4] + wHh[row + j] * h[j]
            gates[g] = s
        }
        var out = w.outB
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

    // working memory, reused every frame (no allocation per 32 ms)
    private val x = FloatArray(CONTEXT + FRAME + PAD)
    private val re = FloatArray(WINDOW)
    private val im = FloatArray(WINDOW)
    private val feat0 = FloatArray(BINS * FRAMES)
    private val f1 = FloatArray(CONV_OUT[0] * FRAMES)
    private val f2 = FloatArray(CONV_OUT[1] * FRAMES)
    private val f3 = FloatArray(CONV_OUT[2] * FRAMES)
    private val f4 = FloatArray(CONV_OUT[3] * FRAMES)
    private val gates = FloatArray(4 * HIDDEN)

    /** 1-D convolution, kernel 3, padding 1, then ReLU; [inp] is [inCh][len] flat, [out] gets [outCh][outLen] */
    private fun conv(inp: FloatArray, inCh: Int, len: Int, w: FloatArray, b: FloatArray, outCh: Int, stride: Int, out: FloatArray) {
        val outLen = (len - 1) / stride + 1
        for (o in 0 until outCh) {
            for (t in 0 until outLen) {
                var s = b[o]
                val p0 = t * stride - 1
                for (ic in 0 until inCh) {
                    val wb = (o * inCh + ic) * 3
                    val rb = ic * len
                    if (p0 >= 0) s += w[wb] * inp[rb + p0]
                    if (p0 + 1 < len) s += w[wb + 1] * inp[rb + p0 + 1]
                    if (p0 + 2 < len) s += w[wb + 2] * inp[rb + p0 + 2]
                }
                out[o * outLen + t] = if (s > 0f) s else 0f
            }
        }
    }

    /** in-place radix-2 FFT of [WINDOW] points, input already in bit-reversed order */
    private fun fft(re: FloatArray, im: FloatArray) {
        var size = 2
        while (size <= WINDOW) {
            val half = size / 2
            val step = WINDOW / size
            var start = 0
            while (start < WINDOW) {
                for (k in 0 until half) {
                    val wr = COS[k * step]
                    val wi = -SIN[k * step]
                    val a = start + k
                    val b = a + half
                    val tr = re[b] * wr - im[b] * wi
                    val ti = re[b] * wi + im[b] * wr
                    re[b] = re[a] - tr; im[b] = im[a] - ti
                    re[a] += tr; im[a] += ti
                }
                start += size
            }
            size *= 2
        }
    }

    private fun sigmoid(v: Float) = 1f / (1f + exp(-v))


    private class Weights(weights: InputStream) {
        val nativeHandle: Long
        val basis: FloatArray          // [258][256]: 129 real then 129 imaginary filters
        val convW: Array<FloatArray>
        val convB: Array<FloatArray>
        val wIh: FloatArray            // [512][128]
        val wHh: FloatArray
        val bIh: FloatArray
        val bHh: FloatArray
        val outW: FloatArray           // [128]
        val outB: Float

        init {
            val all = DataInputStream(weights).use { it.readBytes() }
            require(all.size >= 8 && String(all, 0, 5) == "SVAD5") { "not a Silero v5 weight file" }
            val handle = if (nativeLoaded) nativeLoadWeights(all) else 0L
            if (handle != 0L) {
                nativeHandle = handle
                basis = FloatArray(0)
                convW = emptyArray()
                convB = emptyArray()
                wIh = FloatArray(0)
                wHh = FloatArray(0)
                bIh = FloatArray(0)
                bHh = FloatArray(0)
                outW = FloatArray(0)
                outB = 0f
            } else {
                nativeHandle = 0L
                val buf = ByteBuffer.wrap(all).order(ByteOrder.LITTLE_ENDIAN)
                buf.position(8)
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
        }
    }

    companion object {
        private val nativeLoaded: Boolean = try {
            System.loadLibrary("silero_vad_jni")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }

        @JvmStatic
        private external fun nativeLoadWeights(data: ByteArray): Long

        @JvmStatic
        private external fun nativeProcess(
            weightsHandle: Long,
            frame: FloatArray,
            context: FloatArray,
            h: FloatArray,
            c: FloatArray,
        ): Float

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
        /** STFT frames per call: (640 − 256) / 128 + 1 */
        private const val FRAMES = (CONTEXT + FRAME + PAD - WINDOW) / HOP + 1
        private val HANN = FloatArray(WINDOW) { (0.5 - 0.5 * kotlin.math.cos(2 * Math.PI * it / WINDOW)).toFloat() }
        private val COS = FloatArray(WINDOW / 2) { kotlin.math.cos(2 * Math.PI * it / WINDOW).toFloat() }
        private val SIN = FloatArray(WINDOW / 2) { kotlin.math.sin(2 * Math.PI * it / WINDOW).toFloat() }
        private val BITREV = IntArray(WINDOW) { i -> Integer.reverse(i) ushr (32 - 8) }
    }
}

/** the official weights bundled in this library */
fun bundledWeights(): InputStream =
    SileroVad::class.java.getResourceAsStream(SileroVad.WEIGHTS) ?: error("silero weights missing from resources")
