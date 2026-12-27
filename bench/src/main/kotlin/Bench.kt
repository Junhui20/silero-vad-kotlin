import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import io.github.junhui20.silerovad.SileroVad
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** A voice detector that takes 512 samples (32 ms at 16 kHz, scaled to -1..1) and returns the chance of speech. */
interface Engine { fun process(frame: FloatArray): Float; fun reset() }

class KotlinEngine : Engine {
    private val vad = SileroVad()
    val native get() = vad.usingNative    // true when the optional C + NEON library was found and is in use
    override fun process(frame: FloatArray) = vad.process(frame)
    override fun reset() = vad.reset()
}

/**
 * The official silero_vad.onnx on ONNX Runtime, set up for speed: the input and state tensors are made once over
 * direct buffers and only refilled for each frame, so nothing is allocated or copied on the way in.
 */
class OrtEngine(model: String, threads: Int) : Engine {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(model, OrtSession.SessionOptions().apply {
        if (threads > 0) { setIntraOpNumThreads(threads); setInterOpNumThreads(threads) }
    })
    private fun direct(n: Int) = ByteBuffer.allocateDirect(n * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val input = direct(64 + 512)                // 64 samples of context, then the frame
    private val state = direct(2 * 128)
    private val x = OnnxTensor.createTensor(env, input, longArrayOf(1, 576))
    private val s = OnnxTensor.createTensor(env, state, longArrayOf(2, 1, 128))
    private val sr = OnnxTensor.createTensor(env, longArrayOf(16000))
    private val feeds = mapOf("input" to x, "state" to s, "sr" to sr)
    private val context = FloatArray(64)

    override fun process(frame: FloatArray): Float {
        input.clear(); input.put(context); input.put(frame)
        session.run(feeds).use { out ->
            val p = (out[0] as OnnxTensor).floatBuffer.get(0)
            state.clear(); state.put((out[1] as OnnxTensor).floatBuffer)
            frame.copyInto(context, 0, 512 - 64, 512)
            return p
        }
    }
    override fun reset() {
        context.fill(0f); state.clear(); repeat(2 * 128) { state.put(0f) }
    }
}

fun readFrames(pcm: String): Array<FloatArray> {
    val b = ByteBuffer.wrap(File(pcm).readBytes()).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
    return Array(b.remaining() / 512) { i -> FloatArray(512) { b.get(i * 512 + it) / 32768f } }
}

fun engine(name: String, model: String?): Engine = when (name) {
    "kotlin" -> KotlinEngine()
    "ort1" -> OrtEngine(model!!, 1)       // one thread: what a streaming app would set
    "ort" -> OrtEngine(model!!, 0)        // ONNX Runtime's default thread count
    else -> error("engine: kotlin | ort1 | ort")
}

/**
 * probs <engine> <in.pcm> <out.txt> [model.onnx]     one probability per 32 ms frame; a file is one stream
 * speed <engine> <in.pcm> [model.onnx]               prints one JSON line of timings (run each engine in its own JVM)
 */
fun main(args: Array<String>) {
    when (args[0]) {
        "probs" -> {
            val e = engine(args[1], args.getOrNull(4))
            File(args[3]).printWriter().use { w -> for (f in readFrames(args[2])) w.println("%.6f".format(e.process(f))) }
        }
        "speed" -> {
            val frames = readFrames(args[2])
            val t0 = System.nanoTime()
            val e = engine(args[1], args.getOrNull(3))
            val load = System.nanoTime() - t0
            val t1 = System.nanoTime()
            e.process(frames[0])
            val first = System.nanoTime() - t1
            // the first second of audio, as a user would feel it right after start (before the JIT has warmed up)
            val t2 = System.nanoTime()
            for (i in 1..31) e.process(frames[i])
            val firstSecond = first + (System.nanoTime() - t2)
            e.reset(); for (f in frames) e.process(f)                 // warm up: one full pass
            val passes = 5
            val ns = LongArray(frames.size * passes)
            var k = 0; var sum = 0.0
            repeat(passes) {
                e.reset()
                for (f in frames) { val a = System.nanoTime(); sum += e.process(f); ns[k++] = System.nanoTime() - a }
            }
            ns.sort()
            fun us(v: Long) = "%.1f".format(v / 1000.0)
            println("""{"engine":"${args[1]}${if ((e as? KotlinEngine)?.native == true) "+jni" else ""}","frames":${frames.size},"passes":$passes,"load_ms":${"%.1f".format(load / 1e6)},""" +
                """"first_frame_ms":${"%.2f".format(first / 1e6)},"first_second_ms":${"%.1f".format(firstSecond / 1e6)},""" +
                """"median_us":${us(ns[ns.size / 2])},"mean_us":${"%.1f".format(ns.average() / 1000)},"p99_us":${us(ns[(ns.size * 0.99).toInt()])},""" +
                """"checksum":${"%.3f".format(sum)}}""")
        }
        else -> error("probs | speed")
    }
}
