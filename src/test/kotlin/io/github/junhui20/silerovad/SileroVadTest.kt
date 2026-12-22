package io.github.junhui20.silerovad

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class SileroVadTest {
    private fun vad() = SileroVad()
    private fun res(name: String) = javaClass.classLoader!!.getResourceAsStream(name)!!.readBytes()

    /** a crowd clip then a steady-noise clip (speech, then noise only), against ONNX Runtime's output on the same frames */
    @Test fun matchesOnnxRuntimeFrameByFrame() {
        val pcm = res("silero_golden.pcm")
        val expected = String(res("silero_golden.txt")).trim().lines().map { it.toFloat() }
        val b = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN)
        val samples = FloatArray(pcm.size / 2) { b.getShort() / 32768f }
        val v = vad()
        var worst = 0f
        val got = expected.indices.map { i ->
            v.process(samples.copyOfRange(i * SileroVad.FRAME, (i + 1) * SileroVad.FRAME)).also { worst = maxOf(worst, kotlin.math.abs(it - expected[i])) }
        }
        assertTrue("worst difference $worst", worst < 1e-3f)
        assertEquals(expected.count { it >= 0.5f }, got.count { it >= 0.5f })
    }

    @Test fun silenceIsNotVoice() {
        val v = vad()
        repeat(30) { assertTrue(v.process(FloatArray(SileroVad.FRAME)) < 0.1f) }
    }

    @Test fun resetForgetsTheLastRecording() {
        val pcm = res("silero_golden.pcm")
        val b = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN)
        val first = FloatArray(SileroVad.FRAME) { b.getShort() / 32768f }
        val v = vad()
        val a = v.process(first)
        repeat(20) { v.process(first) }
        v.reset()
        assertEquals(a, v.process(first), 0f)
    }

    @Test fun shortFramesMatchFloatFrames() {
        val pcm = res("silero_golden.pcm")
        val b = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN)
        val s = ShortArray(SileroVad.FRAME) { b.getShort() }
        assertEquals(vad().process(FloatArray(SileroVad.FRAME) { s[it] / 32768f }), vad().process(s), 0f)
    }
}
