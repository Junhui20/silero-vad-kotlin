package io.github.junhui20.silerovad

import org.junit.Assert.assertTrue
import org.junit.Test

class SpeedTest {
    /** prints the time per 32 ms frame on this machine (warm) */
    @Test fun timePerFrame() {
        val vad = SileroVad()
        val frame = FloatArray(SileroVad.FRAME) { kotlin.math.sin(it * 0.05f) * 0.1f }
        repeat(500) { vad.process(frame) }
        val n = 3_000
        val t0 = System.nanoTime()
        repeat(n) { vad.process(frame) }
        val us = (System.nanoTime() - t0) / 1_000.0 / n
        println("SileroVad: %.0f µs per 32 ms frame (%.1f%% of real time, one thread)".format(us, us / 320.0))
        assertTrue(us < 32_000)
    }
}
