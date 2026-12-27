plugins {
    kotlin("jvm") version "2.2.21"
    application
}

repositories { mavenCentral() }

dependencies {
    implementation("io.github.junhui20:silero-vad-kotlin:0.2.0")   // the library in .. (composite build)
    implementation("com.microsoft.onnxruntime:onnxruntime:1.32.0")
}

kotlin { jvmToolchain(17) }
application { mainClass.set("BenchKt") }
