plugins {
    kotlin("jvm") version "2.2.21"
    `java-library`
    `maven-publish`
}

group = "io.github.junhui20"
version = "0.2.0"

repositories { mavenCentral() }

dependencies {
    testImplementation("junit:junit:4.13.2")
}

kotlin { jvmToolchain(17) }
java { withSourcesJar() }

tasks.test {
    testLogging { events("passed", "failed"); showStandardStreams = true }
}

publishing {
    publications { create<MavenPublication>("maven") { from(components["java"]) } }
}
