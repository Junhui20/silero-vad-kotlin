cmake_minimum_required(VERSION 3.22.1)
project(silero_vad_jni C)

add_library(silero_vad_jni SHARED silero_vad_jni.c)

target_compile_options(silero_vad_jni PRIVATE -O3 -fno-math-errno -Wall -Wextra)
if(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(silero_vad_jni PRIVATE -mfpu=neon)
endif()

# Android 15+/16 requires 16 KB ELF segment alignment on Google Play
target_link_options(silero_vad_jni PRIVATE -Wl,-z,max-page-size=16384)
target_link_libraries(silero_vad_jni m)
