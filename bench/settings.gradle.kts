// A separate build so the library itself keeps zero dependencies. Run: ./gradlew -p bench run --args="..."
rootProject.name = "bench"
includeBuild("..")
