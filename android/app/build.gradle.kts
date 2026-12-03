plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "io.github.foadsf.holoscan"
    compileSdk {
        version = release(37) { minorApiLevel = 0 }
    }
    buildToolsVersion = "37.0.0"
    // r26 supports minSdk 21 (meta/platforms.json: min 21) and is installed on GitHub runners' sdkmanager.
    ndkVersion = "26.1.10909125"

    defaultConfig {
        applicationId = "io.github.foadsf.holoscan"
        minSdk = 21
        targetSdk = 35
        versionCode = 8
        versionName = "0.4.1"
        ndk {
            abiFilters += listOf("armeabi-v7a", "arm64-v8a", "x86", "x86_64")
        }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DANDROID_STL=c++_static")
                cppFlags += "-std=c++17"
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    // Optional shared debug key, as in the author's other apps: if `debug.keystore` exists next to
    // settings.gradle.kts (gitignored), every machine that has it signs identically; otherwise
    // ~/.android/debug.keystore is used.
    val sharedDebugKey = rootProject.file("debug.keystore")
    if (sharedDebugKey.exists()) {
        signingConfigs {
            getByName("debug") {
                storeFile = sharedDebugKey
                storePassword = "android"
                keyAlias = "androiddebugkey"
                keyPassword = "android"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Release builds are signed with the debug key so they install directly (GitHub releases).
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging {
        jniLibs {
            // Uncompressed, page-aligned .so files in the APK (16 KB page-size devices).
            useLegacyPackaging = false
        }
    }

    // No Google-encrypted dependency blob in the APK.
    dependenciesInfo {
        includeInApk = false
        includeInBundle = false
    }

    lint {
        abortOnError = false
    }

    // Rig profiles (profiles/<model>.json) ship as assets: on-device reconstruction uses the one matching Build.MODEL.
    sourceSets["main"].assets.srcDir(rootProject.file("../profiles"))
}

dependencies {
    testImplementation(libs.junit)
    // android.jar's org.json is a stub in JVM unit tests; the reference implementation stands in for it
    testImplementation(libs.orgjson)
}
