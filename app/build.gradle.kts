plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.redstone.cam"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.redstone.cam"
        minSdk = 30
        targetSdk = 34
        versionCode = (project.findProperty("buildNumber") as String?)?.toIntOrNull() ?: 1
        versionName = "2.3." + ((project.findProperty("buildNumber") as String?) ?: "0")
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    // Llave fija: así cada APK nueva se instala encima de la anterior sin desinstalar.
    signingConfigs {
        create("redstone") {
            storeFile = file("redstone-debug.jks")
            storePassword = "redstone"
            keyAlias = "redstone"
            keyPassword = "redstone"
        }
    }

    buildTypes {
        getByName("debug") {
            signingConfig = signingConfigs.getByName("redstone")
        }
        getByName("release") {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("redstone")
        }
    }

    buildFeatures {
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    androidResources {
        noCompress += "tflite"
    }

    packaging {
        jniLibs {
            pickFirsts += listOf("**/libc++_shared.so", "**/libtensorflowlite_jni.so")
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("org.opencv:opencv:4.9.0")
    implementation("org.tensorflow:tensorflow-lite:2.14.0")
    implementation("com.google.mediapipe:tasks-vision:0.10.14")
}
