# holoscan-core app: JNI bridge + the shared C++ core (capture writer), no Vulkan, no tests.
cmake_minimum_required(VERSION 3.18)
project(holoscan_core_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(HOLOSCAN_CORE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(HOLOSCAN_CORE_BUILD_CAPI OFF CACHE BOOL "" FORCE)
set(HOLOSCAN_CORE_VULKAN OFF CACHE BOOL "" FORCE)
set(HOLOSCAN_CORE_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
get_filename_component(HSC_CORE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../core" ABSOLUTE)
add_subdirectory(${HSC_CORE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/core)
# The reconstruction runs on the phone: optimise the core even in debug builds (later -O wins over AGP's -O0).
target_compile_options(holoscan_core_static PRIVATE -O2)

# The C ABI (c_api.cpp) is compiled straight into the JNI library; it is the only entry to the core.
add_library(holoscan_core_jni SHARED
  jni_bridge.cpp
  native_capture.cpp
  imu_reader.cpp
  ${HSC_CORE_DIR}/src/c_api.cpp)
target_include_directories(holoscan_core_jni PRIVATE ${HSC_CORE_DIR}/include)
target_link_libraries(holoscan_core_jni PRIVATE holoscan_core_static android log)
target_compile_options(holoscan_core_jni PRIVATE -Wall -Wextra)
# Lets newer NDK symbols (ASensorManager_getInstanceForPackage, API 26) be called behind __builtin_available.
target_compile_definitions(holoscan_core_jni PRIVATE __ANDROID_UNAVAILABLE_SYMBOLS_ARE_WEAK__)
# 16 KB page-size devices (Android 15+): LOAD segments aligned to 0x4000; harmless on 4 KB devices.
target_link_options(holoscan_core_jni PRIVATE -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384
  -Wl,--gc-sections -Wl,--build-id=none)
