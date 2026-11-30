# holoscan-core app: JNI bridge + the shared C++ core (capture, reconstruction) + the Vulkan compute backend
# (headers from the NDK sysroot; libvulkan.so is opened at run time, so phones without Vulkan still load). No tests.
cmake_minimum_required(VERSION 3.18)
project(holoscan_core_app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(HOLOSCAN_CORE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(HOLOSCAN_CORE_BUILD_CAPI OFF CACHE BOOL "" FORCE)
set(HOLOSCAN_CORE_VULKAN ON CACHE BOOL "" FORCE)
set(HOLOSCAN_CORE_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
get_filename_component(HSC_CORE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../core" ABSOLUTE)
add_subdirectory(${HSC_CORE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/core)
# The reconstruction runs on the phone: optimise the core even in debug builds (later -O wins over AGP's -O0).
target_compile_options(holoscan_core_static PRIVATE -O2)
if(TARGET holoscan_core_vk)
  target_compile_options(holoscan_core_vk PRIVATE -O2)
endif()

# The C ABI (c_api.cpp) is compiled straight into the JNI library; it is the only entry to the core.
add_library(holoscan_core_jni SHARED
  jni_bridge.cpp
  native_capture.cpp
  imu_reader.cpp
  ${HSC_CORE_DIR}/src/c_api.cpp)
target_include_directories(holoscan_core_jni PRIVATE ${HSC_CORE_DIR}/include)
target_link_libraries(holoscan_core_jni PRIVATE holoscan_core_static android log)
if(TARGET holoscan_core_vk)
  target_link_libraries(holoscan_core_jni PRIVATE holoscan_core_vk)
  target_compile_definitions(holoscan_core_jni PRIVATE HOLOSCAN_CORE_HAS_VK=1)
else()
  message(WARNING "holoscan_core_vk not built: the app reconstructs on the CPU only")
endif()
target_compile_options(holoscan_core_jni PRIVATE -Wall -Wextra)
# Lets newer NDK symbols (ASensorManager_getInstanceForPackage, API 26) be called behind __builtin_available.
target_compile_definitions(holoscan_core_jni PRIVATE __ANDROID_UNAVAILABLE_SYMBOLS_ARE_WEAK__)
# 16 KB page-size devices (Android 15+): LOAD segments aligned to 0x4000; harmless on 4 KB devices.
target_link_options(holoscan_core_jni PRIVATE -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384
  -Wl,--gc-sections -Wl,--build-id=none)
