cmake_minimum_required(VERSION 3.18)
project(holoscan_core_static VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(HOLOSCAN_CORE_BUILD_TESTS "Build the core unit tests" ON)
option(HOLOSCAN_CORE_BUILD_CAPI "Build the shared C API library used by the Python tools" ON)
option(HOLOSCAN_CORE_VULKAN "Build the Vulkan compute backend (needs Vulkan headers; loads the loader at run time)" ON)

set(HSC_CORE_SOURCES
  src/crc32.cpp
  src/mcap_writer.cpp
  src/capture.cpp
  src/census.cpp
)
foreach(extra src/geometry.cpp src/sgm.cpp src/tsdf.cpp src/ply.cpp src/photometric.cpp src/gating.cpp
              src/linalg.cpp src/json.cpp src/capture_reader.cpp src/imu.cpp src/tracker.cpp src/lm.cpp
              src/sfm.cpp src/scale.cpp src/viba.cpp src/recon.cpp src/image_ops.cpp src/export.cpp src/mesh_print.cpp src/marker.cpp src/stereo.cpp)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${extra})
    list(APPEND HSC_CORE_SOURCES ${extra})
  endif()
endforeach()

add_library(holoscan_core_static STATIC ${HSC_CORE_SOURCES})
target_include_directories(holoscan_core_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
find_package(Threads REQUIRED)  # marker search runs one detector per core
target_link_libraries(holoscan_core_static PUBLIC Threads::Threads)
set_target_properties(holoscan_core_static PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(WIN32)
  target_compile_definitions(holoscan_core_static PUBLIC _CRT_SECURE_NO_WARNINGS _USE_MATH_DEFINES)
endif()
if(MSVC)
  target_compile_options(holoscan_core_static PRIVATE /W4 /permissive-)
else()
  target_compile_options(holoscan_core_static PRIVATE -Wall -Wextra -Wpedantic)
endif()

option(HOLOSCAN_CORE_BUILD_TOOLS "Build the native reconstruction CLI (holoscan_recon)" ON)
if(HOLOSCAN_CORE_BUILD_TOOLS AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/holoscan_recon.cpp)
  add_executable(holoscan_recon tools/holoscan_recon.cpp)
  target_link_libraries(holoscan_recon PRIVATE holoscan_core_static)
  add_executable(holoscan_stereo_depth tools/holoscan_stereo_depth.cpp)
  target_link_libraries(holoscan_stereo_depth PRIVATE holoscan_core_static)
  add_executable(holoscan_mesh_print tools/holoscan_mesh_print.cpp)
  target_link_libraries(holoscan_mesh_print PRIVATE holoscan_core_static)
endif()

if(HOLOSCAN_CORE_BUILD_CAPI AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/c_api.cpp)
  add_library(holoscan_core SHARED src/c_api.cpp)
  target_link_libraries(holoscan_core PRIVATE holoscan_core_static)
  target_compile_definitions(holoscan_core PRIVATE HOLOSCAN_CORE_BUILDING_CAPI)
  set_target_properties(holoscan_core PROPERTIES CXX_VISIBILITY_PRESET hidden)
endif()

if(HOLOSCAN_CORE_BUILD_TESTS)
  enable_testing()
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt)
    add_subdirectory(tests)
  endif()
endif()

if(HOLOSCAN_CORE_VULKAN AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/vulkan/CMakeLists.txt)
  add_subdirectory(vulkan)
endif()
if(TARGET holoscan_recon AND TARGET holoscan_core_vk)
  target_link_libraries(holoscan_recon PRIVATE holoscan_core_vk)
  target_compile_definitions(holoscan_recon PRIVATE HOLOSCAN_CORE_HAS_VK=1)
endif()
