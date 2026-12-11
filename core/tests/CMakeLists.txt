foreach(t test_capture test_sensing test_sweep test_dense_fill test_tsdf test_intrinsics test_marker test_parallel test_stereo
          test_stereo_ba test_dense_empty test_readout test_stl test_two_level test_profile test_flash test_track_merge)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE holoscan_core_static)
  add_test(NAME ${t} COMMAND ${t} ${CMAKE_CURRENT_BINARY_DIR})
endforeach()

# Bug-hunt regressions (CO-1..CO-22, AN-4b), except CO-4. Links the static
# library only: linking both it and the shared library would duplicate the
# same translation units and trip ASan's ODR check.
add_executable(test_bughunt test_bughunt.cpp)
target_link_libraries(test_bughunt PRIVATE holoscan_core_static)
add_test(NAME test_bughunt COMMAND test_bughunt ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(test_bughunt PROPERTIES TIMEOUT 300)

# CO-4: the C API null-argument checks. Links the shared C API library only,
# so the real hsc_* entry points are exercised.
if(TARGET holoscan_core)
  add_executable(test_bughunt_capi test_bughunt_capi.cpp)
  target_link_libraries(test_bughunt_capi PRIVATE holoscan_core)
  # The shared C API target does not export the include dir (it links the
  # static library privately), so add it explicitly for this test.
  target_include_directories(test_bughunt_capi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
  if(WIN32)
    add_custom_command(TARGET test_bughunt_capi POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              $<TARGET_FILE:holoscan_core> $<TARGET_FILE_DIR:test_bughunt_capi>)
  endif()
  add_test(NAME test_bughunt_capi COMMAND test_bughunt_capi ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(test_bughunt_capi PROPERTIES TIMEOUT 60)
endif()

# stl_from_ply <mesh.ply> <out.stl>: the core's write_stl on a PLY mesh, for python/tests/test_stl_export.py
# (C++ and Python writers must give the same bytes).
add_executable(stl_from_ply stl_from_ply.cpp)
target_link_libraries(stl_from_ply PRIVATE holoscan_core_static)

# Negative controls: the same oracles fed a deliberately wrong input must fail.
add_test(NAME test_capture_negative COMMAND test_capture ${CMAKE_CURRENT_BINARY_DIR} --corrupt)
add_test(NAME test_sweep_negative COMMAND test_sweep ${CMAKE_CURRENT_BINARY_DIR} --wrong-baseline)
add_test(NAME test_tsdf_negative COMMAND test_tsdf ${CMAKE_CURRENT_BINARY_DIR} --wrong-radius)
add_test(NAME test_dense_fill_coarse_negative COMMAND test_dense_fill ${CMAKE_CURRENT_BINARY_DIR} --no-coarse)
add_test(NAME test_dense_fill_free_space_negative COMMAND test_dense_fill ${CMAKE_CURRENT_BINARY_DIR} --no-free-space)
add_test(NAME test_sensing_negative COMMAND test_sensing ${CMAKE_CURRENT_BINARY_DIR} --no-ambient-subtraction)
add_test(NAME test_intrinsics_negative COMMAND test_intrinsics ${CMAKE_CURRENT_BINARY_DIR} --stretch)
add_test(NAME test_marker_negative COMMAND test_marker ${CMAKE_CURRENT_BINARY_DIR} --mirror)
add_test(NAME test_marker_bias_negative COMMAND test_marker ${CMAKE_CURRENT_BINARY_DIR} --corner-bias)
add_test(NAME test_parallel_negative COMMAND test_parallel ${CMAKE_CURRENT_BINARY_DIR} --reorder)
add_test(NAME test_stereo_negative COMMAND test_stereo ${CMAKE_CURRENT_BINARY_DIR} --long-baseline)
add_test(NAME test_stereo_ba_negative COMMAND test_stereo_ba ${CMAKE_CURRENT_BINARY_DIR} --bias)
add_test(NAME test_readout_negative COMMAND test_readout ${CMAKE_CURRENT_BINARY_DIR} --off)
add_test(NAME test_dense_empty_negative COMMAND test_dense_empty ${CMAKE_CURRENT_BINARY_DIR} --textured-as-empty)
add_test(NAME test_stl_negative COMMAND test_stl ${CMAKE_CURRENT_BINARY_DIR} --metres)
add_test(NAME test_two_level_negative COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --perturb)
add_test(NAME test_pose_check_negative COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --diverged)
add_test(NAME test_profile_negative COMMAND test_profile ${CMAKE_CURRENT_BINARY_DIR} --ram-share)
add_test(NAME test_flash_negative COMMAND test_flash ${CMAKE_CURRENT_BINARY_DIR} --fired-bit)
add_test(NAME test_track_merge_negative COMMAND test_track_merge ${CMAKE_CURRENT_BINARY_DIR} --no-gyro)
set_tests_properties(test_capture_negative test_sweep_negative test_tsdf_negative test_dense_fill_coarse_negative
                     test_dense_fill_free_space_negative test_sensing_negative
                     test_intrinsics_negative test_marker_negative test_marker_bias_negative test_parallel_negative test_stereo_negative
                     test_stereo_ba_negative test_readout_negative test_dense_empty_negative test_stl_negative
                     test_two_level_negative test_pose_check_negative test_profile_negative test_flash_negative test_track_merge_negative
                     PROPERTIES WILL_FAIL TRUE)

# The keyframe solver's results must not depend on the thread count: the same run under 1 and 3 workers, compared
# byte for byte.
add_test(NAME test_two_level_threads1 COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --digest t1)
add_test(NAME test_two_level_threads3 COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --digest t3)
set_tests_properties(test_two_level_threads1 PROPERTIES ENVIRONMENT "HOLOSCAN_CORE_THREADS=1")
set_tests_properties(test_two_level_threads3 PROPERTIES ENVIRONMENT "HOLOSCAN_CORE_THREADS=3")
add_test(NAME test_two_level_thread_identity COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --compare t1 t3)
set_tests_properties(test_two_level_thread_identity PROPERTIES DEPENDS "test_two_level_threads1;test_two_level_threads3")

# Dense stage: the remap-table undistortion equals the per-pixel loop, the CPU lane overlapping the sweeps writes
# the serial schedule's bytes, and those bytes are the same under 1 and 3 workers. The negative control quantises
# the undistortion oracle to 1/16 px, which must not match.
add_executable(test_dense_pipeline test_dense_pipeline.cpp)
target_link_libraries(test_dense_pipeline PRIVATE holoscan_core_static)
add_test(NAME test_dense_pipeline_threads1 COMMAND test_dense_pipeline ${CMAKE_CURRENT_BINARY_DIR} --digest t1)
add_test(NAME test_dense_pipeline_threads3 COMMAND test_dense_pipeline ${CMAKE_CURRENT_BINARY_DIR} --digest t3)
set_tests_properties(test_dense_pipeline_threads1 PROPERTIES ENVIRONMENT "HOLOSCAN_CORE_THREADS=1")
set_tests_properties(test_dense_pipeline_threads3 PROPERTIES ENVIRONMENT "HOLOSCAN_CORE_THREADS=3")
add_test(NAME test_dense_pipeline_thread_identity COMMAND test_dense_pipeline ${CMAKE_CURRENT_BINARY_DIR} --compare t1 t3)
set_tests_properties(test_dense_pipeline_thread_identity
                     PROPERTIES DEPENDS "test_dense_pipeline_threads1;test_dense_pipeline_threads3")
add_test(NAME test_dense_pipeline_negative COMMAND test_dense_pipeline ${CMAKE_CURRENT_BINARY_DIR} --quantise16)
set_tests_properties(test_dense_pipeline_negative PROPERTIES WILL_FAIL TRUE)

# Mesh colour: a 1-thread run writes the colour hash, the default (all cores) run must reproduce it; without the
# visibility test the sphere's colour leaks onto the plane behind it and the oracle must fail.
add_executable(test_colour test_colour.cpp)
target_link_libraries(test_colour PRIVATE holoscan_core_static)
add_test(NAME test_colour_1thread COMMAND test_colour ${CMAKE_CURRENT_BINARY_DIR} --write-hash)
set_tests_properties(test_colour_1thread PROPERTIES ENVIRONMENT HOLOSCAN_CORE_THREADS=1 FIXTURES_SETUP colour_hash)
add_test(NAME test_colour COMMAND test_colour ${CMAKE_CURRENT_BINARY_DIR} --check-hash)
set_tests_properties(test_colour PROPERTIES FIXTURES_REQUIRED colour_hash)
add_test(NAME test_colour_negative COMMAND test_colour ${CMAKE_CURRENT_BINARY_DIR} --no-visibility)
set_tests_properties(test_colour_negative PROPERTIES WILL_FAIL TRUE)
