foreach(t test_capture test_sensing test_sweep test_tsdf test_intrinsics test_marker test_parallel test_stereo test_stereo_ba test_two_level)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE holoscan_core_static)
  add_test(NAME ${t} COMMAND ${t} ${CMAKE_CURRENT_BINARY_DIR})
endforeach()

# Negative controls: the same oracles fed a deliberately wrong input must fail.
add_test(NAME test_capture_negative COMMAND test_capture ${CMAKE_CURRENT_BINARY_DIR} --corrupt)
add_test(NAME test_sweep_negative COMMAND test_sweep ${CMAKE_CURRENT_BINARY_DIR} --wrong-baseline)
add_test(NAME test_tsdf_negative COMMAND test_tsdf ${CMAKE_CURRENT_BINARY_DIR} --wrong-radius)
add_test(NAME test_sensing_negative COMMAND test_sensing ${CMAKE_CURRENT_BINARY_DIR} --no-ambient-subtraction)
add_test(NAME test_intrinsics_negative COMMAND test_intrinsics ${CMAKE_CURRENT_BINARY_DIR} --stretch)
add_test(NAME test_marker_negative COMMAND test_marker ${CMAKE_CURRENT_BINARY_DIR} --mirror)
add_test(NAME test_marker_bias_negative COMMAND test_marker ${CMAKE_CURRENT_BINARY_DIR} --corner-bias)
add_test(NAME test_parallel_negative COMMAND test_parallel ${CMAKE_CURRENT_BINARY_DIR} --reorder)
add_test(NAME test_stereo_negative COMMAND test_stereo ${CMAKE_CURRENT_BINARY_DIR} --long-baseline)
add_test(NAME test_stereo_ba_negative COMMAND test_stereo_ba ${CMAKE_CURRENT_BINARY_DIR} --bias)
add_test(NAME test_two_level_negative COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --perturb)
add_test(NAME test_pose_check_negative COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --diverged)
set_tests_properties(test_capture_negative test_sweep_negative test_tsdf_negative test_sensing_negative
                     test_intrinsics_negative test_marker_negative test_marker_bias_negative test_parallel_negative test_stereo_negative
                     test_stereo_ba_negative test_two_level_negative test_pose_check_negative
                     PROPERTIES WILL_FAIL TRUE)

# The keyframe solver's results must not depend on the thread count: the same run under 1 and 3 workers, compared
# byte for byte.
add_test(NAME test_two_level_threads1 COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --digest t1)
add_test(NAME test_two_level_threads3 COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --digest t3)
set_tests_properties(test_two_level_threads1 PROPERTIES ENVIRONMENT "HOLOSCAN_CORE_THREADS=1")
set_tests_properties(test_two_level_threads3 PROPERTIES ENVIRONMENT "HOLOSCAN_CORE_THREADS=3")
add_test(NAME test_two_level_thread_identity COMMAND test_two_level ${CMAKE_CURRENT_BINARY_DIR} --compare t1 t3)
set_tests_properties(test_two_level_thread_identity PROPERTIES DEPENDS "test_two_level_threads1;test_two_level_threads3")
