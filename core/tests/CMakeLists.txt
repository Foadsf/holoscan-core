foreach(t test_capture test_sensing test_sweep test_tsdf test_intrinsics test_marker test_parallel test_stereo test_stereo_ba
          test_dense_empty test_readout test_stl)
  add_executable(${t} ${t}.cpp)
  target_link_libraries(${t} PRIVATE holoscan_core_static)
  add_test(NAME ${t} COMMAND ${t} ${CMAKE_CURRENT_BINARY_DIR})
endforeach()

# stl_from_ply <mesh.ply> <out.stl>: the core's write_stl on a PLY mesh, for python/tests/test_stl_export.py
# (C++ and Python writers must give the same bytes).
add_executable(stl_from_ply stl_from_ply.cpp)
target_link_libraries(stl_from_ply PRIVATE holoscan_core_static)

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
add_test(NAME test_readout_negative COMMAND test_readout ${CMAKE_CURRENT_BINARY_DIR} --off)
add_test(NAME test_dense_empty_negative COMMAND test_dense_empty ${CMAKE_CURRENT_BINARY_DIR} --textured-as-empty)
add_test(NAME test_stl_negative COMMAND test_stl ${CMAKE_CURRENT_BINARY_DIR} --metres)
set_tests_properties(test_capture_negative test_sweep_negative test_tsdf_negative test_sensing_negative
                     test_intrinsics_negative test_marker_negative test_marker_bias_negative test_parallel_negative test_stereo_negative
                     test_stereo_ba_negative test_readout_negative test_dense_empty_negative test_stl_negative
                     PROPERTIES WILL_FAIL TRUE)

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
