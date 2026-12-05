add_executable(piazzibench_tests
  test_main.cpp
  test_counting_evaluator.cpp
  test_mgh.cpp
  test_runner.cpp
  test_shared_override.cpp
  test_solver.cpp
  test_toy_problem.cpp)
if(PIAZZIBENCH_HAS_IPOPT)
  target_sources(piazzibench_tests PRIVATE test_ipopt.cpp)
endif()
target_link_libraries(piazzibench_tests
  PRIVATE piazzibench::piazzibench doctest::doctest)
# Before doctest_discover_tests, whose POST_BUILD step runs the tests.
piazzibench_copy_ipopt_dlls(piazzibench_tests)

# doctest's test discovery script lives in its source tree when fetched and
# next to its package config when prebuilt.
if(doctest_SOURCE_DIR)
  list(APPEND CMAKE_MODULE_PATH "${doctest_SOURCE_DIR}/scripts/cmake")
else()
  list(APPEND CMAKE_MODULE_PATH "${doctest_DIR}")
endif()
include(doctest)
doctest_discover_tests(piazzibench_tests)
