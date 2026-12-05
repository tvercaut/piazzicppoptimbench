add_executable(piazzibench_tests test_main.cpp test_toy_problem.cpp)
target_link_libraries(piazzibench_tests
  PRIVATE piazzibench::piazzibench doctest::doctest)

# doctest's test discovery script lives in its source tree when fetched and
# next to its package config when prebuilt.
if(doctest_SOURCE_DIR)
  list(APPEND CMAKE_MODULE_PATH "${doctest_SOURCE_DIR}/scripts/cmake")
else()
  list(APPEND CMAKE_MODULE_PATH "${doctest_DIR}")
endif()
include(doctest)
doctest_discover_tests(piazzibench_tests)
