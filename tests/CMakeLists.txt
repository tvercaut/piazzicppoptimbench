add_executable(piazzibench_tests
  test_main.cpp
  test_bal.cpp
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
# A test that needs the BAL files and finds none says so, and is reported as
# skipped rather than passed.
doctest_discover_tests(piazzibench_tests
  PROPERTIES SKIP_REGULAR_EXPRESSION "BAL data not available")

# The BAL regression benchmark (test_bal_benchmark.cpp): a few minutes for
# the slow tier and much longer for the very slow one, so built only on
# request, and run by label: ctest -L '^slow$', ctest -L very_slow (-L slow,
# a regular expression, runs both).
if(PIAZZIBENCH_SLOW_TESTS)
  add_executable(piazzibench_bal_benchmark test_main.cpp test_bal_benchmark.cpp)
  target_link_libraries(piazzibench_bal_benchmark
    PRIVATE piazzibench::piazzibench doctest::doctest)
  target_compile_definitions(piazzibench_bal_benchmark PRIVATE
    PIAZZIBENCH_BAL_BASELINE="${CMAKE_CURRENT_SOURCE_DIR}/bal_baseline.json")
  piazzibench_copy_ipopt_dlls(piazzibench_bal_benchmark)
  foreach(problem IN ITEMS ladybug_49 ladybug_73 trafalgar_21 trafalgar_50
                           dubrovnik_16 dubrovnik_88 ladybug_138 venice_52)
    if(problem MATCHES "^(dubrovnik_88|ladybug_138|venice_52)$")
      set(tier very_slow)
    else()
      set(tier slow)
    endif()
    add_test(NAME bal_benchmark.${problem}
             COMMAND piazzibench_bal_benchmark --test-case=bal.${problem})
    set_tests_properties(bal_benchmark.${problem} PROPERTIES
      LABELS ${tier}
      SKIP_REGULAR_EXPRESSION "BAL data not available")
  endforeach()
endif()

# scripts/build_site.py, which builds the benchmark pages (Python's
# unittest; Python is only needed for this and the pages' CI job).
find_package(Python3 3.10 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME build_site.unit
           COMMAND Python3::Interpreter
                   ${CMAKE_CURRENT_SOURCE_DIR}/test_build_site.py)
endif()

# The x0 and x of the rows of `piazzibench run` (--keep-x, --no-x), through
# the command-line tool; skipped without the BAL files.
if(Python3_Interpreter_FOUND AND TARGET piazzibench_cli)
  add_test(NAME cli.run.keep_x
           COMMAND Python3::Interpreter
                   ${CMAKE_CURRENT_SOURCE_DIR}/test_cli_keep_x.py
                   $<TARGET_FILE:piazzibench_cli>)
  set_tests_properties(cli.run.keep_x PROPERTIES SKIP_RETURN_CODE 77)
endif()
