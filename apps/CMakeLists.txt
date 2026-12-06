add_executable(piazzibench_cli piazzibench_cli.cpp)
set_target_properties(piazzibench_cli PROPERTIES OUTPUT_NAME piazzibench)
target_link_libraries(piazzibench_cli
  PRIVATE piazzibench::piazzibench CLI11::CLI11 spdlog::spdlog)
piazzibench_copy_ipopt_dlls(piazzibench_cli)

if(BUILD_TESTING)
  add_test(NAME cli.version COMMAND piazzibench_cli --version)
  add_test(NAME cli.hello COMMAND piazzibench_cli hello --x0 -3)
  set_tests_properties(cli.hello PROPERTIES
    PASS_REGULAR_EXPRESSION "\"converged\": true")
  add_test(NAME cli.list.solvers COMMAND piazzibench_cli list solvers)
  set_tests_properties(cli.list.solvers PROPERTIES
    PASS_REGULAR_EXPRESSION "ceres.lm\tbounds.*ceres.lbfgs\tno bounds")
  add_test(NAME cli.list.problems
           COMMAND piazzibench_cli list problems --family mgh)
  set_tests_properties(cli.list.problems PROPERTIES
    PASS_REGULAR_EXPRESSION "scipy.rosen\tmgh.pb1.*mgh.pb3:bounded.*mgh.pb35")
  # Gay's bounded Powell and Brown badly scaled, from their three starts,
  # with Ceres' MGH settings: LM solves all six.
  add_test(NAME cli.run
           COMMAND piazzibench_cli run -p mgh.pb4 -p mgh.pb3:bounded
                   -s ceres.lm --mgh-settings --runner ctest
                   -o ${CMAKE_CURRENT_BINARY_DIR}/cli_run.json)
  set_tests_properties(cli.run PROPERTIES
    PASS_REGULAR_EXPRESSION "solved 6 of 6 runs"
    FIXTURES_SETUP cli_run_report)
  # The benchmark pages draw that report with torch-piazzi's report.js:
  # scripts/build_site.py refuses a report that lacks what report.js needs.
  # Python is only needed for this check, and the pages' CI job.
  find_package(Python3 3.10 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME cli.run.site
             COMMAND Python3::Interpreter
                     ${PROJECT_SOURCE_DIR}/scripts/build_site.py
                     --reports ${CMAKE_CURRENT_BINARY_DIR}/cli_run.json
                     --out ${CMAKE_CURRENT_BINARY_DIR}/site)
    set_tests_properties(cli.run.site PROPERTIES
      FIXTURES_REQUIRED cli_run_report
      PASS_REGULAR_EXPRESSION "1 report\\(s\\) in")
  endif()
  # Ceres' nonlinear CG warns through glog at each restart, thousands of
  # lines on the MGH problems: the adapter keeps glog quiet unless verbose.
  # Only with glog: Ceres' miniglog (Conan's build has no glog target)
  # fixes its level at compile time and cannot be quieted.
  if(TARGET glog::glog)
    add_test(NAME cli.run.quiet
             COMMAND piazzibench_cli run -p mgh.* -s ceres.ncg --start 0
                     --mgh-settings
                     -o ${CMAKE_CURRENT_BINARY_DIR}/cli_run_quiet.json)
    set_tests_properties(cli.run.quiet PROPERTIES
      PASS_REGULAR_EXPRESSION "solved [0-9]+ of 45 runs"
      FAIL_REGULAR_EXPRESSION "Restarting non-linear conjugate gradients")
  endif()
  add_test(NAME cli.run.unknown_problem
           COMMAND piazzibench_cli run -p nope.*
                   -o ${CMAKE_CURRENT_BINARY_DIR}/cli_run_nope.json)
  set_tests_properties(cli.run.unknown_problem PROPERTIES WILL_FAIL TRUE)
  add_test(NAME cli.list.bal COMMAND piazzibench_cli list problems --family bal)
  set_tests_properties(cli.list.bal PROPERTIES
    PASS_REGULAR_EXPRESSION "bal.ladybug_49\nbal.ladybug_73.*bal.venice_52")
  # Without its file a BAL problem is a failure of the run, which says how
  # to download it, and the other problems still run.
  add_test(NAME cli.run.bal_missing
           COMMAND piazzibench_cli run -p bal.ladybug_49 -p mgh.pb4
                   -s ceres.lm
                   -o ${CMAKE_CURRENT_BINARY_DIR}/cli_run_bal_missing.json)
  set_tests_properties(cli.run.bal_missing PROPERTIES
    ENVIRONMENT "PIAZZIBENCH_DATA_DIR=${CMAKE_CURRENT_BINARY_DIR}/no_data"
    PASS_REGULAR_EXPRESSION "solved 3 of 3 runs.*scripts/download_bal.cmake")
  add_test(NAME cli.run.keep_x_excludes_no_x
           COMMAND piazzibench_cli run -p mgh.pb4 --keep-x --no-x
                   -o ${CMAKE_CURRENT_BINARY_DIR}/cli_run_keep_no_x.json)
  set_tests_properties(cli.run.keep_x_excludes_no_x PROPERTIES WILL_FAIL TRUE)
  if(PIAZZIBENCH_HAS_IPOPT)
    add_test(NAME cli.hello.ipopt
             COMMAND piazzibench_cli hello --x0 -3 --solver ipopt.lbfgs)
    set_tests_properties(cli.hello.ipopt PROPERTIES
      PASS_REGULAR_EXPRESSION
      "\"converged\": true.*\"solver\": \"ipopt.lbfgs\"")
  endif()
endif()

# clang-analyzer reports a leak inside CLI11's std::function callbacks
# (App_inl.hpp, libc++ `__f_`) that is a false positive of the analyzer, not a
# bug here or in CLI11. Drop that one check for this target only.
if(CLANG_TIDY_EXE)
  set_target_properties(piazzibench_cli PROPERTIES CXX_CLANG_TIDY
    "${CLANG_TIDY_EXE};--checks=-clang-analyzer-cplusplus.NewDeleteLeaks")
endif()
