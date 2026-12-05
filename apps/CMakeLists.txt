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
