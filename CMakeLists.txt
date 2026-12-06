cmake_minimum_required(VERSION 3.28)

project(piazzicppoptimbench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(cmake/GitVersion.cmake)
configure_file(
  include/piazzibench/version.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/piazzibench/version.hpp
  @ONLY)

find_package(ASan)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL
    "Export compile commands for tools like clang-tidy")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(PIAZZIBENCH_BUILD_APPS "Build the command-line applications" ON)
option(PIAZZIBENCH_SLOW_TESTS
       "Build the slow benchmark regression tests (ctest -L slow)" OFF)
option(PIAZZIBENCH_WARNINGS_AS_ERRORS
       "Make compiler warnings in this project's own targets errors" OFF)
include(CTest)

# Third-party dependencies: each one is taken from a prebuilt install when
# find_package locates it (Homebrew, apt, conda, vcpkg, CMAKE_PREFIX_PATH),
# and fetched and built from source otherwise. See cmake/Dependencies.cmake.
include(cmake/Dependencies.cmake)

# Warnings and clang-tidy are set up after the dependencies so that they only
# apply to this project's own targets.
if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_program(CLANG_TIDY_EXE NAMES clang-tidy)
if(CLANG_TIDY_EXE)
  set(CMAKE_CXX_CLANG_TIDY ${CLANG_TIDY_EXE})
  message(STATUS "Found clang-tidy: ${CLANG_TIDY_EXE}.")
else()
  message(STATUS "clang-tidy not found. Skipping corresponding checks.")
endif()

configure_file(
  include/piazzibench/config.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/piazzibench/config.hpp)

add_library(piazzibench
  src/bal.cpp
  src/benchmark.cpp
  src/ceres_solver.cpp
  src/counting_evaluator.cpp
  src/mgh.cpp
  src/problem.cpp
  src/runner.cpp
  src/scipy.cpp
  src/solver.cpp
  src/toy_problem.cpp)
add_library(piazzibench::piazzibench ALIAS piazzibench)
if(PIAZZIBENCH_HAS_IPOPT)
  target_sources(piazzibench PRIVATE src/ipopt_solver.cpp)
  target_link_libraries(piazzibench PRIVATE piazzibench_ipopt)
endif()
target_include_directories(
  piazzibench
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
         $<INSTALL_INTERFACE:include>)
target_compile_features(piazzibench PUBLIC cxx_std_23)
target_link_libraries(piazzibench
  PUBLIC nlohmann_json::nlohmann_json
  PRIVATE Ceres::ceres BZip2::BZip2)
# Where the BAL files are read from unless PIAZZIBENCH_DATA_DIR says
# otherwise (data/README.md).
set(PIAZZIBENCH_DEFAULT_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/data/downloads"
    CACHE PATH "Default folder of the downloaded datasets")
target_compile_definitions(piazzibench PRIVATE
  PIAZZIBENCH_DEFAULT_DATA_DIR="${PIAZZIBENCH_DEFAULT_DATA_DIR}")
# bzlib.h includes windows.h on Windows, whose min and max macros break
# std::numeric_limits<int>::max() and std::min in the sources after it.
if(WIN32)
  target_compile_definitions(piazzibench PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(PIAZZIBENCH_BUILD_APPS)
  add_subdirectory(apps)
endif()

if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

# Compiler warnings are errors on this project's own targets only (never on
# the fetched dependencies), when asked for: CI does, but a user's newer
# compiler should not break their build.
if(PIAZZIBENCH_WARNINGS_AS_ERRORS)
  get_property(piazzibench_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  if(PIAZZIBENCH_BUILD_APPS)
    get_property(apps_targets DIRECTORY apps PROPERTY BUILDSYSTEM_TARGETS)
    list(APPEND piazzibench_targets ${apps_targets})
  endif()
  if(BUILD_TESTING)
    get_property(tests_targets DIRECTORY tests PROPERTY BUILDSYSTEM_TARGETS)
    list(APPEND piazzibench_targets ${tests_targets})
  endif()
  set_target_properties(${piazzibench_targets}
                        PROPERTIES COMPILE_WARNING_AS_ERROR ON)
endif()
