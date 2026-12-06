# Third-party dependencies.
#
# Every dependency follows the same pattern as emdgrid: use a prebuilt install
# when find_package locates one (Homebrew, apt, conda, vcpkg, or a directory on
# CMAKE_PREFIX_PATH), and fetch and build a pinned release otherwise, so that a
# plain `cmake -B build` works on a fresh machine. To force the source build of
# a dependency that is installed, pass -DCMAKE_DISABLE_FIND_PACKAGE_<Name>=ON
# (for example -DCMAKE_DISABLE_FIND_PACKAGE_Ceres=ON; not Eigen3, which the
# Ceres source build itself requires).
#
# Fetched targets are marked SYSTEM and excluded from clang-tidy so that their
# warnings do not fail this project's build.

include(FetchContent)

# Ignore CMake's user package registry (~/.cmake/packages), where the build
# tree of an unrelated project can register itself and then be picked up as a
# "prebuilt" dependency.
set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)

# Mark an imported or fetched target as third-party code.
function(piazzibench_mark_third_party target)
  if(NOT TARGET ${target})
    return()
  endif()
  get_target_property(_aliased ${target} ALIASED_TARGET)
  if(_aliased)
    set(target ${_aliased})
  endif()
  get_target_property(_imported ${target} IMPORTED)
  if(NOT _imported)
    set_target_properties(${target} PROPERTIES SYSTEM TRUE CXX_CLANG_TIDY "")
  endif()
endfunction()

# --- nlohmann/json -----------------------------------------------------------
find_package(nlohmann_json 3.11 QUIET)
if(nlohmann_json_FOUND)
  message(STATUS "Found nlohmann_json: ${nlohmann_json_DIR}")
else()
  message(STATUS "Could NOT find nlohmann_json: Fetching it")
  FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
    URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM
  )
  FetchContent_MakeAvailable(nlohmann_json)
endif()

# --- Ceres Solver (and Eigen) ------------------------------------------------
find_package(Ceres 2.2 QUIET)
if(Ceres_FOUND)
  message(STATUS "Found Ceres ${Ceres_VERSION}: ${Ceres_DIR}")
else()
  message(STATUS "Could NOT find Ceres: Building it (this takes a while)")
  # Eigen declares BUILD_TESTING with cmake_dependent_option, which overwrites
  # the cache entry (INTERNAL, OFF) when Eigen is not the top-level project.
  set(_piazzibench_build_testing ${BUILD_TESTING})
  block()
    # Fetched projects that declare an old cmake_minimum_required must still
    # honour the cache options set here.
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    set(BUILD_TESTING OFF)

    find_package(Eigen3 3.3 QUIET NO_MODULE)
    if(NOT Eigen3_FOUND)
      message(STATUS "Could NOT find Eigen3: Fetching it")
      set(EIGEN_BUILD_DOC OFF)
      set(EIGEN_BUILD_PKGCONFIG OFF)
      set(EIGEN_BUILD_TESTING OFF)
      set(EIGEN_BUILD_BLAS OFF)
      set(EIGEN_BUILD_LAPACK OFF)
      set(EIGEN_BUILD_DEMOS OFF)
      # Ceres' install(EXPORT) needs Eigen's target in an export set, which
      # Eigen only declares with its CMake package on. Eigen would then also
      # register its build tree in ~/.cmake/packages, unless told not to.
      set(EIGEN_BUILD_CMAKE_PACKAGE ON)
      set(CMAKE_EXPORT_PACKAGE_REGISTRY OFF)
      set(_eigen_version 3.4.1)
      FetchContent_Declare(
        Eigen3
        URL https://gitlab.com/libeigen/eigen/-/archive/${_eigen_version}/eigen-${_eigen_version}.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        SYSTEM
        # Lets Ceres' own find_package(Eigen3) see the fetched copy.
        OVERRIDE_FIND_PACKAGE
      )
      FetchContent_MakeAvailable(Eigen3)
      # The redirect config that OVERRIDE_FIND_PACKAGE writes sets no version,
      # and Ceres checks Eigen3_VERSION.
      file(WRITE "${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}/eigen3-extra.cmake"
           "set(Eigen3_VERSION ${_eigen_version})\n")
    endif()

    # A minimal Ceres: no glog/gflags (miniglog instead), no SuiteSparse or
    # CUDA. Eigen's sparse solvers cover sparse problems such as BAL; install
    # a prebuilt Ceres to benchmark with SuiteSparse/CHOLMOD.
    set(MINIGLOG ON)
    set(GFLAGS OFF)
    set(SUITESPARSE OFF)
    set(EIGENSPARSE ON)
    set(USE_CUDA OFF)
    set(BUILD_EXAMPLES OFF)
    set(BUILD_BENCHMARKS OFF)
    set(BUILD_DOCUMENTATION OFF)
    set(PROVIDE_UNINSTALL_TARGET OFF)
    set(EXPORT_BUILD_DIR OFF)
    FetchContent_Declare(
      Ceres
      GIT_REPOSITORY https://github.com/ceres-solver/ceres-solver.git
      GIT_TAG 2.2.0
      GIT_SHALLOW TRUE
      SYSTEM
    )
    FetchContent_MakeAvailable(Ceres)
  endblock()
  set(BUILD_TESTING ${_piazzibench_build_testing} CACHE BOOL
      "Build the testing tree." FORCE)
  if(NOT TARGET Ceres::ceres)
    add_library(Ceres::ceres ALIAS ceres)
  endif()
endif()
piazzibench_mark_third_party(Ceres::ceres)

# --- bzip2 -------------------------------------------------------------------
# For the BAL files, which BAL distributes compressed with bzip2 (and CMake
# cannot decompress: file(ARCHIVE_EXTRACT) only takes archives, not a bare
# .bz2 stream). Prebuilt in the macOS SDK, apt (libbz2-dev) and Conan; the
# fallback builds the library from the release's sources, which have no
# CMake build of their own.
find_package(BZip2 QUIET)
if(BZip2_FOUND)
  message(STATUS "Found BZip2: ${BZIP2_LIBRARIES}")
else()
  message(STATUS "Could NOT find BZip2: Fetching it")
  enable_language(C)
  FetchContent_Declare(
    bzip2
    URL https://sourceware.org/pub/bzip2/bzip2-1.0.8.tar.gz
    URL_HASH SHA256=ab5a03176ee106d3f0fa90e381da478ddae405918153cca248e682cd0c4a2269
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM
  )
  FetchContent_MakeAvailable(bzip2)
  add_library(piazzibench_bz2 STATIC
    ${bzip2_SOURCE_DIR}/blocksort.c
    ${bzip2_SOURCE_DIR}/bzlib.c
    ${bzip2_SOURCE_DIR}/compress.c
    ${bzip2_SOURCE_DIR}/crctable.c
    ${bzip2_SOURCE_DIR}/decompress.c
    ${bzip2_SOURCE_DIR}/huffman.c
    ${bzip2_SOURCE_DIR}/randtable.c)
  target_include_directories(piazzibench_bz2 SYSTEM PUBLIC ${bzip2_SOURCE_DIR})
  set_target_properties(piazzibench_bz2 PROPERTIES
    C_CLANG_TIDY "" C_INCLUDE_WHAT_YOU_USE "")
  add_library(BZip2::BZip2 ALIAS piazzibench_bz2)
endif()

# --- Ipopt (optional) --------------------------------------------------------
# Prebuilt only: building Ipopt needs autotools, a Fortran compiler (for the
# MUMPS linear solver) and BLAS/LAPACK, which is not worth doing here. It is
# found with pkg-config (Homebrew, apt, conda). AUTO uses it when found and
# skips the ipopt.* solvers otherwise, without downloading anything; ON fails
# when it is missing, except with Visual Studio, where ON downloads the
# official Windows binaries of the Ipopt release instead.
set(PIAZZIBENCH_WITH_IPOPT AUTO CACHE STRING
    "Ipopt back end: AUTO (use an installed Ipopt if found), ON (required; \
downloaded with Visual Studio) or OFF")
set_property(CACHE PIAZZIBENCH_WITH_IPOPT PROPERTY STRINGS AUTO ON OFF)
set(PIAZZIBENCH_HAS_IPOPT OFF)
if(NOT PIAZZIBENCH_WITH_IPOPT STREQUAL "OFF")
  # 3.11 is what Ubuntu 24.04 ships (26.04 has 3.14); the adapter uses
  # nothing newer.
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(IPOPT QUIET IMPORTED_TARGET ipopt>=3.11)
  endif()
  if(IPOPT_FOUND)
    message(STATUS "Found Ipopt ${IPOPT_VERSION} (pkg-config)")
    add_library(piazzibench_ipopt INTERFACE IMPORTED)
    target_link_libraries(piazzibench_ipopt INTERFACE PkgConfig::IPOPT)
    set(PIAZZIBENCH_HAS_IPOPT ON)
  elseif(PIAZZIBENCH_WITH_IPOPT STREQUAL "ON" AND MSVC
         AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    # Built with Visual Studio 2022, with MUMPS and the Intel runtime
    # libraries it needs as DLLs, once with the release C++ runtime (/MD) and
    # once with the debug one (/MDd). The adapter passes std::string to Ipopt,
    # whose layout differs between the two, so a Debug build must link the
    # /MDd binaries and every other configuration the /MD ones.
    message(STATUS "Could NOT find Ipopt: Fetching the prebuilt Windows "
                   "binaries")
    set(_ipopt_release 3.14.20)
    set(_ipopt_url https://github.com/coin-or/Ipopt/releases/download/releases%2F${_ipopt_release}/Ipopt-${_ipopt_release}-win64-msvs2022)
    FetchContent_Declare(
      ipopt_win64
      URL ${_ipopt_url}-md.zip
      URL_HASH SHA256=1fd1de97d3e8e48c298f6ccf5ac91cbfc417b42c61262c08d193fd14117e9098
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_Declare(
      ipopt_win64_debug
      URL ${_ipopt_url}-mdd.zip
      URL_HASH SHA256=fa11167933d96c122fb07cd148ae4f32fea3b36a9a111eac2c4a327b9b8d8088
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    # No CMakeLists.txt inside: this only downloads and unpacks them.
    FetchContent_MakeAvailable(ipopt_win64 ipopt_win64_debug)
    add_library(piazzibench_ipopt SHARED IMPORTED)
    set_target_properties(piazzibench_ipopt PROPERTIES
      IMPORTED_LOCATION "${ipopt_win64_SOURCE_DIR}/bin/ipopt-3.dll"
      IMPORTED_IMPLIB "${ipopt_win64_SOURCE_DIR}/lib/ipopt.dll.lib"
      IMPORTED_LOCATION_DEBUG "${ipopt_win64_debug_SOURCE_DIR}/bin/ipopt-3.dll"
      IMPORTED_IMPLIB_DEBUG "${ipopt_win64_debug_SOURCE_DIR}/lib/ipopt.dll.lib"
      INTERFACE_INCLUDE_DIRECTORIES "${ipopt_win64_SOURCE_DIR}/include/coin-or")
    # Every DLL that ipopt-3.dll loads, for piazzibench_copy_ipopt_dlls.
    file(GLOB PIAZZIBENCH_IPOPT_DLLS "${ipopt_win64_SOURCE_DIR}/bin/*.dll")
    file(GLOB PIAZZIBENCH_IPOPT_DLLS_DEBUG
         "${ipopt_win64_debug_SOURCE_DIR}/bin/*.dll")
    set(PIAZZIBENCH_HAS_IPOPT ON)
  elseif(PIAZZIBENCH_WITH_IPOPT STREQUAL "ON")
    message(FATAL_ERROR "PIAZZIBENCH_WITH_IPOPT is ON but no prebuilt Ipopt "
                        "3.11 or later was found by pkg-config (see README)")
  else()
    message(STATUS "Could NOT find Ipopt: The ipopt.* solvers are skipped")
  endif()
endif()

# Copy the DLLs of the fetched Windows Ipopt next to `target`, those of the
# configuration being built, so that it runs (and doctest can list its tests)
# without changing PATH. Elsewhere, Ipopt is found through the usual library
# search path or rpath and this does nothing.
function(piazzibench_copy_ipopt_dlls target)
  if(PIAZZIBENCH_IPOPT_DLLS)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "$<$<CONFIG:Debug>:${PIAZZIBENCH_IPOPT_DLLS_DEBUG}>"
              "$<$<NOT:$<CONFIG:Debug>>:${PIAZZIBENCH_IPOPT_DLLS}>"
              $<TARGET_FILE_DIR:${target}>
      COMMAND_EXPAND_LISTS
      VERBATIM)
  endif()
endfunction()

# --- CLI11, spdlog (command-line applications only) --------------------------
if(PIAZZIBENCH_BUILD_APPS)
  find_package(CLI11 2.4 QUIET)
  if(CLI11_FOUND)
    message(STATUS "Found CLI11: ${CLI11_DIR}")
  else()
    message(STATUS "Could NOT find CLI11: Fetching it")
    FetchContent_Declare(
      cli11_proj
      GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
      GIT_TAG v2.7.2
      GIT_SHALLOW TRUE
      SYSTEM
    )
    FetchContent_MakeAvailable(cli11_proj)
  endif()

  # 1.13 is the first release on fmt 10. Older ones (Ubuntu 24.04 has 1.12 on
  # fmt 9) fail to compile with clang in C++23, clang-tidy included: fmt 9's
  # compile-time format strings are rejected as not constant expressions.
  find_package(spdlog 1.13 QUIET)
  if(spdlog_FOUND)
    message(STATUS "Found spdlog: ${spdlog_DIR}")
  else()
    message(STATUS "Could NOT find spdlog: Fetching it")
    FetchContent_Declare(
      spdlog
      GIT_REPOSITORY https://github.com/gabime/spdlog.git
      GIT_TAG v1.17.0
      GIT_SHALLOW TRUE
      SYSTEM
    )
    FetchContent_MakeAvailable(spdlog)
  endif()
  piazzibench_mark_third_party(spdlog)
endif()

# --- doctest (tests only) ----------------------------------------------------
if(BUILD_TESTING)
  find_package(doctest 2.4 QUIET)
  if(doctest_FOUND)
    message(STATUS "Found doctest: ${doctest_DIR}")
  else()
    message(STATUS "Could NOT find doctest: Fetching it")
    FetchContent_Declare(
      doctest
      GIT_REPOSITORY https://github.com/doctest/doctest.git
      GIT_TAG v2.5.3
      GIT_SHALLOW TRUE
      SYSTEM
    )
    FetchContent_MakeAvailable(doctest)
  endif()
endif()
