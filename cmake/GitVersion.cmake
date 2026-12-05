# Determine a version string from git describe, falling back to "NOTAVAILABLE"
# if git is not found or no tags/commits exist.
#
# Sets the variable PIAZZIBENCH_GIT_VERSION in the caller's scope.

find_package(Git QUIET)

set(PIAZZIBENCH_GIT_VERSION "NOTAVAILABLE")

if(Git_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} describe --tags --always --dirty
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE _git_describe
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE _git_result)
  if(_git_result EQUAL 0 AND _git_describe)
    set(PIAZZIBENCH_GIT_VERSION "${_git_describe}")
  endif()
endif()

message(STATUS "piazzibench version: ${PIAZZIBENCH_GIT_VERSION}")
