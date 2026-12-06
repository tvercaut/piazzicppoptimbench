# Download the BAL problem files of `piazzibench` (bal.*) into
# data/downloads/bal/, as torch-piazzi names them, skipping those already
# there:
#
#   cmake -P scripts/download_bal.cmake
#   cmake -DPROBLEMS="ladybug_49;trafalgar_21" -P scripts/download_bal.cmake
#   cmake -DDATA_DIR=/some/folder -P scripts/download_bal.cmake
#
# PROBLEMS defaults to every problem; DATA_DIR to $ENV{PIAZZIBENCH_DATA_DIR}
# if it is set, otherwise data/downloads/ of this repository (where
# piazzibench reads them by default, see data/README.md). The files stay
# compressed: piazzibench reads them with libbz2.
#
# The list is that of src/bal.cpp (bal_entries), which is torch-piazzi's
# PROBLEMS in src/piazzi/benchmark/_bal.py: keep them in step.

cmake_minimum_required(VERSION 3.28)

# name -> family/cameras/points
set(_bal_problems
  "ladybug_49 ladybug 49 7776"
  "ladybug_73 ladybug 73 11032"
  "trafalgar_21 trafalgar 21 11315"
  "trafalgar_50 trafalgar 50 20431"
  "dubrovnik_16 dubrovnik 16 22106"
  "dubrovnik_88 dubrovnik 88 64298"
  "ladybug_138 ladybug 138 19878"
  "venice_52 venice 52 64053")

if(NOT DEFINED DATA_DIR)
  if(DEFINED ENV{PIAZZIBENCH_DATA_DIR} AND NOT "$ENV{PIAZZIBENCH_DATA_DIR}" STREQUAL "")
    set(DATA_DIR "$ENV{PIAZZIBENCH_DATA_DIR}")
  else()
    get_filename_component(DATA_DIR
      "${CMAKE_CURRENT_LIST_DIR}/../data/downloads" ABSOLUTE)
  endif()
endif()

set(_known)
foreach(_entry IN LISTS _bal_problems)
  string(REPLACE " " ";" _fields "${_entry}")
  list(GET _fields 0 _name)
  list(APPEND _known ${_name})
endforeach()
if(NOT DEFINED PROBLEMS)
  set(PROBLEMS ${_known})
endif()
foreach(_name IN LISTS PROBLEMS)
  if(NOT _name IN_LIST _known)
    message(FATAL_ERROR "Unknown BAL problem '${_name}' (known: ${_known})")
  endif()
endforeach()

foreach(_entry IN LISTS _bal_problems)
  string(REPLACE " " ";" _fields "${_entry}")
  list(GET _fields 0 _name)
  list(GET _fields 1 _family)
  list(GET _fields 2 _cameras)
  list(GET _fields 3 _points)
  if(NOT _name IN_LIST PROBLEMS)
    continue()
  endif()
  set(_file "problem-${_cameras}-${_points}-pre.txt.bz2")
  set(_path "${DATA_DIR}/bal/${_file}")
  if(EXISTS "${_path}")
    file(READ "${_path}" _magic LIMIT 3 HEX)
    if(_magic STREQUAL "425a68")  # "BZh"
      message(STATUS "bal.${_name}: ${_path} is there")
      continue()
    endif()
  endif()
  set(_url "https://grail.cs.washington.edu/projects/bal/data/${_family}/${_file}")
  message(STATUS "bal.${_name}: downloading ${_url}")
  # Into a partial file first, so that an interrupted download never passes
  # for the file.
  file(DOWNLOAD "${_url}" "${_path}.part" STATUS _status TLS_VERIFY ON)
  list(GET _status 0 _code)
  if(NOT _code EQUAL 0)
    file(REMOVE "${_path}.part")
    message(FATAL_ERROR "Cannot download ${_url}: ${_status}")
  endif()
  file(READ "${_path}.part" _magic LIMIT 3 HEX)
  if(NOT _magic STREQUAL "425a68")
    file(REMOVE "${_path}.part")
    message(FATAL_ERROR "${_url} is not a bzip2 file")
  endif()
  file(RENAME "${_path}.part" "${_path}")
endforeach()
