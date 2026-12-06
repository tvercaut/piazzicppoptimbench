#pragma once

// doctest, as every test file includes it: in place of <doctest/doctest.h>,
// so that every translation unit sees the same stringification.
//
// doctest prints a const char* as an address, so CAPTURE(solver) over
// string literals said "solver := 0x61f2551db9a0" and hid which solver
// failed. DOCTEST_CONFIG_TREAT_CHAR_STAR_AS_STRING would print it as text,
// but quotes every C string, the labels of CAPTURE and INFO included
// ("solver := "ceres.lm). This prints a const char* value as plain text and
// leaves the rest as doctest has it.

#include <doctest/doctest.h>

namespace doctest {

template <>
struct StringMaker<const char*> {
  static String convert(const char* value) {
    return value == nullptr ? String("nullptr") : String(value);
  }
};

template <>
struct StringMaker<char*> {
  static String convert(const char* value) {
    return StringMaker<const char*>::convert(value);
  }
};

}  // namespace doctest
