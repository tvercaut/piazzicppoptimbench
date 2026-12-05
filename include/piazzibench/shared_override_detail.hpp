#pragma once

// A setting overridden for as long as any of several overlapping scopes,
// on any threads, needs it: how the Ceres adapter keeps glog quiet during a
// solve (src/ceres_solver.cpp).

#include <mutex>

namespace piazzibench::detail {

// The state shared by the overrides of one setting.
struct SharedOverrideState {
  std::mutex mutex;
  int depth = 0;  // overrides alive
  int saved = 0;  // the value found by the first
};

// Sets `setting` to `value` while it lives, and when the last of the
// overrides that share `state` ends, whatever the order in which they end,
// restores the value that the first one found. A plain save and restore
// would let a scope that ends first restore the setting under another one
// still running, or a scope that started second restore the first one's
// override for good.
//
// Overrides that overlap should set the same value. Code that reads or
// writes `setting` without going through `state` (glog reading its flag)
// is not synchronised by it.
class SharedOverride {
 public:
  SharedOverride(int& setting, int value, SharedOverrideState& state)
      : m_setting(&setting), m_state(&state) {
    const std::lock_guard lock(m_state->mutex);
    if (m_state->depth++ == 0) {
      m_state->saved = *m_setting;
    }
    *m_setting = value;
  }

  ~SharedOverride() {
    const std::lock_guard lock(m_state->mutex);
    if (--m_state->depth == 0) {
      *m_setting = m_state->saved;
    }
  }

  SharedOverride(const SharedOverride&) = delete;
  SharedOverride(SharedOverride&&) = delete;
  SharedOverride& operator=(const SharedOverride&) = delete;
  SharedOverride& operator=(SharedOverride&&) = delete;

 private:
  int* m_setting;
  SharedOverrideState* m_state;
};

}  // namespace piazzibench::detail
