// detail::SharedOverride, which keeps glog quiet during Ceres solves.

#include <memory>
#include <thread>
#include <vector>


#include "piazzibench_doctest.hpp"  // NOLINT(build/include_subdir)
#include "piazzibench/shared_override_detail.hpp"

using piazzibench::detail::SharedOverride;
using piazzibench::detail::SharedOverrideState;

TEST_CASE("an override restores the setting when it ends") {
  int level = 0;
  SharedOverrideState state;
  {
    const SharedOverride quiet(level, 3, state);
    CHECK(level == 3);
  }
  CHECK(level == 0);
}

TEST_CASE("overlapping overrides restore the setting when the last ends") {
  // Two solves on two threads: the first ends while the second still runs.
  // A plain save and restore would give 0 to the second while it runs, then
  // 3 (the first one's override) for good once both have ended.
  int level = 0;
  SharedOverrideState state;
  auto first = std::make_unique<SharedOverride>(level, 3, state);
  auto second = std::make_unique<SharedOverride>(level, 3, state);
  first.reset();
  CHECK(level == 3);
  second.reset();
  CHECK(level == 0);
}

TEST_CASE("overrides on many threads leave the setting as they found it") {
  int level = 1;
  SharedOverrideState state;
  constexpr int n_threads = 8;
  std::vector<std::thread> threads;
  threads.reserve(n_threads);
  for (int t = 0; t < n_threads; ++t) {
    threads.emplace_back([&level, &state] {
      for (int i = 0; i < 1000; ++i) {
        const SharedOverride quiet(level, 3, state);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  CHECK(level == 1);
  CHECK(state.depth == 0);
}
