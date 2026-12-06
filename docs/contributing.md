# Contributing

[AGENTS.md](../AGENTS.md) holds the expectations for every change, by people and AI agents alike. In short:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
ctest --test-dir build --output-on-failure
cpplint --recursive include src apps tests
```

## Dependencies

`cmake/Dependencies.cmake` looks for each dependency with `find_package` and fetches a pinned release when it is missing:

| Dependency | Used by | Prebuilt (Homebrew / apt) | Conan Center | Fetched |
|---|---|---|---|---|
| Ceres Solver 2.2 (and Eigen) | library | `ceres-solver` (with `tbb`) / `libceres-dev` | `ceres-solver/2.2.0` (Eigen `3.4.0`), minimal | `2.2.0` (Eigen `3.4.1`), minimal: miniglog, no SuiteSparse |
| bzip2 | library (reading the BAL files) | in the macOS SDK / `libbz2-dev` | `bzip2/1.0.8` | `1.0.8` sources, built as a static library by `cmake/Dependencies.cmake` (the release has no CMake build) |
| nlohmann/json 3.11+ | library | `nlohmann-json` / `nlohmann-json3-dev` | `nlohmann_json/3.12.0` | `v3.12.0` |
| CLI11 2.4+ | CLI | `cli11` / `libcli11-dev` | `cli11/2.7.2` | `v2.7.2` |
| spdlog 1.13+ | CLI | `spdlog` / none: Ubuntu 24.04's `libspdlog-dev` is 1.12, which clang rejects in C++23, so it is fetched | `spdlog/1.17.0` | `v1.17.0` |
| doctest 2.4+ | tests | `doctest` / `doctest-dev` | `doctest/2.5.3` | `v2.5.3` |
| Ipopt 3.11+ (optional, `PIAZZIBENCH_WITH_IPOPT`) | library | `ipopt` / `coinor-libipopt-dev` (with `pkg-config`) | none | never built; with Visual Studio and `ON`, the official binaries of release `3.14.20` (`-md` and, for Debug, `-mdd`) |

With Conan, `conanfile.txt` provides every dependency (see the README): `conan install` writes CMake package files and presets into `build-conan/`, and the same `find_package` calls pick them up, so `CMakeLists.txt` has no Conan-specific code. Conan Center has prebuilt Ceres binaries for a few compilers only (gcc 13, Apple clang 17, Visual Studio 2022), made against a given revision of the Eigen recipe, which `conanfile.txt` pins; with another compiler `--build=missing` builds Ceres from source once and caches it in `~/.conan2`. Homebrew's `ceres-solver` links `libtbb` without depending on it, so install `tbb` with it. Keep the versions in `conanfile.txt` in step with the pinned releases of `cmake/Dependencies.cmake`.

To check the fallback of an installed dependency, disable its lookup, for example `cmake -B build-fetch -DCMAKE_DISABLE_FIND_PACKAGE_Ceres=ON`. The user package registry (`~/.cmake/packages`) is ignored, so that the build tree of another project is never taken for an install.

clang-tidy runs during the build when CMake finds it (or with `-DCLANG_TIDY_EXE=...`), with warnings as errors; AddressSanitizer is enabled with `-DUSE_ASAN=ON`. Ubuntu's Ipopt links the MPI build of MUMPS (OpenMPI, UCX), and a test binary linked with it crashes on start-up under ASan, so CI runs ASan without Ipopt (`-DPIAZZIBENCH_WITH_IPOPT=OFF`).

## Continuous integration

`cmake.yml` builds and tests once per OS, always against prebuilt dependencies: Ubuntu with apt packages, clang-tidy and AddressSanitizer (as the `@claude` bot does), macOS with Homebrew, and Windows (Visual Studio 2022) with Conan. The FetchContent fallbacks are not run in CI; check them locally as above when you change `cmake/Dependencies.cmake`. `lint.yml` runs cpplint. Dependabot keeps the GitHub Actions up to date.

## The @claude bot

Maintainers can mention `@claude` in an issue, a PR comment or a review, and Claude Code works on it in GitHub Actions (`.github/workflows/claude.yml`, adapted from [torch-piazzi](https://github.com/cai4cai/torch-piazzi)), following `AGENTS.md`. From an issue it pushes a `claude/...` branch and opens a draft PR; on a PR it commits to the PR's branch. Only the maintainers listed in the workflow can start it (currently tvercaut), and PRs from forks are skipped (the bot says so in a comment and the run fails, instead of ending green). On a PR that the bot itself opened (author `claude[bot]`, a `claude/...` branch of this repository) it may build and run the tests, so that it can act on review comments; on a PR from any other bot, such as Dependabot, the action denies every command that runs code from the checkout (`restrict_untrusted_prs`).

A repository admin installs the [Claude GitHub App](https://github.com/apps/claude) once. Each maintainer who wants to use the bot runs `claude setup-token` signed in to their own Claude account and stores the token as a repository Actions secret named `CLAUDE_CODE_OAUTH_TOKEN_<id>`, where `<id>` is their numeric GitHub user id (`gh api users/<login> --jq .id`). To add a maintainer, add their login to the list in the job's `if` and to this paragraph.

Claude usage counts against the requester's subscription. Without a configured token the workflow stops before Claude starts. To request work on an existing issue, write a new `@claude` comment. Rotate your secret when the token expires; to opt out, remove the secret and revoke the token.

Put `haiku`, `sonnet` or `opus` right after the first mention to choose Claude Haiku 5.5, Sonnet 5.5 or Opus 5.5 for that task, for example `@claude opus port the MGH problems`. Without a keyword the bot uses Sonnet 5.5. Quoted lines (starting with `>`) and fenced code blocks are ignored.

The bot runs on a single-use GitHub Actions VM with the prebuilt dependencies installed and `build/` configured. It may run `cmake`, `ctest`, `cpplint` and the built `piazzibench`, read-only `git` (with `fetch`, `ls-remote` and `branch`), and `gh` to open, read, edit and comment on PRs and to read issues, but not to merge, close or approve one. Its edit tool may change `include/`, `src/`, `apps/`, `tests/`, `cmake/`, `docs/`, `scripts/`, `CMakeLists.txt`, `README.md`, `data/README.md` and the git-ignored `local_sandbox/`. That list is not a limit: a build runs any code it compiles. The sandbox, the protected `main`, the code-owner review of `.github/` and `AGENTS.md`, and the fact that the GitHub App cannot push workflow files are what limit it. The commands run in a sandbox with the tokens removed from their environment (best effort), and can reach only GitHub, GitLab (Eigen) and the BAL data host; `WebFetch` may read the documentation of Ceres, CMake, cppreference, the C++ Core Guidelines, Eigen, CLI11, nlohmann/json, torch-piazzi and GitHub. `WebSearch` is disabled. The bot reads everything in the thread it is started on: do not start it on a thread with text from outsiders that you have not read.
