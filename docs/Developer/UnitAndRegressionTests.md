# Unit and Regression Testing

Graphitti has two kinds of automated tests:

- **Unit tests** check individual classes and functions. They are written with [GoogleTest](GoogleTestsTutorial.md) and built into the `tests` executable.
- **Regression tests** run complete simulations and compare their output with known-good output stored in the repository. They catch changes in simulation results that no single unit test would notice.

Both kinds run in two places:

|                  | GitHub CI (automatic)                     | Local machine (manual)                                               |
|:-----------------|:------------------------------------------|:---------------------------------------------------------------------|
| Unit tests       | CPU build                                 | CPU or GPU build                                                     |
| Regression tests | CPU build, compared with `GoodOutput/Cpu` | CPU or GPU build, compared with `GoodOutput/Cpu` or `GoodOutput/Gpu` |

GitHub's runners have no GPU, so GPU code can only be tested locally, on a machine with CUDA and an NVIDIA GPU.

## Running tests in GitHub CI

Two workflows run the tests (details in [GitHub Actions](GHActions.md)):

- **Unit tests** ([`unit-tests.yml`](GHActions.md#unit-tests-unit-testsyml)) build `tests` and run `./tests`.
- **Regression tests** ([`regression-tests.yml`](GHActions.md#regression-tests-regression-testsyml)) build `cgraphitti` and run 10 configurations from `Testing/RegressionTesting/configfiles`. Each output is compared with `GoodOutput/Cpu` by `compare_matrices`, which allows a relative difference of 1e-6.

Both run on pushes to the main branches and on pull requests, but only when the change touches code or test files; see [When the test workflows run](GHActions.md#when-the-test-workflows-run). To re-run them by hand, use the "Run workflow" button on the workflow's Actions page, or:

    gh workflow run unit-tests.yml --ref <branch>
    gh workflow run regression-tests.yml --ref <branch>

## Running tests locally

### Everything at once: `RunTests.sh`

`Testing/RunTests.sh` builds Graphitti, runs the unit tests, and then runs and checks the regression tests. Run it from the `Testing` directory; it builds in `../build`.

    bash RunTests.sh              # CPU build
    bash RunTests.sh -g           # GPU build (requires CUDA)
    bash RunTests.sh -g -a 86     # GPU build for a specific compute capability

On the GPU build, the regression outputs are compared with `GoodOutput/Gpu`.

`RunTests.sh` differs from CI in two ways:

- It compares outputs with `cmp`, which requires the files to be byte-for-byte identical. A local CPU run can report `FAILED` where CI's tolerance-based comparison passes, for example with a different compiler (see [#957]).
- It doesn't stop at the first failure, and its exit status doesn't reflect test results. Read the output.

Replacing it with separate unit and regression test scripts that match CI, without the build step, is [#996].

### Unit tests only

From the `build` directory:

    make tests
    ./tests

`./tests` ignores command-line options, so `--gtest_filter` has no effect. Use GoogleTest's environment variables instead:

    GTEST_FILTER='EventBuffer*' ./tests          # run a subset
    GTEST_ALSO_RUN_DISABLED_TESTS=1 ./tests      # include DISABLED_ tests

To build the unit tests for the GPU, configure with `cmake .. -D ENABLE_CUDA=YES` first. This defines `USE_GPU`, which compiles out tests that use CPU-only code and compiles in the few GPU tests (so far only `DeviceVector`'s device-memory tests). Adding more GPU unit tests is [#995].

### Serialization tests

The serialization tests are separate executables, because each one runs a whole simulation and the simulator's singletons can't be reset between simulations. Neither CI nor `RunTests.sh` runs them. To run them, build `serialFullTest`, `serialFirstHalfTest` and `serialSecondHalfTest`, then run `./run_serial_test.sh` from the `build` directory. They currently link only on Linux, and they compare the structure of the serialized files, not the values (see [#996]).

## Writing unit tests

- **One test file per class**, named `<ClassName>Tests.cpp`, in `Testing/UnitTesting` (`Testing/Utils` for utility classes). Shared fixtures and helpers can go in a header next to the tests that use them.
- **Add each new file** to the `tests` executable's source list near the end of `CMakeLists.txt`. GoogleTest finds only the tests compiled into the executable.
- **Mind the singletons.** `Simulator`, `ParameterManager`, `OperationManager` and `GraphManager` are singletons shared by every test in `tests`. Restore any global state a test changes. If a test must run a whole simulation, give it its own executable (see below).
- **Guard CPU-only code** with `#if !defined(USE_GPU)`, so that `tests` still compiles in a GPU build.
- **Paths are relative to `build`**, where the tests run, for example `../configfiles/test-tiny.xml`.

### Tests that need their own executable

A test that runs a whole simulation, or otherwise leaves the singletons in a state other tests can't recover from, needs its own executable, as the serialization tests have:

1. Add the executable near the end of `CMakeLists.txt`, after the `tests` target. `Testing/RunTests.cpp` provides `main()`, so link `gtest` (not `gtest_main`) and `combinedLib`:

   ```cmake
   add_executable(myNewTest
           Testing/RunTests.cpp
           Testing/UnitTesting/MyNewTest.cpp)
   target_link_libraries(myNewTest gtest combinedLib)
   ```

2. Add the executable's name to `.gitignore`, next to `tests` and `serialFullTest`, so the built binary doesn't show up as an untracked file.
3. Build it with `make myNewTest` and run `./myNewTest` from `build`.

CI doesn't run extra executables on its own. To have CI run it, add it to `unit-tests.yml`.

## Updating the known-good regression output

When a change is meant to alter simulation results, regenerate the affected files and commit them with the change:

1. Run the simulation from `build`, for example `./cgraphitti -c ../Testing/RegressionTesting/configfiles/test-tiny.xml` (`./ggraphitti` for the GPU).
2. Copy `Testing/RegressionTesting/TestOutput/<name>-out.xml` to `Testing/RegressionTesting/GoodOutput/Cpu/` (or `Gpu/`).

The CPU files must match what CI produces. CI is pinned to Ubuntu 24.04 because newer GCC versions change the neural outputs ([#957]). The GPU files can only be regenerated on a GPU machine; [`Testing/README.md`] records how the current ones were made.

---------
[<< Go back to the Graphitti home page](../index.md)

[//]: # (Moving URL links to the bottom of the document for ease of updating - LS)
[//]: # (Links to repo items which exist outside of the docs folder need an absolute link.)

[#957]: <https://github.com/UWB-Biocomputing/Graphitti/issues/957>
[#995]: <https://github.com/UWB-Biocomputing/Graphitti/issues/995>
[#996]: <https://github.com/UWB-Biocomputing/Graphitti/issues/996>
[`Testing/README.md`]: <https://github.com/UWB-Biocomputing/Graphitti/blob/master/Testing/README.md>
