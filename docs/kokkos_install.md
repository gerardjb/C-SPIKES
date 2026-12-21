# Native build and Kokkos prerequisites

Use the [build and release guide](build-and-release.md) for reproducible
Linux x86-64/ARM64 and Windows x86-64 CPU/CUDA wheels and Apple Silicon CPU
wheels. It covers `uv`, the pinned `vcpkg` dependency manifest, CUDA
provisioning, installed-wheel tests, and CI artifacts.

CMake fetches Kokkos 5.2.2 at a fixed commit and builds with C++20; a separate
global Kokkos installation is unnecessary.

The [historical Linux numerical-provider profile](numerical-provider-linux.md)
and [native-core installation notes](native-core-installation.md) still require
the original archive/runtime bundle. Selecting them does not restore the
handoff's older Kokkos version or reproduce its qualified environment. The
production module no longer requires Armadillo, though some optional reference
tests still require its headers.

See [test profiles](../tests/README.md) before choosing additional qualification
tests. Optional training frameworks and GUI operation need their own validation.
