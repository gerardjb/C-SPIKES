# Developer notes

This guide collects source-build, native-dependency, packaging, and testing
references for C-SPIKES contributors. End-user installation and inference guides
live in the [root README](../README.md) and [detailed usage guide](usage-guide.md).

## Source checkout and editable installs

C-SPIKES uses `uv` for Python environment management (`uv.lock`) and
`scikit-build-core` + CMake for the native C++/CUDA extensions (`pgas` and
`oasis`). From a source checkout with the platform compiler prerequisites
installed:

```bash
uv sync
```

This creates `.venv`, prepares the pinned native dependencies via `vcpkg`
(GSL, JsonCpp, serial LP64 OpenBLAS, reference LAPACK, and LLVM OpenMP where
needed), fetches Kokkos 5.2.2 at a fixed commit, and builds an editable CPU
installation. Python edits take effect immediately; after changing C++ or CMake
files, rebuild with:

```bash
uv sync --reinstall-package c-spikes
```

Optional extras can be enabled with `uv sync --extra gui`, `--extra ens2`,
`--extra cascade`, or `--extra all`. Because TensorFlow/CASCADE currently
supports Python 3.11–3.13, pin Python 3.13 (`uv python pin 3.13`) before
syncing `--extra cascade` or `--extra all`.

## Kokkos and native dependencies

- CMake automatically fetches **Kokkos 5.2.2** at a pinned commit and compiles
  with C++20; a separate global Kokkos installation is unnecessary.
- The production native modules do not require Armadillo (some optional
  reference tests still use its headers).
- OASIS builds from checked-in generated C++ (`src/c_spikes/oasis/oasis_methods.cpp`)
  without requiring Cython at build time.

## Building CPU and CUDA wheels locally

Full platform prerequisites, CI workflows, and release publishing are documented
in [build-and-release.md](build-and-release.md). On Linux (x86-64/ARM64) or
Windows x86-64, you can provision the pinned CUDA toolkit and build/test a
portable combined wheel locally:

```bash
uv run --no-sync python scripts/prepare_cuda.py
uv run --no-sync python scripts/build_native.py --backend cuda --cuda-root build/tools/cuda-12.9.1 --cuda-arch PORTABLE --test
```

## Developer reference index

| Topic | Document |
|---|---|
| Platform builds, local wheels & CI publishing | [build-and-release.md](build-and-release.md) |
| Combined CPU/CUDA wheel isolation & smoke tests | [combined-wheels.md](combined-wheels.md) |
| GPU PGAS runtime modes & reproducibility options | [pgas_gpu_options.md](pgas_gpu_options.md) |
| Focused GPU PGAS validation checks | [pgas_gpu_validation.md](pgas_gpu_validation.md) |
| Optional build-time observational diagnostics | [observational-diagnostics.md](observational-diagnostics.md) |
| Pytest & native test profiles | [tests/README.md](../tests/README.md) |
| Historical Linux numerical-provider / native-core profiles | [numerical-provider-linux.md](numerical-provider-linux.md) · [native-core-installation.md](native-core-installation.md) |
