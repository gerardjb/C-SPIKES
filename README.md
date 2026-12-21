# C-SPIKES

C-SPIKES provides calcium-imaging spike inference with biophysical particle Gibbs
sampling (**BiophysSMC / PGAS**), synthetic-data generation and supervised-model
training (**BiophysML**), and adapters for ENS2, CASCADE and OASIS. It includes a
Python API, command-line tools and a desktop GUI.

The Python distribution is named `c-spikes`; its import package is `c_spikes`
(`import c_spikes`), located in `src/c_spikes/`. C-SPIKES remains the project name.

## System requirements and installation

The release wheels target CPython 3.11–3.14 on **Linux x86-64/ARM64 and Windows x86-64**
(CPU OpenMP + CUDA) and **Apple Silicon macOS 14 or newer** (CPU OpenMP).
Linux wheels require glibc 2.28 or newer. ARM CUDA targets SBSA servers such as
Grace Hopper/Blackwell; Jetson is not covered, and ARM GPU runtime testing is pending.
Every wheel includes CPU OASIS. CPU execution needs no NVIDIA driver; CUDA
execution needs a compatible driver but no system CUDA toolkit.
Intel Macs and Windows ARM64 are not yet supported.

Once a release containing this packaging is published to PyPI:

```text
uv pip install c-spikes
```

For a consumer uv project, use `uv add c-spikes`, then `uv sync` as usual.
Run `c-spikes --help` in the installed environment, or `uv run c-spikes --help`
in a uv project, to see the batch inference options.
No extra index or CUDA-specific version suffix is needed. See the
[build and release guide](https://github.com/gerardjb/C-SPIKES/blob/main/docs/build-and-release.md) for driver requirements,
CI and tag-triggered publishing, and the
[combined backend design](https://github.com/gerardjb/C-SPIKES/blob/main/docs/combined-wheels.md) for runtime isolation and tests.

From a complete source checkout with the native compiler prerequisites installed:

```text
uv sync
```

This creates `.venv`, prepares the pinned native dependencies, and builds an
editable CPU installation. The checkout defaults to Python 3.14. Python edits
are available immediately; after changing C++ or CMake files, run
`uv sync --reinstall-package c-spikes` to rebuild. Run commands with `uv run`.

On Apple Silicon, install Xcode command-line tools and `brew install gcc@14 pkgconf`
before `uv sync`. The native OpenMP runtime and numerical libraries are built
automatically. Published wheels bundle the required runtimes and do not need Homebrew.

On Linux (x86-64/ARM64) or Windows x86-64, to build and test a CUDA wheel locally, provision the pinned toolkit and use
the portable GPU profile (including the RTX 2080 Ti):

```text
uv run --no-sync python scripts/prepare_cuda.py
uv run --no-sync python scripts/build_native.py --backend cuda --cuda-root build/tools/cuda-12.9.1 --cuda-arch PORTABLE --test
```

Install the repaired wheel produced under `dist/` when distributing a build.
CUDA 12.9 wheels contain native GPU code for Turing, Ampere, Ada, Hopper and
Blackwell, plus PTX for forward compatibility. Runtime checks cover the RTX 2080 Ti.
See the guide for the exact artifacts tested and remaining validation limits.

GUI, ENS2 and CASCADE framework requirements are optional extras: use
`uv sync --extra gui`, `--extra ens2`, `--extra cascade`, or `--extra all`.
For TensorFlow/CASCADE, select Python 3.13 with `uv python pin 3.13`, then run
`uv sync --extra cascade` (or `uv sync --extra all`). Core wheel tests do not establish full GUI or
training compatibility. OASIS builds from checked-in generated C++ without Cython.
TensorFlow/CASCADE currently requires Python 3.11–3.13; core PGAS/OASIS builds do
not install TensorFlow or PyTorch and also support Python 3.14.

GPU PGAS is the intended inference/performance path. CPU PGAS is available for
small smoke checks; do not assume it is a practical substitute for long GPU runs.
The lazy `pgas_bound` shim defaults to CPU. Set `C_SPIKES_PGAS_BACKEND=cuda`
to select GPU for an inference command, or use the native API explicitly:

```python
from c_spikes.pgas import get_backend

cpu = get_backend("cpu")
gpu = get_backend("cuda")  # Linux/Windows: requires a working NVIDIA GPU and compatible driver.
# Use cpu.Analyzer(...) or gpu.Analyzer(...); existing objects keep their backend.
```

The [historical Linux provider](https://github.com/gerardjb/C-SPIKES/blob/main/docs/numerical-provider-linux.md) and
[native-core installation](https://github.com/gerardjb/C-SPIKES/blob/main/docs/native-core-installation.md) still require the
original hash-qualified dependency bundle. Selecting them does not restore the
handoff's older Kokkos version. The new provider and Kokkos upgrade need separate
scientific acceptance; passing build and regression checks does not establish
reproduction of the handoff's exact numerical references.

## Demo with supplied data

After installation, the existing comparison script can run **OASIS only** on the
first epoch of a supplied recording without loading pretrained ML models:

```bash
python scripts/demo_compare_methods.py \
  --dataset sample_data/janelia_8f/excitatory/jGCaMP8f_ANM471993_cell01.mat \
  --epoch-start 0 --epoch-stop 1 \
  --run-oasis --skip-pgas --skip-ens2 --skip-cascade --no-cache
```

The script prints `Methods run: ['oasis']` and correlations when ground-truth spikes
are present. Add `--plot` for an interactive fluorescence/ground-truth/inference
overlay. With `--no-cache`, this example does not create a method cache; omitting
it enables caching. OASIS's default output is continuous nonnegative event amplitude,
not a calibrated spike probability or count; optional binary event support uses
an explicit threshold.

The command and sample path are present in this source. A fresh end-to-end runtime
and numerical reference output for this exact demo command have not yet been
recorded; no completion-time promise is made. This demonstration is separate from
GPU PGAS inference and full BiophysML training. See [detailed workflows](https://github.com/gerardjb/C-SPIKES/blob/main/docs/usage-guide.md)
for those entrypoints and required inputs.

## Use with your own data

Input requirements differ by entrypoint:

| Path | Input contract |
|---|---|
| Batch CLI and comparison demo | MATLAB files read by `scipy.io.loadmat`, with numeric `time_stamps` and `dff` arrays shaped `(trials, samples)`, and an `ap_times` key. Times are in seconds. Use an empty `ap_times` array when ground truth is unavailable. |
| Desktop GUI | `time_stamps` and `dff`, with optional `ap_times`; supports epoch extraction and a separate h5py fallback for MATLAB v7.3. This is not a general-purpose HDF5 importer. |
| External prediction import | `.mat` or `.npz` containing timestamps and predicted `spike_prob`, with configurable key names; imports predictions into the cache/evaluation layout rather than raw arbitrary imaging formats. |

Nonfinite time/fluorescence pairs are filtered by the workflow. Prepare aligned
arrays and check sampling/model requirements: OASIS requires regular within-trial
sampling, and PGAS requires appropriate indicator and cell/noise parameters.
Providing correctly named arrays does not establish scientific suitability.

For example, export a compatible batch input:

```python
import numpy as np
from scipy.io import savemat

savemat("my_recording.mat", {
    "time_stamps": time_stamps,  # trials x samples, seconds
    "dff": dff,                  # same shape
    "ap_times": np.asarray(ap_times),  # spike times in seconds, or an empty array
})
```

Inspect GUI inputs with `python scripts/validate_gui_mat.py --data-dir /path/to/data --deep`.
With the `gui` extra installed, launch the desktop interface with
`c-spikes-gui` (or `uv run --extra gui c-spikes-gui` from this checkout);
use its Edge Selection tab to choose windows.
The GUI uses packaged PGAS parameters, or project-specific files discovered
through the checkout or `C_SPIKES_PROJECT_ROOT`.

The batch CLI and synthetic-generation API also load their default GCaMP
parameters from the installed package. Override them with `--pgas-constants` /
`--pgas-gparam` on the CLI or the corresponding Python arguments for your sensor.
Input recordings, pretrained models, and output directories are user-managed;
they are not supplied by these parameter defaults.

| Task | Entry point / guide |
|---|---|
| Batch inference and evaluation | `c-spikes --help` or `python -m c_spikes.cli.run --help`; [detailed workflows](https://github.com/gerardjb/C-SPIKES/blob/main/docs/usage-guide.md) |
| Programmatic inference | [workflow.py](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/inference/workflow.py), [configuration/results](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/inference/types.py) |
| GPU modes and reproducibility | [GPU PGAS options](https://github.com/gerardjb/C-SPIKES/blob/main/docs/pgas_gpu_options.md), [validation limits](https://github.com/gerardjb/C-SPIKES/blob/main/docs/pgas_gpu_validation.md) |
| Synthetic generation and model training | [BiophysML pipeline](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/biophys_ml/pipeline.py), `scripts/demo_pgas_to_ens2.py`, `scripts/pgas_to_ens2.py`, `scripts/pgas_to_cascade.py`; [examples](https://github.com/gerardjb/C-SPIKES/blob/main/docs/usage-guide.md) |
| Downsampled MAT export | `scripts/export_downsampled_mat_dir.py --help` |
| External prediction import | `scripts/import_matlab_cache.py --help`, [import API](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/inference/import_external.py) |
| Plots and cached results | [visualization notebook](https://github.com/gerardjb/C-SPIKES/blob/main/notebooks/trialwise_visualizations.ipynb), [cache comparison notebook](https://github.com/gerardjb/C-SPIKES/blob/main/notebooks/inference_cache_compare.ipynb) |

Model assets use nested directories: `Pretrained_models/ENS2/ens2_published` and
`Pretrained_models/CASCADE/Cascade_Universal_30Hz`. Some older CLI defaults use a
different `results/Pretrained_models` layout; pass explicit model paths as described
in the workflow guide. Do not assume a single symlink repairs every entrypoint.
Synthetic generation requires native GCaMP and sensor/noise data; ENS2/CASCADE
training additionally requires their frameworks and training configuration.

An interactive Google Colab demonstration covering OASIS, GPU PGAS, pretrained ENS2 / BiophysML (plus opt-in CASCADE), and BiophysML synthetic-data distillation is available in [notebooks/cspikes_colab.ipynb](notebooks/cspikes_colab.ipynb) (see [notebooks/README.colab.md](notebooks/README.colab.md) for setup notes and the Colab launch link). Broader ingestion routines remain planned.

## Tests, license, and citation/publication

[Test profiles](https://github.com/gerardjb/C-SPIKES/blob/main/tests/README.md) separate native-core regression, Python adapters
and optional application tests. A passing native profile does not certify every
backend, model or installation environment. Optional
[observational diagnostics](https://github.com/gerardjb/C-SPIKES/blob/main/docs/observational-diagnostics.md) are a build-time
choice, separate from mandatory correctness protections.

The repository includes the [GNU GPL v3 license](https://github.com/gerardjb/C-SPIKES/blob/main/LICENSE). Retain applicable
third-party notices; [OASIS provenance](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/oasis/PROVENANCE.md) documents
its source attribution and local changes. Model/data licensing and attribution
must be considered separately from the code license.

When reporting results, identify the software version/revision, inference method,
model and parameter settings, and cite the associated publication and data/software
records as appropriate. The [publication reference](https://github.com/gerardjb/C-SPIKES/blob/main/docs/PUBLICATION_REFERENCE.md)
links the existing archived materials and explains their relationship to this code.

The [Code Ocean capsule](https://codeocean.com/capsule/0036463/tree) provides the
publication's runnable workflow; associated materials are on
[Figshare](https://doi.org/10.6084/m9.figshare.28550441). This repository is not
claimed to be identical to that capsule or to reproduce every manuscript result.
See the [publication reference](https://github.com/gerardjb/C-SPIKES/blob/main/docs/PUBLICATION_REFERENCE.md).
