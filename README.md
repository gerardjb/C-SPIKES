# C-SPIKES

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gerardjb/C-SPIKES/blob/main/notebooks/cspikes_colab.ipynb)

**C-SPIKES** is an end-to-end toolkit for inferring neuronal action potentials from calcium imaging fluorescence (ΔF/F). It combines biophysical particle Gibbs sampling (**BiophysSMC / PGAS**), PGAS-guided synthetic data generation and supervised model training (**BiophysML**), and unified interfaces for **OASIS**, **ENS2**, and **CASCADE**—available through a Python API, command-line interface (`c-spikes`), desktop GUI (`c-spikes-gui`), and Google Colab.

The PyPI distribution is `c-spikes` and the Python import package is `c_spikes` (`import c_spikes`).

---

## Try it in Google Colab

Launch the standalone [Colab demo notebook](https://colab.research.google.com/github/gerardjb/C-SPIKES/blob/main/notebooks/cspikes_colab.ipynb) with **Runtime → Change runtime type → T4 GPU** and **Runtime → Run all** (no Google Drive mount or local setup required). It runs OASIS, GPU PGAS with automatic noise calibration, pretrained Stock ENS2 vs. BiophysML/ENS2 (plus opt-in CASCADE), and a live BiophysML synthetic-generation and training workflow on supplied jGCaMP8 recordings or your own uploaded `.mat` / `.npz` / `.csv` trace. See [notebooks/README.colab.md](https://github.com/gerardjb/C-SPIKES/blob/main/notebooks/README.colab.md) for details.

---

## Installation

Prebuilt wheels support **Python 3.11–3.14** on:
- **Linux x86-64 / ARM64** and **Windows x86-64** (CPU OpenMP + CUDA; requires glibc ≥ 2.28 on Linux; ARM CUDA targets SBSA servers rather than Jetson)
- **Apple Silicon macOS 14+** (CPU OpenMP)

Every wheel includes CPU OASIS and CPU PGAS. CUDA execution needs only a compatible NVIDIA driver—no separate system CUDA toolkit or extra pip index is required.

```bash
pip install c-spikes
# or with uv:
uv pip install c-spikes
```

Install optional extras as needed for the desktop GUI or deep-learning backends:

```bash
pip install "c-spikes[gui]"      # PySide6 desktop GUI
pip install "c-spikes[ens2]"     # PyTorch for ENS2 / BiophysML
pip install "c-spikes[cascade]"  # TensorFlow for CASCADE (Python 3.11-3.13)
pip install "c-spikes[all]"      # All optional extras (Python 3.11-3.13)
```

*(For building from source or developing C-SPIKES locally, see the [build and release guide](https://github.com/gerardjb/C-SPIKES/blob/main/docs/build-and-release.md).)*

### Choosing GPU vs. CPU for PGAS

**GPU PGAS** is the recommended path for real recordings; CPU PGAS is intended for quick smoke tests rather than long inference runs. Set `C_SPIKES_PGAS_BACKEND=cuda` for CLI/workflow runs, or select the backend explicitly in Python:

```python
from c_spikes.pgas import get_backend

gpu = get_backend("cuda")  # Linux/Windows with a compatible NVIDIA GPU + driver
cpu = get_backend("cpu")   # Small smoke checks or CPU-only machines
# Use gpu.Analyzer(...) or cpu.Analyzer(...); existing objects keep their backend.
```

---

## Quick start

### Desktop GUI

After installing `c-spikes[gui]`, launch the interactive interface for window/edge selection, multi-method spike inference, and BiophysML runs:

```bash
c-spikes-gui
```

### Batch CLI

Run `c-spikes --help` (or `python -m c_spikes.cli.run --help`) to see all batch inference and evaluation options.

From a repository checkout, you can run a quick **OASIS-only** smoke check on the first epoch of a supplied jGCaMP8f recording without loading ML checkpoints:

```bash
python scripts/demo_compare_methods.py \
  --dataset sample_data/janelia_8f/excitatory/jGCaMP8f_ANM471993_cell01.mat \
  --epoch-start 0 --epoch-stop 1 \
  --run-oasis --skip-pgas --skip-ens2 --skip-cascade --no-cache
```

Add `--plot` for an interactive fluorescence / ground-truth / inference overlay. OASIS outputs continuous nonnegative event amplitudes (not calibrated spike probabilities); see the [detailed workflows guide](https://github.com/gerardjb/C-SPIKES/blob/main/docs/usage-guide.md) for full GPU PGAS, ENS2, CASCADE, and BiophysML examples.

---

## Using your own data

Input expectations depend on the interface:

| Interface | Expected format |
|---|---|
| Batch CLI & Python workflow | MATLAB `.mat` readable by `scipy.io.loadmat` containing numeric `time_stamps` and `dff` arrays of shape `(trials, samples)` in seconds, plus `ap_times` (use an empty array when ground truth is unavailable). |
| Desktop GUI | `time_stamps` and `dff` with optional `ap_times`; supports epoch extraction and an `h5py` fallback for MATLAB v7.3 files. |
| Colab notebook | Preset supplied `.mat` files, or upload `.mat`, `.npz` (`time`, `dff`, optional `ap_times`), or 2-column `.csv` (`time,dff`). |
| External prediction import | `.mat` or `.npz` containing timestamps and predicted `spike_prob` imported into the evaluation/cache layout. |

Exporting a compatible `.mat` file from NumPy arrays:

```python
import numpy as np
from scipy.io import savemat

savemat("my_recording.mat", {
    "time_stamps": time_stamps,          # shape (trials, samples), seconds
    "dff": dff,                          # same shape
    "ap_times": np.asarray(ap_times),    # spike times in seconds, or np.empty(0)
})
```

Nonfinite time/fluorescence samples are filtered automatically. OASIS requires regular within-trial sampling, and PGAS requires constants/sensor parameters appropriate for your indicator. Validate a directory of `.mat` files before opening in the GUI with:

```bash
python scripts/validate_gui_mat.py --data-dir /path/to/data --deep
```

The CLI, GUI, and synthetic-generation APIs load default GCaMP parameters from the installed package; override them with `--pgas-constants` / `--pgas-gparam` (or the corresponding Python arguments) for other sensors (e.g., jGCaMP8m). Pretrained checkpoints in the repository live under:
- `Pretrained_models/BiophysML/bio_ml_ens2_synth_comparison_k1_r12_s2p0_d0p45_sb11000`
- `Pretrained_models/ENS2/ens2_published`
- `Pretrained_models/CASCADE/Cascade_Universal_30Hz`

---

## Workflows and documentation

| Task | Guide / entry point |
|---|---|
| Interactive Colab demo | [cspikes_colab.ipynb](https://colab.research.google.com/github/gerardjb/C-SPIKES/blob/main/notebooks/cspikes_colab.ipynb) · [Colab README](https://github.com/gerardjb/C-SPIKES/blob/main/notebooks/README.colab.md) |
| CLI, GUI, OASIS, PGAS & BiophysML workflows | [Detailed usage guide](https://github.com/gerardjb/C-SPIKES/blob/main/docs/usage-guide.md) |
| Programmatic inference API | [workflow.py](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/inference/workflow.py) · [types.py](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/inference/types.py) |
| Synthetic generation & BiophysML training | [BiophysML pipeline](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/biophys_ml/pipeline.py) · `scripts/demo_pgas_to_ens2.py` |
| Downsampled export & external import | `scripts/export_downsampled_mat_dir.py` · `scripts/import_matlab_cache.py` |
| Result plotting & cache inspection | [trialwise_visualizations.ipynb](https://github.com/gerardjb/C-SPIKES/blob/main/notebooks/trialwise_visualizations.ipynb) · [inference_cache_compare.ipynb](https://github.com/gerardjb/C-SPIKES/blob/main/notebooks/inference_cache_compare.ipynb) |

---

## Development, source builds, and testing

Developer setup, native C++/CUDA compilation, wheel packaging, and validation guides live under `docs/` and `tests/`:

- **Building from source & release wheels**: [docs/build-and-release.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/build-and-release.md) (`uv sync`, local CPU/CUDA wheel builds, toolkit provisioning, platform matrix)
- **Native architecture & Kokkos notes**: [docs/combined-wheels.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/combined-wheels.md) · [docs/kokkos_install.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/kokkos_install.md)
- **GPU options, validation & diagnostics**: [docs/pgas_gpu_options.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/pgas_gpu_options.md) · [docs/pgas_gpu_validation.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/pgas_gpu_validation.md) · [docs/observational-diagnostics.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/observational-diagnostics.md)
- **Test profiles & historical provider notes**: [tests/README.md](https://github.com/gerardjb/C-SPIKES/blob/main/tests/README.md) · [docs/numerical-provider-linux.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/numerical-provider-linux.md) · [docs/native-core-installation.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/native-core-installation.md)

---

## License, citation, and publication

C-SPIKES is distributed under the [GNU GPL v3 license](https://github.com/gerardjb/C-SPIKES/blob/main/LICENSE). Retain applicable third-party notices; [src/c_spikes/oasis/PROVENANCE.md](https://github.com/gerardjb/C-SPIKES/blob/main/src/c_spikes/oasis/PROVENANCE.md) documents OASIS source attribution and local modifications. Model and dataset licenses/attributions apply separately from the code license.

When reporting results, identify the software version/revision, inference method, and parameter/model settings, and cite the associated publication and archived records:
- **Publication reference**: [docs/PUBLICATION_REFERENCE.md](https://github.com/gerardjb/C-SPIKES/blob/main/docs/PUBLICATION_REFERENCE.md)
- **Code Ocean capsule**: [codeocean.com/capsule/0036463/tree](https://codeocean.com/capsule/0036463/tree)
- **Figshare archive**: [doi:10.6084/m9.figshare.28550441](https://doi.org/10.6084/m9.figshare.28550441)

This repository is actively maintained and is not claimed to be identical to the archived capsule or to reproduce every manuscript figure verbatim.
