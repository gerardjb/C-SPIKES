# Colab fluorescence-to-spikes demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gerardjb/C-SPIKES/blob/main/notebooks/cspikes_colab.ipynb)

Select **Runtime → Change runtime type → T4 GPU** (or newer), then **Runtime → Run all**. No Google Drive mount, companion Python files, or source compilation is required.

The notebook creates an isolated Python virtual environment (via `uv` when available, with a stdlib `venv` fallback), installs published `c-spikes` binary wheels from PyPI, and sparse-checks out only the required sample recording, parameter, noise, and checkpoint assets from the `main` branch of this repository. Allow ~3 GB of downloads (mostly PyTorch CUDA wheels) and ~10 GB of free disk space. On a free Colab Tesla T4 GPU, the full default run takes ~14 minutes end-to-end (~12 minutes for 200 GPU PGAS iterations on a 12 s trace at 122 Hz, and under 1 minute each for OASIS, pretrained ENS2, synthetic generation, and 200-epoch live BiophysML/ENS2 training).

## What the notebook demonstrates

1. **Configurable input & Bring Your Own Data**: Choose from supplied jGCaMP8f / jGCaMP8m recordings (defaulting to an automatically selected active window with recorded action potentials) or upload your own `.mat`, `.npz`, or `.csv` trace.
2. **OASIS (`c_spikes.inference.oasis`)**: Fast CPU baseline using the compiled extension bundled in the core wheel, with automatic per-trial AR(1) and noise estimation.
3. **BiophysSMC / GPU PGAS (`c_spikes.inference.pgas`)**: Biophysical particle Gibbs sampling (default 1,000 particles, 200 iterations, 100 burn-in) with automatic `bm_sigma` / `sigma2` noise calibration, fluorescence reconstruction, posterior parameter traces, and log-probability diagnostics.
4. **Pretrained ML comparison**: Runs both stock published ENS2 (`Pretrained_models/ENS2/ens2_published`) and the pretrained BiophysML/ENS2 model (`Pretrained_models/BiophysML/bio_ml_ens2_synth_comparison_k1_r12_s2p0_d0p45_sb11000`), plus an opt-in toggle for CASCADE (`Pretrained_models/CASCADE/Cascade_Universal_30Hz`).
5. **BiophysML distillation (`c_spikes.syn_gen` + `c_spikes.ens2.train_model`)**: Uses the PGAS posterior `param_samples_*.dat` to synthesize ground-truth training fluorescence traces, previews the synthetic data, and optionally trains a custom ENS2 model live on the GPU before evaluating it on the recording.
6. **Comparison plots, correlations & results export**: Plots every method on its own native y-axis alongside fluorescence reconstructions and PGAS diagnostics, computes smoothed correlations when ground-truth APs are present, and exports a downloadable results `.zip` (excluding model weights).

## Notes and attribution

- Sample recordings originate from [Janelia / DANDI 000168](https://dandiarchive.org/dandiset/000168/draft) (Rozsa et al.; jGCaMP8, Zhang et al.; CC BY 4.0). Publication materials are archived at [Code Ocean](https://codeocean.com/capsule/0036463/tree) and [Figshare](https://doi.org/10.6084/m9.figshare.28550441).
- Native PGAS, PyTorch, and TensorFlow run in separate fresh subprocesses so CUDA contexts are released cleanly between stages.
- Both the Colab badge above and `REPO_REF` inside the notebook point to `main` (`gerardjb/C-SPIKES`) and install published `c-spikes` wheels from PyPI (`CSPIKES_VERSION` can be adjusted in Cell 1).
