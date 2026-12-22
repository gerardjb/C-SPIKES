# Colab fluorescence-to-spikes demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gerardjb/C-SPIKES/blob/main/notebooks/cspikes_colab.ipynb)

Select **Runtime → Change runtime type → T4 GPU** (or newer), then **Runtime → Run all**. No Google Drive mount, virtual environment setup, or source compilation is required.

The notebook installs `c-spikes` directly from PyPI into the Colab runtime (reusing Colab's preinstalled PyTorch, NumPy, SciPy, and Matplotlib) and downloads a sample Janelia jGCaMP8f recording along with two pretrained ENS2 checkpoints. On a free Colab Tesla T4 GPU, the full run takes about 7–8 minutes (about 6.5 minutes for 200 GPU PGAS iterations on a 6 s trace at 122 Hz, and under 1 minute for every other step).

## What the notebook demonstrates

1. **Sample trace (or your own data):** Loads a spike-rich 6 s window (`337.0–343.0 s`, epoch 0) from `jGCaMP8f_ANM471993_cell01.mat`, with an optional toggle to upload your own `.mat`, `.npz`, or `.csv` trace.
2. **OASIS (`c_spikes.inference.oasis`):** Fast CPU AR(1) deconvolution baseline using the compiled extension bundled in `c-spikes`.
3. **BiophysSMC / GPU PGAS (`c_spikes.inference.pgas`):** Biophysical particle Gibbs inference on GPU (200 iterations, 100 burn-in, fixed `bm_sigma = 0.03`), returning posterior spike probabilities, fluorescence reconstruction, and cell kinetic parameters.
4. **Pretrained ML (`c_spikes.inference.ens2`):** Compares Stock published ENS2 (`Pretrained_models/ENS2/ens2_published`) against pretrained BiophysML/ENS2 (`Pretrained_models/BiophysML/bio_ml_ens2_synth_comparison_k1_r12_s2p0_d0p45_sb11000`).
5. **BiophysML distillation (`c_spikes.syn_gen` + `c_spikes.ens2.train_model`):** Uses the PGAS posterior parameter samples to synthesize biophysical training data, previews example synthetic traces, trains a custom ENS2 model live on the GPU (200 epochs), and evaluates it on the real recording.
6. **Comparison & correlations (`c_spikes.inference.eval`):** Plots every method alongside the observed trace and recorded action potentials and prints smoothed Pearson correlations (`50 ms` and `100 ms`).

## Notes and attribution

- Sample recordings originate from [Janelia / DANDI 000168](https://dandiarchive.org/dandiset/000168/draft) (Rozsa et al.; jGCaMP8, Zhang et al.; CC BY 4.0). Publication materials are archived at [Code Ocean](https://codeocean.com/capsule/0036463/tree) and [Figshare](https://doi.org/10.6084/m9.figshare.28550441).
