<div align="center">

# Neural Generalized Langevin Equation (Neural GLE)

A structured extension of stochastic Langevin regression for complex fluid–structure interactions in cell membranes

**Naman Dixit** · *University of Rajasthan, Jaipur, India*

</div>

<br>

<p align="center">
  <a href="https://naman-dixit00.github.io/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/"><img src="https://img.shields.io/badge/PROJECT-PAGE-2563EB?style=plastic&logo=githubpages&logoColor=2563EB&labelColor=FFFFFF" alt="Project Page"></a>
  <a href="https://colab.research.google.com/drive/1qKGS447GKlc5BLBJJDveQp4dnTPU8kUn?usp=sharing"><img src="https://img.shields.io/badge/OPEN_IN-COLAB-F9AB00?style=plastic&logo=googlecolab&logoColor=F9AB00&labelColor=FFFFFF" alt="Open In Colab"></a>
  <a href="https://doi.org/10.5281/zenodo.24472917"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24472917-EC4899?style=plastic&logo=zenodo&logoColor=EC4899&labelColor=FFFFFF" alt="DOI"></a>
  <a href="https://arxiv.org"><img src="https://img.shields.io/badge/SLR-REFERENCE-EF4444?style=plastic&logo=arxiv&logoColor=EF4444&labelColor=FFFFFF" alt="SLR Reference"></a>
  <a href="https://doi.org"><img src="https://img.shields.io/badge/DATASET-DRYAD-10B981?style=plastic&logo=dataverse&logoColor=10B981&labelColor=FFFFFF" alt="Dataset"></a>
  <a href="https://notebooklm.link.google/1iykKpecwHkK"><img src="https://img.shields.io/badge/VIDEO-OVERVIEW-F43F5E?style=plastic&logo=youtube&logoColor=F43F5E&labelColor=FFFFFF" alt="Video"></a>
</p>

<br>

---

## Framework Overview & Architecture

<p align="center">
  <video src="https://github.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/raw/main/Assets/Neural_GLE_Framework.mp4" controls width="100%"></video>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/Assets/final_neural_gle_plot.png" alt="Neural GLE Framework Architecture and Final Benchmark Results" width="100%">
</p>

<br>

---

<br>

## Overview & Problem Statement

Stochastic Langevin Regression (SLR) introduced by Khiangte et al. (2026) provides an interpretable reduced-order model for turbulent binary-fluid droplet fluctuations by assuming memoryless Markovian dynamics, uncoupled spatial modes (`|Cᵢⱼ| < 0.005`), and delta-correlated white noise. Extending this framework to biological cell membranes and nanoscale viscoelastic interfaces—as highlighted in Section IV of the original study—breaks these assumptions due to persistent viscoelastic memory, strong cross-modal coupling, and temporally correlated thermal fluctuations.

At small droplet radii (`L = 70`), strong state-dependent multiplicative diffusion (`σ(aₓ) = K₀ + K₁aₓ + K₂aₓ²`) further introduces severe tail intermittency that degrades first-order Euler–Maruyama integration. To preserve physical interpretability and linear computational scaling under these regimes, this repository implements the **Neural Generalized Langevin Equation (Neural GLE)** framework:

* **Non-Markovian Memory & Auxiliary States:** Replaces memoryless drift with a damped-oscillatory Prony series kernel (`Γ_θ(t) = Σₖ₌₁ᴹ Cₖ e^(-γₖt) cos(ωₖt)`) regularized via an `L₁` sparsity penalty (`λ₁ Σ ‖Cₖ‖₁`). Paired cosine/sine auxiliary states (`(zₖᶜ, zₖˢ)`) convert the `O(N²)` history integral into an `O(MN)`—or `O(N)` for fixed `M`—Markovian system.
* **Cross-Modal Coupling:** Captures instantaneous nonlinear interactions via a learned drift network (`f_θ(q(t))`) and memory-mediated linear coupling across modes via off-diagonal Prony matrices (`Cₖ`).
* **Colored Noise & Milstein Integration:** Separates fast white noise from slow colored environmental fluctuations (`η(t)`) (motivated by Mercer covariance decomposition via a white-noise-driven state-space filter) and incorporates the second-order Itô correction term (`½ σᵢ(qᵢ) σᵢ'(qᵢ) [(ΔWᵢ)² − Δt]`) where multiplicative diffusion conditions are satisfied.

<br>

---

## Key Results & Benchmarks

### 1. Scalar Droplet-Acceleration SDE Benchmark

Evaluated on the published scalar droplet-acceleration SDE (Eqs. 35–41 at `L = 70.0`, `Δt_fine = 10⁻⁵`, `Δt_coarse = 2 × 10⁻⁴`, 90,001 post-burn-in samples):

* **Raw Solver Stability Audit:** Unmodified explicit Euler–Maruyama and Milstein both exhibit 100% numerical blow-up (5/5 failures exceeding `|aₓ| > 10¹²`) before `t = 0.01` due to cubic drift and quadratic multiplicative noise stiffness.
* **Coefficient-Tamed Comparison (10 Independent Realizations):** Using matched Brownian increments against a fine-step (`Δt = 10⁻⁵`) tamed Milstein numerical reference, coarse **tamed Milstein** achieves lower KL divergence than coarse **tamed EM** in **10/10 realizations**:

| Metric (at `Δt = 2.0 × 10⁻⁴`) | Coefficient-Tamed EM | Coefficient-Tamed Milstein | Improvement |
| :--- | :---: | :---: | :--- |
| **Mean `D_KL(ref ‖ method)`** | `0.364299` nats | `0.186510` nats | **48.816% reduction** (`[48.129%, 49.504%]` 95% CI) |
| **Pooled Pathwise RMSE** | `1.783977` | `1.672317` | **Lower pathwise error** across all 4 step sizes |

<br>

### 2. Live *Drosophila* Neural Stem-Cell (NSC) Membrane Dynamics (Experiments 1B & 2B)

Extracted open plasma-membrane interface fluctuations (`H(s, t)`) from live *Drosophila* NSC fluorescence microscopy (`6D_Arp66b_NSC2_time_20_sec_per_frame.tif`, `317 × 317` px, `Δt = 20.0 s`) projected onto DCT-II spatial modes:

* **Strong Cross-Modal Coupling:** Real NSC membrane modes exhibit a maximum absolute cross-modal correlation of **`0.8933744`** (far exceeding the `|Cᵢⱼ| < 0.005` uncoupled regime of turbulent droplets).
* **Prony-Free Direct Neural GLE + Diagonal Milstein (Experiment 1B):** Evaluates direct-history Neural GLE with diagonal Milstein integration against the uncoupled cubic SLR + Euler–Maruyama baseline on the real NSC modal transition split.
* **Strict Observed-`q` `L₁`-Prony Neural GLE + Milstein (Experiment 2B / Cell 13):** Fits a two-mode damped-oscillatory `L₁`-Prony Neural GLE using strict `q`-only sequential Kalman inference and Milstein integration against uncoupled SLR on the live *Drosophila* NSC modal trajectory, achieving a **validation RMSE of `0.241813`** (best validation epoch: **`47`**) and a **7-step rollout RMSE of `0.660552`**.

<br>

---

## Key Results & Benchmarks

### 1. Experiment 1A: Small-Scale Droplet Acceleration Benchmark (`L = 70`, Cells 4–8)

Evaluated on the published scalar droplet-acceleration SDE (Khiangte et al., 2026, Eqs. 35–41) at `L = 70.0` (`K₀ = 202.8`, `K₁ = -356.6`, `K₂ = 176.7`, `c₀ = 209.85`, `c₁ = -208.91`, `c₃ = -15.47`) with fine numerical reference `Δt_fine = 10⁻⁵`, coarse benchmark `Δt_coarse = 2 × 10⁻⁴`, `T = 20.0`, burn-in `2.0` (`90,001` post-burn-in samples):

> [!WARNING]
> **Raw Explicit Stability Audit:** Unmodified explicit Euler–Maruyama and scalar Milstein both fail in **5/5 realizations (100.00% failure rate)** at both `Δt = 2.0 × 10⁻⁴` (median failure step: `9` for EM, `7` for Milstein) and `Δt = 1.0 × 10⁻⁵` (median failure step: `174` for EM, `317` for Milstein).

* **10-Seed Coefficient-Tamed Comparison (`Δt = 2.0 × 10⁻⁴`, 160 common histogram bins):** Tamed Milstein achieves lower KL divergence than tamed EM in **10/10 independent realizations**:

| Metric (10 Independent Realizations at `Δt = 2.0 × 10⁻⁴`) | Coefficient-Tamed EM | Coefficient-Tamed Milstein | Improvement / Summary |
| :--- | :---: | :---: | :--- |
| **Mean `D_KL(ref ‖ method)`** | `0.364299` nats (`95% CI: 0.358438, 0.370161`) | `0.186510` nats (`95% CI: 0.181405, 0.191615`) | **`48.816%` mean KL reduction** (`95% CI: 48.129%, 49.504%`) |
| **Mean Pathwise RMSE** | `1.783977` (`95% CI: 1.765629, 1.802325`) | `1.672317` (`95% CI: 1.654477, 1.690156`) | **Lower RMSE across all 4 refinement steps** |
| **Empirical Log-Log RMSE Slope** | `0.1739` | `0.3070` | **Higher refinement scaling slope** |

<br>

### 2. Experiment 1B: Prony-Free Direct Neural GLE + Diagonal Milstein vs. SLR on *Drosophila* NSC Data (Cells 11–12B)

Extracted open plasma-membrane interface fluctuations (`H(s, t)`) from live *Drosophila* neural stem-cell fluorescence microscopy (`6D_Arp66b_NSC2_time_20_sec_per_frame.tif`, C0 `PLCδ-PH-mCherry`, `Z ∈ {6, 7, 8}`, `Δt = 20.0 s`, 46 primary frames) projected onto DCT-II spatial modes. Real NSC modes exhibit a maximum off-diagonal cross-modal correlation of **`0.893374`** (far exceeding the `|Cᵢⱼ| < 0.005` droplet regime). Evaluated on DCT modes `[4, 1, 2]` across `30 / 7 / 7` (train / validation / test) transitions:

| Window | Metric | Markovian SLR + EM (Cell 12B) | Direct Neural GLE + Milstein (Cell 12) | Difference (`SLR - NGLE`) |
| :--- | :---: | :---: | :---: | :---: |
| **Train (one-step)** | **RMSE** | `0.271444` | `0.249385` | `+0.022059` |
| **Train (one-step)** | **MAE** | `0.219872` | `0.197354` | `+0.022517` |
| **Validation (one-step)** | **RMSE** | `0.352606` | `0.436361` | `-0.083754` |
| **Validation (one-step)** | **MAE** | `0.282975` | `0.340472` | `-0.057496` |
| **Test (one-step)** | **RMSE** | `0.266430` | `0.767549` | `-0.501119` |
| **Test (one-step)** | **MAE** | `0.224123` | `0.587228` | `-0.363104` |
| **Test (stochastic rollout)** | **RMSE** | `0.673052` | `1.879722` | `-1.206669` |
| **Test (stochastic rollout)** | **MAE** | `0.605390` | `1.478438` | `-0.873049` |

<br>

### 3. Experiment 2: Strict `q`-Only Coupled `L₁`-Prony Neural GLE + Milstein vs. Uncoupled SLR on *Drosophila* NSC Data (Cell 13)

Fits the full two-mode coupled `L₁`-Prony Neural GLE (`M = 2` damped-oscillatory modes, coupled drift `f_θ(q)`, full `2 × 2` memory matrices `Cₖ`, online Kalman-filtered colored noise `η(t)`, and diagonal Milstein integration; best validation epoch: `47`) strictly from observed `q` trajectories (`DCT modes [4, 1]`, `Δt = 20.0 s`, `30 / 7 / 7` transitions, zero latent labels) against matching two-mode Markovian SLR + EM and the `[4, 1]` projection of Direct Neural GLE + Milstein:

| Model | Window | RMSE | MAE |
| :--- | :--- | :---: | :---: |
| **Markovian SLR + EM** | `train` | `0.268451` | `0.216315` |
| **Markovian SLR + EM** | `validation` | `0.362789` | `0.299398` |
| **Markovian SLR + EM** | `test` | `0.297728` | `0.257754` |
| **Markovian SLR + EM** | `test_rollout_7_steps` | `0.699648` | `0.645813` |
| **Direct Neural GLE + Milstein (3-mode fit, `[4,1]` projection)** | `train` | `0.272673` | `0.219471` |
| **Direct Neural GLE + Milstein (3-mode fit, `[4,1]` projection)** | `validation` | `0.452628` | `0.339394` |
| **Direct Neural GLE + Milstein (3-mode fit, `[4,1]` projection)** | `test` | `0.332543` | `0.264457` |
| **Direct Neural GLE + Milstein (3-mode fit, `[4,1]` projection)** | `test_rollout_7_steps` | `1.946935` | `1.449734` |
| **Q-only `L₁`-Prony Neural GLE + Milstein (Ours)** | `train` | `0.345927` | `0.282619` |
| **Q-only `L₁`-Prony Neural GLE + Milstein (Ours)** | `validation` | **`0.241813`** | **`0.183808`** |
| **Q-only `L₁`-Prony Neural GLE + Milstein (Ours)** | `test` | `0.309970` | `0.262861` |
| **Q-only `L₁`-Prony Neural GLE + Milstein (Ours)** | `test_rollout_7_steps` | **`0.660552`** | **`0.554376`** |

#### Key Takeaways from Cell 13

> [!TIP]
> **Validation & 7-Step Rollout Gains:** Incorporating `L₁`-regularized damped-oscillatory Prony memory and Kalman-filtered colored noise reduces **validation RMSE from `0.362789` (SLR) and `0.452628` (Direct Neural GLE) down to `0.241813`**, and achieves the lowest **7-step stochastic rollout error (`RMSE = 0.660552`, `MAE = 0.554376`)** across all three models without overfitting the short 30-transition training window.

* **Learned Prony Rates:** `γ = [0.01013645, 0.02023786] s⁻¹`, `ω = [0.00609754, 0.01212517] s⁻¹`.

> [!IMPORTANT]
> **Scientific Scope Note:** Because a single 46-frame biological recording (`30` training transitions) is short relative to the parameter space, fitted kernel and noise parameters are treated as exploratory diagnostics rather than validated biological ground truth.

<br>

---
## Core Experiment Plots

<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <sub><code>droplet_sde_l70/experiment1_tamed_pdf_comparison.png</code></sub><br><br>
      <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/droplet_sde_l70/experiment1_tamed_pdf_comparison.png" alt="experiment1 tamed pdf comparison" width="100%">
    </td>
    <td width="50%" valign="top" align="center">
      <sub><code>synthetic_viscoelastic_2mode/experiment2_two_panel_summary.png</code></sub><br><br>
      <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/synthetic_viscoelastic_2mode/experiment2_two_panel_summary.png" alt="experiment2 two panel summary" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <sub><code>nsc_direct_neural_gle/cell12B_slr_vs_neural_gle_metrics.png</code></sub><br><br>
      <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_slr_vs_neural_gle_metrics.png" alt="cell12B slr vs neural gle metrics" width="100%">
    </td>
    <td width="50%" valign="top" align="center">
      <sub><code>drosophila_nsc_qonly_prony/cell13_real_qonly_metrics.png</code></sub><br><br>
      <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_metrics.png" alt="cell13 real qonly metrics" width="100%">
    </td>
  </tr>
</table>

> [!NOTE]
> Full interactive visualizations, uncertainty diagnostics, and exported JSON/NPZ artifacts are documented on the [Project Website](https://naman-dixit00.github.io/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/).

<br>

---
## Installation & Setup

1. **Create a Python environment and install dependencies:**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install numpy scipy matplotlib pandas torch tifffile imagecodecs scikit-image
```

2. **Dataset Setup (for Live Microscopy Notebooks):** Download `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` from the [LaFoya et al. (2026) Dryad Dataset](https://doi.org) and place it in `nsc_microscopy_data/`.

---

## Quick Start

### Run Standalone Training & Evaluation Scripts

The standalone scripts mirror the three architectures (Direct Neural GLE, Uncoupled SLR, and Strict `q`-only `L₁`-Prony Neural GLE):

```bash
# 1. Uncoupled Markovian SLR baseline
python train/slr_train.py
python test/slr_test.py

# 2. Prony-free Direct-History Neural GLE + Diagonal Milstein
python train/neural_gle_train.py
python test/neural_gle_test.py

# 3. Full L1-Prony Neural GLE + Milstein (Cell 13 architecture)
python train/prony_neural_gle_train.py
python test/prony_neural_gle_test.py
```

### Run Research Notebooks

Execute the notebooks in sequence to reproduce all numerical audits, microscopy preprocessing, and figures:

1. `notebooks/exp_1_notebook/droplet_sde_l70.ipynb` — `L = 70` raw stability audit, tamed EM vs. Milstein PDF/KL comparison, block bootstrap, 10-seed replication, and time-step refinement.
2. `notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb` — Live *Drosophila* NSC TIFF inspection, polar interface extraction (`H(s, t)`), DCT-II projection, and Direct Neural GLE vs. SLR comparison.
3. `notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb` — Two-mode `L₁`-Prony Neural GLE with sequential Kalman inference and Milstein integration vs. SLR (Cell 13).

---

## Citation

If you use this code, benchmarks, or the Neural GLE formulation in your research, please cite:

```bibtex
@misc{dixit2026neuralgle,
  author       = {Dixit, Naman},
  title        = {Neural Generalized Langevin Equation (Neural GLE): A Structured Extension of Stochastic Langevin Regression for Complex Fluid--Structure Interactions in Cell Membranes},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24472917}
}
```

Please also cite this foundational reference paper, as it was used as a reference in this work:

```bibtex
@misc{khiangte2026interface,
  author        = {Khiangte, S. Z. and Sanyal, T. and Sarkar, S. and Pal, N.},
  title         = {Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods},
  year          = {2026},
  eprint        = {2603.02341},
  archivePrefix = {arXiv},
  primaryClass  = {physics.flu-dyn}
}
```
