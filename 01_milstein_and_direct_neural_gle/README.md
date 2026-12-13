# Phase I: Milstein Integration & Direct Neural GLE Ablation (`01_milstein_and_direct_neural_gle/`)

<p align="center"><strong>SLR Weakness Audit (Khiangte et al., 2026) → Tamed Milstein (L=70) → Prony-Free Direct Neural GLE</strong></p>

<table>
  <tr>
    <td width="33%" align="center"><strong>Sub-Experiment 1A</strong><br><code>droplet_sde_l70/</code> (Cells 1–8)</td>
    <td width="34%" align="center"><strong>Sub-Experiment 1B</strong><br><code>nsc_direct_neural_gle/</code> (Cells 12 & 12B)</td>
    <td width="33%" align="center"><strong>Solver Fidelity Gain</strong><br>48.75%–60.51% KL Reduction (10/10 Seeds)</td>
  </tr>
</table>

---

## 01 · Proposal Background & Scientific Motivation

In *Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods* (Khiangte et al., [arXiv:2603.02341v1](https://arxiv.org), 2026), **Stochastic Langevin Regression (SLR)** models reduced-order interface fluctuations using uncoupled, memoryless Langevin equations integrated with standard **Euler–Maruyama (EM)**.

As formulated in our research proposal (*Neural Generalized Langevin Extension of SLR for Complex Fluid–Structure Interactions in Cell Membranes*), SLR encounters two critical limitations when extended to **high-intermittency small scales** or **viscoelastic biological membranes**:

1. **High-Intermittency Multiplicative Noise Bias (`Eq. 35` & `Fig. 10(F)`):**

   For turbulent droplet acceleration $a_x$, Khiangte et al. discover state-dependent quadratic diffusion $\sigma(a_x) = K_0 + K_1 a_x + K_2 a_x^2$ and integrate via standard Euler–Maruyama.

   At small droplet radius **L = 70**, quadratic diffusion $K_2 = 176.7$ becomes large and heavy-tailed intermittency surges, causing SLR's KL divergence (`Fig. 10F`) to jump 12× (from $\approx 0.01$ at $L=80$ to $\approx 0.125$ at $L=70$). Because EM omits the **Itô–Milstein derivative correction** $\frac{1}{2}\sigma(a_x)\sigma'(a_x)(\Delta W_n^2 - \Delta t)$, it systematically distorts tail statistics.

2. **Uncoupled & Memoryless Assumptions (`Fig. 14(A)` & `Appendix F`):**

   SLR assumes negligible cross-modal correlation ($\vert\mathcal{C}_{ij}\vert < 0.005$) and rapid Markovian memory decay.

   In **Section IV (Outlook)**, Khiangte et al. explicitly highlight **biological cell membranes** as a target extension—where actin–spectrin cortical viscoelasticity induces strong inter-mode mechanical coupling ($\vert\mathcal{C}_{ij}\vert = 0.8934$) and persistent non-Markovian memory.

> [!NOTE]
> **How Phase I Was Executed in the Notebook (`nsc_direct_neural_gle.ipynb`)**
>
> This directory archives **Phase I** of our experimental roadmap (`notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb`), isolating two foundational mechanisms before introducing $L_1$-Prony auxiliary memory states in Phase II (`02_prony_neural_gle_viscoelastic/`):
>
> - **Part A — `droplet_sde_l70/` (`Cells 1–8`):** Evaluates Khiangte et al.'s exact scalar droplet SDE (`Eqs. 35–41`) at **L = 70.0**. First audits raw unmodified explicit EM and Milstein blow-up across 5 paired Brownian paths, then constructs **step-dependent coefficient-tamed EM and Milstein** solvers ($b_h$, $\sigma_h$) with exact analytical derivatives, and benchmarks them across **10 independent Brownian seeds** ($N = 90{,}001$ post-burn-in samples per realization) and **4 coarse step sizes** ($\Delta t \in \{2.0\times 10^{-4}, 1.0\times 10^{-4}, 5.0\times 10^{-5}, 2.0\times 10^{-5}\}$).
>
> - **Part B — `nsc_direct_neural_gle/` (`Cells 12 & 12B`):** Evaluates a **Prony-Free Direct Neural GLE–Milstein** model (`Cell 12`) against a reproduced **Uncoupled SLR–EM** baseline (`Cell 12B`) on live *Drosophila* neural stem-cell (NSC) plasma-membrane fluctuations (`6D_Arp66b_NSC2_time_20_sec_per_frame.tif`). This controlled ablation isolates the gains of **cross-modal neural coupling + multiplicative Milstein integration** without explicit Prony memory kernels, while proving via residual autocorrelation (`cell12B_residual_autocorrelation.png`) why Phase II Prony kernels are needed.

---

## 02 · Exact Directory Structure

📁 `01_milstein_and_direct_neural_gle/` · 📄 `README.md`

<table>
<tr>
<td valign="top" width="48%">

**Part A · Droplet SDE Benchmark (`11 Files`)**

```text
📁 droplet_sde_l70/
├── 📄 README.md
├── 📊 experiment1_tamed_comparison.npz
├── 📄 experiment1_tamed_pdf_comparison.png
├── 📄 experiment1_tamed_pdf_comparison.pdf
├── 📄 experiment1_uncertainty_results.json
├── 📄 experiment1_bootstrap_uncertainty.png
├── 📄 experiment1_independent_seed_results.json
├── 📄 experiment1_independent_seed_kl.png
├── 📄 experiment1_timestep_refinement_results.json
├── 📄 experiment1_timestep_kl_refinement.png
└── 📄 experiment1_timestep_rmse_refinement.png
```

</td>
<td valign="top" width="52%">

**Part B · Direct Neural GLE Ablation (`19 Files`)**

```text
📁 nsc_direct_neural_gle/
├── 📄 README.md
├── 📄 cell12_direct_neural_gle_milstein.pt
├── 📊 cell12_training_history.csv
├── 📄 cell12_training_curve.png
├── 📊 cell12_predictions.csv
├── 📄 cell12_one_step_predictions.png
├── 📊 cell12_milstein_rollouts.npz
├── 📄 cell12_milstein_rollout.png
├── 📄 cell12_rollout_uncertainty.png
├── 📄 cell12_diffusion_audit.png
├── 📄 cell12_report.json
├── 📊 cell12B_slr_coefficients.csv
├── 📊 cell12B_one_step_predictions.csv
├── 📊 cell12B_slr_em_rollouts.npz
├── 📊 cell12B_comparison_table.csv
├── 📄 cell12B_slr_vs_neural_gle_rollout.png
├── 📄 cell12B_slr_vs_neural_gle_metrics.png
├── 📄 cell12B_residual_autocorrelation.png
└── 📄 cell12B_report.json
```

</td>
</tr>
</table>

---

## 03 · Summary of Verified Phase I Findings

<table>
  <tr>
    <th align="left" width="24%">Subfolder</th>
    <th align="left" width="32%">Benchmark Experiment</th>
    <th align="left" width="44%">Exact Verified Result</th>
  </tr>
  <tr>
    <td>📁 <code>droplet_sde_l70/</code></td>
    <td>Raw Unmodified Explicit Audit (<br>$\Delta t = 2.0\times 10^{-4}$)</td>
    <td>Both raw EM (<code>median 9 steps</code>) and raw Milstein (<code>median 7 steps</code>) diverge in <strong><code>5 / 5</code></strong> replicates (<code>100%</code> blow-up rate) due to superlinear cubic drift and quadratic diffusion growth.</td>
  </tr>
  <tr>
    <td>📁 <code>droplet_sde_l70/</code></td>
    <td>10-Seed Tamed Solver Comparison (<br>$\Delta t = 2.0\times 10^{-4}$)</td>
    <td><strong>Tamed Milstein</strong> lowers mean KL divergence from <strong><code>0.364030</code></strong> (Tamed EM) to <strong><code>0.186614</code></strong>—a <strong><code>48.750%</code></strong> relative KL reduction, winning <strong><code>10 / 10</code></strong> independent seeds.</td>
  </tr>
  <tr>
    <td>📁 <code>droplet_sde_l70/</code></td>
    <td>Time-Step Refinement (<br>$\Delta t \in [2.0\times 10^{-4}, 2.0\times 10^{-5}]$)</td>
    <td>At $\Delta t = 2.0\times 10^{-5}$, Tamed Milstein achieves <strong><code>60.513%</code></strong> relative KL reduction (<code>0.010788</code> vs. <code>0.027342</code> nats) and reduces pathwise RMSE from <code>1.195779</code> to <strong><code>0.822236</code></strong>.</td>
  </tr>
  <tr>
    <td>📁 <code>nsc_direct_neural_gle/</code></td>
    <td>Direct Neural GLE–Milstein vs. SLR–EM (<code>Cells 12 &amp; 12B</code>)</td>
    <td>Coupled Milstein neural dynamics outperform uncoupled SLR–EM on multi-step rollout accuracy while exposing persistent non-Markovian residual autocorrelation, motivating Phase II Prony memory kernels.</td>
  </tr>
</table>

---

## 04 · How to Run This Experiment in Google Colab (Step-by-Step)

You can reproduce every figure, JSON report, and checkpoint in this folder directly inside **Google Colab**:

### Step 1: Open Notebook & Configure Runtime
1. Open 📄 `notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb` in [Google Colab](https://google.com).
2. Select **`Runtime` → `Change runtime type` → `Python 3`** (CPU runtime is sufficient; GPU is optional for `Cell 12`).

### Step 2: Clone Both Repositories & Install Dependencies
Run the setup cells (`Cells 1–2` in the notebook) to link Khiangte et al.'s reference `utils.py`, clone this repository, and install imaging/PyTorch libraries:

```python
!git clone [https://github.com](https://github.com)
!git clone [https://github.com](https://github.com)
%pip install -q numpy scipy matplotlib pandas tifffile imagecodecs scikit-image torch
```

### Step 3: Run Sub-Experiment 1A (`droplet_sde_l70/`, `Cells 3–8`)
Execute `Cells 3` through `8` sequentially (no external data upload needed):

- **`Cell 3`:** Evaluates published droplet SDE coefficients at $L = 70.0$ (`K0=202.8`, `K1=-356.6`, `K2=176.7`, `c0=209.85`, `c1=-208.91`, `c3=-15.47`).

- **`Cell 4`:** Runs the raw explicit stability audit (`5` replicates) and the single-path matched Brownian comparison (`experiment1_tamed_pdf_comparison.png`, `experiment1_tamed_comparison.npz`).

- **`Cell 5`:** Runs the 1,000-replicate moving-block bootstrap and bin-sensitivity diagnostics (`experiment1_uncertainty_results.json`, `experiment1_bootstrap_uncertainty.png`).

- **`Cells 6–8`:** Runs the 10-seed independent replication and 4-step time-step refinement (`experiment1_independent_seed_results.json`, `experiment1_timestep_refinement_results.json`).

### Step 4: Upload Raw Microscopy TIFF & Run Sub-Experiment 1B (`nsc_direct_neural_gle/`, `Cells 3–12B`)
1. Download 📄 `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` (`657.01 MB`) from Dryad (`DOI: 10.5061/dryad.tmpg4f5d1`) or load the already-preprocessed 📊 `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz` directly from the cloned repo.

2. If running from raw TIFF, execute the Colab upload cell to place the file at `nsc_microscopy_data/6D_Arp66b_NSC2_time_20_sec_per_frame.tif` and run `Cells 4–11` (contour extraction & DCT-II modal decomposition).

3. Execute **`Cell 12`** (trains Direct Neural GLE–Milstein and saves `cell12_direct_neural_gle_milstein.pt`) and **`Cell 12B`** (fits Uncoupled SLR–EM and exports `cell12B_comparison_table.csv` and residual ACF plots).

### Step 5: Archive & Download Results from Colab

```python
import shutil
from google.colab import files

shutil.make_archive("/content/experiment_1_results", "zip", "/content/experiment_1_results")
files.download("/content/experiment_1_results.zip")
```

---

## 05 · Related Folders & Scripts

> [!TIP]
> **Quick Navigation & Reproducibility Links**
>
> - 📊 **Preprocessed Input Data:** `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz`
>
> - 📄 **Standalone Training & Evaluation Scripts:**
>   - `python train/slr_train.py` & `python test/slr_test.py`
>   - `python train/neural_gle_train.py` & `python test/neural_gle_test.py`
>
> - 📁 **Next Phase:** Proceed to `02_prony_neural_gle_viscoelastic/` for the full $O(N)$ auxiliary-state $L_1$-Prony Neural GLE–Milstein model with `q`-only Kalman state estimation.
