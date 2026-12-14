# Phase I Research Notebooks (`notebooks/exp_1_notebook/`)

<p align="center">
  <strong>Turbulent Droplet SDE Numerical Fidelity (<code>droplet_sde_l70.ipynb</code>) &nbsp;→&nbsp; Live <em>Drosophila</em> NSC Membrane Ablation (<code>nsc_direct_neural_gle.ipynb</code>)</strong>
</p>

---

# Experiment 1 Notebooks

1. `droplet_sde_l70.ipynb` — Tamed Euler–Maruyama vs. Tamed Milstein for turbulent droplet acceleration at L = 70.
2. `nsc_direct_neural_gle.ipynb` — Direct Neural GLE with Milstein vs. Markovian SLR with Euler–Maruyama on the Drosophila NSC membrane interface.

---

## 1. Directory Overview & Scientific Motivation

This directory houses the complete, reproducible Jupyter notebooks for **Phase I** of our research project (*Neural Generalized Langevin Extension of SLR for Complex Fluid–Structure Interactions in Cell Membranes*), extending the **Stochastic Langevin Regression (SLR)** framework introduced by Khiangte et al. (*Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods*, [arXiv:2603.02341v1](https://arxiv.org), 2026).

### Why Phase I Splits Into Two Dedicated Notebooks

In Khiangte et al. (2026), reduced-order stochastic interface models rely on standard **Euler–Maruyama (EM)** integration, **uncoupled spatial modes** ($\vert\mathcal{C}_{ij}\vert < 0.005$), and **memoryless Markovian dynamics**. As outlined in our research proposal, extending SLR to high-intermittency regimes and living viscoelastic cell membranes requires isolating each architectural upgrade systematically:

1. **`droplet_sde_l70.ipynb` (Numerical Solver & Small-Scale Intermittency Benchmark):**
   * Directly targets **Eqs. (35)–(41)** and **Fig. 10(F)** of Khiangte et al. (2026) at the high-intermittency small droplet radius **$L = 70.0$**, where quadratic multiplicative noise $K_2 = 176.7$ causes standard Euler–Maruyama's KL divergence (`Eq. 32`) to spike $12\times$.
   * Audits raw explicit solver blow-up, constructs step-dependent **Coefficient-Tamed Euler–Maruyama** and **Coefficient-Tamed Milstein** schemes (retaining the exact Itô derivative term $\frac{1}{2}\sigma(a_x)\sigma'(a_x)(\Delta W_n^2 - \Delta t)$), and benchmarks them across $10$ independent Brownian realizations and $4$ coarse step sizes.
   * **Archived Outputs:** `../../01_milstein_and_direct_neural_gle/droplet_sde_l70/`

2. **`nsc_direct_neural_gle.ipynb` (End-to-End Microscopy Pipeline & Prony-Free Direct Neural GLE Ablation):**
   * Implements **Section IV (Outlook)** of Khiangte et al. (2026) on live spinning-disk confocal microscopy of dividing *Drosophila* neural stem cells (`6D_Arp66b_NSC2_time_20_sec_per_frame.tif`, LaFoya & Prehoda, *iScience* 29(4), 115430, 2026; Dryad DOI: `10.5061/dryad.tmpg4f5d1`).
   * Executes the full image-processing pipeline (`Cells 6–11`)—from dual-channel Z-stack auditing (`C0: PLCδ-PH-mCherry` membrane vs. `C1: Arp66b-GFP` actin) and bounded sub-pixel dynamic-programming ridge tracking $H(s, t)$ to orthogonal DCT-II modal decomposition $\mathbf{q}(t)$—proving strong inter-mode coupling (**$\vert\mathcal{C}_{ij}\vert = 0.8934 \gg 0.005$**).
   * Trains and evaluates a **Prony-Free Direct Neural GLE–Milstein** model (`Cell 12`) against a reproduced **Uncoupled SLR–EM** baseline (`Cell 12B`) on the chronological `30 / 7 / 7` train/validation/test split, isolating the gains of **cross-modal coupling + Milstein integration** while exposing residual non-Markovian autocorrelation that motivates **Phase II ($L_1$-Prony Neural GLE)** in `../exp_2_notebook/`.
   * **Archived Outputs:** `../../shared_data/drosophila_nsc_preprocessing/` and `../../01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/`

---

## 2. Exact Directory Structure

```text
notebooks/exp_1_notebook/
├── README.md                        # Complete technical documentation & execution guide (this file)
├── droplet_sde_l70.ipynb            # Notebook 1: L = 70 droplet SDE raw audit, Tamed EM vs. Milstein & refinement
└── nsc_direct_neural_gle.ipynb      # Notebook 2: Drosophila NSC preprocessing (Cells 6–11) & Direct Neural GLE ablation (Cells 12–12B)
```

---

## 3. Notebook 1 Deep Dive: `droplet_sde_l70.ipynb`

### 3.1 Mathematical Formulation (`Eqs. 35–41`)

Scalar droplet acceleration $a_x(t)$ in homogeneous isotropic turbulence obeys the nonlinear multiplicative-noise SDE:

$$da_x = b(a_x)\,dt + \sigma(a_x)\,dW_t$$

$$b(a_x) = c_0 + c_1 a_x + c_3 a_x^3, \qquad \sigma(a_x) = K_0 + K_1 a_x + K_2 a_x^2$$

| Parameter | Published Polynomial Formula (`Eqs. 36–41`) | Exact Value at $L = 70.0$ | Physical Role |
| :--- | :--- | :---: | :--- |
| **$K_0$** | $2.6 \times 10^{-2} L^2 - 7.0 L + 565.4$ | **`202.80`** | Baseline additive diffusion floor |
| **$K_1$** | $-5.2 \times 10^{-2} L^2 + 14.8 L - 1137.8$ | **`-356.60`** | Linear state-dependent diffusion asymmetry |
| **$K_2$** | $2.5 \times 10^{-2} L^2 - 7.3 L + 565.2$ | **`176.70`** | Quadratic multiplicative intermittency amplification |
| **$c_0$** | $1.23 L + 123.75$ | **`209.85`** | Constant mean acceleration drift offset |
| **$c_1$** | $-1.62 L - 95.51$ | **`-208.91`** | Linear damping restoring rate |
| **$c_3$** | $-0.33 L + 7.63$ | **`-15.47`** | Cubic nonlinear tail confinement |

* **Verified Analytical Properties (`Cell 3`):** Global diffusion minimum occurs at $a_{\min} = -K_1 / (2K_2) = 1.009054895303$ with strictly positive amplitude $\sigma_{\min} = 22.885512167516 > 0$. All trajectories start from the unique real deterministic drift fixed point $a(0) = 0.942501590850$ ($b(a(0)) = 2.1316\times 10^{-14}$).

### 3.2 Step-by-Step Execution Workflow (`Cells 1–8`)

* **Cells 1–3 (Environment Setup & Exact Coefficient Audit):** Clones Khiangte et al.'s reference repository (`utils.py`) and asserts exact agreement (`rtol = 1e-10`) with the published polynomial coefficients at $L = 70.0$.
* **Cell 4, Part 1 (Raw Unmodified Explicit Solver Stability Audit):** Integrates raw untamed EM and scalar Milstein updates across $5$ paired Brownian paths (`RAW_AUDIT_HORIZON = 2.0`, blow-up threshold $\vert a_x \vert > 10^{12}$, zero clipping) at $\Delta t = 2.0\times 10^{-4}$ and $\Delta t = 1.0\times 10^{-5}$.
* **Cell 4, Part 2 (Coefficient-Tamed Solvers & Matched Brownian Reference):** Implements step-dependent coefficient taming with exact analytical derivative consistency:

  $$
  b_h(a) = \frac{b(a)}{1 + h\vert b(a)\vert}, \qquad \sigma_h(a) = \frac{\sigma(a)}{1 + \sqrt{h}\,\sigma(a)}, \qquad \sigma_h'(a) = \frac{\sigma'(a)}{(1 + \sqrt{h}\,\sigma(a))^2}
  $$

  Generates a fine reference trajectory ($\Delta t_{\text{fine}} = 10^{-5}$, $T_{\text{total}} = 20.0$, $2{,}000{,}000$ steps, burn-in $2.0$, $N = 90{,}001$ post-burn-in samples) and sums increments ($\Delta W_{\text{coarse}} = \sum_{j=1}^{20} \Delta W_{\text{fine},j}$) so Tamed EM and Tamed Milstein share identical Brownian paths at $\Delta t_{\text{coarse}} = 2.0\times 10^{-4}$.
* **Cell 5 (Moving-Block Bootstrap & Histogram Bin Sensitivity):** Evaluates single-path statistical uncertainty via $1{,}000$-replicate paired moving-block bootstrap (`block_size = 200` samples, $450.005$ effective blocks) and tests histogram bin sensitivity across `60, 80, 120, 160, 240, 320` bins.
* **Cells 6–8 (10-Seed Independent Replication & Multi-Step Refinement):** Scales the matched Brownian comparison across **$10$ independent Brownian seeds** (`seed = 20261330` plus $9$ independent realizations) and **$4$ coarse step sizes** $\Delta t \in \{2.0\times 10^{-4}, 1.0\times 10^{-4}, 5.0\times 10^{-5}, 2.0\times 10^{-5}\}$ on a common $160$-bin support (Jeffreys pseudocount `0.5`).

### 3.3 Verified Quantitative Tables (`droplet_sde_l70.ipynb`)

#### Table 1A: Raw Unmodified Explicit Solver Blow-Up Audit (`Cell 4`)

| Time Step $\Delta t$ | Unmodified Explicit Scheme | Failure Rate ($5$ Replicates) | Median First-Failure Step | Failure Mechanism |
| :--- | :--- | :---: | :---: | :--- |
| **`2.0e-04`** | Raw EM | **`100.00%` (`5 / 5`)** | **`9` steps** (`t = 0.0018`) | Superlinear cubic drift & quadratic noise blow-up |
| **`2.0e-04`** | Raw Milstein | **`100.00%` (`5 / 5`)** | **`7` steps** (`t = 0.0014`) | Superlinear cubic drift & quadratic noise blow-up |
| **`1.0e-05`** | Raw EM | **`100.00%` (`5 / 5`)** | **`174` steps** (`t = 0.00174`) | Superlinear cubic drift & quadratic noise blow-up |
| **`1.0e-05`** | Raw Milstein | **`100.00%` (`5 / 5`)** | **`317` steps** (`t = 0.00317`) | Superlinear cubic drift & quadratic noise blow-up |

#### Table 1B: 10-Seed Coefficient-Tamed Distributional KL Divergence (`Cell 8`)

| Coarse Step $\Delta t$ | Tamed EM KL (nats) | Tamed Milstein KL (nats) | Paired KL Diff ($\text{EM} - \text{Milstein}$) | Mean Relative KL Reduction | Seeds Won by Milstein |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`2.0e-04`** | `0.364030` `(0.357999, 0.370061)` | **`0.186614`** `(0.181488, 0.191740)` | `+0.177416` `(0.175185, 0.179647)` | **`48.750%`** `(48.074%, 49.425%)` | **`10 / 10`** |
| **`1.0e-04`** | `0.240777` `(0.236164, 0.245390)` | **`0.119004`** `(0.115740, 0.122269)` | `+0.121772` `(0.118973, 0.124572)` | **`50.579%`** `(49.766%, 51.392%)` | **`10 / 10`** |
| **`5.0e-05`** | `0.124755` `(0.122990, 0.126521)` | **`0.059547`** `(0.058014, 0.061080)` | `+0.065208` `(0.064083, 0.066333)` | **`52.276%`** `(51.464%, 53.087%)` | **`10 / 10`** |
| **`2.0e-05`** | `0.027342` `(0.026636, 0.028049)` | **`0.010788`** `(0.010442, 0.011135)` | `+0.016554` `(0.015874, 0.017233)` | **`60.513%`** `(59.157%, 61.869%)` | **`10 / 10`** |

#### Table 1C: Time-Step Refinement & Pathwise Strong RMSE (`Cell 7`)

| Coarse Step $\Delta t$ | Tamed EM Pathwise RMSE | Tamed Milstein Pathwise RMSE | Tamed EM Pooled KL (nats) | Tamed Milstein Pooled KL (nats) |
| :--- | :---: | :---: | :---: | :---: |
| **`2.0e-04`** | `1.783977` `(1.765629, 1.802325)` | **`1.672317`** `(1.654477, 1.690156)` | `0.377708` | **`0.200692`** |
| **`1.0e-04`** | `1.710551` `(1.691986, 1.729116)` | **`1.524991`** `(1.507683, 1.542298)` | `0.244519` | **`0.123471`** |
| **`5.0e-05`** | `1.560487` `(1.541337, 1.579637)` | **`1.307473`** `(1.289825, 1.325121)` | `0.125110` | **`0.059959`** |
| **`2.0e-05`** | `1.195779` `(1.173982, 1.217577)` | **`0.822236`** `(0.792162, 0.852311)` | `0.027132` | **`0.010588`** |

Use code with caution.
(Empirical log-log RMSE convergence slopes: Tamed EM = 0.1739, Tamed Milstein = 0.3070; Single-path bootstrap at $\Delta t = 2.0\times 10^{-4}$: EM KL = 0.365842 vs. Milstein KL = 0.188230.)


## 4. Notebook 2 Deep Dive: nsc_direct_neural_gle.ipynb


### 4.1 Biological Dataset & Section IV Extension Rationale

To test SLR's Section IV (Outlook) on real living cell membranes, nsc_direct_neural_gle.ipynb processes the 5D spinning-disk confocal recording 6D_Arp66b_NSC2_time_20_sec_per_frame.tif (114 × 15 × 2 × 317 × 317, TZCYX, uint16, dividing Drosophila melanogaster larval-brain neural stem cell; LaFoya & Prehoda, 2026; Dryad DOI: 10.5061/dryad.tmpg4f5d1):
• Channel C0 (PLCδ-PH-mCherry): Plasma-membrane phosphoinositide sensor (extracted target).
• Channel C1 (Arp66b-GFP): Branched cortical actin sensor (audited in Cells 6–9 and strictly excluded prior to ridge tracking so actin fluorescence never contaminates membrane contours).

### 4.2 Complete Cell-by-Cell Execution Pipeline (Cells 1–12B)

1. Setup, TIFF Upload & Metadata Audit (Cells 1–5):
  * Configures deterministic seed (SEED = 20261201), loads the 5D microscopy stack via tifffile, and renders raw_microscopy_preview.png.
2. Multi-Channel & Z-Stack Quality Audit (Cells 6–7):
  * Computes per-plane SNR and dynamic range across all $15$ Z-slices for both C0 and C1 (cell6_channel_z_audit.json, cell6_membrane_z_montage.png, cell6_arp66b_z_montage.png).
  * Audits spectral bleed-through and 3D volumetric alignment (cell7_dual_channel_audit.json, cell7_dual_channel_overlay_montage.png, cell7_dual_channel_3d_projection.png), identifying optimal focal planes $Z \in {6, 7, 8}$ centered at $Z = 7$ (cell7_membrane_candidate_planes.png).
3. Intercellular-Bridge (ICB) ROI Localization & Channel Isolation (Cells 8–9):
  * Computes spatial contrast (cell8_membrane_contrast_heatmap.png) and edge gradients (cell8_membrane_gradient_heatmap.png) across $T = 46$ high-SNR frames ($\Delta t = 20\text{ s/frame}$, $900\text{ s}$ total window) to lock onto a drift-free ROI spanning the open intercellular-bridge plasma-membrane neck (cell8_icb_roi_audit.json, cell8_temporal_icb_roi_contact_sheet.png, cell8_temporal_roi_quality.png).
  * Isolates pure C0 membrane frames at $Z = 7$ (cell9_membrane_channel_only_z7.png) and archives C1 actin frames (cell9_arp66b_channel_only_z7.png, cell9_channel_comparison_z7.png, cell9_full_frame_coordinate_reference.png).
4. Initial, Bounded & Sub-Pixel Dynamic-Programming Contour Tracking (Cells 10, 10B, 10C):
  * Cell 10: Traces an initial seed contour (cell10_initial_contour_seed.png) and runs dynamic-programming ridge extraction (cell10_tracked_membrane_contours.png, cell10_H_st_heatmap.png, cell10_H_profiles.png).
  * Cell 10B: Adds spatial continuity bounds around a mean reference contour (cell10B_reference_contour.png) to eliminate boundary jump artifacts across all $46$ frames (cell10B_bounded_tracking.png, cell10B_tracking_quality.png, cell10B_H_st_heatmap.png).
  * Cell 10C: Refines integer-pixel ridge coordinates to sub-pixel precision via transverse parabolic interpolation (cell10C_subpixel_diagnostics.png, cell10C_temporal_movement.png) and verifies invariance across smoothing/window hyperparameters (cell10C_tracking_sensitivity.png, cell10C_H_st_sensitivity.png), saving cell10C_subpixel_interface_data.npz.
5. DCT-II Modal Decomposition & Empirical Violation of SLR Assumptions (Cell 11):
  * Projects sub-pixel normal interface fluctuations $H(s, t)$ onto orthogonal Discrete Cosine Transform (DCT-II) basis modes (cell11_cosine_mode_energy.png, cell11_modal_reconstruction.png, cell11_modal_time_series.png).
  * Audits temporal autocorrelation functions (cell11_modal_acf.png, cell11_acf_summary.csv) and equal-time cross-modal correlations (cell11_cross_modal_correlation.png, cell11_cross_modal_correlation.csv), discovering $\vert\mathcal{C}_{ij}\vert = 0.8934 \gg 0.005$—a $178\times$ violation of SLR's uncoupled mode assumption—and exports cell11_modal_training_data.npz (30 train / 7 validation / 7 test chronological transitions).
6. Prony-Free Direct Neural GLE–Milstein vs. Uncoupled SLR–EM Ablation (Cells 12 & 12B):
  * Cell 12: Trains a coupled nonlinear drift $\mathbf{f}\theta(\mathbf{q})$ and state-dependent multiplicative diffusion $\boldsymbol{\Sigma}\theta(\mathbf{q})$ neural SDE integrated via Milstein updates (with autograd diffusion Jacobians) without Prony memory states (cell12_direct_neural_gle_milstein.pt, cell12_training_curve.png, cell12_diffusion_audit.png, cell12_milstein_rollout.png, cell12_rollout_uncertainty.png).
  * Cell 12B: Reproduces Khiangte et al.'s uncoupled polynomial SLR–EM baseline (cell12B_slr_coefficients.csv, cell12B_slr_em_rollouts.npz) and compares both models head-to-head (cell12B_comparison_table.csv, cell12B_slr_vs_neural_gle_rollout.png, cell12B_slr_vs_neural_gle_metrics.png). Auditing innovation autocorrelation (cell12B_residual_autocorrelation.png) reveals significant unmodeled temporal correlation, proving the necessity of Phase II $L_1$-Prony viscoelastic memory kernels.

### 4.3 Summary Table of nsc_direct_neural_gle.ipynb Pipeline Stages & Outputs


| Notebook Stage | Key Operation Performed | Primary Diagnostic Plots | Exported Data & Checkpoints |
| :--- | :--- | :--- | :--- |
| Cells 6–7 | 5D TIFF SNR audit & Z-plane selection ($Z=7$) | cell6_membrane_z_montage.png, cell7_dual_channel_3d_projection.png | cell6_channel_z_audit.json, cell7_dual_channel_audit.json |
| Cells 8–9 | Drift-free ICB ROI crop & pure C0 isolation | cell8_membrane_contrast_heatmap.png, cell9_channel_comparison_z7.png | cell8_icb_roi_audit.json, cell9_isolated_channel_audit.json |
| Cells 10–10C | Bounded DP contour tracking & parabolic sub-pixel fit | cell10B_bounded_tracking.png, cell10C_subpixel_diagnostics.png | cell10C_subpixel_interface_data.npz, cell10C_refinement_report.json |
| Cell 11 | Orthogonal DCT-II modal projection & correlation audit | cell11_modal_time_series.png, cell11_cross_modal_correlation.png, cell11_modal_acf.png | cell11_modal_training_data.npz (30/7/7 split, $\vert\mathcal{C}_{ij}\vert = 0.8934$) |
| Cell 12 | Prony-free Direct Neural GLE–Milstein training & rollouts | cell12_training_curve.png, cell12_diffusion_audit.png, cell12_milstein_rollout.png | cell12_direct_neural_gle_milstein.pt, cell12_milstein_rollouts.npz |
| Cell 12B | Uncoupled SLR–EM baseline & residual ACF audit | cell12B_slr_vs_neural_gle_rollout.png, cell12B_slr_vs_neural_gle_metrics.png, cell12B_residual_autocorrelation.png | cell12B_comparison_table.csv, cell12B_report.json |


### 4.4 Key Visual Gallery from nsc_direct_neural_gle.ipynb

#### Stage A: Live Fluorescence Microscopy, ICB Localization, Sub-Pixel Ridge Tracking & Modal Energy (`Cells 6–11`)

1. **Dual-Channel Z-Stack & Temporal ICB ROI Localization (`Cells 6–8`):**
   - Raw 5D spinning-disk confocal stack (`6D_Arp66b_NSC2_time_20_sec_per_frame.tif`, `114 × 15 × 2 × 317 × 317`, `TZCYX`) separates **Channel `C0` (`PLCδ-PH-mCherry`, plasma membrane)** from **Channel `C1` (`Arp66b-GFP`, cortical actin)**.
   - Z-plane SNR auditing selects optimal focal plane **$Z = 7$** (`Z ∈ {6, 7, 8}`), while spatial contrast and transverse gradient heatmaps localize a drift-free Region of Interest (ROI) spanning the open **Intercellular Bridge (ICB)** across $T = 46$ high-SNR frames ($\Delta t = 20\text{ s}$, $900\text{ s}$ window).

**Exact Plots for Stage A (`shared_data/drosophila_nsc_preprocessing/`):**

- **Raw Microscopy & Z-Stack Audits (`Cells 6–7`):**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/raw_microscopy_preview.png" width="48%" alt="Raw Microscopy Preview"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell6_membrane_z_montage.png" width="48%" alt="Membrane Z Montage"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell6_arp66b_z_montage.png" width="48%" alt="Arp66b Z Montage"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell7_membrane_candidate_planes.png" width="48%" alt="Membrane Candidate Planes"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell7_dual_channel_overlay_montage.png" width="48%" alt="Dual Channel Overlay Montage"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell7_dual_channel_3d_projection.png" width="48%" alt="Dual Channel 3D Projection"/>
</p>

- **Dual-Channel ICB Localization & Full Temporal ROI Audit (`Cell 8`):**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_membrane_contrast_heatmap.png" width="48%" alt="Membrane Contrast Heatmap"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_membrane_gradient_heatmap.png" width="48%" alt="Membrane Gradient Heatmap"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_magnified_icb_candidate_roi.png" width="48%" alt="Magnified ICB Candidate ROI"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_temporal_icb_roi_contact_sheet.png" width="48%" alt="Temporal ICB ROI Contact Sheet"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_temporal_roi_quality.png" width="65%" alt="Temporal ROI Quality"/>
</p>

2. **Isolated Membrane Inspection & Bounded Sub-Pixel Tracking (`Cells 9–10C`):**
   - Channel `C1` (`Arp66b-GFP`) is strictly excluded so actin fluorescence never contaminates membrane contours (`cell9_channel_comparison_z7.png`).
   - Initial dynamic-programming (DP) contour tracking (`Cell 10`) is constrained within spatial continuity bounds around a mean reference contour (`Cell 10B`) to eliminate boundary jumps, then refined to **sub-pixel precision** via transverse parabolic interpolation (`Cell 10C`) to yield the local normal displacement field $H(s, t)$.

- **Isolated Membrane Channel Inspection (`Cell 9`):**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell9_membrane_channel_only_z7.png" width="48%" alt="Membrane Channel Only Z7"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell9_arp66b_channel_only_z7.png" width="48%" alt="Arp66b Channel Only Z7"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell9_channel_comparison_z7.png" width="48%" alt="Channel Comparison Z7"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell9_full_frame_coordinate_reference.png" width="48%" alt="Full Frame Coordinate Reference"/>
</p>

- **Tracked Interface Quality Diagnosis, Local Normal Displacement Field & Profiles (`Cells 10 & 10B`):**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_initial_contour_seed.png" width="48%" alt="Initial Contour Seed"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_tracked_membrane_contours.png" width="48%" alt="Tracked Membrane Contours"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_tracking_quality.png" width="48%" alt="Tracking Quality"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_H_st_heatmap.png" width="48%" alt="H_st Heatmap"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_H_profiles.png" width="48%" alt="H Profiles"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_initial_seed.png" width="48%" alt="Initial Seed B"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_reference_contour.png" width="48%" alt="Reference Contour"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_bounded_tracking.png" width="48%" alt="Bounded Tracking"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_tracking_quality.png" width="48%" alt="Tracking Quality B"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_H_st_heatmap.png" width="48%" alt="H_st Heatmap B"/>
</p>

- **Sub-Pixel Interface Refinement & Parameter Sensitivity Summary (`Cell 10C`):**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_subpixel_diagnostics.png" width="48%" alt="Subpixel Diagnostics"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_temporal_movement.png" width="48%" alt="Temporal Movement"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_tracking_sensitivity.png" width="48%" alt="Tracking Sensitivity"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_H_st_sensitivity.png" width="48%" alt="H_st Sensitivity"/>
</p>

3. **Orthogonal DCT-II Spatial Cosine Mode Decomposition (`Cell 11`):**
   - Projecting $H(s, t)$ onto orthogonal Discrete Cosine Transform (DCT-II) basis modes extracts reduced-order modal coordinates $\mathbf{q}(t)$, proving strong equal-time cross-modal coupling (**$\vert\mathcal{C}_{ij}\vert = 0.8934 \gg 0.005$**) and persistent viscoelastic autocorrelation tails.

- **Spatial Cosine Mode Energy & Modal Audit (`Cell 11`):**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_cosine_mode_energy.png" width="48%" alt="Cosine Mode Energy"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_modal_reconstruction.png" width="48%" alt="Modal Reconstruction"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_modal_time_series.png" width="48%" alt="Modal Time Series"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_modal_acf.png" width="48%" alt="Modal ACF"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_cross_modal_correlation.png" width="65%" alt="Cross Modal Correlation"/>
</p>

---

#### Stage B: Prony-Free Direct Neural GLE–Milstein Training, Diffusion Audit & SLR–EM Comparison (`Cells 12 & 12B`)

1. **Direct Neural GLE–Milstein (`Cell 12`):**
   - Models coupled nonlinear drift $\mathbf{f}_\theta(\mathbf{q})$ and state-dependent multiplicative diffusion $\boldsymbol{\Sigma}_\theta(\mathbf{q})$ on the top DCT-II modes (`[4, 1, 2]`, chronological `30 / 7 / 7` split, $\Delta t = 20\text{ s}$) *without* Prony auxiliary memory states, integrated via Milstein updates (retaining autograd diffusion Jacobians).

**Exact Plots for Stage B (`01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/`):**

- **Direct Neural GLE–Milstein Training & Rollouts (`Cell 12`):**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_training_curve.png" width="48%" alt="Training Curve"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_one_step_predictions.png" width="48%" alt="One Step Predictions"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_milstein_rollout.png" width="48%" alt="Milstein Rollout"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_rollout_uncertainty.png" width="48%" alt="Rollout Uncertainty"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_diffusion_audit.png" width="65%" alt="Diffusion Audit"/>
</p>

2. **Uncoupled SLR–EM Baseline & Residual ACF Proof (`Cell 12B`):**
   - Reproduces Khiangte et al.'s uncoupled polynomial Langevin regression baseline per mode (`a0 + a1*q + a3*q^3`, Euler–Maruyama integration).
   - Innovation autocorrelation (`cell12B_residual_autocorrelation.png`) reveals significant unwhitened lag correlation, proving that instantaneous Markovian drift alone cannot capture cortical viscoelastic memory—motivating **Notebook 2 (`exp_2_notebook/`)**.

- **SLR–EM Comparison & Residual Autocorrelation (`Cell 12B`):**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_slr_vs_neural_gle_rollout.png" width="48%" alt="SLR vs Neural GLE Rollout"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_slr_vs_neural_gle_metrics.png" width="48%" alt="SLR vs Neural GLE Metrics"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_residual_autocorrelation.png" width="65%" alt="Residual Autocorrelation"/>
</p>

---

## 5. How to Run Both Notebooks in Google Colab

### 5.1 Running droplet_sde_l70.ipynb (Zero External Data Needed)

1. Open notebooks/exp_1_notebook/droplet_sde_l70.ipynb in Google Colab (Runtime → Change runtime type → Python 3).
2. Run all cells sequentially (Cells 1–8). The notebook automatically clones Khiangte et al.'s reference repository (utils.py), runs the raw blow-up audit, executes the 10-seed Tamed EM vs. Milstein benchmark and 4-step refinement, and exports a downloadable .zip archive of all plots and JSON reports.

### 5.2 Running nsc_direct_neural_gle.ipynb

1. Open notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb in Google Colab.
2. Install required packages (tifffile, imagecodecs, scikit-image, torch, scipy, pandas, matplotlib).
3. Fast Execution Mode (Recommended): Clone this repository and load ../../shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz directly in Cell 12 and Cell 12B to reproduce all Direct Neural GLE–Milstein and SLR–EM models in minutes.
4. Full From-Scratch Mode: Download 6D_Arp66b_NSC2_time_20_sec_per_frame.tif (657.01 MB) from Dryad (DOI: 10.5061/dryad.tmpg4f5d1), upload it via the Colab file-picker cell, and execute Cells 4–12B sequentially.
