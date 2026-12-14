<h1 align="center">🧫 Live <em>Drosophila</em> Neural Stem-Cell Membrane Dataset</h1>

<p align="center"><strong>Shared Experimental Data · Neural GLE Research</strong></p>

<p align="center">
  <strong><img src="assets/workflow_dataprocessing.gif" alt="Workflow Data Processing" width="94%" /></strong>
</p>

---

## 🧬 Research Overview

This directory contains the experimental preprocessing pipeline and derived datasets for studying **non-Markovian viscoelastic plasma-membrane fluctuations** in live dividing *Drosophila melanogaster* neural stem cells (NSCs).

The dataset provides experimentally extracted membrane-interface dynamics $H(s,t)$ and their corresponding Discrete Cosine Transform (DCT-II) modal coordinates $\mathbf{q}(t)$, serving as the biological benchmark for the **Neural Generalized Langevin Equation (Neural GLE)** framework.

<table>
  <tr>
    <td width="50%"><strong>Experimental System</strong><br>Live dividing <em>Drosophila</em> larval-brain NSC</td>
    <td width="50%"><strong>Imaging Channel</strong><br><code>C0</code> · PLCδ-PH-mCherry</td>
  </tr>
  <tr>
    <td><strong>Temporal Resolution</strong><br>20 seconds per frame</td>
    <td><strong>Recording Length</strong><br>46 frames · 900 seconds</td>
  </tr>
  <tr>
    <td><strong>Primary Observable</strong><br><em>H</em>(<em>s</em>, <em>t</em>) and <strong>q</strong>(<em>t</em>)</td>
    <td><strong>Inference Setting</strong><br>Strict <code>q</code>-only observability</td>
  </tr>
</table>

### 📊 Key Experimental Findings

| Diagnostic | Observed Result |
|---|---:|
| Maximum equal-time cross-modal correlation | **0.8934** |
| SLR uncoupled-mode reference threshold | 0.005 |
| Primary optical plane | $Z=7$ |
| Spatial modes | DCT-II |
| Temporal sampling | 20 s |
| Chronological transitions | 30 / 7 / 7 |

> [!NOTE]
> **Research Motivation**
>
> The experimentally observed cross-modal dependence and persistent temporal correlations motivate extending independent-mode, memoryless Langevin regression toward coupled non-Markovian dynamics with learned memory kernels and partially observable latent states.

---

# 🔬 01 · Scientific Motivation

## From Turbulent Fluid Interfaces to Living Cell Membranes

### 1.1 Limitations of Stochastic Langevin Regression

In *Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods*, Khiangte et al. ([arXiv:2603.02341v1](https://arxiv.org/abs/2603.02341), 2026) formulate Stochastic Langevin Regression (SLR) and validate it using Direct Numerical Simulation (DNS) data of binary fluid droplets in homogeneous isotropic turbulence.

The framework provides an interpretable reduced-order Langevin description of fluctuating fluid interfaces. However, its simplifying assumptions create important challenges when extending the approach to biological membranes.

**Three assumptions motivate this extension:**

**A. Independent Spatial Modes**

$$
\vert{}\mathcal{C}_{ij}\vert{} < 0.005
$$

Negligible equal-time cross-modal correlations allow spatial modes to be modeled independently.

**B. Markovian Dynamics**

Memory effects are neglected by selecting a suitable lag time $\tau$, with stochastic forcing approximated as delta-correlated white noise.

**C. Homogeneous Fluid Interface**

The original benchmark considers turbulent binary-fluid droplets rather than actively regulated biological membranes with viscoelastic scaffolding.

### 1.2 The Biological Extension

Living plasma membranes are mechanically coupled to the underlying cytoskeleton and surrounded by a complex intracellular environment.

These properties motivate three extensions:

| Physical Mechanism | Modeling Implication |
|---|---|
| Viscoelastic membrane–cortex interactions | Non-Markovian memory |
| Coupling between membrane wavelengths | Coupled modal dynamics |
| Thermal and active fluctuations | Temporally correlated stochastic forcing |

In particular, the active actin cortex, membrane tension, and surrounding cytoplasm can contribute to persistent mechanical correlations and complex relaxation behavior.

The Neural GLE framework investigates these effects through learned memory representations and latent-state inference.

### 1.3 Why This Experimental Dataset?

The selected recording, 📄 `6D_Arp66b_NSC2_time_20_sec_per_frame.tif`, captures a dividing *Drosophila* larval-brain neural stem cell using dual-channel spinning-disk confocal microscopy.

Its relevance comes from five experimental characteristics:

1. **Independent fluorescence channels:** Plasma membrane (`C0`: `PLCδ-PH-mCherry`) and cortical actin (`C1`: `Arp66b-GFP`) are separately labeled.
2. **Intercellular bridge geometry:** The dynamic intercellular bridge (ICB) provides a quasi-one-dimensional membrane contour suitable for interface reconstruction.
3. **Temporal sampling:** A 20-second sampling interval across 46 frames provides a 900-second observation window.
4. **Strong modal dependence:** The measured modal correlation reaches 0.8934, substantially exceeding the 0.005 reference used for the SLR uncoupled-mode assumption.
5. **Partial observability:** Auxiliary memory variables and colored-noise states are latent computational quantities, making the dataset suitable for evaluating inference from observed $\mathbf{q}(t)$ alone.

---

# 🧪 02 · Experimental Dataset

## 📷 Acquisition Specifications

| Parameter | Description |
|---|---|
| Raw recording | `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` |
| Organism | *Drosophila melanogaster* |
| Specimen | Dividing larval-brain neural stem cell |
| Biological structure | Intercellular bridge plasma-membrane neck |
| Imaging technique | Spinning-disk confocal fluorescence microscopy |
| Acquisition dimensions | $X,Y,Z,C,T$ |
| Channel C0 | `PLCδ-PH-mCherry` |
| Channel C1 | `Arp66b-GFP` |
| Selected optical planes | $Z=6,7,8$ |
| Primary focal plane | $Z=7$ |
| Temporal interval | 20 seconds/frame |
| Total frames | 46 |
| Observation duration | 900 seconds |
| Data partition | 30 training / 7 validation / 7 test transitions |

### 🧫 Fluorescence Channel Assignment

| Channel | Fluorescence Marker | Role |
|---|---|---|
| `C0` | PLCδ-PH-mCherry | Primary plasma-membrane extraction |
| `C1` | Arp66b-GFP | Independent cortical-actin diagnostic |

The actin channel is retained for structural comparison and quality auditing but excluded from the membrane ridge-tracking input.

---

# ⚙️ 03 · Experimental Preprocessing Pipeline

All preprocessing artifacts are generated through 📄 `notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb`, and the implementation is organized under 📁 `src/neural_gle_research/preprocessing/`. The complete workflow consists of five stages.

## 🔍 Stage 01 — Multi-Channel and Z-Stack Quality Audit

**Notebook cells:** 6–7

- Inspected raw 5D TIFF metadata and fluorescence intensity distributions.
- Evaluated signal-to-noise characteristics across optical Z-planes.
- Compared membrane and actin fluorescence channels.
- Generated Z-plane montages and dual-channel 3D projections.
- Selected $Z=7$ as the primary focal plane, retaining neighboring planes $Z=6,8$ for quality assessment.

**Principal outputs:**

- `cell6_channel_z_audit.json`
- `cell6_membrane_z_montage.png`
- `cell6_arp66b_z_montage.png`
- `cell7_dual_channel_audit.json`
- `cell7_dual_channel_overlay_montage.png`
- `cell7_dual_channel_3d_projection.png`

## 📍 Stage 02 — Intercellular-Bridge Localization and Channel Isolation

**Notebook cells:** 8–9

- Computed spatial intensity-contrast and edge-gradient heatmaps.
- Localized a fixed region of interest spanning the intercellular bridge.
- Audited temporal ROI quality across all 46 frames.
- Isolated the membrane fluorescence channel (`C0`).
- Archived the actin channel (`C1`) for independent structural comparison.

**Principal outputs:**

- `cell8_icb_roi_audit.json`
- `cell8_membrane_contrast_heatmap.png`
- `cell8_membrane_gradient_heatmap.png`
- `cell8_magnified_icb_candidate_roi.png`
- `cell8_temporal_icb_roi_contact_sheet.png`
- `cell8_temporal_roi_quality.png`
- `cell9_isolated_channel_audit.json`
- `cell9_membrane_channel_only_z7.png`
- `cell9_arp66b_channel_only_z7.png`
- `cell9_channel_comparison_z7.png`

## 📐 Stage 03 — Initial and Bounded Dynamic-Programming Contour Tracking

**Notebook cells:** 10–10B

- Initialized a membrane-ridge seed contour.
- Formulated ridge extraction as a bounded dynamic-programming shortest-path problem.
- Enforced spatial continuity constraints relative to a reference contour.
- Suppressed boundary-jump artifacts across the complete temporal recording.
- Extracted the membrane displacement field $H(s,t)$ along arc-length coordinate $s$.

**Principal outputs:**

- `cell10_initial_contour_seed.png`
- `cell10_tracked_membrane_contours.png`
- `cell10_H_st_heatmap.png`
- `cell10B_bounded_tracking.png`
- `cell10B_reference_contour.png`
- `cell10B_H_st_data.npz`
- `cell10B_extraction_report.json`

## 🎯 Stage 04 — Sub-Pixel Refinement and Sensitivity Analysis

**Notebook cell:** 10C

- Refined integer-pixel ridge coordinates through local transverse parabolic interpolation.
- Obtained sub-pixel membrane displacement estimates.
- Evaluated sensitivity across smoothing and search-window configurations.
- Generated final refined interface data.

**Principal outputs:**

- `cell10C_subpixel_diagnostics.png`
- `cell10C_temporal_movement.png`
- `cell10C_tracking_sensitivity.png`
- `cell10C_H_st_sensitivity.png`
- `cell10C_parameter_sensitivity.csv`
- `cell10C_subpixel_interface_data.npz`
- `cell10C_refinement_report.json`

## 📈 Stage 05 — DCT-II Modal Decomposition and Statistical Audit

**Notebook cell:** 11

The extracted interface field is projected onto orthogonal DCT-II spatial basis functions:

$$
H(s,t)\longrightarrow\mathbf{q}(t)
$$

The resulting modal coordinates are subsequently examined through:

- Modal energy spectra.
- Temporal autocorrelation functions.
- Equal-time cross-modal correlation matrices.
- Modal reconstruction diagnostics.

**Principal outputs:**

- `cell11_cosine_mode_energy.png`
- `cell11_modal_time_series.png`
- `cell11_modal_reconstruction.png`
- `cell11_modal_acf.png`
- `cell11_cross_modal_correlation.png`
- `cell11_cross_modal_correlation.csv`
- `cell11_acf_summary.csv`
- `cell11_modal_audit_report.json`
- `cell11_modal_training_data.npz`

---

# 📊 04 · Empirical Findings

## 4.1 Strong Inter-Mode Correlation

The dominant spatial modes `[4, 1]` exhibit an equal-time cross-modal correlation magnitude of:

$$
\boxed{\vert{}\mathcal{C}_{ij}\vert{}=0.8934}
$$

This is substantially greater than the reference threshold of 0.005 associated with the uncoupled-mode assumption in the SLR benchmark.

The observation motivates explicitly accounting for cross-modal dependence during Neural GLE training.

## 4.2 Persistent Temporal Correlations

The modal autocorrelation functions exhibit slowly decaying tails and damped oscillatory behavior across multiple sampling intervals.

These observations motivate investigating memory-dependent dynamics rather than imposing a purely memoryless stochastic description.

## 4.3 Implications for Neural GLE

| Experimental Observation | Neural GLE Research Direction |
|---|---|
| Strong cross-modal correlation | Coupled modal representation |
| Persistent temporal correlations | Non-Markovian memory kernels |
| Hidden auxiliary states | Latent-state inference |
| Correlated stochastic forcing | Colored-noise modeling |
| Discrete temporal observations | Milstein integration and sequential filtering |

> [!IMPORTANT]
> **Observability constraint:** The microscope directly measures fluorescence-derived membrane fluctuations. Auxiliary memory variables $(\mathbf{z}_k^c,\mathbf{z}_k^s)$ and colored-noise processes $\boldsymbol{\eta}(t)$ are not directly measured; they must be inferred computationally from the observed modal coordinates $\mathbf{q}(t)$.

---

# 🗂️ 05 · Directory Structure

The preprocessing directory contains the complete collection of intermediate audits, extracted interface fields, statistical diagnostics, and final modal archives (55 files in flat layout).

📁 `shared_data/` → 📁 `drosophila_nsc_preprocessing/`

<table>
<tr>
<td valign="top" width="50%">

```text
├── 📄 README.md
├── 📄 raw_microscopy_preview.png
├── 📄 cell6_channel_z_audit.json
├── 📄 cell6_membrane_z_montage.png
├── 📄 cell6_arp66b_z_montage.png
├── 📄 cell7_dual_channel_audit.json
├── 📄 cell7_membrane_candidate_planes.png
├── 📄 cell7_dual_channel_overlay_montage.png
├── 📄 cell7_dual_channel_3d_projection.png
├── 📄 cell8_icb_roi_audit.json
├── 📊 cell8_full_temporal_roi_audit.csv
├── 📄 cell8_membrane_contrast_heatmap.png
├── 📄 cell8_membrane_gradient_heatmap.png
├── 📄 cell8_magnified_icb_candidate_roi.png
├── 📄 cell8_temporal_icb_roi_contact_sheet.png
├── 📄 cell8_temporal_roi_quality.png
├── 📄 cell9_isolated_channel_audit.json
├── 📄 cell9_membrane_channel_only_z7.png
├── 📄 cell9_arp66b_channel_only_z7.png
├── 📄 cell9_channel_comparison_z7.png
├── 📄 cell9_full_frame_coordinate_reference.png
├── 📄 cell10_initial_contour_seed.png
├── 📄 cell10_tracked_membrane_contours.png
├── 📄 cell10_tracking_quality.png
├── 📊 cell10_contour_tracking_quality.csv
├── 📄 cell10_H_st_heatmap.png
├── 📄 cell10_H_st_interface_data.npz
├── 📊 cell10_H_st_pointwise.csv
└── 📄 cell10_H_profiles.png
```

</td>
<td valign="top" width="50%">

```text
├── 📄 cell10_interface_extraction_report.json
├── 📄 cell10B_initial_seed.png
├── 📄 cell10B_reference_contour.png
├── 📄 cell10B_bounded_tracking.png
├── 📄 cell10B_tracking_quality.png
├── 📊 cell10B_tracking_quality.csv
├── 📄 cell10B_H_st_heatmap.png
├── 📄 cell10B_H_st_data.npz
├── 📊 cell10B_H_st_pointwise.csv
├── 📄 cell10B_extraction_report.json
├── 📄 cell10C_subpixel_diagnostics.png
├── 📄 cell10C_temporal_movement.png
├── 📄 cell10C_tracking_sensitivity.png
├── 📄 cell10C_H_st_sensitivity.png
├── 📄 cell10C_subpixel_interface_data.npz
├── 📊 cell10C_H_st_pointwise.csv
├── 📊 cell10C_parameter_sensitivity.csv
├── 📄 cell10C_refinement_report.json
├── 📄 cell11_cosine_mode_energy.png
├── 📄 cell11_modal_time_series.png
├── 📄 cell11_modal_reconstruction.png
├── 📄 cell11_modal_acf.png
├── 📊 cell11_acf_summary.csv
├── 📄 cell11_cross_modal_correlation.png
├── 📊 cell11_cross_modal_correlation.csv
├── 📊 cell11_modal_coefficients.csv
├── 📄 cell11_modal_audit_report.json
└── 📄 cell11_modal_training_data.npz
```

</td>
</tr>
</table>

---

# 💻 06 · Loading the Processed Dataset

The two primary NumPy archives provide the interface displacement field and its DCT-II modal representation.

### 6.1 Primary Modal Coordinates — $\mathbf{q}(t)$

Used for downstream SDE training, Neural GLE inference, and rollout evaluation.

```python
import numpy as np

data_dir = "shared_data/drosophila_nsc_preprocessing/"
modal_archive = np.load(data_dir + "cell11_modal_training_data.npz", allow_pickle=True)
print("Modal archive keys:", list(modal_archive.keys()))
```

### 6.2 Final Sub-Pixel Interface Field — $H(s,t)$

Contains the refined membrane displacement field extracted through bounded tracking and parabolic sub-pixel refinement.

```python
interface_archive = np.load(data_dir + "cell10C_subpixel_interface_data.npz", allow_pickle=True)
print("Interface archive keys:", list(interface_archive.keys()))
```

---

# 🧩 07 · Downstream Neural GLE Experiments

The shared experimental dataset supports two complementary experimental phases using the shared preprocessing archives rather than independently repeating the microscopy extraction pipeline.

<table>
  <tr>
    <th align="left" width="28%">Research Phase</th>
    <th align="left" width="36%">Notebook</th>
    <th align="left" width="36%">Archived Results</th>
  </tr>
  <tr>
    <td><strong>Phase I — Direct Neural GLE Ablation</strong></td>
    <td><code>notebooks/exp_1_notebook/<br>nsc_direct_neural_gle.ipynb</code></td>
    <td><code>01_milstein_and_direct_neural_gle/<br>nsc_direct_neural_gle/</code></td>
  </tr>
  <tr>
    <td><strong>Phase II — Prony Neural GLE Benchmark</strong></td>
    <td><code>notebooks/exp_2_notebook/<br>drosophila_nsc_qonly_prony.ipynb</code></td>
    <td><code>02_prony_neural_gle_viscoelastic/<br>drosophila_nsc_qonly_prony/</code></td>
  </tr>
</table>

- **Phase I — Direct Neural GLE:** Establishes the direct Neural GLE baseline using experimentally extracted membrane modal coordinates.
- **Phase II — Prony Neural GLE:** Investigates non-Markovian viscoelastic dynamics through Prony memory representations and sequential latent-state inference under strict `q`-only observability.

---

# 📚 08 · Reproducibility and Data Provenance

The complete experimental preprocessing workflow is documented in 📄 `notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb`. The primary data dependencies are:

| Data Product | Archive |
|---|---|
| Original experimental recording | `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` |
| Sub-pixel interface displacement | `cell10C_subpixel_interface_data.npz` |
| DCT-II modal coordinates | `cell11_modal_training_data.npz` |
| Cross-modal correlation audit | `cell11_cross_modal_correlation.csv` |
| Modal autocorrelation audit | `cell11_acf_summary.csv` |

All derived outputs should be interpreted in conjunction with the original experimental recording and its associated preprocessing diagnostics.

### 📖 Primary Dataset Citation

When using the original microscopy recording or its derived modal coordinates, cite the original experimental dataset alongside this repository.

```bibtex
@dataset{lafoya2026drosophila_dryad,
  author    = {LaFoya, B. and Prehoda, K. E.},
  title     = {Live spinning-disk confocal fluorescence time-lapse of dividing Drosophila neural stem cells (6D_Arp66b_NSC2_time_20_sec_per_frame.tif)},
  year      = {2026},
  publisher = {Dryad Digital Repository},
  doi       = {10.5061/dryad.tmpg4f5d1}
}
```

---

<p align="center"><strong>NEURAL GLE RESEARCH</strong><br><em>Experimental Membrane Dynamics · Non-Markovian Modeling · Partial Observability</em></p>
