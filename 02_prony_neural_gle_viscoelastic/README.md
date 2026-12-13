# Phase II: Coupled $L_1$-Prony Neural GLE–Milstein (`02_prony_neural_gle_viscoelastic/`)

<p align="center"><strong>Damped-Oscillatory Prony Kernel (Eqs. 1–6) → Mercer Colored Noise (Eqs. 7–8) → Strict <code>q</code>-Only Kalman Rollouts</strong></p>

<table>
  <tr>
    <td width="33%" align="center"><strong>Sub-Experiment 2A</strong><br><code>synthetic_viscoelastic_2mode/</code></td>
    <td width="34%" align="center"><strong>Sub-Experiment 2B</strong><br><code>drosophila_nsc_qonly_prony/</code> (Cell 13)</td>
    <td width="33%" align="center"><strong>Complexity &amp; Observability</strong><br>$O(N)$ Auxiliary States · Strict <code>q</code>-Only</td>
  </tr>
</table>

---

## 01 · Proposal Formulation & Governing Equations

In *Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods* (Khiangte et al., [arXiv:2603.02341v1](https://arxiv.org), 2026), Stochastic Langevin Regression (SLR) assumes uncoupled spatial modes ($\vert\mathcal{C}_{ij}\vert < 0.005$), Markovian memory decay, and delta-correlated white noise. However, **Section IV (Outlook)** identifies **biological cell membranes** as a key frontier—where actin–spectrin cortical viscoelasticity produces strong inter-mode coupling (**$\vert\mathcal{C}_{ij}\vert = 0.8934 \gg 0.005$**) and persistent non-Markovian memory.

As derived in Section II of our research proposal (*Neural Generalized Langevin Extension of SLR for Complex Fluid–Structure Interactions in Cell Membranes*), **Phase II** replaces SLR's memoryless dynamics with a structured **Neural Generalized Langevin Equation (Neural GLE)**:

$$d\mathbf{q}(t) = \left[\mathbf{f}_\theta(\mathbf{q}(t)) - \sum_{k=1}^{M} \mathbf{C}_k \mathbf{z}_k^c(t) + \boldsymbol{\Sigma}_c(\mathbf{q}(t))\boldsymbol{\eta}(t)\right]dt + \boldsymbol{\Sigma}_w(\mathbf{q}(t))\,d\mathbf{W}_1(t) \qquad (\text{Eq. } 1)$$

1. **$L_1$-Regularized Damped-Oscillatory Prony Memory (`Eqs. 2–6`):**

   Instead of an opaque black-box recurrent network, the viscoelastic memory kernel is parameterized *ante hoc* as an $M$-component damped-oscillatory Prony series with $L_1$ sparsity penalty $\lambda_1 \sum_{k=1}^M \Vert \mathbf{C}_k \Vert_1$ and characteristic relaxation timescales $\tau_k = 1/\gamma_k$:

   $$\boldsymbol{\Gamma}_\theta(t) = \sum_{k=1}^{M} \mathbf{C}_k e^{-\gamma_k t}\cos(\omega_k t) \qquad (\text{Eq. } 2)$$

   Exploiting the exponential–trigonometric semigroup structure converts the $O(N^2)$ history integral into an **$O(MN)$ (linear $O(N)$ for fixed $M$)** Markovian auxiliary-state system:

   $$d\mathbf{z}_k^c = \left[\mathbf{q} - \gamma_k \mathbf{z}_k^c - \omega_k \mathbf{z}_k^s\right]dt, \qquad d\mathbf{z}_k^s = \left[\omega_k \mathbf{z}_k^c - \gamma_k \mathbf{z}_k^s\right]dt \qquad (\text{Eq. } 6)$$

2. **Mercer-Based Colored Environmental Forcing (`Eqs. 7–8`):**

   Temporally correlated bath and active cytoskeletal fluctuations $\boldsymbol{\eta}(t)$ are modeled via a truncated Mercer covariance eigenmode decomposition $C(t,s) = \sum_{k=1}^\infty \lambda_k \phi_k(t)\phi_k(s)$ realized by a white-noise-driven state-space filter:

   $$d\boldsymbol{\eta}(t) = -\boldsymbol{\Lambda}\boldsymbol{\eta}(t)\,dt + \mathbf{B}\,d\mathbf{W}_2(t) \qquad (\text{Eq. } 7)$$

3. **Augmented State-Space Milstein Integration (`Eq. 9`):**

   The full augmented Markovian state vector $\mathbf{X}(t) = [\mathbf{q}(t), \mathbf{z}_1^c, \mathbf{z}_1^s, \dots, \mathbf{z}_M^c, \mathbf{z}_M^s, \boldsymbol{\eta}(t)]$ is integrated forward using the **Milstein scheme** (retaining multiplicative white-noise Itô derivative corrections).

> [!NOTE]
> **Two-Part Notebook Execution (`notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb`)**
>
> - **Sub-Experiment 2A — `synthetic_viscoelastic_2mode/` (`Experiment 2`):** Generates a controlled 2-mode coupled viscoelastic membrane trajectory with ground-truth damped-oscillatory memory $\Gamma(t) = C e^{-\gamma t}\cos(\omega t)$ and colored noise $\boldsymbol{\eta}(t)$. Trains the Structured Prony Neural GLE (`experiment2_structured_prony_gle.pt`), verifies recovery of autocorrelation $C(\tau)$ and stationary densities against Markovian SLR, and empirically benchmarks **$O(N)$ linear auxiliary-state runtime scaling** vs. $O(N^2)$ direct history integration (`experiment2_runtime_scaling.csv`).
>
> - **Sub-Experiment 2B — `drosophila_nsc_qonly_prony/` (`Cell 13`):** Applies the Structured $L_1$-Prony Neural GLE–Milstein model to the live *Drosophila* neural stem-cell (NSC) plasma-membrane dataset (`shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz`, $\Delta t = 20\text{ s}$, `30 / 7 / 7` chronological train/validation/test split) under **strict `q`-only partial observability**—using sequential Kalman filtering to infer unobserved $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ and $\boldsymbol{\eta}(t)$ strictly from observed modal coordinates $\mathbf{q}(t)$.

---

## 02 · Exact Directory Structure

📁 `02_prony_neural_gle_viscoelastic/` · 📄 `README.md`

<table>
<tr>
<td valign="top" width="48%">

**Sub-Experiment 2A · Synthetic 2-Mode (`8 Files`)**

```text
📁 synthetic_viscoelastic_2mode/
├── 📄 README.md
├── 📄 experiment2_structured_prony_gle.pt
├── 📊 experiment2_training_history.csv
├── 📊 experiment2_synthetic_two_mode_trajectory.npz
├── 📊 experiment2_stationary_comparison.npz
├── 📊 experiment2_runtime_scaling.csv
├── 📄 experiment2_two_panel_summary.png
└── 📄 experiment2_report.json
```

</td>
<td valign="top" width="52%">

**Sub-Experiment 2B · Drosophila q-Only (`11 Files`)**

```text
📁 drosophila_nsc_qonly_prony/
├── 📄 README.md
├── 📄 cell13_qonly_structured_prony_gle.pt
├── 📊 cell13_qonly_training_history.csv
├── 📊 cell13_real_qonly_predictions.csv
├── 📊 cell13_real_qonly_rollouts.npz
├── 📊 cell13_real_qonly_comparison.csv
├── 📊 cell13_real_qonly_prony_parameters.csv
├── 📄 cell13_real_qonly_rollouts.png
├── 📄 cell13_real_qonly_metrics.png
├── 📄 cell13_real_qonly_residual_acf.png
└── 📄 cell13_real_qonly_report.json
```

</td>
</tr>
</table>

---

## 03 · How to Run Phase II in Google Colab

1. Open 📄 `notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb` in [Google Colab](https://google.com) (`Runtime` → `Change runtime type` → `Python 3`).
2. Clone this repository and install dependencies:
   ```python
   !git clone [https://github.com](https://github.com)
   %cd Neural-GLE-Research
   %pip install -q numpy scipy matplotlib pandas torch
   ```
3. **Run `Experiment 2` cells (`synthetic_viscoelastic_2mode/`):** Generates the 2-mode synthetic viscoelastic benchmark, trains `experiment2_structured_prony_gle.pt`, and exports `experiment2_two_panel_summary.png` and `experiment2_runtime_scaling.csv`.
4. **Run `Cell 13` (`drosophila_nsc_qonly_prony/`):** Loads 📊 `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz`, trains the `q`-only Kalman-filtered $L_1$-Prony Neural GLE–Milstein model (`cell13_qonly_structured_prony_gle.pt`), and exports all rollout, residual ACF, and learned Prony parameter tables.

> [!TIP]
> **Standalone Scripts**
> Alternatively, reproduce from the repository root via `python train/prony_neural_gle_train.py` and `python test/prony_neural_gle_test.py`.

---
---

# Experiment 2: $O(N)$ Auxiliary-State Prony GLE Benchmark on 2-Mode Viscoelastic Data (`synthetic_viscoelastic_2mode/`)

<table>
  <tr>
    <td width="33%" align="center"><strong>Benchmark System</strong><br>2-Mode Coupled Viscoelastic $\mathbf{q}(t) \in \mathbb{R}^2$</td>
    <td width="34%" align="center"><strong>Memory Formulation</strong><br>Damped-Oscillatory Prony + Paired States</td>
    <td width="33%" align="center"><strong>Runtime Scaling</strong><br>Linear $O(N)$ vs. Quadratic $O(N^2)$</td>
  </tr>
</table>

---

## 01 · Scientific Purpose & Mathematical Formulation

Before deploying the Structured Prony Neural GLE onto experimental *Drosophila* microscopy data where ground-truth latent states are unobservable, **Experiment 2** validates the core auxiliary-state architecture (`Eqs. 1–7` of our proposal) on a **controlled 2-mode coupled viscoelastic membrane benchmark** (📊 `experiment2_synthetic_two_mode_trajectory.npz`).

### Governing Synthetic System

The benchmark trajectory simulates two mechanically coupled membrane modes $\mathbf{q}(t) \in \mathbb{R}^2$ driven by:

1. **Damped-Oscillatory Viscoelastic Memory (`Eq. 2`):**

   $$\boldsymbol{\Gamma}(t) = \sum_{k=1}^{M} \mathbf{C}_k e^{-\gamma_k t}\cos(\omega_k t)$$

   capturing both exponential viscous relaxation ($e^{-\gamma_k t}$) and elastic cortical ringing ($\cos(\omega_k t)$).

2. **Paired Markovian Auxiliary States (`Eq. 6`):**

   $$d\mathbf{z}_k^c = \left[\mathbf{q} - \gamma_k \mathbf{z}_k^c - \omega_k \mathbf{z}_k^s\right]dt, \qquad d\mathbf{z}_k^s = \left[\omega_k \mathbf{z}_k^c - \gamma_k \mathbf{z}_k^s\right]dt$$

   eliminating past-history storage and reducing memory evaluation complexity from **$O(N^2)$** (direct convolution integral) to **$O(MN)$ (linear $O(N)$ for fixed $M$)**.

3. **Colored Environmental Noise (`Eq. 7`):**

   $$d\boldsymbol{\eta}(t) = -\boldsymbol{\Lambda}\boldsymbol{\eta}(t)\,dt + \mathbf{B}\,d\mathbf{W}_2(t)$$

---

## 02 · Notebook Execution Workflow

1. **Synthetic 2-Mode Trajectory Generation:** Simulated coupled viscoelastic trajectories with known ground-truth memory parameters $(\mathbf{C}_k, \gamma_k, \omega_k)$ and colored noise (📊 `experiment2_synthetic_two_mode_trajectory.npz`).

2. **Structured Prony Neural GLE Training:** Fitted the $L_1$-regularized damped-oscillatory Prony Neural GLE (📄 `experiment2_structured_prony_gle.pt`) and logged epoch-by-epoch convergence (📊 `experiment2_training_history.csv`).

3. **Statistical & Autocorrelation Verification vs. Markovian SLR:** Evaluated stationary probability densities $P(q_1, q_2)$ and multi-lag autocorrelation functions $C(\tau)$ (📊 `experiment2_stationary_comparison.npz`), demonstrating that Structured Prony Neural GLE recovers the damped-oscillatory $C(\tau)$ oscillations where memoryless Markovian SLR fails.

4. **Empirical Runtime Complexity Scaling ($O(N)$ vs. $O(N^2)$):** Benchmarked wall-clock execution time across increasing trajectory lengths $N$ (📊 `experiment2_runtime_scaling.csv`), confirming linear $O(N)$ scaling for the auxiliary-state ODE/SDE formulation versus quadratic $O(N^2)$ blow-up for direct history integration.

---

## 03 · Visual Two-Panel Summary

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/synthetic_viscoelastic_2mode/experiment2_two_panel_summary.png" width="92%" alt="Two-Panel Summary: Autocorrelation/PDF Match and O(N) vs O(N^2) Runtime Scaling"/>
</p>

> [!NOTE]
> *Left panel: Autocorrelation $C(\tau)$ and stationary PDF match comparing Structured Prony Neural GLE against Markovian SLR. Right panel: Empirical linear $O(N)$ auxiliary-state runtime scaling vs. $O(N^2)$ direct history integral.*

---

## 04 · How to Run in Google Colab

1. Open 📄 `notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb` in Google Colab and run the initial setup cell (`numpy`, `scipy`, `matplotlib`, `pandas`, `torch`).
2. Execute the **Experiment 2** benchmark cells sequentially; no external data upload is required because the 2-mode synthetic viscoelastic dataset is generated deterministically in-memory.
3. Exact quantitative metrics and scaling numbers are exported automatically to 📄 `experiment2_report.json` and 📊 `experiment2_runtime_scaling.csv`.

---

## 05 · Single-Line Description of Every File (`7 Artifacts`)

- 📊 `experiment2_structured_prony_gle.pt` — PyTorch checkpoint containing trained weights and learned Prony parameters $(\mathbf{C}_k, \gamma_k, \omega_k)$ for the 2-mode synthetic benchmark.
- 📊 `experiment2_training_history.csv` — Epoch-by-epoch training and validation loss log for Structured Prony Neural GLE optimization.
- 📊 `experiment2_synthetic_two_mode_trajectory.npz` — Compressed NumPy archive storing the ground-truth 2-mode coupled viscoelastic trajectory, auxiliary states, and colored noise.
- 📊 `experiment2_stationary_comparison.npz` — NumPy archive comparing stationary distributions and autocorrelation functions $C(\tau)$ across ground truth, Prony Neural GLE, and Markovian SLR.
- 📊 `experiment2_runtime_scaling.csv` — Empirical wall-clock timing table contrasting $O(N)$ auxiliary-state Prony integration against $O(N^2)$ direct history integration across horizon lengths $N$.
- 📄 `experiment2_two_panel_summary.png` — Two-panel publication figure displaying $C(\tau)$/PDF recovery (left) and $O(N)$ vs. $O(N^2)$ runtime scaling (right).
- 📄 `experiment2_report.json` — Structured JSON report archiving Experiment 2 configuration, parameter recovery accuracy, and runtime scaling exponents.

---
---

# Phase II Winning Benchmark: Strict `q`-Only Prony Neural GLE–Milstein on Live *Drosophila* NSC Membranes (`drosophila_nsc_qonly_prony/`)

<table>
  <tr>
    <td width="33%" align="center"><strong>Experimental System</strong><br>Live <em>Drosophila</em> NSC (<code>C0</code>, $Z=7$, $\Delta t = 20\text{ s}$)</td>
    <td width="34%" align="center"><strong>Observability Regime</strong><br>Strict <code>q</code>-Only Sequential Kalman Filter</td>
    <td width="33%" align="center"><strong>Data Split &amp; Coupling</strong><br><code>30 / 7 / 7</code> Split · $\vert\mathcal{C}_{ij}\vert = 0.8934$</td>
  </tr>
</table>

---

## 01 · Scientific Role & Partial-Observability Challenge

This directory contains the **flagship experimental validation (`Cell 13`)** of our research proposal (*Neural Generalized Langevin Extension of SLR for Complex Fluid–Structure Interactions in Cell Membranes*), evaluating the **Coupled $L_1$-Regularized Prony Neural GLE–Milstein** model on real living cell-membrane fluctuations extracted from *Drosophila* neural stem cells (📄 `6D_Arp66b_NSC2_time_20_sec_per_frame.tif`, LaFoya & Prehoda, *iScience* 29(4), 115430, 2026; Dryad DOI: `10.5061/dryad.tmpg4f5d1`).

### Why Strict `q`-Only Partial Observability Is Critical

Under live-cell spinning-disk confocal microscopy, we observe only the plasma-membrane contour displacement $H(s, t)$ (`C0: PLCδ-PH-mCherry`, $Z = 7$, $\Delta t = 20\text{ s}$) and its reduced-order DCT-II modal coordinates $\mathbf{q}(t)$ (📊 `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz`). The underlying actin–spectrin viscoelastic memory states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ and colored bath/active fluctuations $\boldsymbol{\eta}(t)$ (`Eqs. 6–7`) are **completely unobserved**.

> [!IMPORTANT]
> **Zero-Leakage Partial Observability & Chronological Split**
>
> - **Sequential Kalman State Estimation:** Both during training and out-of-sample test rollouts, latent states $(\mathbf{z}_k^c, \mathbf{z}_k^s, \boldsymbol{\eta})$ are inferred **strictly sequentially from observed $\mathbf{q}(t)$ alone** (`q-only`), never accessing ground-truth future or latent states.
>
> - **Chronological `30 / 7 / 7` Split:** Evaluated on the exact same chronological `30` train / `7` validation / `7` held-out test transitions used in Phase I (📁 `01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/`), where cross-modal correlation reaches **$\vert\mathcal{C}_{ij}\vert = 0.8934 \gg 0.005$**.

---

## 02 · Notebook Execution Workflow (`Cell 13`)

1. **Data Loading & Strict `q`-Only Filter Initialization:**

   Loaded 📊 `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz` ($\Delta t = 20\text{ s}$, `30 / 7 / 7` chronological split), and initialized the augmented state-space model $\mathbf{X}(t) = [\mathbf{q}(t), \mathbf{z}_1^c, \mathbf{z}_1^s, \dots, \mathbf{z}_M^c, \mathbf{z}_M^s, \boldsymbol{\eta}(t)]$ with a sequential Kalman filter updating latent memory and colored-noise posteriors solely from observed increments $\Delta \mathbf{q}_n$.

2. **$L_1$-Regularized Prony Neural GLE–Milstein Training:**

   Trained coupled nonlinear drift $\mathbf{f}_\theta(\mathbf{q})$, $L_1$-penalized damped-oscillatory Prony matrices $\mathbf{C}_k$, decay rates $\gamma_k > 0$, oscillation frequencies $\omega_k$, colored-noise filter parameters $(\boldsymbol{\Lambda}, \mathbf{B})$, and multiplicative diffusion $\boldsymbol{\Sigma}_w(\mathbf{q})$ integrated via **Milstein updates** (📊 `cell13_qonly_structured_prony_gle.pt`, 📊 `cell13_qonly_training_history.csv`).

3. **Interpretable Viscoelastic Parameter Extraction:**

   Exported learned decay rates $\gamma_k$, characteristic relaxation timescales $\tau_k = 1/\gamma_k$, oscillation frequencies $\omega_k$, and inter-mode coupling norms $\Vert \mathbf{C}_k \Vert$ to 📊 `cell13_real_qonly_prony_parameters.csv`.

4. **Out-of-Sample Rollout & Residual Whiteness Audit:**

   Executed closed-loop multi-step stochastic rollouts on the held-out test split (📊 `cell13_real_qonly_rollouts.npz`, 📄 `cell13_real_qonly_rollouts.png`), benchmarked head-to-head against Phase I baselines (Uncoupled SLR–EM and Prony-free Direct Neural GLE–Milstein) in 📊 `cell13_real_qonly_comparison.csv` and 📄 `cell13_real_qonly_metrics.png`, and audited innovation autocorrelation (📄 `cell13_real_qonly_residual_acf.png`), verifying that explicit Prony memory kernels whiten the non-Markovian residual correlations left behind in Phase I (📄 `cell12B_residual_autocorrelation.png`).

---

## 03 · Visual Diagnostic Results

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_rollouts.png" width="48%" alt="Strict q-Only Prony Neural GLE-Milstein Test Rollouts"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_metrics.png" width="48%" alt="Head-to-Head Model Comparison Metrics on Drosophila NSC"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_residual_acf.png" width="65%" alt="Residual Autocorrelation Whitening Audit"/>
</p>

---

## 04 · How to Run in Google Colab

1. Open 📄 `notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb` in Google Colab and clone the repository so 📊 `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz` is available locally.
2. Execute **`Cell 13`** to run `q`-only Kalman-filtered training, multi-step test rollouts, Prony timescale extraction, and residual ACF diagnostics.
3. Exact scalar comparison scores and learned Prony timescales are stored in 📊 `cell13_real_qonly_comparison.csv`, 📊 `cell13_real_qonly_prony_parameters.csv`, and 📄 `cell13_real_qonly_report.json`.

---

## 05 · Single-Line Description of Every File (`10 Artifacts`)

- 📊 `cell13_qonly_structured_prony_gle.pt` — PyTorch checkpoint storing trained weights, Kalman filter parameters, and learned Prony kernels for the winning `q`-only model.
- 📊 `cell13_qonly_training_history.csv` — Epoch-by-epoch training and validation loss history for `Cell 13` `q`-only optimization.
- 📊 `cell13_real_qonly_predictions.csv` — Tabular export of one-step-ahead Kalman-filtered modal predictions and ground-truth observations on the *Drosophila* NSC dataset.
- 📊 `cell13_real_qonly_rollouts.npz` — Compressed NumPy archive containing multi-step closed-loop stochastic Milstein rollout ensembles on the held-out test split.
- 📊 `cell13_real_qonly_comparison.csv` — Quantitative benchmark table comparing `q`-only Prony Neural GLE–Milstein against Phase I Direct Neural GLE–Milstein and Uncoupled SLR–EM.
- 📊 `cell13_real_qonly_prony_parameters.csv` — Extracted physical Prony parameters including decay rates $\gamma_k$, relaxation timescales $\tau_k = 1/\gamma_k$, frequencies $\omega_k$, and coupling strengths.
- 📄 `cell13_real_qonly_rollouts.png` — Multi-step out-of-sample rollout trajectories with uncertainty intervals overlaid on ground-truth *Drosophila* membrane modes.
- 📄 `cell13_real_qonly_metrics.png` — Visual bar-chart comparison of rollout error, calibration, and statistical fidelity across all competing architectures.
- 📄 `cell13_real_qonly_residual_acf.png` — Innovation autocorrelation function (ACF) audit confirming removal of persistent non-Markovian residual memory.
- 📄 `cell13_real_qonly_report.json` — Structured JSON summary archiving `Cell 13` configuration, learned Prony timescales, and full test-set evaluation metrics.
