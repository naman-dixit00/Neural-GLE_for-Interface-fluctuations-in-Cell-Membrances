# Phase II Experiment Notebook (`notebooks/exp_2_notebook/`)

<p align="center">
  <strong>Coupled $L_1$-Prony Neural GLE + Milstein + Strict <code>q</code>-Only Kalman Inference (<code>drosophila_nsc_qonly_prony.ipynb</code>)</strong>
</p>

---

## 1. Scientific Background: Professor's Paper Gaps & Proposal Solution

This directory houses **`drosophila_nsc_qonly_prony.ipynb`**, the flagship **Phase II** experimental notebook of our research project (*Neural Generalized Langevin Extension of SLR for Complex Fluid–Structure Interactions in Cell Membranes*).

### 1.1 Limitations Identified in Khiangte et al. (2026)

In *Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods* (Khiangte et al., [arXiv:2603.02341v1](https://arxiv.org), 2026), **Stochastic Langevin Regression (SLR)** provides an interpretable reduced-order Langevin description of turbulent binary-fluid droplet fluctuations, but relies on four restrictive assumptions:

1. **Uncoupled Spatial Modes (`Fig. 14(A)` & `Appendix F`):** SLR discards all off-diagonal modal interactions because equal-time correlations in turbulent droplets satisfy $\vert\mathcal{C}_{ij}\vert < 0.005$ (`Eqs. 24, 34`).

2. **Memoryless Markovian Approximation:** By selecting a separation lag $\tau$ where autocorrelation decays ($0.2 < C(\tau) < 0.8$), SLR neglects long-lived viscoelastic memory and models environmental driving solely as delta-correlated white noise.

3. **Euler–Maruyama Integration Bias (`Eq. 35` & `Fig. 10(F)`):** For multiplicative noise $\sigma(a_x) = K_0 + K_1 a_x + K_2 a_x^2$, Euler–Maruyama omits the Itô–Milstein derivative correction $\frac{1}{2}\sigma(a_x)\sigma'(a_x)(\Delta W_n^2 - \Delta t)$, causing distributional KL error to spike $12\times$ at small droplet scale $L = 70$.

4. **Outlook Toward Biological Membranes (`Section IV`):** Khiangte et al. explicitly highlight **biological cell membranes** as a primary target for extending SLR—where cortical actin–spectrin networks create strong inter-mode mechanical coupling (**$\vert\mathcal{C}_{ij}\vert = 0.8934 \gg 0.005$** in our live *Drosophila* NSC dataset) and persistent non-Markovian memory.

### 1.2 Our Proposal Formulation (`Eqs. 1–9` of `Naman_Dixit_Neural_GLE.pdf`)

To bridge SLR to viscoelastic biological interfaces while preserving physical interpretability and linear $O(N)$ scaling, our proposal formulates the **Structured $L_1$-Regularized Prony Neural GLE**:

- $$d\mathbf{q}(t) = \left[\mathbf{f}_\theta(\mathbf{q}(t)) - \sum_{k=1}^{M} \mathbf{C}_k \mathbf{z}_k^c(t) + \boldsymbol{\Sigma}_c(\mathbf{q}(t))\boldsymbol{\eta}(t)\right]dt + \boldsymbol{\Sigma}_w(\mathbf{q}(t))\,d\mathbf{W}_1(t) \qquad (\text{Eq. } 1)$$

- **Damped-Oscillatory Prony Memory Kernel (`Eqs. 2–4`):**

  $$\boldsymbol{\Gamma}_\theta(t) = \sum_{k=1}^{M} \mathbf{C}_k e^{-\gamma_k t}\cos(\omega_k t), \qquad \text{Sparsity Penalty: } \lambda_1 \sum_{k=1}^{M} \Vert \mathbf{C}_k \Vert_1, \qquad \tau_k = \frac{1}{\gamma_k}$$

  where $e^{-\gamma_k t}$ captures viscous relaxation and $\cos(\omega_k t)$ captures elastic cortical ringing across coupled $2\times 2$ matrices $\mathbf{C}_k$.

- **$O(MN)$ Linear Auxiliary-State Reformulation (`Eq. 6`):**

  Instead of an $O(N^2)$ direct history convolution, paired cosine/sine auxiliary states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ convert the memory integral into a Markovian ODE system integrated analytically via exact frozen-$\mathbf{q}$ propagators over $\Delta t$:

  $$d\mathbf{z}_k^c = \left[\mathbf{q} - \gamma_k \mathbf{z}_k^c - \omega_k \mathbf{z}_k^s\right]dt, \qquad d\mathbf{z}_k^s = \left[\omega_k \mathbf{z}_k^c - \gamma_k \mathbf{z}_k^s\right]dt$$

- **Mercer-Based Colored Environmental Noise (`Eqs. 7–8`):**

  Temporally correlated bath and active cytoskeletal forcing $\boldsymbol{\eta}(t)$ is represented via a truncated Mercer eigenmode state-space Ornstein–Uhlenbeck (OU) filter advanced with its exact linear-Gaussian discrete transition ($\mathbf{F}_m = e^{-\boldsymbol{\Lambda}\Delta t}$, analytic Lyapunov stationary covariance $\mathbf{P}_\infty$):

  $$d\boldsymbol{\eta}(t) = -\boldsymbol{\Lambda}\boldsymbol{\eta}(t)\,dt + \mathbf{B}\,d\mathbf{W}_2(t)$$

- **Componentwise Diagonal Milstein Integration (`Eq. 9`):**

  State-dependent white diffusion $\sigma_i(q_i) = 0.003 + 0.147\,\text{sigmoid}(\text{slope}_i \cdot q_i + \text{bias}_i)$ yields exact analytical derivatives $\sigma_i'(q_i)$ for genuine Milstein updates $\frac{1}{2}\sigma_i(q_i)\sigma_i'(q_i)(\Delta W_{1,i}^2 - \Delta t)$.

---

## 2. Exact Directory Structure

```text
notebooks/exp_2_notebook/
├── README.md                        # Complete technical documentation, analysis & Colab guide (this file)
└── drosophila_nsc_qonly_prony.ipynb # Phase II notebook: synthetic 2-mode & real Drosophila q-only Prony GLE

```

---

## 3. Data Processing, Training & Analysis Workflow

### 3.1 Input Data & Chronological Partition (`30 / 7 / 7` Transitions)

- **Preprocessed Modal Archive:** Loads `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz` (`q_standardized` shape `(46, 8)`, extracted from `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` at optimal plasma-membrane slice `Z = 7`, channel `C0: PLCδ-PH-mCherry`, sampling interval `DT = 20.0 s`).
- **Top-Energy Two-Mode Selection (`ACTIVE_MODES = [4, 1]`):** Selects the two highest-energy DCT-II spatial fluctuation modes (`STATE_DIM = 2`, `N_PRONY = 2`) from `Cell 11`.
- **Exact Leakage-Free Chronological Split:** Matches `Cells 12` and `12B` frame-for-frame:
- **Training (`TRAIN_TRANSITIONS = 1..30`):** $30$ transitions predicting targets $\mathbf{q}[2\dots 31]$.
- **Validation (`VAL_TRANSITIONS = 31..37`):** $7$ transitions predicting targets $\mathbf{q}[32\dots 38]$.
- **Out-of-Sample Test (`TEST_TRANSITIONS = 38..44`):** $7$ transitions predicting targets $\mathbf{q}[39\dots 45]$.



### 3.2 Strict `q`-Only Partial Observability Pipeline (`SEED = 20261202`)

In real fluorescence microscopy, latent Prony states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ and colored noise $\boldsymbol{\eta}(t)$ are never observed. `Cell 13` enforces **strict `q`-only inference**:

1. **Zero Oracle Latent Labels:** No ground-truth $\mathbf{z}_k^c, \mathbf{z}_k^s, \boldsymbol{\eta}, \mathbf{f}(\mathbf{q}), \boldsymbol{\Sigma}_c(\mathbf{q}), \boldsymbol{\Sigma}_w(\mathbf{q}), \mathbf{C}_k, \gamma_k, \omega_k, \boldsymbol{\Lambda},$ or $\mathbf{B}$ values are ever read or supervised.
2. **Online Sequential Kalman Filtering (`run_q_only_filter`):**
- At each step $t$, $\mathbf{z}_k^c, \mathbf{z}_k^s$ are updated deterministically from observed $\mathbf{q}_t$ history alone via `update_prony_states`.
- The prior $(\boldsymbol{\eta}_{\text{mean}}, \boldsymbol{\eta}_{\text{cov}})$ predicts the one-step conditional mean $\hat{\mathbf{q}}_{t+1} = \mathbf{q}_t + \Delta t[\mathbf{f}_\theta(\mathbf{q}_t) - \sum_k \mathbf{C}_k \mathbf{z}_{k,t}^c + \boldsymbol{\Sigma}_c(\mathbf{q}_t)\boldsymbol{\eta}_{\text{mean}}]$ and innovation covariance $\mathbf{S} = \mathbf{H}\boldsymbol{\eta}_{\text{cov}}\mathbf{H}^\top + \mathbf{R}$ (combining white variance $\Delta t\sigma_i^2$ and Milstein variance $\frac{1}{2}(\sigma_i\sigma_i')^2\Delta t^2$).
- Only *after* computing the Gaussian Cholesky negative log-likelihood (NLL) does the Kalman measurement update assimilate $\Delta\mathbf{q}_t = \mathbf{q}_{t+1} - \mathbf{q}_t$ and propagate $\boldsymbol{\eta}$ to $t+1$.


3. **Optimization & Early Stopping:** Trained via `AdamW` (`EPOCHS = 100`, `PATIENCE = 20`, `lr = 8e-4`, `weight_decay = 2e-3`, `L1_WEIGHT = 2e-3`, `DRIFT_REG = 2e-4`, `NOISE_NET_REG = 2e-4`, `GRAD_CLIP = 2.0`, rate bounds `[1.0e-4, 4.0e-2] s⁻¹`). Early stopping halted at **epoch `67**`, restoring best validation checkpoint **epoch `47**` (`best_val = 0.092763`).
4. **Closed-Loop 7-Step Stochastic Rollouts (`N_ROLLOUTS = 30`):** Filters observations strictly up to $t = 37$ to obtain the initial hidden state posterior at $\mathbf{q}[38]$ (without touching $\mathbf{q}[39\dots 45]$), then simulates $30$ coupled Milstein trajectories over $7$ future steps (`140 s`).

---

## 4. Verified Results, Learned Parameters & Critical Analysis

### 4.1 Three-Way Benchmark on Real *Drosophila* NSC Membranes (`Modes [4, 1]`, $\Delta t = 20\text{ s}$)

| Model Architecture | Evaluation Window | RMSE | MAE |
| --- | --- | --- | --- |
| **Markovian SLR + EM** (refitted on `[4, 1]`) | `train` (1-step) | `0.268451` | `0.216315` |
| **Markovian SLR + EM** (refitted on `[4, 1]`) | `validation` (1-step) | `0.362789` | `0.299398` |
| **Markovian SLR + EM** (refitted on `[4, 1]`) | `test` (1-step) | `0.297728` | `0.257754` |
| **Markovian SLR + EM** (refitted on `[4, 1]`) | **`test_rollout_7_steps`** | `0.699648` | `0.645813` |
| **Direct Neural GLE + Milstein** (`Cell 12` `[4, 1]` proj.) | `train` (1-step) | `0.272673` | `0.219471` |
| **Direct Neural GLE + Milstein** (`Cell 12` `[4, 1]` proj.) | `validation` (1-step) | `0.452628` | `0.339394` |
| **Direct Neural GLE + Milstein** (`Cell 12` `[4, 1]` proj.) | `test` (1-step) | `0.332543` | `0.264457` |
| **Direct Neural GLE + Milstein** (`Cell 12` `[4, 1]` proj.) | **`test_rollout_7_steps`** | `1.946935` | `1.449734` |
| **`Q`-only $L_1$-Prony Neural GLE + Milstein** | `train` (1-step) | `0.345927` | `0.282619` |
| **`Q`-only $L_1$-Prony Neural GLE + Milstein** | **`validation` (1-step)** | **`0.241813`** | **`0.183808`** |
| **`Q`-only $L_1$-Prony Neural GLE + Milstein** | `test` (1-step) | `0.309970` | `0.262861` |
| **`Q`-only $L_1$-Prony Neural GLE + Milstein** | **`test_rollout_7_steps`** | **`0.660552`** | **`0.554376`** |

### 4.2 Key Analytical Findings

- **Superior Multi-Step Rollout Stability:** On held-out 7-step closed-loop rollouts, `Q`-only $L_1$-Prony Neural GLE + Milstein achieves the best accuracy (`RMSE = 0.660552`, `MAE = 0.554376`)—outperforming Markovian SLR + EM (`RMSE = 0.699648`, `MAE = 0.645813`) and preventing the multi-step trajectory divergence (`RMSE = 1.946935`) exhibited by pronyless Direct Neural GLE + Milstein.
- **Best Validation Generalization:** Achieves the lowest validation 1-step error (`RMSE = 0.241813`, `MAE = 0.183808`), confirming that $L_1$-regularized Prony memory and Kalman-filtered colored noise regularize neural drift against overfitting on short biological trajectories.
- **Identifiability & Sample-Size Caveat:** As documented in `cell13_real_qonly_report.json`, $30$ training transitions are short relative to the full latent parameter space; thus, fitted Prony and OU parameters below are reported as exploratory diagnostics rather than definitive biological constants, and no stationary $D_{KL}$ is claimed.

### 4.3 Learned Exploratory Prony & Colored-Noise Parameters (Best Epoch = 47)

| Parameter | Component 0 ($k=0$) | Component 1 ($k=1$) | Role in Augmented State Space |
| --- | --- | --- | --- |
| **Decay Rate $\gamma_k$ ($\text{s}^{-1}$)** | `0.01013645` ($\tau_0 \approx 98.65\text{ s}$) | `0.02023786` ($\tau_1 \approx 49.41\text{ s}$) | Viscoelastic memory damping rates |
| **Oscillation Freq. $\omega_k$ ($\text{s}^{-1}$)** | `0.00609754` | `0.01212517` | Damped cortical oscillation frequencies |
| **Coupling Matrix $\mathbf{C}_k$** | `[[-0.00047388, 0.00055787], [0.00100496, -0.00044833]]` | `[[0.00039297, -0.00065965], [-0.00163322, 0.00120265]]` | Full $2\times 2$ cross-modal Prony memory coupling |
| **OU Drift $\boldsymbol{\Lambda}$ ($\text{s}^{-1}$)** | `[[0.01176217, 0.0], [0.00022606, 0.01780859]]` | — | Lower-triangular colored-noise damping |
| **OU Diffusion $\mathbf{B}$** | `[[0.01037824, 0.0], [-0.00120171, 0.01028496]]` | — | Lower-triangular colored-noise forcing |

---

## 5. Visual Diagnostic Plots & Archived Outputs

### A. Synthetic 2-Mode Viscoelastic & $O(N)$ Runtime Scaling (`Experiment 2`)

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/synthetic_viscoelastic_2mode/experiment2_two_panel_summary.png" width="90%" alt="Experiment 2 Two-Panel Summary: Autocorrelation/PDF Match and O(N) vs O(N^2) Runtime Scaling"/>
</p>

- **Other Archived Files:** `experiment2_structured_prony_gle.pt`, `experiment2_training_history.csv`, `experiment2_synthetic_two_mode_trajectory.npz`, `experiment2_stationary_comparison.npz`, `experiment2_runtime_scaling.csv`, `experiment2_report.json`.

### B. Live *Drosophila* NSC Strict `q`-Only Diagnostics (`Cell 13`)

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_metrics.png" width="48%" alt="RMSE & MAE bar comparison across train/val/test/7-step rollout"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_rollouts.png" width="48%" alt="7-step test rollouts from observed q[38] across modes [4, 1]"/>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_residual_acf.png" width="65%" alt="Training one-step residual ACF diagnostic"/>
</p>

- **Other Archived Files:** `cell13_qonly_structured_prony_gle.pt`, `cell13_qonly_training_history.csv`, `cell13_real_qonly_comparison.csv`, `cell13_real_qonly_predictions.csv`, `cell13_real_qonly_prony_parameters.csv`, `cell13_real_qonly_rollouts.npz`, `cell13_real_qonly_report.json`.

---

## 6. How to Setup & Run in Google Colab (Step-by-Step)

1. **Open Notebook & Select Runtime:**
- Open `notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb` in Google Colab (`Runtime` → `Change runtime type` → `Python 3`; CPU or T4 GPU both run `Cell 13` in under 2 minutes).


2. **Clone Repository & Install Dependencies:**
```python
!git clone [https://github.com](https://github.com)
%cd Neural-GLE-Research
%pip install -q numpy scipy matplotlib pandas torch

```


3. **Verify Required Phase I Input Files in `neural_gle_nsc_results/`:**
- Copy or symlink the preprocessed modal archive and Phase I `Cell 12` comparison artifacts into `neural_gle_nsc_results/`:


```python
import os, shutil
os.makedirs("neural_gle_nsc_results", exist_ok=True)
shutil.copy("shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz", "neural_gle_nsc_results/")
shutil.copy("01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_predictions.csv", "neural_gle_nsc_results/")
shutil.copy("01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_milstein_rollouts.npz", "neural_gle_nsc_results/")

```


4. **Execute Notebook Cells:**
- Run the `Experiment 2` cells to reproduce the 2-mode synthetic viscoelastic benchmark and $O(N)$ vs. $O(N^2)$ runtime scaling table.
- Run `Cell 13` to train `QOnlyStructuredPronyGLE` from scratch (`SEED = 20261202`), run 30-path 7-step test rollouts, generate all 3 diagnostic figures, and save all 10 output files to `neural_gle_nsc_results/`.
