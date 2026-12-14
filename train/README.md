# Training & Checkpoint Generation Pipeline (`train/`)

<p align="center">
  <strong>Direct Neural GLE–Milstein (<code>neural_gle_train.py</code>) &nbsp;→&nbsp; Uncoupled SLR Baseline (<code>slr_train.py</code>) &nbsp;→&nbsp; Strict <code>q</code>-Only $L_1$-Prony Neural GLE (<code>prony_neural_gle_train.py</code>)</strong>
</p>

---

## 1. Scientific Foundation & Proposal Motivation

This directory contains the standalone, modular Python training scripts for all three competing stochastic dynamical architectures evaluated on the live *Drosophila* neural stem-cell (NSC) plasma-membrane dataset (`shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz`, $\Delta t = 20.0\text{ s}$).

### Bridging SLR (Khiangte et al., 2026) to Living Viscoelastic Membranes

In *Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods* (Khiangte et al., [arXiv:2603.02341v1](https://arxiv.org), 2026), **Stochastic Langevin Regression (SLR)** models reduced-order fluid interface fluctuations as uncoupled ($\left|\mathcal{C}_{ij}\right| < 0.005$), memoryless Markovian Langevin processes driven by delta-correlated white noise. In **Section IV (Outlook)**, Khiangte et al. identify **biological cell membranes** as a primary extension target—where actin–spectrin cortical viscoelasticity produces **strong inter-mode mechanical coupling** ($\left|\mathcal{C}_{ij}\right| = 0.8934 \gg 0.005$) and persistent non-Markovian memory.

Following Section II of our research proposal (*Neural Generalized Langevin Extension of SLR for Complex Fluid–Structure Interactions in Cell Membranes*), the `train/` module implements a controlled, three-stage model progression:

1. **`neural_gle_train.py` (Phase I Direct Neural GLE + Diagonal Milstein):** Replaces SLR's uncoupled polynomial drift with a coupled neural drift $\mathbf{f}_\theta(\mathbf{q})$, explicit finite-lag neural history (`MEMORY_LAGS = 2`), and residual-calibrated state-dependent multiplicative diffusion (`Cell 12` formulation).

2. **`slr_train.py` (Uncoupled Markovian Cubic SLR Baseline):** Fits independent mode-wise cubic restoring drifts and constant diagonal white diffusion on the exact same `30 / 7 / 7` chronological split (`Cell 12B` formulation).

3. **`prony_neural_gle_train.py` (Phase II Winning $L_1$-Prony Neural GLE + Colored OU Noise + Milstein):** Implements the full proposal architecture (`Eqs. 1–9`) using $O(N)$ auxiliary Prony memory states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$, Mercer-inspired colored Ornstein–Uhlenbeck noise $\boldsymbol{\eta}(t)$, componentwise diagonal Milstein integration, and **strict `q`-only sequential Kalman filtering** (`Cell 13` formulation).
---

## 2. Exact Directory Structure

```text
train/
├── README.md                    # Complete training documentation, hyperparameters & CLI guide (this file)
├── slr_train.py                 # Fits uncoupled cubic SLR baseline & exports slr_transfer_state.pkl
├── neural_gle_train.py          # Trains 3-mode Direct Neural GLE + Milstein & exports cell12_transfer_state.pkl
└── prony_neural_gle_train.py    # Trains 2-mode strict q-only L1-Prony Neural GLE & exports prony_transfer_state.pkl
```

---

## 3. Detailed Script-by-Script Technical Breakdown

### 3.1 `neural_gle_train.py` — Direct Neural GLE + Diagonal Milstein (`SEED = 20261330`)

**Governing Equation:**

$$
d\mathbf{q}(t) = \left[\mathbf{f}_\theta(\mathbf{q}(t)) + \text{direct\_memory}(\mathbf{q}_{t}, \mathbf{q}_{t-1})\right]dt + \boldsymbol{\Sigma}_\theta(\mathbf{q}(t))\,d\mathbf{W}(t) \quad (\text{Modes } [4, 1, 2],\; \Delta t = 20.0\text{ s})
$$

**Step-by-Step Training Pipeline:**

- **Data Loading & Integrity Audit:** Loads `neural_gle_nsc_results/cell11_modal_training_data.npz` (`q_standardized` shape `(46, 8)`) and verifies exact `30 / 7 / 7` chronological transitions across the top three DCT-II modes `ACTIVE_MODES = [4, 1, 2]` (`DIM = 3`).
- **Two-Lag History Construction (`make_history`):** Builds sliding history tensors $[\mathbf{q}(t), \mathbf{q}(t-1)]$ (`MEMORY_LAGS = 2`) for training (`t = 1..30`), validation (`t = 31..37`), and held-out test (`t = 38..44`).
- **Stage 1 — Conditional-Mean Drift & Direct Memory Optimization:** Trains `DirectNeuralGLE` (`drift_net`, explicit `lag_weights`, and nonlinear `memory_net`, `HIDDEN = 8`) with `AdamW` (`MAX_EPOCHS = 400`, `PATIENCE = 50`, `LR = 5e-4`, `WEIGHT_DECAY = 1e-3`, `MEMORY_REG = 5e-3`, `GRAD_CLIP = 1.0`) to minimize one-step increment MSE plus $L_2$ memory regularization, restoring the lowest validation-loss checkpoint (`best_state`).
- **Stage 2 — Leakage-Free Residual Diffusion Calibration:** Computes training-only residual standard deviations (`sigma_init = np.clip(residual_std / np.sqrt(DT), 1e-5, 0.05)`) and trains `diffusion_net` ($\sigma(\mathbf{q}) \in [10^{-5}, 0.05]$) for `150` Adam steps (`lr = 1e-3`) strictly on `X_train` so held-out validation/test transitions never leak into diffusion scaling.
- **Checkpoint Serialization:** Saves and round-trip verifies all 30 state variables via `cloudpickle` into `neural_gle_nsc_results/cell12_transfer_state.pkl` for downstream evaluation in `test/neural_gle_test.py`.

**Visual Training Diagnostics — Direct Neural GLE–Milstein**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_training_curve.png" width="48%" alt="Direct Neural GLE Training and Validation Loss Curve"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_diffusion_audit.png" width="48%" alt="Residual-Calibrated State-Dependent Diffusion Audit"/>
</p>

---

### 3.2 `slr_train.py` — Uncoupled Markovian Cubic SLR Baseline (`SEED = 20261330`)

**Governing Equation:**

$$
dq_i = \left(a_{0,i} + a_{1,i} q_i + a_{3,i} q_i^3\right)dt + \sigma_i\,dW_i, \qquad a_{1,i} \le 0,\; a_{3,i} \le 0 \quad (i \in \{4, 1, 2\})
$$

**Step-by-Step Training Pipeline:**

- **Prerequisite Artifact Check:** Verifies `cell11_modal_training_data.npz`, `cell12_report.json`, `cell12_predictions.csv`, and `cell12_milstein_rollouts.npz` to guarantee an apples-to-apples comparison on identical `30 / 7 / 7` transitions (`X_train = q[1:31] -> Y_train = q[2:32]`).
- **Constrained Polynomial Least Squares:** Scales each mode's design matrix $\mathbf{A} = [1, q_i, q_i^3]$ by column $L_2$ norms and solves bounded trust-region reflective least squares (`scipy.optimize.lsq_linear`, `method="trf"`, `tol=1e-12`, `max_iter=1000`) enforcing negative linear and cubic restoring signs ($a_{1,i} \le 0, a_{3,i} \le 0$) with unconstrained offset $a_{0,i}$.
- **Constant White-Noise Calibration:** Computes mode-wise constant diffusion $\sigma_i = \text{std}(\text{residuals}, \text{ddof}=1)/\sqrt{\Delta t}$.
- **Checkpoint Serialization:** Saves and verifies all 23 state objects into `neural_gle_nsc_results/slr_transfer_state.pkl` for `test/slr_test.py`.

**Visual Comparison Diagnostics — SLR–EM Baseline**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_slr_vs_neural_gle_metrics.png" width="48%" alt="SLR-EM vs Direct Neural GLE Comparison Metrics"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_residual_autocorrelation.png" width="48%" alt="Residual Autocorrelation Function Diagnostic"/>
</p>

---

### 3.3 `prony_neural_gle_train.py` — Strict `q`-Only Coupled $L_1$-Prony Neural GLE + Milstein (`SEED = 20261202`)

**Governing Equation (`Proposal Eqs. 1–9`):**

$$
d\mathbf{q}(t) = \left[\mathbf{f}_\theta(\mathbf{q}(t)) - \sum_{k=1}^{2} \mathbf{C}_k \mathbf{z}_k^c(t) + \boldsymbol{\Sigma}_c(\mathbf{q}(t))\boldsymbol{\eta}(t)\right]dt + \boldsymbol{\Sigma}_w(\mathbf{q}(t))\,d\mathbf{W}_1(t) \quad (\text{Modes } [4, 1],\; \Delta t = 20.0\text{ s})
$$

**Step-by-Step Training Pipeline:**

- **Top-Energy Two-Mode Selection (`ACTIVE_MODES = [4, 1]`):** Extracts the two highest-energy DCT-II spatial modes (`STATE_DIM = 2`, `N_PRONY = 2`) on the exact `30 / 7 / 7` chronological transitions (`TRAIN_TRANSITIONS = 1..30`, `VAL_TRANSITIONS = 31..37`, `TEST_TRANSITIONS = 38..44`).
- **Strict `q`-Only Partial Observability (`run_q_only_filter`):** Zero oracle latent labels ($\mathbf{z}_k^c, \mathbf{z}_k^s, \boldsymbol{\eta}$) are read. Paired cosine/sine Prony auxiliary states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ advance deterministically from observed $\mathbf{q}_t$ via exact frozen-$\mathbf{q}$ exponential-trigonometric propagators (`update_prony_states`, bounded inverse-second rates `[1.0e-4, 4.0e-2] s⁻¹`). Unobserved colored noise $\boldsymbol{\eta}_t$ (driven by lower-triangular OU drift $\boldsymbol{\Lambda}$ and diffusion $\mathbf{B}$ initialized at analytic continuous Lyapunov stationary covariance $\mathbf{P}_\infty$) is inferred sequentially via an online **Kalman filter** using Cholesky Gaussian transition NLL (incorporating white variance $\Delta t\sigma_i^2$ and diagonal Milstein variance $\frac{1}{2}(\sigma_i\sigma_i')^2\Delta t^2$).
- **Optimization & Checkpoint Export:** Trained via `AdamW` (`EPOCHS = 100`, `PATIENCE = 20`, `LEARNING_RATE = 8e-4`, `WEIGHT_DECAY = 2e-3`, `L1_WEIGHT = 2e-3`, `DRIFT_REG = 2e-4`, `NOISE_NET_REG = 2e-4`, `GRAD_CLIP = 2.0`), converging at **best epoch `47`** (`best_val = 0.092763`, early stopping at epoch `67`). Saves `cell13_qonly_structured_prony_gle.pt`, `cell13_qonly_training_history.csv`, and `prony_transfer_state.pkl` (alongside refitted 2-mode SLR parameters) for `test/prony_neural_gle_test.py`.

**Visual Diagnostics — Strict `q`-Only $L_1$-Prony Neural GLE**

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_metrics.png" width="48%" alt="Strict q-Only L1-Prony Neural GLE Metrics Comparison"/>
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_rollouts.png" width="48%" alt="Seven-Step Out-of-Sample Test Rollouts"/>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_residual_acf.png" width="60%" alt="Training Residual Autocorrelation Diagnostic"/>
</p>

---

## 4. Architecture & Hyperparameter Comparison Matrix

| Training Script | Active Modes | Memory Representation | Noise & Integrator | Observability | Key Optimization Settings | Exported Checkpoint |
| :--- | :---: | :--- | :--- | :---: | :--- | :--- |
| **`neural_gle_train.py`** | `[4, 1, 2]` | Direct 2-lag neural + linear weights | Calibrated $\boldsymbol{\Sigma}(\mathbf{q})$ + Diagonal Milstein | `q`-only | `HIDDEN=8`, `LR=5e-4`, `MEMORY_REG=5e-3` | `cell12_transfer_state.pkl` |
| **`slr_train.py`** | `[4, 1, 2]` | None (Markovian) | Constant white + Euler–Maruyama | `q`-only | `lsq_linear` (`a1 <= 0, a3 <= 0`) | `slr_transfer_state.pkl` |
| **`prony_neural_gle_train.py`** | `[4, 1]` | $M=2$ coupled $2\times 2$ $L_1$-Prony states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ | Colored OU $\boldsymbol{\eta}(t)$ + Diagonal Milstein | Strict `q`-only Kalman filter | `LR=8e-4`, `L1_WEIGHT=2e-3`, `best_epoch=47` | `prony_transfer_state.pkl` & `.pt` |

---

## 5. How to Setup & Run Training (Local CLI or Google Colab)

### 5.1 Prerequisites & Staging the Shared Dataset

Run all commands from the **repository root directory** (`Neural-GLE-Research/`). Ensure `neural_gle_nsc_results/cell11_modal_training_data.npz` is staged from `shared_data/drosophila_nsc_preprocessing/`:

> Use code with caution.

**1. Install required scientific & PyTorch packages**

```bash
pip install -q numpy scipy matplotlib pandas torch cloudpickle
```

**2. Stage preprocessed DCT-II modal archive into the working output folder**

```bash
mkdir -p neural_gle_nsc_results
cp shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz neural_gle_nsc_results/
```

### 5.2 Sequential Execution Order (Train → Test)

Because `slr_train.py` and `prony_neural_gle_train.py` benchmark against Cell 12 outputs (`cell12_report.json`, `cell12_predictions.csv`, `cell12_milstein_rollouts.npz`), run the pipelines in this exact order:

**Step 1: Train & evaluate Phase I Direct Neural GLE + Milstein**

```bash
python train/neural_gle_train.py
python test/neural_gle_test.py
```

**Step 2: Fit & evaluate Uncoupled Markovian SLR + EM baseline**

```bash
python train/slr_train.py
python test/slr_test.py
```

**Step 3: Train & evaluate Winning Phase II Strict q-Only L1-Prony Neural GLE + Milstein**

```bash
python train/prony_neural_gle_train.py
python test/prony_neural_gle_test.py
```
