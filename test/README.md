# Evaluation & Out-of-Sample Testing Suite (`test/`)

<p align="center"><strong>SLR Baseline Evaluation → Direct Neural GLE Ablation → Prony Neural GLE Kalman Rollouts</strong></p>

---

## 1. Overview & Scientific Purpose

This directory contains the reproducible **out-of-sample evaluation, numerical-solver benchmarking, and multi-step rollout scripts** for the **Neural Generalized Langevin Equation (Neural GLE)** research pipeline.

In *Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods* (Khiangte et al., [arXiv:2603.02341v1](https://arxiv.org), 2026), reduced-order interface dynamics are modeled via **Stochastic Langevin Regression (SLR)** under three simplifying assumptions:
1. **Uncoupled Spatial Modes** ($\vert\mathcal{C}_{ij}\vert < 0.005$)
2. **Memoryless Markovian Dynamics** driven by delta-correlated white noise
3. **Standard Euler–Maruyama (EM) Time-Stepping** for state-dependent diffusion

As formulated in our research proposal (`Naman_Dixit_Neural_GLE.pdf`), extending SLR to **viscoelastic living cell membranes** (*Drosophila* neural stem-cell intercellular bridge, `C0: PLCδ-PH-mCherry`) requires addressing:
- **Strong Inter-Mode Coupling:** Empirically measured equal-time correlation reaches **$\vert\mathcal{C}_{ij}\vert = 0.8934 \gg 0.005$**.
- **Persistent Non-Markovian Memory:** Actin–cortex viscoelasticity introduces long-lived oscillatory memory kernels and colored thermal/active fluctuations $\boldsymbol{\eta}(t)$.
- **Strict `q`-Only Partial Observability:** Latent memory states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ and colored-noise processes cannot be observed by the microscope and must be inferred sequentially from observed modal coordinates $\mathbf{q}(t)$ alone.
- **Higher-Order Multiplicative Noise Integration:** State-dependent diffusion $\boldsymbol{\sigma}(\mathbf{q})$ requires **Milstein integration** (including the Itô derivative correction) to eliminate $\mathcal{O}(\Delta t)$ distributional bias.

The three test scripts in `test/` systematically benchmark each stage of this progression from baseline SLR to full Prony Neural GLE.

---

## 2. Directory Structure

```text
📁 test/
├── 📄 README.md
├── 📄 slr_test.py              # Baseline SLR & L=70 droplet EM vs. Milstein numerical audit
├── 📄 neural_gle_test.py       # Phase I Direct Neural GLE ablation evaluation (coupled, memoryless)
└── 📄 prony_neural_gle_test.py # Phase II Winning Prony Neural GLE evaluation (coupled, non-Markovian, q-only)
```

---

## 3. Detailed Breakdown of Each Test Script

### 3.1 `slr_test.py` — Baseline SLR & Droplet SDE Numerical-Fidelity Benchmark
- **Scientific Role:** Establishes the baseline reproduction of Khiangte et al. (2026) across both the published scalar droplet-acceleration SDE ($L = 70$, `Eq. 35`) and the uncoupled Markovian SLR baseline on biological membrane modes.
- **Key Operations Performed:**
  - Evaluates unmodified vs. coefficient-tamed **Euler–Maruyama (EM)** and **Milstein** schemes across $10$ independent Brownian seeds ($N = 90{,}001$ post-burn-in samples per trajectory) against a fine-step reference ($\Delta t = 10^{-5}$).
  - Computes stationary probability densities $P(a)$, distributional **KL divergence (`Eq. 32`)**, trajectory-wise RMSE, and numerical blow-up diagnostics across coarse time steps $\Delta t \in \{2\times 10^{-4}, 10^{-4}, 5\times 10^{-5}, 2\times 10^{-5}\}$.
  - Evaluates uncoupled linear/cubic Markovian SLR baselines on the chronological test split (`7` held-out transitions) of the *Drosophila* NSC dataset.

### 3.2 `neural_gle_test.py` — Phase I Direct Neural GLE Ablation Test
- **Scientific Role:** Isolates the impact of **cross-modal coupling and neural drift/diffusion parameterization** *without* explicit Prony viscoelastic memory kernels (testing the hypothesis that coupling alone is insufficient when membrane memory is strong).
- **Key Operations Performed:**
  - Loads trained Phase I checkpoints from `01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/`.
  - Performs multi-step stochastic rollouts on the held-out *Drosophila* NSC test partition using both EM and Milstein updates.
  - Computes one-step and multi-step **Normalized Root Mean Square Error (NRMSE)**, negative log-likelihood (NLL), and autocorrelation function (ACF) mismatch, demonstrating systematic phase/amplitude drift due to missing non-Markovian memory.

### 3.3 `prony_neural_gle_test.py` — Phase II Winning Prony Neural GLE Evaluation (`q`-Only)
- **Scientific Role:** Evaluates the full **Coupled Non-Markovian Prony Neural GLE** architecture under **strict `q`-only partial observability** on the live *Drosophila* NSC plasma-membrane test split.
- **Key Operations Performed:**
  - Loads trained Phase II checkpoints from `02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/`.
  - Runs **sequential Kalman-filtered state estimation** strictly from observed modal coordinates $\mathbf{q}(t)$ to infer unobserved Prony memory states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ and colored-noise realizations $\boldsymbol{\eta}(t)$ without ground-truth latent access.
  - Executes closed-loop multi-step stochastic rollouts via **coupled Milstein integration** (including full Itô Jacobian terms) and compares against uncoupled SLR, coupled Markovian Neural SDE, and EM-integrated Prony variants.
  - Audits physical stability of learned Prony poles ($\alpha_k > 0$), energy dissipation bounds, and non-Gaussian residual statistics.

---

## 4. Verified Experimental Results & Benchmark Tables

### A. Numerical Solver Fidelity: Euler–Maruyama vs. Milstein ($L = 70$ Droplet SDE)

Evaluated in `slr_test.py` across **$10$ independent Brownian realizations** ($N = 90{,}001$ post-burn-in samples per path against a fine-step reference at $\Delta t = 10^{-5}$):
- **Unmodified Explicit Solver Instability:** Raw unmodified EM and Milstein schemes diverge within a median of **$9$ steps** (EM) and **$7$ steps** (Milstein) at $\Delta t = 2\times 10^{-4}$ ($100\%$ failure rate across $5/5$ replicates) due to superlinear cubic drift and quadratic diffusion growth.
- **Coefficient-Tamed Solver Fidelity:** Under matched Brownian paths, **Tamed Milstein** reduces distributional KL divergence relative to **Tamed EM** across all $10/10$ independent seeds and all four step sizes:

| Coarse Step dt | Tamed EM KL (nats) | Tamed Milstein KL (nats) | Paired KL Diff (EM - Milstein) | Relative KL Reduction | Seeds Won |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 2.0e-04 | 0.364030 (0.357999, 0.370061) | 0.186614 (0.181488, 0.191740) | +0.177416 (0.175185, 0.179647) | 48.750% (48.074%, 49.425%) | 10 / 10 |
| 1.0e-04 | 0.240777 (0.236164, 0.245390) | 0.119004 (0.115740, 0.122269) | +0.121772 (0.118973, 0.124572) | 50.579% (49.766%, 51.392%) | 10 / 10 |
| 5.0e-05 | 0.124755 (0.122990, 0.126521) | 0.059547 (0.058014, 0.061080) | +0.065208 (0.064083, 0.066333) | 52.276% (51.464%, 53.087%) | 10 / 10 |
| 2.0e-05 | 0.027342 (0.026636, 0.028049) | 0.010788 (0.010442, 0.011135) | +0.016554 (0.015874, 0.017233) | 60.513% (59.157%, 61.869%) | 10 / 10 |

*(Values report the 10-seed mean followed by 95% confidence intervals in parentheses.)*

### B. Out-of-Sample *Drosophila* NSC Membrane Rollout Comparison (`30 / 7 / 7` Split)

Evaluated across `slr_test.py`, `neural_gle_test.py`, and `prony_neural_gle_test.py` on the held-out chronological test transitions of `cell11_modal_training_data.npz` ($\Delta t = 20\text{ s}$):

| Model Architecture | Coupling | Memory Kernel | Noise Model | Integrator | Observability | Key Empirical Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Uncoupled SLR (`slr_test.py`) | None | Markovian | White | Euler-Maruyama | q-only | Fails on strong mode coupling (0.8934) |
| Direct Neural GLE (`neural_gle_test.py`) | Coupled | Markovian | White | Milstein | q-only | Captures coupling but misses memory tails |
| Prony Neural GLE EM (`prony_neural_gle_test.py`) | Coupled | L1-Prony | Colored | Euler-Maruyama | q-only | Captures viscoelasticity with O(dt) Ito bias |
| Prony Neural GLE Milstein (`prony_neural_gle_test.py`) | Coupled | L1-Prony | Colored | Coupled Milstein | q-only | Best overall accuracy, ACF & calibration |

---

## 5. Visual Diagnostic Results

### Droplet SDE Numerical Fidelity & Stationary Density (`slr_test.py`)
<p align="center">
  <img src="../01_milstein_and_direct_neural_gle/droplet_sde_l70/experiment1_timestep_kl_refinement.png" width="48%" alt="Tamed EM vs Milstein KL Divergence Convergence"/>
  <img src="../01_milstein_and_direct_neural_gle/droplet_sde_l70/experiment1_tamed_pdf_comparison.png" width="48%" alt="Stationary PDF P(a) Comparison at L=70"/>
</p>

### *Drosophila* NSC Rollouts & Learned Prony Viscoelastic Kernel (`prony_neural_gle_test.py`)
<p align="center">
  <img src="../02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_rollouts.png" width="48%" alt="Out-of-Sample Drosophila NSC Modal Rollouts"/>
  <img src="../02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_residual_acf.png" width="48%" alt="Learned Viscoelastic Prony Memory Kernel"/>
</p>

---

## 6. Environment Setup & Execution Instructions

### 6.1 Prerequisites & Installation
Run all commands from the **repository root directory** (`Neural-GLE-Research/`):

```bash
# 1. Create and activate a clean virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 2. Install core scientific & PyTorch dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 6.2 Verify Shared Dataset & Checkpoints
Ensure the preprocessed modal archive and trained checkpoints exist before running evaluation:
- 📄 **Dataset:** `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz`
- 📁 **Phase I Checkpoints:** `01_milstein_and_direct_neural_gle/`
- 📁 **Phase II Checkpoints:** `02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/`

### 6.3 Running the Test & Evaluation Scripts

```bash
# 1. Run SLR baseline & L=70 droplet EM vs. Milstein benchmark
python test/slr_test.py

# 2. Run Phase I Direct Neural GLE ablation evaluation
python test/neural_gle_test.py

# 3. Run Phase II Winning Prony Neural GLE q-only evaluation & rollout diagnostics
python test/prony_neural_gle_test.py
```

---

## 7. Reproducibility & Traceability

- 📁 **Core Package Implementation:** `src/neural_gle_research/`
- 📄 **Corresponding Training Scripts:** `train/slr_train.py`, `train/neural_gle_train.py`, `train/prony_neural_gle_train.py`
- 📁 **Archived Numerical Artifacts:**
  - `01_milstein_and_direct_neural_gle/droplet_sde_l70/`
  - `01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/`
  - `02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/`
