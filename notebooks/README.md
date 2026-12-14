# Neural Generalized Langevin Extension of SLR for Complex Fluid–Structure Interactions in Cell Membranes

<p align="center">
  <strong>Phase I: Numerical Fidelity & Direct Neural GLE Ablation &nbsp;→&nbsp; Phase II: Coupled $L_1$-Prony Neural GLE with Strict <code>q</code>-Only Inference</strong>
</p>

---

## 🔬 Project Overview

This repository develops a structured extension of **Stochastic Langevin Regression (SLR)** for stochastic interface dynamics, progressing from a numerical solver benchmark in turbulent droplets to experimentally observed, viscoelastic *Drosophila* neural stem-cell (NSC) membranes.

The work is organized into two phases:

| Phase | Focus | Main contribution |
| :--- | :--- | :--- |
| **I — Solver fidelity & direct model** | Tamed EM/Milstein benchmark at droplet radius $L=70$; microscopy-derived membrane modes; Direct Neural GLE vs. uncoupled SLR | Tests solver stability and exposes strong cross-modal coupling and residual temporal memory in a living membrane. |
| **II — Structured memory & partial observability** | Coupled $L_1$-regularized Prony Neural GLE, colored OU forcing, Milstein integration and sequential Kalman inference | Models viscoelastic memory while inferring hidden states using only observed modal coordinates. |

The reference SLR framework is Khiangte et al., *Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods*, arXiv:2603.02341v1 (2026). Its assumptions of weakly coupled modes ($|\mathcal{C}_{ij}|<0.005$), memoryless Markovian dynamics and Euler–Maruyama integration motivate the successive extensions below.

> [!NOTE]
> **Research progression.** Phase I evaluates numerical integration and identifies cross-modal coupling and residual temporal memory in live-cell data. Phase II builds on those findings with structured Prony memory and strict `q`-only hidden-state inference.

## Repository Structure

```text
.
├── README.md
├── notebooks/
│   ├── exp_1_notebook/
│   │   ├── droplet_sde_l70.ipynb
│   │   └── nsc_direct_neural_gle.ipynb
│   └── exp_2_notebook/
│       └── drosophila_nsc_qonly_prony.ipynb
├── shared_data/
│   └── drosophila_nsc_preprocessing/
├── 01_milstein_and_direct_neural_gle/
│   ├── droplet_sde_l70/
│   └── nsc_direct_neural_gle/
└── 02_prony_neural_gle_viscoelastic/
    ├── synthetic_viscoelastic_2mode/
    └── drosophila_nsc_qonly_prony/
```

---

# Phase I — Numerical Solver Fidelity & Direct Neural GLE

**Notebooks:** `droplet_sde_l70.ipynb` and `nsc_direct_neural_gle.ipynb` in `notebooks/exp_1_notebook/`.

## 1. Turbulent Droplet SDE: Tamed Euler–Maruyama vs. Tamed Milstein

The first notebook targets Eqs. (35)–(41) and Fig. 10(F) of Khiangte et al. at the high-intermittency droplet radius $L=70$. The scalar acceleration follows

$$
da_x=b(a_x)\,dt+\sigma(a_x)\,dW_t,
$$

with

$$
b(a_x)=c_0+c_1a_x+c_3a_x^3,\qquad
\sigma(a_x)=K_0+K_1a_x+K_2a_x^2.
$$

At $L=70$, the audited coefficients are:

| Coefficient | Value | Role |
| :--- | ---: | :--- |
| $K_0$ | $202.80$ | Additive diffusion floor |
| $K_1$ | $-356.60$ | Linear state-dependent diffusion |
| $K_2$ | $176.70$ | Quadratic multiplicative-noise amplification |
| $c_0$ | $209.85$ | Constant drift offset |
| $c_1$ | $-208.91$ | Linear damping |
| $c_3$ | $-15.47$ | Cubic tail confinement |

The notebook audits raw explicit EM and scalar Milstein updates, then implements coefficient-tamed schemes:

$$
b_h(a)=\frac{b(a)}{1+h|b(a)|},\qquad
\sigma_h(a)=\frac{\sigma(a)}{1+\sqrt{h}\,\sigma(a)},\qquad
\sigma'_h(a)=\frac{\sigma'(a)}{(1+\sqrt{h}\,\sigma(a))^2}.
$$

The Milstein update retains the Itô correction

$$
\frac{1}{2}\sigma(a_x)\sigma'(a_x)(\Delta W_n^2-\Delta t).
$$

A fine reference path uses $\Delta t_{\rm fine}=10^{-5}$ over $T=20$, with burn-in $2$ and $90{,}001$ post-burn-in samples. Coarse Brownian increments are sums of the corresponding fine increments, so Tamed EM and Tamed Milstein are compared on matched paths. The multi-seed benchmark uses **10 independent Brownian realizations**, four coarse step sizes and a common 160-bin histogram support.

### 📊 Numerical findings

Both raw explicit schemes blew up in all five paired paths at both tested step sizes. The tamed 10-seed benchmark then showed lower distributional KL divergence for Milstein at every coarse step:

| $\Delta t$ | Tamed EM KL | Tamed Milstein KL | Mean KL reduction | Milstein wins |
| :---: | ---: | ---: | ---: | :---: |
| $2.0\times10^{-4}$ | 0.364030 | **0.186614** | 48.750% | 10/10 |
| $1.0\times10^{-4}$ | 0.240777 | **0.119004** | 50.579% | 10/10 |
| $5.0\times10^{-5}$ | 0.124755 | **0.059547** | 52.276% | 10/10 |
| $2.0\times10^{-5}$ | 0.027342 | **0.010788** | 60.513% | 10/10 |

Pathwise strong RMSE also decreased for Milstein at each step size:

| $\Delta t$ | Tamed EM RMSE | Tamed Milstein RMSE |
| :---: | ---: | ---: |
| $2.0\times10^{-4}$ | 1.783977 | **1.672317** |
| $1.0\times10^{-4}$ | 1.710551 | **1.524991** |
| $5.0\times10^{-5}$ | 1.560487 | **1.307473** |
| $2.0\times10^{-5}$ | 1.195779 | **0.822236** |

The empirical log–log RMSE slopes were 0.1739 for Tamed EM and 0.3070 for Tamed Milstein. Single-path moving-block bootstrap estimates at $\Delta t=2.0\times10^{-4}$ were KL = 0.365842 (EM) and 0.188230 (Milstein). The raw-solver audit, coefficient checks, bootstrap and refinement outputs are archived in `01_milstein_and_direct_neural_gle/droplet_sde_l70/`.

> [!IMPORTANT]
> **Numerical takeaway.** Across all 10 matched Brownian realizations, Tamed Milstein achieved lower KL divergence at each of the four coarse step sizes (10/10 wins per step). Its pathwise RMSE was also lower at every tested step size.

## 2. Live *Drosophila* NSC Microscopy & Direct Neural GLE Ablation

The second notebook processes the spinning-disk confocal recording `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` (shape `114 × 15 × 2 × 317 × 317`, `TZCYX`, `uint16`) from LaFoya & Prehoda (2026; Dryad DOI: [10.5061/dryad.tmpg4f5d1](https://doi.org/10.5061/dryad.tmpg4f5d1)). It separates **C0 (`PLCδ-PH-mCherry`)**, the plasma-membrane target, from **C1 (`Arp66b-GFP`)**, the cortical-actin channel, which is excluded from membrane ridge tracking.

The image-processing pipeline audits all 15 Z-slices, selects focal planes $Z\in\{6,7,8\}$ centred on $Z=7$, localizes a drift-free intercellular-bridge (ICB) region over 46 high-SNR frames ($\Delta t=20$ s), and extracts the sub-pixel normal displacement field $H(s,t)$. Bounded dynamic-programming ridge tracking and transverse parabolic interpolation produce the interface record. An orthogonal DCT-II decomposition then yields modal coordinates $\mathbf{q}(t)$.

The observed equal-time cross-modal correlation reaches

$$
|\mathcal{C}_{ij}|=0.8934\gg0.005,
$$

approximately a **178×** violation of the weak-coupling assumption used in the reference SLR analysis.

> [!IMPORTANT]
> **Key microscopy result.** The measured cross-modal correlation, $|\mathcal{C}_{ij}|=0.8934$, is approximately 178 times the reference threshold of 0.005. This motivates modelling coupled modes rather than imposing an uncoupled approximation.

### Direct model and baseline

- **Cell 12 — Direct Neural GLE + Milstein:** learns coupled nonlinear drift $\mathbf{f}_\theta(\mathbf{q})$ and state-dependent multiplicative diffusion $\boldsymbol{\Sigma}_\theta(\mathbf{q})$ on the selected modes `[4, 1, 2]`, using a chronological `30 / 7 / 7` train/validation/test split. It is Prony-free and retains autograd diffusion Jacobians in the Milstein update.
- **Cell 12B — Uncoupled SLR + EM:** reproduces the per-mode polynomial SLR baseline and compares it with the Direct Neural GLE. Residual innovation autocorrelation remains, indicating temporal dependence not captured by instantaneous Markovian drift and motivating the Phase II memory model.

Key outputs are archived in `shared_data/drosophila_nsc_preprocessing/` and `01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/`.

### Selected Phase I diagnostics

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_subpixel_diagnostics.png" width="48%" alt="Sub-pixel interface tracking diagnostics" />
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_cross_modal_correlation.png" width="48%" alt="DCT-II cross-modal correlation" />
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_milstein_rollout.png" width="48%" alt="Direct Neural GLE Milstein rollout" />
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_slr_vs_neural_gle_metrics.png" width="48%" alt="SLR and Direct Neural GLE metric comparison" />
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_residual_autocorrelation.png" width="65%" alt="Phase I residual autocorrelation diagnostic" />
</p>

---

# Phase II — Coupled $L_1$-Prony Neural GLE & Strict `q`-Only Inference

**Notebook:** `drosophila_nsc_qonly_prony.ipynb` in `notebooks/exp_2_notebook/`.

## 3. Model Formulation

Phase II extends the Direct Neural GLE with structured viscoelastic memory and a temporally correlated environmental/active-noise process. The proposed reduced dynamics are

$$
 d\mathbf{q}(t)=\left[\mathbf{f}_\theta(\mathbf{q}(t))-\sum_{k=1}^{M}\mathbf{C}_k\mathbf{z}_k^c(t)+\boldsymbol{\Sigma}_c(\mathbf{q}(t))\boldsymbol{\eta}(t)\right]dt
 +\boldsymbol{\Sigma}_w(\mathbf{q}(t))\,d\mathbf{W}_1(t).
$$

The damped-oscillatory Prony memory kernel is

$$
\boldsymbol{\Gamma}_\theta(t)=\sum_{k=1}^{M}\mathbf{C}_k e^{-\gamma_k t}\cos(\omega_k t),\qquad
\text{with penalty }\lambda_1\sum_{k=1}^{M}\|\mathbf{C}_k\|_1.
$$

Paired cosine/sine auxiliary states convert the history convolution into a Markovian state-space system:

$$
\begin{aligned}
d\mathbf{z}_k^c&=(\mathbf{q}-\gamma_k\mathbf{z}_k^c-\omega_k\mathbf{z}_k^s)\,dt,\\
d\mathbf{z}_k^s&=(\omega_k\mathbf{z}_k^c-\gamma_k\mathbf{z}_k^s)\,dt.
\end{aligned}
$$

This gives linear $O(MN)$ auxiliary-state scaling rather than an $O(N^2)$ direct history convolution. Colored forcing is represented by a Mercer-mode Ornstein–Uhlenbeck process,

$$
d\boldsymbol{\eta}(t)=-\boldsymbol{\Lambda}\boldsymbol{\eta}(t)\,dt+\mathbf{B}\,d\mathbf{W}_2(t),
$$

with exact linear-Gaussian discrete transitions. State-dependent white diffusion is integrated with componentwise diagonal Milstein corrections, including the derivative term $\frac12\sigma_i(q_i)\sigma_i'(q_i)(\Delta W_{1,i}^2-\Delta t)$.

## 4. Real-Data Setup & Strict `q`-Only Inference

Phase II loads `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz`, containing standardized modal data of shape `(46, 8)` from the Phase I membrane pipeline. It selects the two highest-energy modes `ACTIVE_MODES = [4, 1]` (`STATE_DIM = 2`, `N_PRONY = 2`) at `DT = 20 s`.

The chronological partition is kept consistent with Phase I:

| Partition | Transitions | Prediction targets |
| :--- | :---: | :--- |
| Train | 30 (`1–30`) | $\mathbf{q}[2\ldots31]$ |
| Validation | 7 (`31–37`) | $\mathbf{q}[32\ldots38]$ |
| Test | 7 (`38–44`) | $\mathbf{q}[39\ldots45]$ |

Because microscopy provides only the modal observations, **Cell 13 uses strict `q`-only inference**: no ground-truth Prony states, colored-noise states, drift/diffusion labels or learned physical parameters are used as supervision. Prony auxiliary states are reconstructed deterministically from observed modal history. A sequential Kalman filter estimates the hidden colored-noise state. At each time step, the one-step predictive mean and innovation covariance are formed first; only after the Gaussian negative log-likelihood is evaluated is the new modal observation assimilated.

For closed-loop evaluation, the filter uses observations only through $\mathbf{q}[38]$ to obtain the initial hidden-state posterior. It then generates **30 stochastic seven-step rollouts** (140 s) without accessing the held-out future observations $\mathbf{q}[39\ldots45]$.

> [!NOTE]
> **Inference constraint.** The Kalman filter and Prony states are inferred from the observed modal history; held-out future observations are not used to initialize or condition the seven-step test rollouts.

Training uses AdamW with early stopping (`EPOCHS = 100`, `PATIENCE = 20`, learning rate `8e-4`, `L1_WEIGHT = 2e-3`). Early stopping occurred at epoch 67 and restored the best validation checkpoint at epoch 47 (`best_val = 0.092763`).

## 5. 📈 Phase II Results

### Three-model benchmark on real *Drosophila* NSC membrane modes `[4, 1]`

| Model | Validation RMSE / MAE | Test RMSE / MAE | 7-step rollout RMSE / MAE |
| :--- | :---: | :---: | :---: |
| Markovian SLR + EM | 0.362789 / 0.299398 | 0.297728 / 0.257754 | 0.699648 / 0.645813 |
| Direct Neural GLE + Milstein | 0.452628 / 0.339394 | 0.332543 / 0.264457 | 1.946935 / 1.449734 |
| **`q`-Only $L_1$-Prony Neural GLE + Milstein** | **0.241813 / 0.183808** | 0.309970 / 0.262861 | **0.660552 / 0.554376** |

The `q`-only Prony model achieves the lowest validation one-step error and the best held-out seven-step rollout error among these three models. The Prony-free Direct Neural GLE exhibits substantially larger rollout error, while the structured memory model improves multi-step stability relative to both baselines.

> [!IMPORTANT]
> **Held-out rollout result.** The `q`-only $L_1$-Prony model records a seven-step test RMSE of **0.660552**, compared with **0.699648** for SLR + EM and **1.946935** for the Prony-free Direct Neural GLE.

### Learned exploratory memory and colored-noise parameters

At the best validation checkpoint (epoch 47), the two learned Prony components have:

| Parameter | Component 0 | Component 1 |
| :--- | ---: | ---: |
| Decay rate $\gamma_k$ ($\mathrm{s}^{-1}$) | 0.01013645 | 0.02023786 |
| Memory time $\tau_k=1/\gamma_k$ | 98.65 s | 49.41 s |
| Oscillation frequency $\omega_k$ ($\mathrm{s}^{-1}$) | 0.00609754 | 0.01212517 |

The learned coupling matrices $\mathbf{C}_k$ and OU parameters $\boldsymbol{\Lambda}$ and $\mathbf{B}$ are saved with the Phase II outputs.

> [!WARNING]
> **Interpretation caveat:** 30 training transitions are limited relative to the latent parameter space; the fitted Prony and OU parameters are exploratory diagnostics, not definitive biological constants. No stationary $D_{KL}$ is claimed.

## 6. Selected Phase II Diagnostics

<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/synthetic_viscoelastic_2mode/experiment2_two_panel_summary.png" width="90%" alt="Synthetic two-mode viscoelastic benchmark and runtime scaling" />
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_metrics.png" width="48%" alt="Phase II q-only model metrics" />
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_rollouts.png" width="48%" alt="Phase II seven-step q-only test rollouts" />
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_residual_acf.png" width="65%" alt="Phase II one-step residual autocorrelation" />
</p>

Synthetic benchmark outputs are archived in `02_prony_neural_gle_viscoelastic/synthetic_viscoelastic_2mode/`. Real-data model weights, training history, comparison tables, predictions, learned parameters, rollouts and report are archived in `02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/`.

---

## 7. ⚙️ Running the Notebooks in Google Colab

### Phase I — Droplet solver benchmark

1. Open `notebooks/exp_1_notebook/droplet_sde_l70.ipynb` in Colab and select a Python 3 runtime.
2. Run Cells 1–8 in order. The notebook clones the reference `utils.py`, runs the raw-solver audit, the 10-seed Tamed EM/Milstein benchmark and the four-step refinement. No external experimental data is required.

### Phase I — Microscopy and Direct Neural GLE

1. Open `notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb`.
2. Install the notebook dependencies: `tifffile`, `imagecodecs`, `scikit-image`, `torch`, `scipy`, `pandas` and `matplotlib`.
3. **Fast mode:** use `shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz` as the input for Cells 12 and 12B.
4. **Full mode:** download `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` (657.01 MB) from [Dryad](https://doi.org/10.5061/dryad.tmpg4f5d1), upload it through the notebook's file picker and run the preprocessing and modelling cells sequentially.

### Phase II — Synthetic and `q`-only Prony Neural GLE

1. Open `notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb` in Colab.
2. Clone the project repository and install the required packages:

```python
!git clone https://github.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances.git
%cd Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances
%pip install -q numpy scipy matplotlib pandas torch
```

3. Ensure the Phase I files required by the notebook are available in `neural_gle_nsc_results/`:

> [!TIP]
> **Phase II inputs.** Before running Cell 13, make sure the Phase I modal archive and the two Cell 12 prediction/rollout artifacts are present in `neural_gle_nsc_results/`, as shown below.

```python
import os
import shutil

os.makedirs("neural_gle_nsc_results", exist_ok=True)
shutil.copy(
    "shared_data/drosophila_nsc_preprocessing/cell11_modal_training_data.npz",
    "neural_gle_nsc_results/",
)
shutil.copy(
    "01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_predictions.csv",
    "neural_gle_nsc_results/",
)
shutil.copy(
    "01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_milstein_rollouts.npz",
    "neural_gle_nsc_results/",
)
```

4. Run the synthetic two-mode experiment cells, followed by Cell 13 to train the `QOnlyStructuredPronyGLE`, perform the 30-path seven-step evaluation and export the diagnostic figures and result files.

---

## References

- Khiangte et al. (2026). *Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods*. arXiv:2603.02341v1.
- LaFoya & Prehoda (2026). *iScience*, 29(4), 115430. *Drosophila* NSC microscopy dataset, Dryad DOI: [10.5061/dryad.tmpg4f5d1](https://doi.org/10.5061/dryad.tmpg4f5d1).
