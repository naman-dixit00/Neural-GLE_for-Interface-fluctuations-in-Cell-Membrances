<div align="center">  
  
# Neural Generalized Langevin Equation (Neural GLE)  
  
### A Structured Extension of Stochastic Langevin Regression for Complex Fluid–Structure Interactions in Cell Membranes  
  
**Naman Dixit**\  
*Independent Undergraduate Student Researcher · University of Rajasthan, Jaipur, India*  
  
[![Project Page](https://img.shields.io/badge/Project-Page-blue?style=for-the-badge&logo=githubpages)](https://naman-dixit00.github.io/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/) [![DOI](https://img.shields.io/badge/DOI-Pending-lightgrey?style=for-the-badge&logo=zenodo)](https://doi.org) [![SLR Reference](https://img.shields.io/badge/SLR-Reference-b31b1b?style=for-the-badge&logo=arxiv)](https://arxiv.org) [![Dataset](https://img.shields.io/badge/Dataset-Dryad-green?style=for-the-badge)](https://doi.org) [![Video](https://img.shields.io/badge/Video-Framework%20Overview-red?style=for-the-badge&logo=github)](https://github.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/raw/main/Assets/Neural_GLE_Framework.mp4) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE.txt)  
  
</div>  
  
---  
  
## 🎥 Framework Overview & Architecture  
  
<p align="center">  
  <video src="https://github.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/raw/main/Assets/Neural_GLE_Framework.mp4" controls width="100%"></video>  
</p>  
  
<p align="center">  
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/Assets/final_neural_gle_plot.png" alt="Neural GLE Framework Architecture and Final Benchmark Results" width="100%">  
</p>  
  
---  
  
## 📖 Overview & Problem Statement  
  
Stochastic Langevin Regression (SLR) introduced by Khiangte et al. (2026) provides an interpretable reduced-order model for turbulent binary-fluid droplet fluctuations by assuming memoryless Markovian dynamics, uncoupled spatial modes ($|\mathcal{C}_{ij}| < 0.005$), and delta-correlated white noise. However, extending this framework to biological cell membranes and nanoscale viscoelastic interfaces—as highlighted in Section IV of the original study—breaks these assumptions due to persistent viscoelastic memory, strong cross-modal coupling, and temporally correlated thermal fluctuations. Furthermore, at small droplet radii ($L = 70$), strong state-dependent multiplicative diffusion ($\sigma(a_x) = K_0 + K_1 a_x + K_2 a_x^2$) introduces severe tail intermittency that degrades first-order Euler–Maruyama integration.  
  
To address these limitations while preserving physical interpretability and linear computational scaling, this repository implements the **Neural Generalized Langevin Equation (Neural GLE)** framework:  
  
* **Non-Markovian Memory & Auxiliary States:** Replaces memoryless drift with a damped-oscillatory Prony series kernel $\mathbf{\Gamma}_\theta(t) = \sum_{k=1}^M \mathbf{C}_k e^{-\gamma_k t}\cos(\omega_k t)$ regularized via an $L_1$ sparsity penalty ($\lambda_1 \sum \|\mathbf{C}_k\|_1$). Paired cosine/sine auxiliary states $(\mathbf{z}_k^c, \mathbf{z}_k^s)$ convert the $\mathcal{O}(N^2)$ history integral into an $\mathcal{O}(MN)$—or $\mathcal{O}(N)$ for fixed $M$—Markovian system.  
* **Cross-Modal Coupling:** Captures instantaneous nonlinear interactions via a learned drift network $\mathbf{f}_\theta(\mathbf{q}(t))$ and memory-mediated linear coupling across modes via off-diagonal Prony matrices $\mathbf{C}_k$.  
* **Colored Noise & Milstein Integration:** Separates fast white noise from slow colored environmental fluctuations $\boldsymbol{\eta}(t)$ (motivated by Mercer covariance decomposition via a white-noise-driven state-space filter) and incorporates the second-order Itô correction term $\frac{1}{2}\sigma_i(q_i)\sigma_i'(q_i)[(\Delta W_i)^2 - \Delta t]$ where multiplicative diffusion conditions are satisfied.  
  
---  
  
## 📊 Key Results & Benchmarks  
  
Evaluated on the published scalar droplet-acceleration SDE (Eqs. 35–41 at $L = 70.0$, $\Delta t_{\text{fine}} = 10^{-5}$, $\Delta t_{\text{coarse}} = 2 \times 10^{-4}$, 90,001 post-burn-in samples):  
  
* **Raw Solver Stability Audit:** Unmodified explicit Euler–Maruyama and Milstein both exhibit 100% numerical blow-up ($5/5$ failures exceeding $|a_x| > 10^{12}$) before $t = 0.01$ due to cubic drift and quadratic multiplicative noise stiffness.  
* **Coefficient-Tamed Comparison (10 Independent Realizations):** Using matched Brownian increments against a fine-step ($\Delta t = 10^{-5}$) tamed Milstein numerical reference, coarse **tamed Milstein** achieves lower KL divergence than coarse **tamed EM** in **10/10 realizations**:  
  
| Metric (at $\Delta t = 2.0 \times 10^{-4}$) | Coefficient-Tamed EM | Coefficient-Tamed Milstein | Improvement |  
| :--- | :---: | :---: | :---: |  
| **Mean $D_{\text{KL}}(\text{ref} \,\|\, \text{method})$** | `0.364299` nats | `0.186510` nats | **48.816% reduction** (`[48.129%, 49.504%]` 95% CI) |  
| **Pooled Pathwise RMSE** | `1.783977` | `1.672317` | **Lower pathwise error** across all 4 step sizes |  
  
### 2. Live *Drosophila* Neural Stem-Cell (NSC) Membrane Dynamics (Experiments 1B & 2B)  
  
Extracted open plasma-membrane interface fluctuations $H(s,t)$ from live *Drosophila* NSC fluorescence microscopy (`6D_Arp66b_NSC2_time_20_sec_per_frame.tif`, $317 \times 317$ px, $\Delta t = 20.0\text{ s}$) projected onto DCT-II spatial modes:  
  
* **Strong Cross-Modal Coupling:** Real NSC membrane modes exhibit a maximum absolute cross-modal correlation of **`0.8933744`** (far exceeding the $|\mathcal{C}_{ij}| < 0.005$ uncoupled regime of turbulent droplets).  
* **Prony-Free Direct Neural GLE + Diagonal Milstein (Experiment 1B):** Evaluates direct-history Neural GLE with diagonal Milstein integration against the uncoupled cubic SLR + Euler–Maruyama baseline on the real NSC modal transition split.  
* **Strict Observed-$\mathbf{q}$ $L_1$-Prony Neural GLE + Milstein (Experiment 2B / Cell 13):** Fits a two-mode damped-oscillatory $L_1$-Prony Neural GLE using strict $\mathbf{q}$-only sequential Kalman inference and Milstein integration against uncoupled SLR on the live *Drosophila* NSC modal trajectory, achieving a **validation RMSE of `0.241813`** (best validation epoch: **`47`**) and a **7-step rollout RMSE of `0.660552`**.  
  
---  
  
## 📈 Core Experiment Plots  
  
<p align="center">  
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/Assets/experiment1_tamed_pdf_comparison.png" alt="Experiment 1: Coefficient-Tamed EM vs Milstein PDF and KL Comparison at L=70" width="85%">  
</p>  
  
<p align="center">  
  <img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/Assets/prony_neural_gle_vs_slr_comparison.png" alt="Experiment 2: Strict q-only L1-Prony Neural GLE vs Uncoupled SLR on Drosophila NSC Modes" width="85%">  
</p>  
  
> *Note: Full interactive visualizations, uncertainty diagnostics, and exported JSON/NPZ artifacts are documented on the [Project Website](https://naman-dixit00.github.io/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/).*  
  
---  
  
## ⚙️ Installation & Setup  
  
1. **Clone the repository:**  
  
   ```bash  
   git clone https://github.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances.git  
   cd Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances

   ```

2. **Create a Python environment and install dependencies:**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install numpy scipy matplotlib pandas torch tifffile imagecodecs scikit-image
   ```

3. **Dataset Setup (for Live Microscopy Notebooks):** Download `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` from the [LaFoya et al. (2026) Dryad Dataset](https://doi.org) and place it in `nsc_microscopy_data/`.

---

## 🚀 Quick Start

### Run Standalone Training & Evaluation Scripts

The standalone scripts mirror the three architectures (Direct Neural GLE, Uncoupled SLR, and Strict $\mathbf{q}$-only $L_1$-Prony Neural GLE):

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

1. `notebooks/exp_1_notebook/droplet_sde_l70.ipynb` — $L=70$ raw stability audit, tamed EM vs. Milstein PDF/KL comparison, block bootstrap, 10-seed replication, and time-step refinement.
2. `notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb` — Live *Drosophila* NSC TIFF inspection, polar interface extraction $H(s,t)$, DCT-II projection, and Direct Neural GLE vs. SLR comparison.
3. `notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb` — Two-mode $L_1$-Prony Neural GLE with sequential Kalman inference and Milstein integration vs. SLR (Cell 13).

---

## 📚 Citation

If you use this code, benchmarks, or the Neural GLE formulation in your research, please cite:

```bibtex
@misc{dixit2026neuralgle,
  author       = {Dixit, Naman},
  title        = {Neural Generalized Langevin Equation (Neural GLE): A Structured Extension of Stochastic Langevin Regression for Complex Fluid--Structure Interactions in Cell Membranes},
  year         = {2026},
  publisher    = {Zenodo}
}
```
