<div align="center">

# Neural Generalized Langevin Equation (Neural GLE)

### A structured extension of Stochastic Langevin Regression for non-Markovian stochastic dynamics

**Research proposal · Numerical benchmarks · Experimental membrane-interface pipeline · Neural GLE implementations**

**Author & Principal Investigator:** Naman Dixit  
**Affiliation:** B.C.A. (Hons. with Research), University of Rajasthan, India  
**Research status:** Technical proposal archived (`v1.0-proposal`) · Benchmark prototype in progress (`v1.1-prototype`)

[Research repository](https://github.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances) · [Proposal DOI](https://doi.org/10.5281/zenodo.24472917) · [License](LICENSE.txt)

</div>

---

## 1. Project overview

This repository documents an original research proposal and its computational implementations: the **Neural Generalized Langevin Equation (Neural GLE)** framework developed by **Naman Dixit**. The project studies structured extensions of data-driven stochastic interface models, with two connected benchmark directions:

1. **Numerical fidelity at small droplet scale:** evaluate Euler–Maruyama (EM) and Milstein integration for the published nonlinear, state-dependent droplet-acceleration SDE at radius parameter \(L=70\).
2. **Coupled, memory-dependent membrane dynamics:** build a microscopy-to-modal-data pipeline for a live *Drosophila melanogaster* neural stem-cell (NSC) membrane interface, then compare an uncoupled Markovian SLR baseline, a direct-history Neural GLE, and a strict observed-\(\mathbf q\)-only \(L_1\)-Prony Neural GLE.

The work is organized as a staged extension of **Stochastic Langevin Regression (SLR)**. The original SLR paper is cited as the scientific starting point and benchmark reference; the Neural GLE proposal, the framework formulation introduced here, the custom implementation, and the reported experiments in this repository are the work of Naman Dixit.

> [!NOTE]
> **Scope of the current results**  
> The droplet study is a numerical benchmark of the paper's scalar SDE, not a new DNS simulation. The biological study analyzes fluorescence-derived membrane-interface coordinates and their DCT-II modes. It does not directly measure membrane stress, elastic modulus, viscosity, or a molecular constitutive law. The fitted memory and colored-noise parameters are exploratory model parameters, not validated biological constants.

## 2. Scientific starting point: the SLR paper

The starting reference is:

> S. Z. Khiangte, T. Sanyal, S. Sarkar, and N. Pal, “Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods,” arXiv:2603.02341v1, 2026.  
> [arXiv abstract and paper](https://arxiv.org/abs/2603.02341)

The paper studies a model binary-fluid droplet under turbulent forcing using direct numerical simulations (DNS), proper orthogonal decomposition (POD), and interpretable data-driven models, including DMD, Hankel DMD, SINDy, and SLR. SLR provides a compact reduced-order stochastic description for the paper's turbulent-fluid interface and droplet-acceleration data.

Three elements of that paper motivate the present extension:

### 2.1 Independent spatial modes in the original SLR setting

The paper treats reduced modal dynamics as uncoupled when the off-diagonal equal-time correlations in its DNS setting are small:

\[
\left|\mathcal C_{ij}\right| < 0.005.
\]

This is a data-specific observation and modeling choice for the paper's turbulent binary-fluid system; it is not assumed to hold for every interface.

### 2.2 Markovian reduced dynamics

The SLR procedure selects a separation lag using autocorrelation behavior and represents the reduced process through a memoryless Langevin description with white stochastic forcing. This is an effective reduced-order modeling choice in the original benchmark. The Neural GLE proposal investigates what changes when persistent history, cross-modal interactions, or temporally correlated forcing are retained.

### 2.3 Multiplicative-noise droplet acceleration

The paper's droplet-acceleration model (Eq. 35) is

\[
da_x = \left(c_0+c_1a_x+c_3a_x^3\right)dt
      +\left(K_0+K_1a_x+K_2a_x^2\right)dW_t.
\]

The paper uses Euler–Maruyama for this SDE. Its Fig. 10(F) reports the change in statistical agreement as the droplet-size parameter is reduced. The paper does **not** establish that the solver alone causes the change. Accordingly, the present numerical experiment treats higher-order integration as a hypothesis to test under matched numerical conditions rather than attributing the paper's discrepancy to EM in advance.

### 2.4 Biological-interface motivation in the paper

Section IV discusses biological cell membranes and other interfaces as possible application areas for data-driven interface modeling. The present project takes that as a motivation to build a separate real-microscopy benchmark; it does not attribute the biological dataset or its analysis to the authors of the SLR paper.

---

## 3. Original contribution and proposal formulation

The original proposal is archived as **Neural Generalized Langevin Extension of SLR for Complex Fluid–Structure Interactions in Cell Membranes** by Naman Dixit. The repository's conceptual contribution is a structured, interpretable augmentation of reduced Markovian stochastic dynamics with learnable memory, auxiliary memory states, colored environmental fluctuations, and multiplicative-noise integration.

### 3.1 Structured Neural GLE equation

The proposal writes the reduced dynamics as

\[
\begin{aligned}
d\mathbf q(t) = \Bigg[\mathbf f_\theta(\mathbf q(t))
- \sum_{k=1}^{M}\mathbf C_k\mathbf z_k^c(t)
+ \boldsymbol\Sigma_c(\mathbf q(t))\boldsymbol\eta(t)\Bigg]dt
+ \boldsymbol\Sigma_w(\mathbf q(t))d\mathbf W_1(t).
\end{aligned}
\tag{1}
\]

Here, \(\mathbf f_\theta\) is the learned instantaneous nonlinear drift; \(\mathbf C_k\) are modal memory-coupling matrices; \(\mathbf z_k^c\) is the cosine-associated memory state; \(\boldsymbol\eta\) is a colored environmental state; and \(\boldsymbol\Sigma_c\), \(\boldsymbol\Sigma_w\) describe colored- and white-noise coupling, respectively.

### 3.2 Damped-oscillatory, \(L_1\)-regularized Prony kernel

The proposal parameterizes memory as a finite damped-oscillatory Prony expansion:

\[
\boldsymbol\Gamma_\theta(t)
= \sum_{k=1}^{M}\mathbf C_k e^{-\gamma_k t}\cos(\omega_k t),
\tag{2}
\]

with the sparsity penalty

\[
\mathcal L_{\mathrm{Prony},L_1}
= \lambda_1\sum_{k=1}^{M}\|\mathbf C_k\|_1,
\qquad \tau_k=\frac{1}{\gamma_k}.
\tag{3–4}
\]

The exponential factor parameterizes decay and the cosine factor parameterizes oscillatory components. The learned \(\gamma_k\), \(\omega_k\), and \(\mathbf C_k\) are interpretable model parameters. In the current real-data experiment, they remain exploratory because the available trajectory is short.

### 3.3 Auxiliary-state realization and computational scaling

Rather than evaluating the complete history convolution at every time step, paired cosine/sine states are introduced:

\[
\begin{aligned}
d\mathbf z_k^c &= [\mathbf q-\gamma_k\mathbf z_k^c-\omega_k\mathbf z_k^s]dt,\\
d\mathbf z_k^s &= [\omega_k\mathbf z_k^c-\gamma_k\mathbf z_k^s]dt.
\end{aligned}
\tag{6}
\]

The memory force enters through \(\mathbf z_k^c\). This converts the finite Prony history representation into an augmented Markovian state system with \(O(MN)\) work over \(N\) time steps, or \(O(N)\) when the number of Prony terms \(M\) is fixed.

### 3.4 Colored environmental fluctuations

The proposal introduces a white-noise-driven state-space filter for temporally correlated environmental forcing:

\[
d\boldsymbol\eta(t)=-\boldsymbol\Lambda\boldsymbol\eta(t)dt
+\mathbf B\,d\mathbf W_2(t).
\tag{7}
\]

The Mercer covariance representation motivating a low-rank colored-noise construction is

\[
C(t,s)=\sum_{k=1}^{\infty}\lambda_k\phi_k(t)\phi_k(s).
\tag{8}
\]

The proposal's intended relationship between covariance structure and the state-space filter is through covariance matching or parameterization. The real-data implementation uses a finite-dimensional OU state and sequential inference; it does not claim to reconstruct a unique physical covariance operator from the short recording.

### 3.5 Augmented state and stochastic integration

The proposal groups the reduced coordinates, paired memory states, and colored-noise filter state into an augmented state:

\[
\mathbf X(t)=[\mathbf q(t),\mathbf z_1^c,\mathbf z_1^s,\ldots,
\mathbf z_M^c,\mathbf z_M^s,\boldsymbol\eta(t)].
\tag{9}
\]

Milstein integration is included where the multiplicative diffusion structure satisfies the applicable conditions. For scalar/diagonal components, the correction has the form

\[
\frac12\sigma_i(q_i)\sigma_i'(q_i)
\left[(\Delta W_i)^2-\Delta t\right].
\]

The framework distinguishes fast white fluctuations from temporally correlated colored forcing rather than absorbing both into a single white-noise term.

### 3.6 Authorship and contribution boundary

The following are attributed to the original SLR paper: its turbulent binary-fluid DNS dataset, published SLR method, published droplet-acceleration equation and coefficient relations, and its reported results. The following are the author's proposal/implementation contributions in this repository: the Neural GLE extension proposal; the structured damped-oscillatory Prony formulation used here; the auxiliary-state/colored-OU model architecture; the numerical benchmark code; the live-microscopy preprocessing and modal-analysis pipeline; the direct-history Neural GLE implementation; the strict q-only Prony/Kalman implementation; and the reported repository experiments and artifacts.

---

## 4. Initial implementation plan and implemented research progression

The initial research plan identified two compact implementation directions, without requiring a full re-run of the original DNS:

| Initial plan | Intended test | Implemented development path |
|---|---|---|
| **Experiment 1 — small-scale droplet SDE** | Evaluate EM versus Milstein using the published Eq. 35 and coefficient relations at \(L=70\), a fine time-step numerical reference, matched Brownian increments, and PDF/KL diagnostics. | Implemented as a raw stability audit followed by a separate coefficient-tamed EM/Milstein comparison, uncertainty analysis, 10-seed replication, and time-step refinement. |
| **Experiment 2 — two-mode viscoelastic toy system** | Generate coupled two-mode dynamics with a damped-oscillatory Prony kernel and colored forcing; compare auxiliary-state Neural GLE with Markovian SLR and assess autocorrelation/PDF fit and computational scaling. | A synthetic two-mode summary figure is archived. The project was then extended to the real microscopy-derived modal trajectory, with a strict q-only Prony/OU/Kalman experiment. Detailed synthetic-run cell outputs are to be appended when supplied. |

The final implementation therefore has a sequence that is broader than the initial two-step plan:

1. Reproduce and numerically audit the published droplet-acceleration SDE at \(L=70\).
2. Acquire and preprocess live *Drosophila* NSC fluorescence data into an open membrane-interface displacement field \(H(s,t)\).
3. Project the extracted interface onto DCT-II modes and audit the modal statistics.
4. Train a Prony-free direct-history Neural GLE with diagonal Milstein integration (Experiment 1 / Cell 12).
5. Reproduce the independent-mode cubic SLR + EM baseline on the same transition split (Cell 12B).
6. Evaluate a two-mode synthetic viscoelastic benchmark (archived summary figure; numeric report to be cross-checked against the additional cell-output file).
7. Fit a two-mode \(L_1\)-Prony Neural GLE to the real membrane modal trajectory using strict q-only sequential Kalman inference and Milstein integration (Experiment 2 / Cell 13).

> [!NOTE]
> **Experiment-label cross-reference:** The supplied consolidated report labels the synthetic viscoelastic model dataset as **Experiment 1 — Stage A** and the real Drosophila three-mode run as **Experiment 1 — Stage B**; it labels the strict q-only Prony run as **Experiment 2**. The notebook/archive layout also contains the separate L=70 droplet-SDE solver benchmark and the `synthetic_viscoelastic_2mode` archive. This README retains the descriptive experiment names and exact archive paths so these notebook/report labels are not silently conflated. The supplied output compilation includes the Stage A heading but no Stage A numerical report body.

---

## 5. Repository map and computational components

The repository separates source notebooks, reusable scripts, data products, trained checkpoints, tests, and archived notebook figures.

```text
Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/
├── README.md
├── LICENSE.txt
├── notebooks/
│   ├── exp_1_notebook/
│   │   ├── droplet_sde_l70.ipynb
│   │   └── nsc_direct_neural_gle.ipynb
│   └── exp_2_notebook/
│       └── drosophila_nsc_qonly_prony.ipynb
├── train/
│   ├── neural_gle_train.py
│   ├── slr_train.py
│   └── prony_neural_gle_train.py
├── test/
│   ├── neural_gle_test.py
│   ├── slr_test.py
│   └── prony_neural_gle_test.py
├── src/
│   └── neural_gle_research/
│       └── preprocessing/
├── shared_data/
│   └── drosophila_nsc_preprocessing/
├── 01_milstein_and_direct_neural_gle/
│   ├── droplet_sde_l70/
│   └── nsc_direct_neural_gle/
├── 02_prony_neural_gle_viscoelastic/
│   ├── synthetic_viscoelastic_2mode/
│   └── drosophila_nsc_qonly_prony/
└── notebook_archive/
    └── cell_outputs/
```

The standalone training scripts mirror the three fitted architectures: direct Neural GLE, uncoupled SLR, and q-only Prony Neural GLE. Their transfer-state/checkpoint outputs are consumed by the corresponding test scripts. The notebooks contain the research workflow and visual/data audits; the archived result folders hold the exported plots, reports, parameters, predictions, rollouts, and checkpoints.

---
## 6. Experiment 1A — numerical-fidelity benchmark for droplet acceleration at L = 70

### 6.1 Published SDE and exact coefficient evaluation

The scalar model is written as

\[
da_x=b(a_x)dt+\sigma(a_x)dW_t,
\]

\[
b(a_x)=c_0+c_1a_x+c_3a_x^3,
\qquad
\sigma(a_x)=K_0+K_1a_x+K_2a_x^2,
\]

with

\[
\sigma'(a_x)=K_1+2K_2a_x.
\]

The notebook evaluates the published coefficient polynomials at \(L=70.0\) and verifies them numerically with `rtol = 1e-10`.

| Coefficient | Published polynomial relation | Value at L = 70.0 | Role in the SDE |
|---|---|---:|---|
| \(K_0\) | \(2.6\times10^{-2}L^2-7.0L+565.4\) | 202.8000000000 | Constant diffusion contribution |
| \(K_1\) | \(-5.2\times10^{-2}L^2+14.8L-1137.8\) | -356.6000000000 | Linear state-dependent diffusion term |
| \(K_2\) | \(2.5\times10^{-2}L^2-7.3L+565.2\) | 176.7000000000 | Quadratic multiplicative diffusion term |
| \(c_0\) | \(1.23L+123.75\) | 209.8500000000 | Constant drift term |
| \(c_1\) | \(-1.62L-95.51\) | -208.9100000000 | Linear drift term |
| \(c_3\) | \(-0.33L+7.63\) | -15.4700000000 | Cubic drift term |

The quadratic diffusion has its minimum at

\[
a_{\min}=-\frac{K_1}{2K_2}=1.0090548953,
\qquad
\sigma_{\min}=22.8855121675>0.
\]

The common deterministic fixed-point initialization is \(a(0)=0.942501590850\), for which \(b(a(0))\approx2.13\times10^{-14}\). This is an explicit initialization convention, not a DNS-sampled initial condition.

### 6.2 Numerical comparison design

The first part audits the unmodified explicit EM and scalar Milstein schemes. The audit uses five paired Brownian paths at each time step, a horizon of 2.0, a diagnostic failure threshold of \(|a_x|>10^{12}\), and no clipping, taming, projection, or rejection.

The second part uses a separately defined step-dependent coefficient-taming construction. For step size \(h\):

\[
b_h(a)=\frac{b(a)}{1+h|b(a)|},
\]

\[
\sigma_h(a)=\frac{\sigma(a)}{1+\sqrt h\,\sigma(a)},
\qquad
\sigma_h'(a)=\frac{\sigma'(a)}{(1+\sqrt h\,\sigma(a))^2}.
\]

The tamed Milstein update includes the derivative correction formed from the tamed diffusion and its derivative:

\[
a_{n+1}=a_n+b_h(a_n)h+\sigma_h(a_n)\Delta W_n
+\frac12\sigma_h(a_n)\sigma_h'(a_n)
\left[(\Delta W_n)^2-h\right].
\]

The fine-step numerical reference uses coefficient-tamed Milstein at \(\Delta t=10^{-5}\); coarse tamed EM and tamed Milstein use matched Brownian increments at \(\Delta t=2\times10^{-4}\). The fine/coarse aggregation ratio is 20. The simulation duration is 20, burn-in is 2, and the post-burn-in comparison contains 90,001 samples.

> [!IMPORTANT]
> The raw stability audit and the coefficient-tamed PDF/KL experiment are different numerical tests. Both raw explicit schemes fail the declared raw audit. The distributional comparison is between the separately defined coefficient-tamed schemes and a fine-step **tamed Milstein numerical reference**—not actual DNS ground truth.

### 6.3 Raw unmodified solver stability audit

| \(\Delta t\) | Scheme | Failures | Failure rate | Median first-failure step |
|---:|---|---:|---:|---:|
| \(2.0\times10^{-4}\) | Raw EM | 5/5 | 100% | 9 |
| \(2.0\times10^{-4}\) | Raw Milstein | 5/5 | 100% | 7 |
| \(1.0\times10^{-5}\) | Raw EM | 5/5 | 100% | 174 |
| \(1.0\times10^{-5}\) | Raw Milstein | 5/5 | 100% | 317 |

The first-failure time is the step index multiplied by the corresponding time step. For example, the median raw-audit failure times at \(2\times10^{-4}\) are 0.0018 for EM and 0.0014 for Milstein. This audit does not establish that either untamed scheme is stable for the full interval.

### 6.4 Single-path distributional comparison and bootstrap

At \(\Delta t=2\times10^{-4}\), the first matched-path histogram comparison gives:

| Method | \(D_{KL}(\text{reference}\,\|\,\text{method})\) |
|---|---:|
| Coefficient-tamed EM | 0.36584170 nats |
| Coefficient-tamed Milstein | 0.18822991 nats |
| Relative KL reduction for Milstein | 48.549% |

The paired moving-block bootstrap uses 1,000 replicates, block size 200, and approximately 450 effective blocks.

| Bootstrap statistic | Estimate | 95% interval |
|---|---:|---:|
| Tamed EM KL | 0.365842 | [0.355712, 0.386169] |
| Tamed Milstein KL | 0.188230 | [0.180072, 0.206636] |
| Paired difference (EM − Milstein) | 0.177612 | [0.168042, 0.186914] |

The histogram-bin sensitivity check was run at 60, 80, 120, 160, 240, and 320 bins. At 160 bins, the KL values are 0.365842 (tamed EM) and 0.188230 (tamed Milstein). The output report includes the full bin-wise values.

### 6.5 Independent-seed distributional validation

The notebook contains two separate 10-realization distributional summaries: Cell 6's independent-seed replication and Cell 8's seed-wise validation. They are kept distinct here rather than silently combined.

**Cell 6 — independent-seed replication summary:**

| Statistic | Mean | 95% confidence interval |
|---|---:|---:|
| Tamed EM KL | 0.364299 | [0.358438, 0.370161] |
| Tamed Milstein KL | 0.186510 | [0.181405, 0.191615] |
| Paired KL difference | 0.177789 | [0.175634, 0.179944] |
| Relative KL reduction | 48.816% | [48.129%, 49.504%] |

Milstein has lower KL in 10/10 realizations in this Cell 6 analysis.

**Cell 8 — seed-wise distributional validation at four time steps:**

| \(\Delta t\) | Tamed EM KL | Tamed Milstein KL | Paired difference | Relative reduction | Milstein lower KL |
|---:|---:|---:|---:|---:|---:|
| \(2.0\times10^{-4}\) | 0.364030 [0.357999, 0.370061] | 0.186614 [0.181488, 0.191740] | 0.177416 [0.175185, 0.179647] | 48.750% [48.074%, 49.425%] | 10/10 |
| \(1.0\times10^{-4}\) | 0.240777 [0.236164, 0.245390] | 0.119004 [0.115740, 0.122269] | 0.121772 [0.118973, 0.124572] | 50.579% [49.766%, 51.392%] | 10/10 |
| \(5.0\times10^{-5}\) | 0.124755 [0.122990, 0.126521] | 0.059547 [0.058014, 0.061080] | 0.065208 [0.064083, 0.066333] | 52.276% [51.464%, 53.087%] | 10/10 |
| \(2.0\times10^{-5}\) | 0.027342 [0.026636, 0.028049] | 0.010788 [0.010442, 0.011135] | 0.016554 [0.015874, 0.017233] | 60.513% [59.157%, 61.869%] | 10/10 |

### 6.6 Time-step refinement and pathwise RMSE

The fine reference remains the coefficient-tamed Milstein trajectory at \(10^{-5}\). Ten matched Brownian realizations are used at each coarse step size.

| Coarse \(\Delta t\) | Tamed EM RMSE (95% CI) | Tamed Milstein RMSE (95% CI) | EM pooled KL | Milstein pooled KL |
|---:|---:|---:|---:|---:|
| \(2.0\times10^{-4}\) | 1.783977 [1.765629, 1.802325] | 1.672317 [1.654477, 1.690156] | 0.377708 | 0.200692 |
| \(1.0\times10^{-4}\) | 1.710551 [1.691986, 1.729116] | 1.524991 [1.507683, 1.542298] | 0.244519 | 0.123471 |
| \(5.0\times10^{-5}\) | 1.560487 [1.541337, 1.579637] | 1.307473 [1.289825, 1.325121] | 0.125110 | 0.059959 |
| \(2.0\times10^{-5}\) | 1.195779 [1.173982, 1.217577] | 0.822236 [0.792162, 0.852311] | 0.027132 | 0.010588 |

The empirical log–log RMSE slopes reported for this particular step-dependent taming construction are 0.1739 (tamed EM) and 0.3070 (tamed Milstein). These are empirical refinement slopes, **not formal strong-convergence orders for the original untamed SDE**.

### 6.7 Experiment 1A plots and exported artifacts

**Matched PDF and KL comparison**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/droplet_sde_l70/experiment1_tamed_pdf_comparison.png" width="82%" alt="experiment1 tamed pdf comparison.png" />
</p>

**Bootstrap uncertainty and bin sensitivity**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/droplet_sde_l70/experiment1_bootstrap_uncertainty.png" width="82%" alt="experiment1 bootstrap uncertainty.png" />
</p>

**Time-step refinement**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/droplet_sde_l70/experiment1_timestep_rmse_refinement.png" width="48%" alt="experiment1 timestep rmse refinement.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/droplet_sde_l70/experiment1_timestep_kl_refinement.png" width="48%" alt="experiment1 timestep kl refinement.png" />
</p>

Principal outputs include `experiment1_tamed_comparison.npz`, `experiment1_uncertainty_results.json`, `experiment1_independent_seed_results.json`, `experiment1_timestep_refinement_results.json`, the PDF/vector plots, and the downloadable results archive generated by the notebook.

---

## 7. Experimental data: live Drosophila NSC membrane interface

### 7.1 Dataset source and provenance

The biological benchmark uses the public microscopy dataset associated with:

> B. LaFoya, M. N. Ortman, A. Fries, B. J. Nolen, and K. E. Prehoda, “Arp2/3 involvement in intercellular bridge membrane fluctuations and constriction during neural stem cell divisions,” *iScience*, 29(4), 115430 (2026). [Article DOI](https://doi.org/10.1016/j.isci.2026.115430) · [Dryad dataset DOI](https://doi.org/10.5061/dryad.tmpg4f5d1)

The source file used by the notebook is `6D_Arp66b_NSC2_time_20_sec_per_frame.tif` (reported file size: 657.01 MB). The TIFF series was inspected as:

| Property | Verified value |
|---|---|
| Array shape | `(114, 15, 2, 317, 317)` |
| Axes | `TZCYX` |
| Data type | `uint16` |
| TIFF pages | 3,420 |
| Time points | 114 |
| Z planes | 15 |
| Channels | 2 |
| Frame interval | 20.0 s |
| Z spacing | 0.3 µm |
| Image size | 317 × 317 pixels |

The notebook identifies `C0` as `PLCδ-PH-mCherry` (plasma-membrane marker) and `C1` as `Arp66b-GFP` (Arp2/3-associated cortical-actin signal). The membrane channel is used as the primary contour-tracking input; the actin channel is retained for channel and structural diagnostics.

> [!WARNING]
> The TIFF metadata inspection did not provide verified XY pixel calibration. Accordingly, the extracted contour length and displacement values are reported in **pixels**, not converted to micrometres. The selected analysis interval is 46 primary frames (900 s), with 11 additional audit frames used by the tracking workflow; this is not the full 114-frame recording.

### 7.2 Acquisition review and preprocessing sequence

The biological workflow is implemented in `notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb`. The steps below follow the notebook's cell order and distinguish initial exploratory extraction from later bounded/sub-pixel processing.

#### Cell 2–5 — Environment, TIFF import, metadata and raw preview

The notebook installs/loads the image-processing and numerical dependencies, uploads the TIFF, opens it with `tifffile`, inspects the image series and creates a raw-image preview. The notebook verifies the 5D series dimensions and page ordering before the channel-specific audits.

**Outputs:** the raw microscopy preview, TIFF metadata inspection, and the loaded `TZCYX` array.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/raw_microscopy_preview.png" width="76%" alt="raw microscopy preview.png" />
</p>

#### Cell 6 — Channel identification and Z-plane audit

The notebook inspects signal intensity and display ranges across the 15 optical planes for both channels, generates membrane and Arp66b Z montages, and writes a channel/Z-plane audit. Cell 6 explicitly does **not** automatically choose a final Z plane.

**Verified outputs:** `cell6_channel_z_audit.json`, `cell6_membrane_z_montage.png`, `cell6_arp66b_z_montage.png`. The output checks confirm JSON serialization, reopening, and integrity verification.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell6_membrane_z_montage.png" width="48%" alt="cell6 membrane z montage.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell6_arp66b_z_montage.png" width="48%" alt="cell6 arp66b z montage.png" />
</p>

#### Cell 7 — Dual-channel overlay, candidate planes and temporal audit

Five time points (`[0, 28, 56, 85, 113]`) are assembled for dual-channel inspection. The notebook generates overlays, a 3D projection and membrane candidate-plane montage. The acquisition audit gives 114 frames, 20 s/frame, 2,260 s total (37.67 min), sampling frequency 0.05 Hz and Nyquist frequency 0.025 Hz. No ROI or final medial plane is automatically selected in this cell.

**Verified outputs:** `cell7_dual_channel_audit.json`, `cell7_dual_channel_overlay_montage.png`, `cell7_dual_channel_3d_projection.png`, `cell7_membrane_candidate_planes.png`.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell7_dual_channel_overlay_montage.png" width="48%" alt="cell7 dual channel overlay montage.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell7_dual_channel_3d_projection.png" width="48%" alt="cell7 dual channel 3d projection.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell7_membrane_candidate_planes.png" width="72%" alt="cell7 membrane candidate planes.png" />
</p>

#### Cell 8 — Full-temporal intercellular-bridge (ICB) localization

The notebook audits all 114 time points at candidate Z planes `[5, 7, 9]` (342 image planes total) within candidate ROI `(95, 250, 145, 300)`. It computes membrane contrast and gradient diagnostics, signal-retention summaries, temporal contact sheets and ROI quality outputs.

**Important output checks:** no segmentation mask is generated; no membrane contour is artificially closed; no photobleaching correction is applied; final ICB ROI selection is still pending in the cell's own report.

**Verified outputs:** `cell8_full_temporal_roi_audit.csv`, `cell8_signal_retention.csv`, `cell8_icb_roi_audit.json`, `cell8_membrane_contrast_heatmap.png`, `cell8_membrane_gradient_heatmap.png`, `cell8_magnified_icb_candidate_roi.png`, `cell8_temporal_icb_roi_contact_sheet.png`, `cell8_temporal_roi_quality.png`.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_membrane_contrast_heatmap.png" width="48%" alt="cell8 membrane contrast heatmap.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_membrane_gradient_heatmap.png" width="48%" alt="cell8 membrane gradient heatmap.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_magnified_icb_candidate_roi.png" width="48%" alt="cell8 magnified icb candidate roi.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_temporal_icb_roi_contact_sheet.png" width="48%" alt="cell8 temporal icb roi contact sheet.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell8_temporal_roi_quality.png" width="72%" alt="cell8 temporal roi quality.png" />
</p>

#### Cell 9 — Isolated channel inspection

The notebook extracts nine contextual images per channel at provisional `Z = 7`, using ROI `(95, 250, 145, 300)`. It preserves original pixel coordinates and uses fixed display contrast. It does not perform automatic segmentation or contour closure; final ICB contour selection remains pending at this stage.

**Verified outputs:** `cell9_isolated_channel_audit.json`, `cell9_membrane_channel_only_z7.png`, `cell9_arp66b_channel_only_z7.png`, `cell9_channel_comparison_z7.png`, `cell9_full_frame_coordinate_reference.png`.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell9_membrane_channel_only_z7.png" width="48%" alt="cell9 membrane channel only z7.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell9_arp66b_channel_only_z7.png" width="48%" alt="cell9 arp66b channel only z7.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell9_channel_comparison_z7.png" width="48%" alt="cell9 channel comparison z7.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell9_full_frame_coordinate_reference.png" width="48%" alt="cell9 full frame coordinate reference.png" />
</p>

#### Cell 10 — Initial C0 membrane contour extraction

Cell 10 performs the first background-corrected C0-only ridge extraction at provisional `Z = 7`. It uses a primary 46-frame window plus 11 audit frames, ROI `(105, 245, 175, 290)`, an initial 12-point contour, Sato ridge responses and an open active-contour tracker. Negative residual values are clipped only for ridge-detection preprocessing; original raw images are preserved. Frame-specific normalization and photobleaching correction are not used.

The resulting primary displacement array has shape `(46, 100)` and a reference arc length of 179.7496 pixels. The quality audit reports median ridge contrast 5.459, median ridge SNR 1.497, 21 low-SNR frames and 36 frames with large tracking steps. The notebook therefore labels this as a **candidate extraction** and instructs visual inspection before fitting a Neural GLE.

**Verified outputs:** `cell10_initial_contour_seed.png`, `cell10_tracked_membrane_contours.png`, `cell10_tracking_quality.png`, `cell10_H_st_heatmap.png`, `cell10_H_profiles.png`, `cell10_H_st_pointwise.csv`, `cell10_contour_tracking_quality.csv`, `cell10_interface_extraction_report.json`, `cell10_H_st_interface_data.npz`.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_initial_contour_seed.png" width="48%" alt="cell10 initial contour seed.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_tracked_membrane_contours.png" width="48%" alt="cell10 tracked membrane contours.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_tracking_quality.png" width="48%" alt="cell10 tracking quality.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_H_st_heatmap.png" width="48%" alt="cell10 H st heatmap.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10_H_profiles.png" width="48%" alt="cell10 H profiles.png" />
</p>

#### Cell 10B — Bounded dynamic-programming membrane-ridge tracking

To address the large steps in the initial contour output, Cell 10B constructs a C0 three-plane average from `Z = [6, 7, 8]` and applies bounded dynamic-programming tracking. The declared normal displacement bound is 15 pixels and the maximum inter-frame movement constraint is 5 pixels. The resulting contours remain open, endpoints are fixed, all contours remain within the ROI, and no artificial closure is applied.

The exported primary field has shape `(46, 100)`. The run reports maximum finite \(|H|=3\) pixels and maximum observed inter-frame movement of approximately 2 pixels. JSON sanitization, serialization, reopening and strict JSON compliance pass. The notebook explicitly cautions that geometric bounds do not by themselves establish biological validity; ridge alignment still requires visual review.

**Verified outputs:** `cell10B_initial_seed.png`, `cell10B_reference_contour.png`, `cell10B_bounded_tracking.png`, `cell10B_tracking_quality.png`, `cell10B_H_st_heatmap.png`, `cell10B_H_st_data.npz`, `cell10B_H_st_pointwise.csv`, `cell10B_tracking_quality.csv`, `cell10B_extraction_report.json`.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_initial_seed.png" width="48%" alt="cell10B initial seed.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_reference_contour.png" width="48%" alt="cell10B reference contour.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_bounded_tracking.png" width="48%" alt="cell10B bounded tracking.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_tracking_quality.png" width="48%" alt="cell10B tracking quality.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10B_H_st_heatmap.png" width="48%" alt="cell10B H st heatmap.png" />
</p>

#### Cell 10C — Sub-pixel normal-ray refinement and sensitivity

Cell 10C refines the tracked ridge along local normal rays using transverse parabolic interpolation. It evaluates three configurations (`baseline`, `moderate`, and `relaxed`) with the same 46 primary frames and 11 audit frames. The subsequent Cell 11 archive records `moderate` as the selected configuration; this is the configured input used downstream, not an automatic claim that it is scientifically optimal.

For the selected `moderate` configuration, the output reports mean ridge response 0.131612, maximum \(|H|=7\) pixels, maximum inter-frame movement 3 pixels, RMS inter-frame movement 0.4557 pixels, valid sub-pixel interpolation fraction 0.232388 (23.24%), integer-valued fraction 0.767612, zero-motion fraction 0.521071, and sub-pixel correction RMS 0.102262 pixels. Invalid peak interpolation is rejected; artificial spline waves, contour closure and ROI escape are not introduced.

**Verified outputs:** `cell10C_subpixel_diagnostics.png`, `cell10C_temporal_movement.png`, `cell10C_tracking_sensitivity.png`, `cell10C_H_st_sensitivity.png`, `cell10C_subpixel_interface_data.npz`, `cell10C_parameter_sensitivity.csv`, `cell10C_H_st_pointwise.csv`, `cell10C_refinement_report.json`.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_subpixel_diagnostics.png" width="48%" alt="cell10C subpixel diagnostics.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_temporal_movement.png" width="48%" alt="cell10C temporal movement.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_tracking_sensitivity.png" width="48%" alt="cell10C tracking sensitivity.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell10C_H_st_sensitivity.png" width="48%" alt="cell10C H st sensitivity.png" />
</p>

#### Cell 11 — DCT-II modal decomposition and statistical audit

Cell 11 uses the Cell 10C `moderate` configuration, excludes three endpoints on each side, and retains 94 spatial points. The processed interface array is \(H(s,t)\in\mathbb R^{46\times94}\), still in pixel units. An orthogonal DCT-II basis generates eight modal coordinates (indices 0–7), and the standardized archive has shape `(46, 8)`.

| Cell 11 diagnostic | Output |
|---|---:|
| Training energy represented by selected eight modes | 0.913544 (91.35%) |
| Modal reconstruction RMSE | 0.609169 pixels |
| Variance retained | 0.905375 (90.54%) |
| Maximum absolute off-diagonal equal-time correlation | 0.8933744 |
| Training observations | 32 frames |
| Validation observations | 7 frames |
| Test observations | 7 frames |
| Sampling interval | 20 s |

The maximum cross-modal correlation is an empirical association in this processed trajectory; the notebook explicitly says it is **not proof of causal or mechanical coupling**.

**Temporal-history check:** the notebook compares AR(1) and AR(2) one-step prediction errors on the same short trajectory:

| History model | Train MSE | Validation MSE | Test MSE |
|---|---:|---:|---:|
| AR(1) | 0.102884 | 0.669596 | 0.324216 |
| AR(2) | 0.070177 | 0.895277 | 0.508801 |

AR(2) lowers training MSE but has higher validation and test MSE in this run. The notebook states that the short test set does not establish non-Markovianity. The Neural GLE models are therefore tested as proposed model classes; these diagnostics are not treated as proof of physical memory.

**Modal archive:** `cell11_modal_training_data.npz` contains `q_raw`, `q_standardized`, `q_train`, `q_validation`, `q_test`, `dct_coefficients`, `reconstruction`, `original_H`, `arc_length`, `time_seconds`, `active_mode_indices`, normalization statistics, and the chronological frame indices. Additional outputs include `cell11_cosine_mode_energy.png`, `cell11_modal_time_series.png`, `cell11_modal_reconstruction.png`, `cell11_modal_acf.png`, `cell11_cross_modal_correlation.png`, `cell11_modal_coefficients.csv`, `cell11_acf_summary.csv`, `cell11_cross_modal_correlation.csv`, and `cell11_modal_audit_report.json`.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_cosine_mode_energy.png" width="48%" alt="cell11 cosine mode energy.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_modal_time_series.png" width="48%" alt="cell11 modal time series.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_modal_reconstruction.png" width="48%" alt="cell11 modal reconstruction.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_modal_acf.png" width="48%" alt="cell11 modal acf.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/shared_data/drosophila_nsc_preprocessing/cell11_cross_modal_correlation.png" width="72%" alt="cell11 cross modal correlation.png" />
</p>

### 7.3 Chronological data partition

The 46-frame modal record is indexed from frame 0 to frame 45. The archive stores 32 training frames (0–31), 7 validation frames (32–38), and 7 test frames (39–45). The model transition split used in Cells 12, 12B and 13 is:

| Partition | Transition indices | Number of transitions |
|---|---|---:|
| Train | 1–30 | 30 |
| Validation | 31–37 | 7 |
| Test | 38–44 | 7 |

The transition counts are not the same as frame counts. The Cell 12 direct-history model needs two-lag input history; the first training input frame is used in constructing its history tensor.

---

## 8. Experiment 1B — Direct Neural GLE with diagonal Milstein on the real NSC modes

### 8.1 Model used in Cell 12

Cell 12 uses the eight-mode archive but selects the three active DCT-II indices `[4, 1, 2]`, so the reduced state has dimension 3. It implements a **Prony-free direct-history Neural GLE** with `MEMORY_LAGS = 2` and hidden width 8.

The learned transition contains an instantaneous neural drift, explicit two-lag history weights and a nonlinear history network, with a state-dependent diagonal diffusion. The componentwise Milstein step uses the diffusion derivative obtained through automatic differentiation. This Cell 12 implementation does **not** contain Prony auxiliary states and does **not** include the colored OU state \(\boldsymbol\eta(t)\); those are implemented in the later q-only Prony experiment.

### 8.2 Training configuration and exact outputs

| Setting | Value |
|---|---:|
| Active DCT modes | `[4, 1, 2]` |
| State dimension | 3 |
| Memory lags | 2 |
| Hidden width | 8 |
| Maximum epochs | 400 |
| Patience | 50 |
| AdamW learning rate | \(5\times10^{-4}\) |
| Weight decay | \(10^{-3}\) |
| Memory regularization | \(5\times10^{-3}\) |
| Gradient clipping | 1.0 |
| Diffusion range | \([10^{-5}, 0.05]\) |
| Rollout repetitions | 30 |
| Best epoch | 267 |
| Best validation loss | 0.1905903 |
| Early stopping | Epoch 317 |

Diffusion initialization is based on training-only residual standard deviations `[0.22870792, 0.31862280, 0.19794902]`, which are clipped to initial diffusion values `[0.05, 0.05, 0.04426275]`. Validation and test transitions are excluded from this diffusion calibration.

### 8.3 Direct Neural GLE one-step and rollout metrics

| Window | RMSE | MAE |
|---|---:|---:|
| Train (one-step) | 0.249385 | 0.197354 |
| Validation (one-step) | 0.436361 | 0.340472 |
| Test (one-step) | 0.767549 | 0.587228 |
| Test stochastic rollout (30 paths, 7 steps) | 1.879722 | 1.478438 |

Per-mode RMSEs from the Cell 12 report:

| Split | Mode 4 | Mode 1 | Mode 2 |
|---|---:|---:|---:|
| Train | 0.224867 | 0.313267 | 0.194622 |
| Validation | 0.186021 | 0.612486 | 0.401856 |
| Test | 0.261466 | 0.390903 | 1.243473 |

### 8.4 Direct Neural GLE diagnostics and outputs

Cell 12 saves the model checkpoint, report JSON, one-step predictions, training history/curve, Milstein rollout archive, rollout uncertainty, and diffusion audit. Principal plots are placed directly below the corresponding implementation:

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_training_curve.png" width="48%" alt="cell12 training curve.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_one_step_predictions.png" width="48%" alt="cell12 one step predictions.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_milstein_rollout.png" width="48%" alt="cell12 milstein rollout.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_rollout_uncertainty.png" width="48%" alt="cell12 rollout uncertainty.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12_diffusion_audit.png" width="70%" alt="cell12 diffusion audit.png" />
</p>

#### Cell 12 training-history export

`cell12_training_history.csv` records epoch-wise training and validation losses. The supplied output excerpt begins with the following values; the complete CSV remains the authoritative full history. The best checkpoint is at epoch 267 with validation loss 0.1905903, and early stopping is reported at epoch 317.

| Epoch | Train loss | Train data loss | Validation loss | Validation data loss |
|---:|---:|---:|---:|---:|
| 1 | 39.272602 | 39.272358 | 18.050404 | 18.050161 |
| 2 | 38.047234 | 38.046989 | 17.824446 | 17.824203 |
| 3 | 36.847614 | 36.847374 | 17.599176 | 17.598934 |
| 4 | 35.673775 | 35.673534 | 17.372879 | 17.372639 |
| 5 | 34.525646 | 34.525406 | 17.143358 | 17.143118 |
| 6 | 33.403072 | 33.402832 | 16.908779 | 16.908539 |
| 7 | 32.305782 | 32.305542 | 16.668577 | 16.668337 |
| 8 | 31.233473 | 31.233232 | 16.422785 | 16.422546 |
| 9 | 30.185839 | 30.185600 | 16.171188 | 16.170950 |
| 10 | 29.162575 | 29.162336 | 15.913335 | 15.913096 |
| 11 | 28.163363 | 28.163124 | 15.648899 | 15.648662 |
| 12 | 27.187862 | 27.187624 | 15.377970 | 15.377732 |
| 13 | 26.235756 | 26.235519 | 15.100931 | 15.100695 |
| 14 | 25.306742 | 25.306505 | 14.818426 | 14.818190 |
| 15 | 24.400526 | 24.400290 | 14.531219 | 14.530984 |
| 16 | 23.516876 | 23.516640 | 14.240088 | 14.239852 |
| 17 | 22.655550 | 22.655315 | 13.945762 | 13.945526 |
| 18 | 21.816336 | 21.816101 | 13.648872 | 13.648638 |
| 19 | 20.999022 | 20.998787 | 13.349949 | 13.349714 |
| 20 | 20.203392 | 20.203157 | 13.049387 | 13.049153 |

**Principal Cell 12 artifacts:** `cell12_report.json`, `cell12_training_history.csv`, `cell12_predictions.csv`, `cell12_milstein_rollouts.npz`, `cell12_direct_neural_gle_milstein.pt`, `cell12_training_curve.png`, `cell12_one_step_predictions.png`, `cell12_milstein_rollout.png`, `cell12_rollout_uncertainty.png`, and `cell12_diffusion_audit.png`.

---

## 9. Experiment 1B baseline — uncoupled Markovian SLR with Euler–Maruyama

### 9.1 Baseline equation and fitting method

Cell 12B fits each selected mode independently using a cubic restoring drift and constant diagonal diffusion:

\[
dq_i=\left(a_{0,i}+a_{1,i}q_i+a_{3,i}q_i^3\right)dt+\sigma_i dW_i,
\qquad a_{1,i}\leq0,\quad a_{3,i}\leq0.
\]

The fit uses the same `[4, 1, 2]` modes and the same 30/7/7 chronological transitions as Cell 12. Each design matrix \([1,q_i,q_i^3]\) is fitted with bounded least squares (`scipy.optimize.lsq_linear`, trust-region reflective method), enforcing non-positive linear and cubic coefficients. Diffusion is estimated as the training residual standard deviation divided by \(\sqrt{\Delta t}\). The integration scheme is Euler–Maruyama; the model has zero memory and no cross-mode coupling.

### 9.2 Fitted SLR coefficients

| DCT mode | \(a_0\) | \(a_1\) | \(a_3\) | Constant \(\sigma\) |
|---:|---:|---:|---:|---:|
| 4 | -0.0040672475 | -0.0064519969 | \(-1.3143\times10^{-15}\) | 0.0451783564 |
| 1 | -0.0047188730 | -0.0114518854 | \(-9.1405\times10^{-11}\) | 0.0735800503 |
| 2 | 0.0023744424 | \(-6.3818\times10^{-11}\) | -0.0022369667 | 0.0630736623 |

**Bounded least-squares solver diagnostics from `cell12B_report.json`:**

| Mode | Solver success | Iterations | Cost | Optimality |
|---:|---|---:|---:|---:|
| 4 | `true` | 11 | 0.0014797858 | \(2.7781\times10^{-17}\) |
| 1 | `true` | 12 | 0.0039251673 | \(5.8713\times10^{-13}\) |
| 2 | `true` | 10 | 0.0028842580 | \(5.8013\times10^{-13}\) |

### 9.3 SLR baseline metrics and Phase I comparison

| Window | SLR + EM RMSE | SLR + EM MAE | Direct Neural GLE + Milstein RMSE | Direct Neural GLE + Milstein MAE |
|---|---:|---:|---:|---:|
| Train (one-step) | 0.271444 | 0.219872 | 0.249385 | 0.197354 |
| Validation (one-step) | 0.352606 | 0.282975 | 0.436361 | 0.340472 |
| Test (one-step) | 0.266430 | 0.224123 | 0.767549 | 0.587228 |
| Test stochastic rollout (7 steps) | 0.673052 | 0.605390 | 1.879722 | 1.478438 |

The SLR EM rollout audit requested 30 trajectories; all 30 completed and no paths failed. On this split and in this evaluation, SLR has lower validation, test and rollout errors; the direct Neural GLE has lower training error. The result is reported as measured, not generalized beyond this short recording.

### 9.4 Baseline comparison and residual diagnostics

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_slr_vs_neural_gle_metrics.png" width="48%" alt="cell12B slr vs neural gle metrics.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_slr_vs_neural_gle_rollout.png" width="48%" alt="cell12B slr vs neural gle rollout.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/01_milstein_and_direct_neural_gle/nsc_direct_neural_gle/cell12B_residual_autocorrelation.png" width="72%" alt="cell12B residual autocorrelation.png" />
</p>

The residual ACF plot is an autocorrelation diagnostic of **training one-step residuals** up to the configured maximum lag (8). It is not a stationary-state autocorrelation function and is not, by itself, proof of non-Markovianity.

**Cell 12B outputs:** `cell12B_comparison_table.csv`, `cell12B_slr_coefficients.csv`, `cell12B_one_step_predictions.csv`, `cell12B_slr_em_rollouts.npz`, `cell12B_report.json`, `cell12B_slr_vs_neural_gle_metrics.png`, `cell12B_slr_vs_neural_gle_rollout.png`, and `cell12B_residual_autocorrelation.png`.

---

## 10. Experiment 2A — synthetic two-mode viscoelastic benchmark

The initial implementation plan proposed a two-mode coupled viscoelastic toy trajectory with a damped-oscillatory Prony memory kernel and colored forcing. The intended comparison was between an auxiliary-state memory representation and a Markovian SLR baseline, with autocorrelation/PDF comparisons and computational scaling diagnostics.

The repository archives `02_prony_neural_gle_viscoelastic/synthetic_viscoelastic_2mode/experiment2_two_panel_summary.png`. The figure shows the synthetic benchmark's autocorrelation/PDF comparison and the runtime-scaling comparison between a direct-history computation and the auxiliary-state Prony implementation.

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/synthetic_viscoelastic_2mode/experiment2_two_panel_summary.png" width="88%" alt="experiment2 two panel summary.png" />
</p>

Supporting files listed with the synthetic archive include `experiment2_structured_prony_gle.pt`, `experiment2_training_history.csv`, `experiment2_synthetic_two_mode_trajectory.npz`, `experiment2_stationary_comparison.npz`, `experiment2_runtime_scaling.csv`, and `experiment2_report.json`.

**Numeric results for this synthetic experiment are deliberately not reproduced in this draft** because the corresponding cell-output/report export was not among the files available for this pass. The supplied cell-output compilation identifies the Experiment 1 Stage A synthetic-viscoelastic heading but does not include its numerical report body. Exact synthetic scores, parameter values, runtime measurements, and training details are therefore left to the corresponding `experiment2_report.json` and additional cell-output export; no values are inferred from the figure.

---

## 11. Experiment 2B — strict q-only L1-Prony Neural GLE on real Drosophila NSC modes

### 11.1 Objective and data selection

Cell 13 evaluates a two-mode structured Prony Neural GLE on `cell11_modal_training_data.npz`. It selects the two modes `[4, 1]`, uses \(\Delta t=20\) s, and fits two Prony terms. The experiment compares:

1. Markovian cubic SLR + Euler–Maruyama, fitted on modes `[4, 1]`.
2. The existing Phase I Direct Neural GLE + Milstein model, originally fitted on `[4, 1, 2]` and projected onto `[4, 1]` for this comparison (it is **not retrained** as a two-mode model).
3. The two-mode strict q-only \(L_1\)-Prony Neural GLE + Milstein.

The transition split is identical in index range: train 1–30, validation 31–37 and test 38–44. The data have 46 frames and the reduced q state shape is `(46, 2)`.

### 11.2 Strict q-only inference protocol

Only the observed modal trajectory \(\mathbf q\) is read from the dataset for fitting. No oracle labels for \(\mathbf z_k^c\), \(\mathbf z_k^s\), \(\boldsymbol\eta\), drift outputs, diffusion outputs, coupling matrices, decay/frequency rates, or OU parameters are supplied as targets.

The hidden-state handling is implemented as follows:

1. **Prony memory states:** paired \((\mathbf z_k^c,\mathbf z_k^s)\) are recursively updated from the observed q-history using exact frozen-q exponential/trigonometric propagators.
2. **Colored-noise state:** the OU state \(\boldsymbol\eta\) is inferred sequentially with a Kalman filter from q-increment innovations. At each transition, the prediction and Gaussian innovation likelihood are formed before assimilating the new q observation.
3. **Likelihood:** the q-transition negative log-likelihood uses a Cholesky factorization. The innovation covariance includes the diagonal white-noise variance \(\Delta t\,\sigma_i^2\) and the Milstein contribution \(\tfrac12(\sigma_i\sigma_i')^2\Delta t^2\).
4. **Rollout initialization:** the filter processes observations only through the last permitted pre-test observation and supplies the hidden-state posterior used to initialize the rollout. The test targets are not used to initialize the hidden state.

### 11.3 Implemented model architecture

The Cell 13 model uses a coupled nonlinear drift network, two full \(2\times2\) Prony coupling matrices, bounded positive decay and oscillation rates, state-dependent colored-noise coupling, diagonal state-dependent white diffusion, and a lower-triangular OU drift/diffusion parameterization.

The implementation settings are:

| Setting | Value |
|---|---:|
| Active DCT modes | `[4, 1]` |
| State dimension | 2 |
| Prony terms | 2 |
| Sampling interval | 20 s |
| Training transitions | 30 (1–30) |
| Validation transitions | 7 (31–37) |
| Test transitions | 7 (38–44) |
| Epoch limit | 100 |
| Early-stopping patience | 20 |
| AdamW learning rate | \(8\times10^{-4}\) |
| Weight decay | \(2\times10^{-3}\) |
| \(L_1\) weight | \(2\times10^{-3}\) |
| Drift regularization | \(2\times10^{-4}\) |
| Noise-network regularization | \(2\times10^{-4}\) |
| Gradient clipping | 2.0 |
| Decay/frequency rate bounds | \([10^{-4},4\times10^{-2}]\,\mathrm{s}^{-1}\) |
| Rollout paths | 30 |
| Best epoch | 47 |
| Best validation objective | 0.0927626342 |
| Early stopping epoch | 67 |

For the diagonal white diffusion, each component is bounded as a logistic-affine function of its own q coordinate:

\[
\sigma_i(q_i)=0.003+0.147\,\operatorname{sigmoid}(s_iq_i+b_i).
\]

The OU filter uses an exact linear-Gaussian discrete transition. The paired Prony states use exact frozen-q propagation over the 20-second time step. The q-state transition itself uses componentwise diagonal Milstein updates.

### 11.4 Real-data three-model comparison

All one-step values below are sequential filtered predictions using only observations available before each predicted transition. Seven-step test rollouts are initialized from observed \(\mathbf q[38]\); the q-only Prony hidden colored-noise state is initialized by filtering through \(\mathbf q[38]\), without using future test targets \(\mathbf q[39\ldots45]\).

| Model | Window | RMSE | MAE |
|---|---|---:|---:|
| Markovian SLR + EM (two-mode fit) | Train | 0.268451 | 0.216315 |
| Markovian SLR + EM (two-mode fit) | Validation | 0.362789 | 0.299398 |
| Markovian SLR + EM (two-mode fit) | Test | 0.297728 | 0.257754 |
| Markovian SLR + EM (two-mode fit) | 7-step test rollout | 0.699648 | 0.645813 |
| Direct Neural GLE + Milstein (three-mode fit, projected to `[4,1]`) | Train | 0.272673 | 0.219471 |
| Direct Neural GLE + Milstein (three-mode fit, projected to `[4,1]`) | Validation | 0.452628 | 0.339394 |
| Direct Neural GLE + Milstein (three-mode fit, projected to `[4,1]`) | Test | 0.332543 | 0.264457 |
| Direct Neural GLE + Milstein (three-mode fit, projected to `[4,1]`) | 7-step test rollout | 1.946935 | 1.449734 |
| **q-only \(L_1\)-Prony Neural GLE + Milstein** | **Train** | 0.345927 | 0.282619 |
| **q-only \(L_1\)-Prony Neural GLE + Milstein** | **Validation** | **0.241813** | **0.183808** |
| **q-only \(L_1\)-Prony Neural GLE + Milstein** | **Test** | 0.309970 | 0.262861 |
| **q-only \(L_1\)-Prony Neural GLE + Milstein** | **7-step test rollout** | **0.660552** | **0.554376** |

The q-only Prony model has the lowest validation one-step RMSE/MAE and the lowest 7-step rollout RMSE/MAE in this three-model comparison. On the one-step test window, the SLR baseline has a slightly lower RMSE/MAE than the q-only Prony model (0.297728/0.257754 versus 0.309970/0.262861). The comparison is conditional on the stated mode selection and different Direct Neural GLE fit dimension.

### 11.5 Learned Prony and colored-OU parameters

The two learned full memory-coupling matrices are:

\[
\mathbf C_0=
\begin{bmatrix}
-0.0004738816 & 0.0005578740\\
0.0010049590 & -0.0004483291
\end{bmatrix},
\qquad
\mathbf C_1=
\begin{bmatrix}
0.0003929716 & -0.0006596463\\
-0.0016332198 & 0.0012026461
\end{bmatrix}.
\]

| Parameter | Prony term 0 | Prony term 1 |
|---|---:|---:|
| \(\gamma_k\) (s\(^{-1}\)) | 0.0101364544 | 0.0202378593 |
| \(\omega_k\) (s\(^{-1}\)) | 0.0060975407 | 0.0121251717 |
| \(\tau_k=1/\gamma_k\) (s) | approx. 98.65 | approx. 49.41 |

**Full-precision Prony coupling matrices from `cell13_real_qonly_report.json`:**

\[
\mathbf C_0=\begin{bmatrix}
-0.0004738816060125828 & 0.0005578739801421762\\
0.0010049589909613132 & -0.00044832914136350155
\end{bmatrix},
\qquad
\mathbf C_1=\begin{bmatrix}
0.00039297156035900116 & -0.0006596463499590755\\
-0.001633219770155847 & 0.001202646060846746
\end{bmatrix}.
\]

The learned OU parameters are:

\[
\boldsymbol\Lambda=
\begin{bmatrix}
0.0117621692 & 0\\
0.0002260558 & 0.0178085901
\end{bmatrix}\;\mathrm{s}^{-1},
\qquad
\mathbf B=
\begin{bmatrix}
0.0103782434 & 0\\
-0.0012017076 & 0.0102849621
\end{bmatrix}.
\]

**Full-precision rates and OU parameters from `cell13_real_qonly_report.json`:**

| Parameter | Term / entry | Exact reported value |
|---|---|---:|
| \(\gamma_0\) | Prony term 0 | 0.010136454366147518 s\(^{-1}\) |
| \(\gamma_1\) | Prony term 1 | 0.020237859338521957 s\(^{-1}\) |
| \(\omega_0\) | Prony term 0 | 0.006097540725022554 s\(^{-1}\) |
| \(\omega_1\) | Prony term 1 | 0.012125171720981598 s\(^{-1}\) |
| \(\Lambda_{11}\) | OU drift | 0.011762169189751148 s\(^{-1}\) |
| \(\Lambda_{21}\) | OU drift | 0.0002260557666886598 s\(^{-1}\) |
| \(\Lambda_{22}\) | OU drift | 0.017808590084314346 s\(^{-1}\) |
| \(B_{11}\) | OU diffusion | 0.010378243401646614 |
| \(B_{21}\) | OU diffusion | -0.001201707636937499 |
| \(B_{22}\) | OU diffusion | 0.010284962132573128 |

The model report and CSV export contain the full parameter precision. These parameters are exploratory fits from a short record, not estimates validated against an independent physical measurement.

**Row-wise Prony parameter export (`cell13_real_qonly_prony_parameters.csv`):**

| Prony term | Row mode | Column mode | \(C_{ij}\) | \(\gamma_k\) (s\(^{-1}\)) | \(\omega_k\) (s\(^{-1}\)) |
|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 4 | -0.000474 | 0.010136 | 0.006098 |
| 0 | 4 | 1 | 0.000558 | 0.010136 | 0.006098 |
| 0 | 1 | 4 | 0.001005 | 0.010136 | 0.006098 |
| 0 | 1 | 1 | -0.000448 | 0.010136 | 0.006098 |
| 1 | 4 | 4 | 0.000393 | 0.020238 | 0.012125 |
| 1 | 4 | 1 | -0.000660 | 0.020238 | 0.012125 |
| 1 | 1 | 4 | -0.001633 | 0.020238 | 0.012125 |
| 1 | 1 | 1 | 0.001203 | 0.020238 | 0.012125 |

### 11.6 Training history and exported outputs

Training began at objective 6852.894531 (train) and 1028.671265 (validation) at epoch 1. The best validation objective was 0.0927626342 at epoch 47; early stopping occurred at epoch 67. `cell13_qonly_training_history.csv` contains 67 rows and five columns: `epoch`, `train_objective`, `train_q_nll`, `validation_objective`, and `validation_q_nll`.

**Selected exact rows from the exported training history:**

| Epoch | Train objective | Train q-NLL | Validation objective | Validation q-NLL |
|---:|---:|---:|---:|---:|
| 1 | 6852.894531 | 6852.890625 | 1028.671265 | 1028.667603 |
| 2 | 5383.959473 | 5383.955566 | 734.865417 | 734.861755 |
| 3 | 4094.348633 | 4094.344971 | 506.249573 | 506.245911 |
| 4 | 2999.013672 | 2999.010010 | 330.774231 | 330.770569 |
| 5 | 2098.709229 | 2098.705566 | 195.979492 | 195.975815 |
| 6 | 1365.238037 | 1365.234375 | 113.953766 | 113.950096 |
| 7 | 806.864990 | 806.861328 | 90.671455 | 90.667793 |
| 8 | 414.731262 | 414.727600 | 122.033043 | 122.029381 |
| 9 | 174.577911 | 174.574249 | 203.682297 | 203.678635 |
| 10 | 91.396996 | 91.393333 | 289.259644 | 289.255981 |
| 11 | 134.338150 | 134.334488 | 359.383728 | 359.380066 |
| 12 | 228.669205 | 228.665543 | 399.742767 | 399.739105 |
| 13 | 302.909607 | 302.905945 | 410.180115 | 410.176453 |
| 14 | 338.392975 | 338.389313 | 395.547455 | 395.543793 |
| 15 | 337.285278 | 337.281616 | 360.498383 | 360.494720 |
| 16 | 306.343567 | 306.339905 | 308.483887 | 308.480225 |
| 17 | 250.931473 | 250.927826 | 244.531601 | 244.527954 |
| 18 | 178.894272 | 178.890625 | 177.295059 | 177.291412 |
| 19 | 105.543587 | 105.539940 | 117.051735 | 117.048096 |
| 20 | 50.607464 | 50.603821 | 70.598000 | 70.594360 |
| 63 | 6.182127 | 6.178521 | 2.294872 | 2.291266 |
| 64 | 3.739057 | 3.735450 | 1.706443 | 1.702837 |
| 65 | 1.779416 | 1.775810 | 2.816670 | 2.813063 |
| 66 | 1.934005 | 1.930398 | 3.715044 | 3.711437 |
| 67 | 3.928200 | 3.924594 | 3.046413 | 3.042807 |

The values above are a selected excerpt from the full 67-epoch history. Epoch 47 is the minimum validation-objective checkpoint; epoch 67 is the final recorded epoch before early stopping, not the selected best checkpoint.

**Two-mode SLR refit used for the Experiment 2 comparison:**

The `cell13_real_qonly_report.json` also exports an SLR fit restricted to modes `[4, 1]`. These two-mode coefficients are distinct from the three-mode Phase I coefficients listed in Section 9.2.

| DCT mode | \(a_0\) | \(a_1\) | \(a_3\) | Constant \(\sigma\) |
|---:|---:|---:|---:|---:|
| 4 | -0.0040672475 | -0.0064519968 | \(-9.2512\times10^{-12}\) | 0.0451783564 |
| 1 | -0.0047188730 | -0.0114518853 | \(-1.1323\times10^{-10}\) | 0.0735800503 |

**Full-precision two-mode SLR parameters from `cell13_real_qonly_report.json`:**

| DCT mode | \(a_0\) | \(a_1\) | \(a_3\) | \(\sigma\) |
|---:|---:|---:|---:|---:|
| 4 | -0.004067247484527351 | -0.006451996833127978 | -9.251157192183327e-12 | 0.04517835644607166 |
| 1 | -0.004718872978862481 | -0.011451885318279984 | -1.1322979949729212e-10 | 0.07358005026293035 |

**Prediction export preview:** the first five rows of `cell13_real_qonly_predictions.csv` are shown below. Values are the exported mode targets and the corresponding q-only Prony, two-mode SLR, and projected three-mode Direct Neural GLE predictions.

| Transition | Target time (s) | Mode 4 target | Mode 4 Prony | Mode 4 SLR | Mode 4 Direct GLE projection |
|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 1.967278 | 2.341773 | 1.776694 | 1.599309 |
| 2 | 60 | 1.444910 | 2.141065 | 1.632075 | 1.541551 |
| 3 | 80 | 1.040932 | 1.513937 | 1.177114 | 1.299140 |
| 4 | 100 | 1.225577 | 0.959437 | 0.825265 | 0.855172 |
| 5 | 120 | 1.026469 | 1.194305 | 0.986084 | 1.055428 |

| Transition | Target time (s) | Mode 1 target | Mode 1 Prony | Mode 1 SLR | Mode 1 Direct GLE projection |
|---:|---:|---:|---:|---:|---:|
| 1 | 40 | 2.119408 | 1.899105 | 1.742737 | 1.686250 |
| 2 | 60 | 1.126998 | 1.540063 | 1.539606 | 1.621887 |
| 3 | 80 | 0.588700 | 0.341407 | 0.774496 | 0.753183 |
| 4 | 100 | 0.849327 | -0.065467 | 0.359488 | 0.282853 |
| 5 | 120 | 0.693933 | 0.382636 | 0.560422 | 0.698497 |

Cell 13 exports:

- `cell13_qonly_training_history.csv`
- `cell13_qonly_structured_prony_gle.pt`
- `cell13_real_qonly_comparison.csv`
- `cell13_real_qonly_predictions.csv`
- `cell13_real_qonly_prony_parameters.csv`
- `cell13_real_qonly_rollouts.npz`
- `cell13_real_qonly_report.json`
- `cell13_real_qonly_metrics.png`
- `cell13_real_qonly_rollouts.png`
- `cell13_real_qonly_residual_acf.png`

**Training objective history and model diagnostics**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_metrics.png" width="48%" alt="cell13 real qonly metrics.png" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_rollouts.png" width="48%" alt="cell13 real qonly rollouts.png" />
</p>
<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/02_prony_neural_gle_viscoelastic/drosophila_nsc_qonly_prony/cell13_real_qonly_residual_acf.png" width="70%" alt="cell13 real qonly residual acf.png" />
</p>

### 11.7 Interpretation limits

The notebook's own report lists the following caveats:

- The 46-frame record and 30 training transitions are short relative to the number of fitted neural, Prony, OU and diffusion parameters.
- The 2-mode SLR and q-only Prony models use modes `[4,1]`; the Direct Neural GLE row is the existing three-mode `[4,1,2]` fit projected onto `[4,1]`, not a separate two-mode retraining.
- One-step metrics are sequential filtered predictions; they are not full-trajectory batch predictions using future observations.
- Test rollouts start from the observed `q[38]` state, with the Prony model's hidden state inferred only from observations through that state.
- A single short biological trajectory does not support a defensible stationary PDF or stationary KL-divergence claim. No stationary \(D_{KL}\) is reported for the real membrane dataset.
- The fitted memory and OU parameters are underdetermined and should be interpreted as exploratory model diagnostics, not biological ground truth.

---

## 12. Combined results at a glance

| Component | Dataset | Main comparison | Main reported result |
|---|---|---|---|
| Experiment 1A | Published droplet-acceleration SDE at \(L=70\) | Raw EM/Milstein audit; coefficient-tamed EM vs Milstein | Raw schemes both fail the declared audit; in the tamed 10-seed tests Milstein has lower KL for all 10 realizations at the tested step sizes. |
| Experiment 1B | Real *Drosophila* NSC modes `[4,1,2]` | Direct Neural GLE + Milstein vs cubic SLR + EM | SLR has lower validation/test and 7-step rollout errors in this split; Direct Neural GLE has lower training error. |
| Experiment 2A | Synthetic two-mode viscoelastic benchmark | Auxiliary-state Prony GLE vs Markovian SLR; ACF/PDF and runtime scaling | Summary figure is archived; exact numeric output table awaits the corresponding synthetic cell-output/report export. |
| Experiment 2B | Real *Drosophila* NSC modes `[4,1]` | q-only \(L_1\)-Prony GLE + Milstein vs SLR + EM and projected Direct GLE | q-only Prony has best validation and 7-step rollout metrics; SLR has the best one-step test metrics in the reported three-way comparison. |

### 12.1 Interpretation of the reported model comparisons

The comparisons are tied to the exact split, active modes, and evaluation procedure stated in the relevant sections. In Experiment 1B, the three-mode Direct Neural GLE and the three-mode SLR baseline are evaluated on `[4,1,2]`. In Experiment 2B, the q-only Prony and SLR models are fitted on `[4,1]`, while the Direct Neural GLE is the existing `[4,1,2]` model projected onto `[4,1]`; it was not retrained as a two-mode model. The one-step metrics are sequential filtered predictions, and the rollout metrics are separate closed-loop evaluations.

The supplied output bundle contains the real-data Cell 12, Cell 12B and Cell 13 reports and comparison tables. It does not include the numeric report body for the synthetic viscoelastic benchmark, so exact numerical results for that benchmark remain intentionally unfilled here.

---

## 13. Reproducibility and run sequence

### 13.1 Environment

The uploaded notebook uses Python with NumPy, SciPy, Matplotlib, Pandas, PyTorch, `tifffile`, `imagecodecs`, `scikit-image`, and `cloudpickle` in its relevant sections. Install the packages required by the workflow being run; the droplet benchmark and microscopy/Neural GLE workflow do not require exactly the same data inputs.

Example package installation for the training scripts:

```bash
pip install numpy scipy matplotlib pandas torch cloudpickle
```

The microscopy notebook additionally uses:

```bash
pip install tifffile imagecodecs scikit-image
```

### 13.2 Notebook sequence

1. Run `notebooks/exp_1_notebook/droplet_sde_l70.ipynb` for the L=70 SDE coefficient audit, raw solver stability audit, tamed EM/Milstein comparison, bootstrap, independent-seed validation and time-step refinement.
2. Run `notebooks/exp_1_notebook/nsc_direct_neural_gle.ipynb` for microscopy upload/metadata inspection, Cells 6–11 preprocessing and modal archive creation, Cell 12 Direct Neural GLE, and Cell 12B SLR baseline.
3. Run `notebooks/exp_2_notebook/drosophila_nsc_qonly_prony.ipynb` for the synthetic two-mode section and Cell 13 real-data q-only Prony fit, using the Phase I modal archive as its real-data input.

### 13.3 Script sequence

From the repository root, the training and corresponding evaluation scripts are arranged in this order:

```bash
# Phase I: Direct Neural GLE + Milstein
python train/neural_gle_train.py
python test/neural_gle_test.py

# Markovian SLR baseline
python train/slr_train.py
python test/slr_test.py

# Phase II: strict q-only L1-Prony Neural GLE + Milstein
python train/prony_neural_gle_train.py
python test/prony_neural_gle_test.py
```

The SLR and Prony comparisons depend on Phase I artifacts in the workflow; run the direct Neural GLE stage before the SLR baseline and the Prony stage. The q-only Prony notebook expects `cell11_modal_training_data.npz` and the preceding Phase I comparison artifacts in its configured result directory.

---

## 14. Complete visual-output archive

The figures below are the principal plots and the additional notebook-cell output images listed in the project workspace. The main figures are embedded in the relevant experimental sections above. This appendix retains the remaining archived output images by their recorded notebook cell/output identifiers so that the original image references remain traceable without assigning unsupported scientific captions to an image based only on its filename.

### Additional microscopy and notebook-cell outputs

**Archive cell 06**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_06/output_01_image_png.png" width="31%" alt="Notebook archive cell 06, output 01" />
</p>

**Archive cell 07**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_07/output_01_image_png.png" width="31%" alt="Notebook archive cell 07, output 01" />
</p>

**Archive cell 09**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_09/output_01_image_png.png" width="31%" alt="Notebook archive cell 09, output 01" />
</p>

**Archive cell 10**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_10/output_01_image_png.png" width="31%" alt="Notebook archive cell 10, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_10/output_02_image_png.png" width="31%" alt="Notebook archive cell 10, output 02" />
</p>

**Archive cell 12**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_12/output_01_image_png.png" width="31%" alt="Notebook archive cell 12, output 01" />
</p>

**Archive cell 18**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_18/output_00_image_png.png" width="31%" alt="Notebook archive cell 18, output 00" />
</p>

**Archive cell 19**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_19/output_01_image_png.png" width="31%" alt="Notebook archive cell 19, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_19/output_02_image_png.png" width="31%" alt="Notebook archive cell 19, output 02" />
</p>

**Archive cell 20**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_20/output_01_image_png.png" width="31%" alt="Notebook archive cell 20, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_20/output_02_image_png.png" width="31%" alt="Notebook archive cell 20, output 02" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_20/output_03_image_png.png" width="31%" alt="Notebook archive cell 20, output 03" />
</p>

**Archive cell 21**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_21/output_02_image_png.png" width="31%" alt="Notebook archive cell 21, output 02" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_21/output_03_image_png.png" width="31%" alt="Notebook archive cell 21, output 03" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_21/output_04_image_png.png" width="31%" alt="Notebook archive cell 21, output 04" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_21/output_05_image_png.png" width="31%" alt="Notebook archive cell 21, output 05" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_21/output_06_image_png.png" width="31%" alt="Notebook archive cell 21, output 06" />
</p>

**Archive cell 22**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_22/output_01_image_png.png" width="31%" alt="Notebook archive cell 22, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_22/output_02_image_png.png" width="31%" alt="Notebook archive cell 22, output 02" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_22/output_03_image_png.png" width="31%" alt="Notebook archive cell 22, output 03" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_22/output_04_image_png.png" width="31%" alt="Notebook archive cell 22, output 04" />
</p>

**Archive cell 23**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_23/output_01_image_png.png" width="31%" alt="Notebook archive cell 23, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_23/output_03_image_png.png" width="31%" alt="Notebook archive cell 23, output 03" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_23/output_04_image_png.png" width="31%" alt="Notebook archive cell 23, output 04" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_23/output_06_image_png.png" width="31%" alt="Notebook archive cell 23, output 06" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_23/output_07_image_png.png" width="31%" alt="Notebook archive cell 23, output 07" />
</p>

**Archive cell 27**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_27/output_01_image_png.png" width="31%" alt="Notebook archive cell 27, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_27/output_03_image_png.png" width="31%" alt="Notebook archive cell 27, output 03" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_27/output_04_image_png.png" width="31%" alt="Notebook archive cell 27, output 04" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_27/output_05_image_png.png" width="31%" alt="Notebook archive cell 27, output 05" />
</p>

**Archive cell 28**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_28/output_02_image_png.png" width="31%" alt="Notebook archive cell 28, output 02" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_28/output_03_image_png.png" width="31%" alt="Notebook archive cell 28, output 03" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_28/output_04_image_png.png" width="31%" alt="Notebook archive cell 28, output 04" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_28/output_05_image_png.png" width="31%" alt="Notebook archive cell 28, output 05" />
</p>

**Archive cell 29**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_29/output_04_image_png.png" width="31%" alt="Notebook archive cell 29, output 04" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_29/output_05_image_png.png" width="31%" alt="Notebook archive cell 29, output 05" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_29/output_06_image_png.png" width="31%" alt="Notebook archive cell 29, output 06" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_29/output_07_image_png.png" width="31%" alt="Notebook archive cell 29, output 07" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_29/output_08_image_png.png" width="31%" alt="Notebook archive cell 29, output 08" />
</p>

**Archive cell 31**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_31/output_01_image_png.png" width="31%" alt="Notebook archive cell 31, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_31/output_02_image_png.png" width="31%" alt="Notebook archive cell 31, output 02" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_31/output_03_image_png.png" width="31%" alt="Notebook archive cell 31, output 03" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_31/output_04_image_png.png" width="31%" alt="Notebook archive cell 31, output 04" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_31/output_05_image_png.png" width="31%" alt="Notebook archive cell 31, output 05" />
</p>

**Archive cell 34**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_34/output_01_image_png.png" width="31%" alt="Notebook archive cell 34, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_34/output_02_image_png.png" width="31%" alt="Notebook archive cell 34, output 02" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_34/output_03_image_png.png" width="31%" alt="Notebook archive cell 34, output 03" />
</p>

**Archive cell 35**

<p align="center">
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_35/output_01_image_png.png" width="31%" alt="Notebook archive cell 35, output 01" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_35/output_02_image_png.png" width="31%" alt="Notebook archive cell 35, output 02" />
<img src="https://raw.githubusercontent.com/naman-dixit00/Neural-GLE_for-Interface-fluctuations-in-Cell-Membrances/main/notebook_archive/cell_outputs/cell_35/output_03_image_png.png" width="31%" alt="Notebook archive cell 35, output 03" />
</p>

### Main plot index

| Research component | Principal figures |
|---|---|
| Droplet SDE | `experiment1_tamed_pdf_comparison.png`, `experiment1_bootstrap_uncertainty.png`, `experiment1_timestep_rmse_refinement.png`, `experiment1_timestep_kl_refinement.png` |
| Microscopy QC and localization | `raw_microscopy_preview.png`, `cell6_*_z_montage.png`, `cell7_dual_channel_*.png`, `cell8_*`, `cell9_*` |
| Interface tracking | `cell10_*`, `cell10B_*`, `cell10C_*` |
| Modal analysis | `cell11_cosine_mode_energy.png`, `cell11_modal_time_series.png`, `cell11_modal_reconstruction.png`, `cell11_modal_acf.png`, `cell11_cross_modal_correlation.png` |
| Direct Neural GLE and SLR | `cell12_training_curve.png`, `cell12_one_step_predictions.png`, `cell12_milstein_rollout.png`, `cell12_rollout_uncertainty.png`, `cell12_diffusion_audit.png`, `cell12B_slr_vs_neural_gle_*.png`, `cell12B_residual_autocorrelation.png` |
| Synthetic viscoelastic benchmark | `experiment2_two_panel_summary.png` |
| Real q-only Prony | `cell13_real_qonly_metrics.png`, `cell13_real_qonly_rollouts.png`, `cell13_real_qonly_residual_acf.png` |

---

## 15. References and data attribution

1. **SLR reference paper:** S. Z. Khiangte, T. Sanyal, S. Sarkar, and N. Pal (2026), “Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods,” [arXiv:2603.02341v1](https://arxiv.org/abs/2603.02341). Cite this work for the original turbulent binary-fluid SLR framework, its published droplet-acceleration SDE and coefficient relations, and the paper's stated application outlook.
2. **Original biological data:** B. LaFoya, M. N. Ortman, A. Fries, B. J. Nolen, and K. E. Prehoda (2026), “Arp2/3 involvement in intercellular bridge membrane fluctuations and constriction during neural stem cell divisions,” *iScience*, 29(4), 115430. [https://doi.org/10.1016/j.isci.2026.115430](https://doi.org/10.1016/j.isci.2026.115430). Data: [Dryad DOI 10.5061/dryad.tmpg4f5d1](https://doi.org/10.5061/dryad.tmpg4f5d1).
3. **Original Neural GLE proposal:** N. Dixit (2026), “Neural Generalized Langevin Equation (Neural GLE): Extending Stochastic Langevin Regression to Non-Markovian Viscoelastic Membranes and Intermittent Regimes.” [https://doi.org/10.5281/zenodo.24472917](https://doi.org/10.5281/zenodo.24472917).
4. **Mathematical background cited in the proposal:** J. Mercer (1909), “Functions of positive and negative type, and their connection with the theory of integral equations,” *Philosophical Transactions of the Royal Society A*, 209, 415–446.
5. **Stochastic integration background cited in the proposal:** G. N. Milstein (1975), “Approximate integration of stochastic differential equations,” *Theory of Probability & Its Applications*.

### Suggested BibTeX entries

```bibtex
@misc{dixit2026neuralgle,
  author    = {Dixit, Naman},
  title     = {Neural Generalized Langevin Equation (Neural GLE): Extending Stochastic Langevin Regression to Non-Markovian Viscoelastic Membranes and Intermittent Regimes},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24472917},
  url       = {https://doi.org/10.5281/zenodo.24472917}
}

@misc{khiangte2026interface,
  author        = {Khiangte, Samuel Z. and Sanyal, Triparna and Sarkar, Sumantra and Pal, Nairita},
  title         = {Interface Fluctuations in a Turbulent Binary Fluid using Data-Driven Methods},
  year          = {2026},
  eprint        = {2603.02341},
  archivePrefix = {arXiv},
  primaryClass  = {physics.flu-dyn},
  url           = {https://arxiv.org/abs/2603.02341}
}

@dataset{lafoya2026drosophila_dryad,
  author    = {LaFoya, Bryce and Ortman, Michelle N. and Fries, Adam and Nolen, Brad J. and Prehoda, Kenneth E.},
  title     = {Imaging data for: Arp2/3 involvement in intercellular bridge membrane fluctuations and constriction during neural stem cell divisions},
  year      = {2026},
  publisher = {Dryad Digital Repository},
  doi       = {10.5061/dryad.tmpg4f5d1},
  url       = {https://doi.org/10.5061/dryad.tmpg4f5d1}
}
```

---

## 16. Authorship, intellectual property and usage

**Copyright © 2026 Naman Dixit. All Rights Reserved.**

The Neural GLE research proposal, original formulation as presented in the proposal, project-specific model architectures and algorithms, repository documentation, and author-written source code are the intellectual property of **Naman Dixit**, subject to the terms stated in [`LICENSE.txt`](LICENSE.txt). No permission to use, reproduce, modify, implement, distribute, or create derivative works is granted without the prior explicit written permission specified in that license.

The SLR paper, its equations and findings remain attributable to their original authors. The microscopy data remain attributable to the original biological-data authors and Dryad record. Third-party methods, data, and references are not claimed as the author's original property. Citation of the SLR paper or the microscopy dataset does not transfer ownership of those works, and the repository's authorship notice does not claim ownership of those third-party materials.

For permission or research collaboration, refer to the contact information and terms in [`LICENSE.txt`](LICENSE.txt).

---

<div align="center">

**NEURAL GLE RESEARCH — NAMAN DIXIT**  
*Structured memory · Coupled stochastic dynamics · Experimental interface data · Partial observability*

</div>
