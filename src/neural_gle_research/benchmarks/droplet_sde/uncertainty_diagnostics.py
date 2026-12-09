# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [7, 8]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 7 ----------------
# ============================================================
# CELL 5
# UNCERTAINTY QUANTIFICATION AND ROBUSTNESS DIAGNOSTICS
#
# Paired moving-block bootstrap
# Histogram-bin sensitivity
# ============================================================

import numpy as np
import warnings
import json

# ------------------------------------------------------------
# 1. Input validation
# ------------------------------------------------------------

series = {
    "Reference": np.asarray(reference_samples, dtype=float),
    "Tamed EM": np.asarray(tamed_em_samples, dtype=float),
    "Tamed Milstein": np.asarray(tamed_milstein_samples, dtype=float),
}

lengths = {len(x) for x in series.values()}

assert len(lengths) == 1, "Series must have identical lengths."

N = lengths.pop()

for name, values in series.items():
    assert np.all(np.isfinite(values)), (
        f"Non-finite values in {name}"
    )

print("Paired observations:", N)


# ------------------------------------------------------------
# 2. FFT-based autocorrelation estimation
# ------------------------------------------------------------

def estimate_integrated_autocorrelation_time(
    x,
    max_lag=5000
):
    """
    Estimate integrated autocorrelation time using an
    initial-positive-sequence truncation.

    Returns:
        tau_int in samples
        estimated ACF
        truncation lag
    """

    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)

    n = len(x)

    if np.var(x) <= 0:
        raise ValueError("Series has zero variance.")

    nfft = 1 << (2 * n - 1).bit_length()

    fx = np.fft.rfft(x, n=nfft)

    acov = np.fft.irfft(
        fx * np.conjugate(fx),
        n=nfft
    )[:max_lag + 1]

    # Unbiased autocovariance normalization
    acov /= np.arange(n, n - max_lag - 1, -1)

    acf = acov / acov[0]

    # Initial positive sequence
    negative_indices = np.flatnonzero(acf[1:] <= 0)

    if len(negative_indices):
        cutoff = int(negative_indices[0] + 1)
    else:
        cutoff = max_lag

    tau_int = 0.5 + np.sum(acf[1:cutoff + 1])

    return float(max(tau_int, 0.5)), acf, cutoff


acf_results = {}

print("\nIntegrated autocorrelation estimates")
print("-------------------------------------")

for name, values in series.items():

    tau, acf, cutoff = (
        estimate_integrated_autocorrelation_time(values)
    )

    acf_results[name] = {
        "tau_int": tau,
        "acf": acf,
        "cutoff": cutoff,
    }

    print(
        f"{name:18s} | "
        f"tau_int={tau:10.3f} samples | "
        f"cutoff={cutoff}"
    )


# ------------------------------------------------------------
# 3. Choose a conservative common block length
# ------------------------------------------------------------

max_tau = max(
    item["tau_int"]
    for item in acf_results.values()
)

# Five integrated autocorrelation times per block.
BLOCK_SIZE = max(
    200,
    int(np.ceil(5.0 * max_tau))
)

if BLOCK_SIZE >= N:
    raise ValueError(
        "Estimated block length is too large for this dataset."
    )

effective_blocks = N / BLOCK_SIZE

print("\nBootstrap block configuration")
print("------------------------------")
print("Block size:", BLOCK_SIZE)
print("Block duration:", BLOCK_SIZE * DT_COARSE)
print("Approximate number of blocks:", effective_blocks)

if effective_blocks < 30:
    warnings.warn(
        "Fewer than 30 effective blocks are available. "
        "Bootstrap intervals may be unreliable. "
        "A longer independent simulation may be needed."
    )


# ------------------------------------------------------------
# 4. Histogram-based KL calculation
# ------------------------------------------------------------

BOOTSTRAP_EDGES = np.asarray(histogram_edges, dtype=float)

def kl_from_samples(reference, candidate, edges, pseudocount=0.5):

    p = histogram_probability(
        reference,
        edges,
        pseudocount
    )

    q = histogram_probability(
        candidate,
        edges,
        pseudocount
    )

    return discrete_kl_divergence(p, q)


# Verify that the original point estimates are reproduced.
kl_em_check = kl_from_samples(
    series["Reference"],
    series["Tamed EM"],
    BOOTSTRAP_EDGES
)

kl_mil_check = kl_from_samples(
    series["Reference"],
    series["Tamed Milstein"],
    BOOTSTRAP_EDGES
)

np.testing.assert_allclose(
    kl_em_check,
    KL_REFERENCE_TO_TAMED_EM,
    rtol=1e-10
)

np.testing.assert_allclose(
    kl_mil_check,
    KL_REFERENCE_TO_TAMED_MILSTEIN,
    rtol=1e-10
)


# ------------------------------------------------------------
# 5. Paired moving-block bootstrap
# ------------------------------------------------------------

N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = RANDOM_SEED + 500

boot_rng = np.random.default_rng(BOOTSTRAP_SEED)

n_blocks = int(np.ceil(N / BLOCK_SIZE))

bootstrap_kl_em = np.empty(N_BOOTSTRAP)
bootstrap_kl_mil = np.empty(N_BOOTSTRAP)
bootstrap_kl_difference = np.empty(N_BOOTSTRAP)

for b in range(N_BOOTSTRAP):

    # Select common temporal blocks.
    # The exact same sampled indices are used for all series.
    starts = boot_rng.integers(
        low=0,
        high=N - BLOCK_SIZE + 1,
        size=n_blocks
    )

    indices = np.concatenate([
        np.arange(start, start + BLOCK_SIZE)
        for start in starts
    ])[:N]

    ref_b = series["Reference"][indices]
    em_b = series["Tamed EM"][indices]
    mil_b = series["Tamed Milstein"][indices]

    kl_em_b = kl_from_samples(
        ref_b,
        em_b,
        BOOTSTRAP_EDGES
    )

    kl_mil_b = kl_from_samples(
        ref_b,
        mil_b,
        BOOTSTRAP_EDGES
    )

    bootstrap_kl_em[b] = kl_em_b
    bootstrap_kl_mil[b] = kl_mil_b

    # Positive difference means Milstein has lower KL.
    bootstrap_kl_difference[b] = (
        kl_em_b - kl_mil_b
    )


# ------------------------------------------------------------
# 6. Confidence intervals
# ------------------------------------------------------------

def percentile_interval(values, confidence=0.95):

    alpha = 1.0 - confidence

    lower = np.quantile(
        values,
        alpha / 2.0
    )

    upper = np.quantile(
        values,
        1.0 - alpha / 2.0
    )

    return float(lower), float(upper)


ci_em = percentile_interval(bootstrap_kl_em)
ci_mil = percentile_interval(bootstrap_kl_mil)
ci_difference = percentile_interval(
    bootstrap_kl_difference
)

print("\n" + "=" * 68)
print("PAIRED BLOCK-BOOTSTRAP RESULTS")
print("=" * 68)

print(
    f"Tamed EM KL:       {KL_REFERENCE_TO_TAMED_EM:.6f} "
    f"(95% CI: {ci_em[0]:.6f}, {ci_em[1]:.6f})"
)

print(
    f"Tamed Milstein KL: {KL_REFERENCE_TO_TAMED_MILSTEIN:.6f} "
    f"(95% CI: {ci_mil[0]:.6f}, {ci_mil[1]:.6f})"
)

print(
    f"KL difference (EM - Milstein): "
    f"{KL_REFERENCE_TO_TAMED_EM - KL_REFERENCE_TO_TAMED_MILSTEIN:.6f}"
)

print(
    f"95% CI for paired KL difference: "
    f"({ci_difference[0]:.6f}, {ci_difference[1]:.6f})"
)

if ci_difference[0] > 0:

    print(
        "\nThe paired bootstrap interval is entirely positive."
    )

    print(
        "Milstein has lower KL in this single-path "
        "paired block-bootstrap analysis."
    )

elif ci_difference[1] < 0:

    print(
        "\nThe paired bootstrap interval is entirely negative."
    )

    print(
        "EM has lower KL in this single-path "
        "paired block-bootstrap analysis."
    )

else:

    print(
        "\nThe paired bootstrap interval includes zero."
    )

    print(
        "This run does not resolve the KL difference "
        "with the selected bootstrap procedure."
    )


# ------------------------------------------------------------
# 7. Histogram-bin sensitivity
# ------------------------------------------------------------

BIN_COUNTS = [60, 80, 120, 160, 240, 320]

bin_sensitivity_results = []

global_low = float(np.min(np.concatenate(list(series.values()))))
global_high = float(np.max(np.concatenate(list(series.values()))))

print("\n" + "=" * 68)
print("HISTOGRAM BIN SENSITIVITY")
print("=" * 68)

for n_bins in BIN_COUNTS:

    edges = np.linspace(
        global_low,
        global_high,
        n_bins + 1
    )

    kl_em = kl_from_samples(
        series["Reference"],
        series["Tamed EM"],
        edges
    )

    kl_mil = kl_from_samples(
        series["Reference"],
        series["Tamed Milstein"],
        edges
    )

    difference = kl_em - kl_mil

    bin_sensitivity_results.append({
        "bins": n_bins,
        "kl_em": kl_em,
        "kl_milstein": kl_mil,
        "difference": difference,
    })

    print(
        f"Bins={n_bins:3d} | "
        f"EM KL={kl_em:.6f} | "
        f"Milstein KL={kl_mil:.6f} | "
        f"Difference={difference:.6f}"
    )


# ------------------------------------------------------------
# 8. Save uncertainty results
# ------------------------------------------------------------

bootstrap_results = {
    "bootstrap_seed": BOOTSTRAP_SEED,
    "bootstrap_replicates": N_BOOTSTRAP,
    "block_size_samples": BLOCK_SIZE,
    "block_duration": BLOCK_SIZE * DT_COARSE,
    "approximate_effective_blocks": effective_blocks,

    "kl_em_point_estimate": KL_REFERENCE_TO_TAMED_EM,
    "kl_milstein_point_estimate": KL_REFERENCE_TO_TAMED_MILSTEIN,

    "kl_em_ci_95": ci_em,
    "kl_milstein_ci_95": ci_mil,
    "paired_difference_ci_95": ci_difference,

    "autocorrelation_times": {
        name: value["tau_int"]
        for name, value in acf_results.items()
    },

    "bin_sensitivity": bin_sensitivity_results,

    "interpretation": (
        "Conditional paired block-bootstrap uncertainty "
        "for one shared Brownian-path realization. "
        "Not a substitute for independent-seed replication."
    )
}

with open(
    OUTPUT_DIR / "experiment1_uncertainty_results.json",
    "w"
) as f:

    json.dump(
        bootstrap_results,
        f,
        indent=4
    )


# ------------------------------------------------------------
# 9. Plot block-bootstrap distributions
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 4.5)
)

axes[0].hist(
    bootstrap_kl_em,
    bins=35,
    density=True,
    alpha=0.65,
    label="Tamed EM"
)

axes[0].hist(
    bootstrap_kl_mil,
    bins=35,
    density=True,
    alpha=0.65,
    label="Tamed Milstein"
)

axes[0].set_xlabel(r"$D_{KL}(P_{\mathrm{ref}}\Vert P_{\mathrm{candidate}})$")
axes[0].set_ylabel("Bootstrap density")
axes[0].set_title("Bootstrap KL distributions")
axes[0].legend()

axes[1].hist(
    bootstrap_kl_difference,
    bins=35,
    density=True,
    alpha=0.75
)

axes[1].axvline(
    0.0,
    linestyle="--",
    linewidth=1.5
)

axes[1].axvline(
    ci_difference[0],
    linestyle=":",
    linewidth=1.5
)

axes[1].axvline(
    ci_difference[1],
    linestyle=":",
    linewidth=1.5
)

axes[1].set_xlabel(
    r"$D_{KL}(\mathrm{EM})-D_{KL}(\mathrm{Milstein})$"
)

axes[1].set_ylabel("Bootstrap density")
axes[1].set_title("Paired KL difference")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "experiment1_bootstrap_uncertainty.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nCell 5 completed.")
print(
    "Saved:",
    OUTPUT_DIR / "experiment1_uncertainty_results.json"
)



# ---------------- NOTEBOOK CELL 8 ----------------
for n_bins in BIN_COUNTS:
    edges = np.linspace(global_low, global_high, n_bins + 1)
    kl_em = kl_from_samples(series["Reference"], series["Tamed EM"], edges)
    kl_mil = kl_from_samples(series["Reference"], series["Tamed Milstein"], edges)
    rel_red = (1.0 - kl_mil / kl_em) * 100.0
    bin_sensitivity_results.append({
        "n_bins": n_bins,
        "kl_em": float(kl_em),
        "kl_mil": float(kl_mil),
        "reduction_pct": float(rel_red),
    })
    print(f"Bins={n_bins:3d} | Tamed EM KL={kl_em:.6f} | Tamed Milstein KL={kl_mil:.6f} | Reduction={rel_red:.2f}%")

print("\nCELL 5 COMPLETED SUCCESSFULLY.")
