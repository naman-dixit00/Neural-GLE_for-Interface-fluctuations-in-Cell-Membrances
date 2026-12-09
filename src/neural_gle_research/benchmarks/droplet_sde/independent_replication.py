# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [9]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 9 ----------------
# CELL 6
# INDEPENDENT-SEED REPLICATION
#
# Total target: 10 independent Brownian realizations
# Existing Cell 4 run is included as seed 1.
#
# Each replicate:
#   Fine-step coefficient-tamed Milstein reference
#   Coarse coefficient-tamed EM
#   Coarse coefficient-tamed Milstein
#
# All three use matched Brownian paths within each replicate.

import numpy as np
import matplotlib.pyplot as plt
import json
from time import perf_counter
from scipy.stats import t as student_t


# ------------------------------------------------------------
# 1. Replication configuration
# ------------------------------------------------------------

N_TOTAL_SEEDS = 10
N_ADDITIONAL_SEEDS = N_TOTAL_SEEDS - 1

assert N_ADDITIONAL_SEEDS > 0

# The existing realization from Cell 4
replication_results = [{
    "seed": TAMED_SEED,
    "reference": np.asarray(reference_samples).copy(),
    "em": np.asarray(tamed_em_samples).copy(),
    "milstein": np.asarray(tamed_milstein_samples).copy(),
}]

# Generate distinct reproducible seeds.
INDEPENDENT_SEEDS = [
    TAMED_SEED + 10000 + 1009 * i
    for i in range(N_ADDITIONAL_SEEDS)
]

assert len(set(INDEPENDENT_SEEDS)) == N_ADDITIONAL_SEEDS
assert TAMED_SEED not in INDEPENDENT_SEEDS

print("=" * 72)
print("CELL 6 — INDEPENDENT-SEED REPLICATION")
print("=" * 72)

print("Existing realization:", TAMED_SEED)
print("Additional seeds:", INDEPENDENT_SEEDS)
print("Target total realizations:", N_TOTAL_SEEDS)


# ------------------------------------------------------------
# 2. Run independent realizations
# ------------------------------------------------------------

replication_start = perf_counter()

for replicate_number, seed in enumerate(
    INDEPENDENT_SEEDS,
    start=2
):

    print("\n" + "-" * 65)
    print(f"REALIZATION {replicate_number}/{N_TOTAL_SEEDS}")
    print("Seed:", seed)

    local_rng = np.random.default_rng(seed)

    # Generate independent fine-grid Brownian increments.
    dW_fine_local = local_rng.normal(
        loc=0.0,
        scale=np.sqrt(DT_FINE),
        size=N_FINE
    )

    # Construct matched coarse increments from the same path.
    dW_coarse_local = dW_fine_local.reshape(
        N_COARSE,
        AGGREGATION_RATIO
    ).sum(axis=1)

    # Fine-step reference.
    start = perf_counter()

    reference_fine_local = simulate_coefficient_tamed(
        dW=dW_fine_local,
        dt=DT_FINE,
        a_initial=A_INITIAL,
        method="Tamed Milstein"
    )

    reference_time_local = perf_counter() - start

    reference_coarse_local = reference_fine_local[
        ::AGGREGATION_RATIO
    ]

    # Coarse tamed EM.
    start = perf_counter()

    em_local = simulate_coefficient_tamed(
        dW=dW_coarse_local,
        dt=DT_COARSE,
        a_initial=A_INITIAL,
        method="Tamed EM"
    )

    em_time_local = perf_counter() - start

    # Coarse tamed Milstein.
    start = perf_counter()

    milstein_local = simulate_coefficient_tamed(
        dW=dW_coarse_local,
        dt=DT_COARSE,
        a_initial=A_INITIAL,
        method="Tamed Milstein"
    )

    milstein_time_local = perf_counter() - start

    # Consistent burn-in and common observation times.
    reference_local_samples = (
        reference_coarse_local[BURN_INDEX:]
    )

    em_local_samples = em_local[BURN_INDEX:]

    milstein_local_samples = milstein_local[BURN_INDEX:]

    assert len(reference_local_samples) == len(em_local_samples)
    assert len(reference_local_samples) == len(milstein_local_samples)

    assert np.all(np.isfinite(reference_local_samples))
    assert np.all(np.isfinite(em_local_samples))
    assert np.all(np.isfinite(milstein_local_samples))

    replication_results.append({
        "seed": int(seed),
        "reference": reference_local_samples.copy(),
        "em": em_local_samples.copy(),
        "milstein": milstein_local_samples.copy(),
    })

    print(
        "Fine reference runtime:",
        f"{reference_time_local:.3f} s"
    )

    print(
        "Coarse EM runtime:",
        f"{em_time_local:.3f} s"
    )

    print(
        "Coarse Milstein runtime:",
        f"{milstein_time_local:.3f} s"
    )

    print(
        "Reference / EM / Milstein sample counts:",
        len(reference_local_samples),
        len(em_local_samples),
        len(milstein_local_samples)
    )

    # Release large arrays before the next realization.
    del dW_fine_local
    del dW_coarse_local
    del reference_fine_local
    del reference_coarse_local
    del em_local
    del milstein_local


total_replication_time = (
    perf_counter() - replication_start
)

assert len(replication_results) == N_TOTAL_SEEDS

print("\nTotal replication runtime:")
print(f"{total_replication_time:.3f} seconds")


# ------------------------------------------------------------
# 3. One common histogram support across ALL seeds
# ------------------------------------------------------------

all_reference_values = np.concatenate([
    r["reference"] for r in replication_results
])

all_em_values = np.concatenate([
    r["em"] for r in replication_results
])

all_milstein_values = np.concatenate([
    r["milstein"] for r in replication_results
])

all_values = np.concatenate([
    all_reference_values,
    all_em_values,
    all_milstein_values
])

support_min = float(np.min(all_values))
support_max = float(np.max(all_values))

support_padding = 0.01 * (
    support_max - support_min
)

support_min -= support_padding
support_max += support_padding

N_COMMON_BINS = 160

common_edges = np.linspace(
    support_min,
    support_max,
    N_COMMON_BINS + 1
)

print("\nCommon histogram support:")
print(f"Minimum: {support_min:.8f}")
print(f"Maximum: {support_max:.8f}")
print("Number of bins:", N_COMMON_BINS)


# ------------------------------------------------------------
# 4. Compute paired KL scores for every realization
# ------------------------------------------------------------

seed_level_metrics = []

for r in replication_results:

    kl_em = kl_from_samples(
        r["reference"],
        r["em"],
        common_edges
    )

    kl_mil = kl_from_samples(
        r["reference"],
        r["milstein"],
        common_edges
    )

    difference = kl_em - kl_mil

    relative_reduction = (
        100.0 * difference / kl_em
        if kl_em > 0
        else np.nan
    )

    seed_level_metrics.append({
        "seed": r["seed"],
        "kl_em": kl_em,
        "kl_milstein": kl_mil,
        "paired_difference": difference,
        "relative_reduction_percent": relative_reduction,
    })


print("\n" + "=" * 72)
print("SEED-LEVEL RESULTS")
print("=" * 72)

for item in seed_level_metrics:

    print(
        f"Seed={item['seed']} | "
        f"EM KL={item['kl_em']:.6f} | "
        f"Milstein KL={item['kl_milstein']:.6f} | "
        f"Difference={item['paired_difference']:.6f} | "
        f"Reduction={item['relative_reduction_percent']:.2f}%"
    )


# ------------------------------------------------------------
# 5. Across-seed confidence intervals
# ------------------------------------------------------------

def mean_t_confidence_interval(values, confidence=0.95):

    values = np.asarray(values, dtype=float)

    n = len(values)

    if n < 2:
        raise ValueError(
            "At least two independent realizations required."
        )

    mean_value = float(np.mean(values))
    std_value = float(np.std(values, ddof=1))

    standard_error = std_value / np.sqrt(n)

    critical_value = student_t.ppf(
        0.5 + confidence / 2.0,
        df=n - 1
    )

    half_width = critical_value * standard_error

    return {
        "n": n,
        "mean": mean_value,
        "std": std_value,
        "standard_error": standard_error,
        "lower": mean_value - half_width,
        "upper": mean_value + half_width,
    }


em_scores = np.array([
    x["kl_em"] for x in seed_level_metrics
])

milstein_scores = np.array([
    x["kl_milstein"] for x in seed_level_metrics
])

paired_differences = np.array([
    x["paired_difference"] for x in seed_level_metrics
])

relative_reductions = np.array([
    x["relative_reduction_percent"]
    for x in seed_level_metrics
])

em_summary = mean_t_confidence_interval(em_scores)

mil_summary = mean_t_confidence_interval(milstein_scores)

difference_summary = mean_t_confidence_interval(
    paired_differences
)

reduction_summary = mean_t_confidence_interval(
    relative_reductions
)


# ------------------------------------------------------------
# 6. Report across-seed results
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("INDEPENDENT-REALIZATION SUMMARY")
print("=" * 72)

print(
    f"EM KL mean: {em_summary['mean']:.6f} | "
    f"SD: {em_summary['std']:.6f} | "
    f"95% CI: "
    f"({em_summary['lower']:.6f}, "
    f"{em_summary['upper']:.6f})"
)

print(
    f"Milstein KL mean: {mil_summary['mean']:.6f} | "
    f"SD: {mil_summary['std']:.6f} | "
    f"95% CI: "
    f"({mil_summary['lower']:.6f}, "
    f"{mil_summary['upper']:.6f})"
)

print(
    f"Paired difference mean: "
    f"{difference_summary['mean']:.6f} | "
    f"SD: {difference_summary['std']:.6f} | "
    f"95% CI: "
    f"({difference_summary['lower']:.6f}, "
    f"{difference_summary['upper']:.6f})"
)

print(
    f"Relative KL reduction mean: "
    f"{reduction_summary['mean']:.3f}% | "
    f"95% CI: "
    f"({reduction_summary['lower']:.3f}%, "
    f"{reduction_summary['upper']:.3f}%)"
)

positive_count = int(np.sum(paired_differences > 0))

print(
    f"\nRealizations with lower Milstein KL: "
    f"{positive_count}/{N_TOTAL_SEEDS}"
)

if difference_summary["lower"] > 0:

    print(
        "Across-seed 95% t-interval for the paired "
        "difference is positive."
    )

elif difference_summary["upper"] < 0:

    print(
        "Across-seed 95% t-interval for the paired "
        "difference is negative."
    )

else:

    print(
        "Across-seed 95% t-interval includes zero; "
        "the direction is not resolved at this sample size."
    )


# ------------------------------------------------------------
# 7. Plot independent-seed paired KL results
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

seed_numbers = np.arange(1, N_TOTAL_SEEDS + 1)

ax.plot(
    seed_numbers,
    em_scores,
    marker="o",
    linewidth=1.5,
    label="Tamed EM"
)

ax.plot(
    seed_numbers,
    milstein_scores,
    marker="s",
    linewidth=1.5,
    label="Tamed Milstein"
)

ax.set_xlabel("Independent realization")
ax.set_ylabel("KL divergence (nats)")
ax.set_title("Independent-seed numerical comparison")
ax.set_xticks(seed_numbers)
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "experiment1_independent_seed_kl.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# 8. Save results
# ------------------------------------------------------------

summary_payload = {
    "experiment": "L70 coefficient-tamed EM vs Milstein",
    "total_independent_realizations": N_TOTAL_SEEDS,
    "dt_fine": DT_FINE,
    "dt_coarse": DT_COARSE,
    "L": L,
    "common_histogram_bins": N_COMMON_BINS,

    "EM_KL_summary": em_summary,
    "Milstein_KL_summary": mil_summary,
    "paired_difference_summary": difference_summary,
    "relative_reduction_summary": reduction_summary,

    "positive_paired_differences": positive_count,

    "seed_level_metrics": seed_level_metrics,

    "reference_definition": (
        "Fine-step coefficient-tamed Milstein trajectory "
        "with common Brownian increments."
    ),

    "limitation": (
        "These results compare coefficient-tamed schemes. "
        "The reference is numerical, not DNS ground truth. "
        "Across-seed t intervals use ten independent "
        "Brownian realizations and should be interpreted "
        "as preliminary uncertainty estimates."
    )
}

with open(
    OUTPUT_DIR / "experiment1_independent_seed_results.json",
    "w"
) as f:

    json.dump(
        summary_payload,
        f,
        indent=4
    )

print("\nCell 6 completed.")
print(
    "Saved:",
    OUTPUT_DIR / "experiment1_independent_seed_results.json"
)
print(
    "Saved:",
    OUTPUT_DIR / "experiment1_independent_seed_kl.png"
)
