# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [12]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 12 ----------------
# CELL 8
# SEED-WISE DISTRIBUTIONAL VALIDATION

import numpy as np
import json
import matplotlib.pyplot as plt

from scipy.stats import kurtosis, t as student_t

# ------------------------------------------------------------
# 1. Validation configuration
# ------------------------------------------------------------

assert len(SEEDS_FOR_REFINEMENT) == 10

assert len(refinement_data) == len(REFINEMENT_STEPS)

seedwise_results = {}

print("=" * 72)
print("CELL 8 — SEED-WISE DISTRIBUTIONAL VALIDATION")
print("=" * 72)


# ------------------------------------------------------------
# 2. Across-seed confidence interval
# ------------------------------------------------------------

def seed_mean_ci(values, confidence=0.95):

    values = np.asarray(values, dtype=float)

    n = len(values)

    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    se = sd / np.sqrt(n)

    critical = student_t.ppf(
        0.5 + confidence / 2,
        df=n - 1
    )

    return {
        "mean": mean,
        "sd": sd,
        "lower": mean - critical * se,
        "upper": mean + critical * se
    }


# ------------------------------------------------------------
# 3. Evaluate each seed independently
# ------------------------------------------------------------

for dt in REFINEMENT_STEPS:

    print("\n" + "-" * 72)
    print(f"TIME STEP: {dt:.2e}")
    print("-" * 72)

    individual = []

    ref_list = refinement_data[dt]["reference"]
    em_list = refinement_data[dt]["em"]
    mil_list = refinement_data[dt]["milstein"]

    assert len(ref_list) == 10
    assert len(em_list) == 10
    assert len(mil_list) == 10

    for i, seed in enumerate(SEEDS_FOR_REFINEMENT):

        ref = np.asarray(ref_list[i], dtype=float)
        em = np.asarray(em_list[i], dtype=float)
        mil = np.asarray(mil_list[i], dtype=float)

        assert len(ref) == len(em) == len(mil)

        assert np.all(np.isfinite(ref))
        assert np.all(np.isfinite(em))
        assert np.all(np.isfinite(mil))

        # Use the common histogram edges from Cell 7.
        kl_em = kl_from_samples(
            ref,
            em,
            common_refinement_edges
        )

        kl_mil = kl_from_samples(
            ref,
            mil,
            common_refinement_edges
        )

        difference = kl_em - kl_mil

        reduction = (
            100.0 * difference / kl_em
            if kl_em > 0
            else np.nan
        )

        # Pathwise error
        rmse_em = float(
            np.sqrt(np.mean((em - ref)**2))
        )

        rmse_mil = float(
            np.sqrt(np.mean((mil - ref)**2))
        )

        # Tail diagnostics: 99th and 99.9th percentiles
        q99_ref = float(np.quantile(np.abs(ref), 0.99))
        q99_em = float(np.quantile(np.abs(em), 0.99))
        q99_mil = float(np.quantile(np.abs(mil), 0.99))

        q999_ref = float(np.quantile(np.abs(ref), 0.999))
        q999_em = float(np.quantile(np.abs(em), 0.999))
        q999_mil = float(np.quantile(np.abs(mil), 0.999))

        # Excess kurtosis
        kurt_ref = float(kurtosis(ref, fisher=True))
        kurt_em = float(kurtosis(em, fisher=True))
        kurt_mil = float(kurtosis(mil, fisher=True))

        item = {
            "seed": int(seed),
            "kl_em": float(kl_em),
            "kl_milstein": float(kl_mil),
            "paired_kl_difference": float(difference),
            "relative_kl_reduction_percent": float(reduction),
            "rmse_em": rmse_em,
            "rmse_milstein": rmse_mil,
            "abs_q99_reference": q99_ref,
            "abs_q99_em": q99_em,
            "abs_q99_milstein": q99_mil,
            "abs_q999_reference": q999_ref,
            "abs_q999_em": q999_em,
            "abs_q999_milstein": q999_mil,
            "excess_kurtosis_reference": kurt_ref,
            "excess_kurtosis_em": kurt_em,
            "excess_kurtosis_milstein": kurt_mil
        }

        individual.append(item)

        print(
            f"Seed {seed} | "
            f"KL EM={kl_em:.5f} | "
            f"KL Milstein={kl_mil:.5f} | "
            f"Difference={difference:.5f} | "
            f"Reduction={reduction:.2f}%"
        )

    # --------------------------------------------------------
    # 4. Independent-seed summary at this timestep
    # --------------------------------------------------------

    def get_metric(name):
        return [x[name] for x in individual]

    em_kl_ci = seed_mean_ci(get_metric("kl_em"))
    mil_kl_ci = seed_mean_ci(get_metric("kl_milstein"))

    diff_ci = seed_mean_ci(
        get_metric("paired_kl_difference")
    )

    reduction_ci = seed_mean_ci(
        get_metric("relative_kl_reduction_percent")
    )

    rmse_em_ci = seed_mean_ci(get_metric("rmse_em"))
    rmse_mil_ci = seed_mean_ci(get_metric("rmse_milstein"))

    wins = sum(
        x["paired_kl_difference"] > 0
        for x in individual
    )

    # --------------------------------------------------------
    # 5. Store results
    # --------------------------------------------------------

    seedwise_results[f"{dt:.8e}"] = {
        "individual_seed_results": individual,
        "EM_KL": em_kl_ci,
        "Milstein_KL": mil_kl_ci,
        "paired_KL_difference": diff_ci,
        "relative_reduction_percent": reduction_ci,
        "EM_RMSE": rmse_em_ci,
        "Milstein_RMSE": rmse_mil_ci,
        "milstein_lower_KL_count": int(wins),
        "total_seeds": 10
    }

    print("\nSummary:")
    print(
        f"EM KL: {em_kl_ci['mean']:.6f} "
        f"(95% CI {em_kl_ci['lower']:.6f}, "
        f"{em_kl_ci['upper']:.6f})"
    )

    print(
        f"Milstein KL: {mil_kl_ci['mean']:.6f} "
        f"(95% CI {mil_kl_ci['lower']:.6f}, "
        f"{mil_kl_ci['upper']:.6f})"
    )

    print(
        f"Paired KL difference: {diff_ci['mean']:.6f} "
        f"(95% CI {diff_ci['lower']:.6f}, "
        f"{diff_ci['upper']:.6f})"
    )

    print(
        f"Relative reduction: {reduction_ci['mean']:.3f}% "
        f"(95% CI {reduction_ci['lower']:.3f}%, "
        f"{reduction_ci['upper']:.3f}%)"
    )

    print(
        f"Seeds with lower Milstein KL: {wins}/10"
    )


# ------------------------------------------------------------
# 6. Plot seed-wise KL differences
# ------------------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 8)
)

for ax, dt in zip(axes.flat, REFINEMENT_STEPS):

    key = f"{dt:.8e}"

    vals = [
        x["paired_kl_difference"]
        for x in seedwise_results[key]["individual_seed_results"]
    ]

    ax.axhline(0, linestyle="--", linewidth=1)

    ax.scatter(
        np.arange(1, 11),
        vals,
        s=35
    )

    ax.axhline(
        np.mean(vals),
        linestyle="-",
        linewidth=1.5,
        label="Across-seed mean"
    )

    ax.set_title(f"dt = {dt:.1e}")
    ax.set_xlabel("Independent realization")
    ax.set_ylabel("KL(EM) - KL(Milstein)")
    ax.legend()

fig.suptitle(
    "Seed-wise paired distributional comparison"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "experiment1_seedwise_kl_diagnostics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# 7. Save seed-wise validation
# ------------------------------------------------------------

output = {
    "experiment": "L=70 coefficient-tamed EM vs Milstein",
    "seeds": SEEDS_FOR_REFINEMENT,
    "time_steps": REFINEMENT_STEPS,
    "histogram_bins": REFINEMENT_BINS,
    "reference": "Fine-step coefficient-tamed Milstein",
    "results": seedwise_results,
    "interpretation": (
        "Seed-wise distributional diagnostics conditional on "
        "the selected tamed numerical formulation. These results "
        "do not constitute comparison against DNS ground truth."
    )
}

with open(
    OUTPUT_DIR / "experiment1_seedwise_validation.json",
    "w"
) as f:

    json.dump(output, f, indent=4)

print("\nCELL 8 COMPLETED")
print(
    "Saved:",
    OUTPUT_DIR / "experiment1_seedwise_validation.json"
)
