# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [10]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 10 ----------------
# CELL 7
# TIME-STEP REFINEMENT AND CONVERGENCE DIAGNOSTICS
#
# 10 independent Brownian paths
# Fine-step reference: coefficient-tamed Milstein, dt=1e-5
#
# Coarse methods:
#   coefficient-tamed EM
#   coefficient-tamed Milstein
#
# Metrics:
#   1. Strong/pathwise RMSE against fine reference
#   2. Pooled histogram KL divergence
#   3. Empirical time-step refinement trend

import numpy as np
import matplotlib.pyplot as plt
import json

from scipy.stats import t as student_t
from time import perf_counter


# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

REFINEMENT_STEPS = [
    2.0e-4,
    1.0e-4,
    5.0e-5,
    2.0e-5
]

SEEDS_FOR_REFINEMENT = [
    int(r["seed"]) for r in replication_results
]

assert len(SEEDS_FOR_REFINEMENT) == 10
assert len(set(SEEDS_FOR_REFINEMENT)) == 10

REFINEMENT_BINS = 160

print("=" * 72)
print("CELL 7 — TIME-STEP REFINEMENT")
print("=" * 72)

print("Independent realizations:", len(SEEDS_FOR_REFINEMENT))
print("Reference dt:", DT_FINE)
print("Coarse time steps:", REFINEMENT_STEPS)


# ------------------------------------------------------------
# 2. Storage
# ------------------------------------------------------------

refinement_data = {
    dt: {
        "reference": [],
        "em": [],
        "milstein": []
    }
    for dt in REFINEMENT_STEPS
}

pathwise_rmse = {
    dt: {
        "em": [],
        "milstein": []
    }
    for dt in REFINEMENT_STEPS
}

simulation_times = {
    dt: {
        "em": [],
        "milstein": []
    }
    for dt in REFINEMENT_STEPS
}


# ------------------------------------------------------------
# 3. Run matched simulations for each independent seed
# ------------------------------------------------------------

refinement_start = perf_counter()

for seed_index, seed in enumerate(
    SEEDS_FOR_REFINEMENT,
    start=1
):

    print("\n" + "-" * 68)
    print(
        f"Independent realization "
        f"{seed_index}/10 | seed={seed}"
    )

    local_rng = np.random.default_rng(seed)

    # Reproduce the same fine Brownian path used in Cell 6.
    dW_fine_local = local_rng.normal(
        loc=0.0,
        scale=np.sqrt(DT_FINE),
        size=N_FINE
    )

    # Fine-step reference
    ref_path = simulate_coefficient_tamed(
        dW=dW_fine_local,
        dt=DT_FINE,
        a_initial=A_INITIAL,
        method="Tamed Milstein"
    )

    assert len(ref_path) == N_FINE + 1

    for dt in REFINEMENT_STEPS:

        ratio_float = dt / DT_FINE
        ratio = int(round(ratio_float))

        assert np.isclose(
            ratio,
            ratio_float
        ), "Coarse dt must be an integer multiple of fine dt."

        assert ratio >= 2

        n_coarse = N_FINE // ratio

        assert n_coarse * ratio == N_FINE

        # Aggregate the same fine Brownian increments.
        dW_coarse_local = dW_fine_local.reshape(
            n_coarse,
            ratio
        ).sum(axis=1)

        # Fine reference evaluated on the coarse grid.
        reference_grid = ref_path[::ratio]

        assert len(reference_grid) == n_coarse + 1

        # Coarse time-dependent burn-in index.
        burn_index = int(round(BURN_IN / dt))

        # ----------------------------------------------------
        # Coefficient-tamed EM
        # ----------------------------------------------------

        start = perf_counter()

        em_path = simulate_coefficient_tamed(
            dW=dW_coarse_local,
            dt=dt,
            a_initial=A_INITIAL,
            method="Tamed EM"
        )

        em_elapsed = perf_counter() - start

        # ----------------------------------------------------
        # Coefficient-tamed Milstein
        # ----------------------------------------------------

        start = perf_counter()

        mil_path = simulate_coefficient_tamed(
            dW=dW_coarse_local,
            dt=dt,
            a_initial=A_INITIAL,
            method="Tamed Milstein"
        )

        mil_elapsed = perf_counter() - start

        assert len(em_path) == n_coarse + 1
        assert len(mil_path) == n_coarse + 1

        # ----------------------------------------------------
        # Comparable post-burn-in trajectories
        # ----------------------------------------------------

        ref_samples = reference_grid[burn_index:]
        em_samples = em_path[burn_index:]
        mil_samples = mil_path[burn_index:]

        assert len(ref_samples) == len(em_samples)
        assert len(ref_samples) == len(mil_samples)

        assert np.all(np.isfinite(ref_samples))
        assert np.all(np.isfinite(em_samples))
        assert np.all(np.isfinite(mil_samples))

        # ----------------------------------------------------
        # Pathwise strong-error diagnostic
        # ----------------------------------------------------

        rmse_em = float(
            np.sqrt(np.mean(
                (em_samples - ref_samples)**2
            ))
        )

        rmse_mil = float(
            np.sqrt(np.mean(
                (mil_samples - ref_samples)**2
            ))
        )

        pathwise_rmse[dt]["em"].append(rmse_em)
        pathwise_rmse[dt]["milstein"].append(rmse_mil)

        # Save distribution samples
        refinement_data[dt]["reference"].append(
            ref_samples.copy()
        )

        refinement_data[dt]["em"].append(
            em_samples.copy()
        )

        refinement_data[dt]["milstein"].append(
            mil_samples.copy()
        )

        simulation_times[dt]["em"].append(em_elapsed)
        simulation_times[dt]["milstein"].append(mil_elapsed)

        print(
            f"dt={dt:.1e} | "
            f"EM RMSE={rmse_em:.6f} | "
            f"Milstein RMSE={rmse_mil:.6f}"
        )

    # Release large arrays for memory efficiency.
    del dW_fine_local
    del ref_path


total_refinement_time = (
    perf_counter() - refinement_start
)

print("\nTotal refinement runtime:")
print(f"{total_refinement_time:.3f} seconds")


# ------------------------------------------------------------
# 4. Confidence intervals across independent realizations
# ------------------------------------------------------------

def mean_ci(values, confidence=0.95):

    values = np.asarray(values, dtype=float)

    n = len(values)

    mean_value = float(np.mean(values))
    std_value = float(np.std(values, ddof=1))

    standard_error = std_value / np.sqrt(n)

    critical = student_t.ppf(
        0.5 + confidence / 2.0,
        df=n - 1
    )

    half_width = critical * standard_error

    return {
        "mean": mean_value,
        "std": std_value,
        "lower": mean_value - half_width,
        "upper": mean_value + half_width
    }


# ------------------------------------------------------------
# 5. Establish common histogram support
# ------------------------------------------------------------

all_minima = []
all_maxima = []

for dt in REFINEMENT_STEPS:

    for key in ("reference", "em", "milstein"):

        for values in refinement_data[dt][key]:

            all_minima.append(float(np.min(values)))
            all_maxima.append(float(np.max(values)))

hist_min = min(all_minima)
hist_max = max(all_maxima)

padding = 0.01 * (hist_max - hist_min)

common_refinement_edges = np.linspace(
    hist_min - padding,
    hist_max + padding,
    REFINEMENT_BINS + 1
)

assert np.all(np.diff(common_refinement_edges) > 0)


# ------------------------------------------------------------
# 6. Distributional KL and pathwise RMSE summaries
# ------------------------------------------------------------

refinement_summary = {}

print("\n" + "=" * 72)
print("TIME-STEP REFINEMENT SUMMARY")
print("=" * 72)

for dt in REFINEMENT_STEPS:

    ref_pooled = np.concatenate(
        refinement_data[dt]["reference"]
    )

    em_pooled = np.concatenate(
        refinement_data[dt]["em"]
    )

    mil_pooled = np.concatenate(
        refinement_data[dt]["milstein"]
    )

    # Common histogram support for both comparisons
    kl_em = kl_from_samples(
        ref_pooled,
        em_pooled,
        common_refinement_edges
    )

    kl_mil = kl_from_samples(
        ref_pooled,
        mil_pooled,
        common_refinement_edges
    )

    em_rmse_summary = mean_ci(
        pathwise_rmse[dt]["em"]
    )

    mil_rmse_summary = mean_ci(
        pathwise_rmse[dt]["milstein"]
    )

    em_time_summary = mean_ci(
        simulation_times[dt]["em"]
    )

    mil_time_summary = mean_ci(
        simulation_times[dt]["milstein"]
    )

    refinement_summary[dt] = {
        "em_kl": float(kl_em),
        "milstein_kl": float(kl_mil),
        "em_pooled_rmse": em_rmse_summary,
        "milstein_pooled_rmse": mil_rmse_summary,
        "em_runtime": em_time_summary,
        "milstein_runtime": mil_time_summary,
        "per_seed_em_rmse": pathwise_rmse[dt]["em"],
        "per_seed_milstein_rmse": pathwise_rmse[dt]["milstein"],
    }

    print(f"\nTime step = {dt:.2e}")
    print("-" * 60)

    print(
        f"EM:       KL={kl_em:.6f} | "
        f"RMSE={em_rmse_summary['mean']:.6f} "
        f"(95% CI "
        f"{em_rmse_summary['lower']:.6f}, "
        f"{em_rmse_summary['upper']:.6f})"
    )

    print(
        f"Milstein: KL={kl_mil:.6f} | "
        f"RMSE={mil_rmse_summary['mean']:.6f} "
        f"(95% CI "
        f"{mil_rmse_summary['lower']:.6f}, "
        f"{mil_rmse_summary['upper']:.6f})"
    )


# ------------------------------------------------------------
# 7. Empirical refinement slopes
# ------------------------------------------------------------

dt_values = np.array(
    REFINEMENT_STEPS,
    dtype=float
)

mean_rmse_em = np.array([
    refinement_summary[dt]["em_pooled_rmse"]["mean"]
    for dt in REFINEMENT_STEPS
])

mean_rmse_mil = np.array([
    refinement_summary[dt]["milstein_pooled_rmse"]["mean"]
    for dt in REFINEMENT_STEPS
])

# Empirical log-log slopes.
# These are descriptive, not theoretical convergence proofs.

slope_em = float(
    np.polyfit(
        np.log(dt_values),
        np.log(mean_rmse_em),
        1
    )[0]
)

slope_mil = float(
    np.polyfit(
        np.log(dt_values),
        np.log(mean_rmse_mil),
        1
    )[0]
)

print("\n" + "=" * 72)
print("EMPIRICAL LOG-LOG RMSE REFINEMENT SLOPES")
print("=" * 72)

print(f"Tamed EM slope:       {slope_em:.4f}")
print(f"Tamed Milstein slope: {slope_mil:.4f}")

print(
    "\nThese slopes describe this particular "
    "step-dependent coefficient-taming construction. "
    "They are not formal convergence-order estimates."
)


# ------------------------------------------------------------
# 8. Plot RMSE refinement
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8.5, 5.5))

ax.loglog(
    dt_values,
    mean_rmse_em,
    marker="o",
    linewidth=2,
    label="Tamed EM"
)

ax.loglog(
    dt_values,
    mean_rmse_mil,
    marker="s",
    linewidth=2,
    label="Tamed Milstein"
)

ax.set_xlabel(r"Coarse time step $\Delta t$")
ax.set_ylabel("Pathwise RMSE against fine reference")
ax.set_title("Time-step refinement: pathwise error")
ax.invert_xaxis()
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "experiment1_timestep_rmse_refinement.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# 9. Plot KL refinement
# ------------------------------------------------------------

kl_em_values = np.array([
    refinement_summary[dt]["em_kl"]
    for dt in REFINEMENT_STEPS
])

kl_mil_values = np.array([
    refinement_summary[dt]["milstein_kl"]
    for dt in REFINEMENT_STEPS
])

fig, ax = plt.subplots(figsize=(8.5, 5.5))

ax.loglog(
    dt_values,
    kl_em_values,
    marker="o",
    linewidth=2,
    label="Tamed EM"
)

ax.loglog(
    dt_values,
    kl_mil_values,
    marker="s",
    linewidth=2,
    label="Tamed Milstein"
)

ax.set_xlabel(r"Coarse time step $\Delta t$")
ax.set_ylabel(r"$D_{KL}(P_{\mathrm{ref}}\Vert P_{\mathrm{candidate}})$")
ax.set_title("Time-step refinement: distributional error")
ax.invert_xaxis()
ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "experiment1_timestep_kl_refinement.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ------------------------------------------------------------
# 10. Save numerical refinement results
# ------------------------------------------------------------

# Convert float dictionary keys to strings for JSON compatibility.
json_ready_refinement = {
    f"{dt:.8e}": metrics
    for dt, metrics in refinement_summary.items()
}

final_refinement_payload = {
    "experiment": "L70 coefficient-tamed solver refinement",
    "independent_seeds": SEEDS_FOR_REFINEMENT,
    "reference_dt": DT_FINE,
    "coarse_dt_values": REFINEMENT_STEPS,
    "common_histogram_bins": REFINEMENT_BINS,
    "empirical_em_rmse_slope": slope_em,
    "empirical_milstein_rmse_slope": slope_mil,
    "summary": json_ready_refinement,
    "methodological_note": (
        "The fine reference is a fine-step coefficient-tamed "
        "Milstein trajectory. The coefficients in the tamed "
        "method depend on the time step. The empirical slopes "
        "are descriptive and must not be interpreted as formal "
        "orders of convergence for the original untamed SDE."
    )
}

with open(
    OUTPUT_DIR / "experiment1_timestep_refinement_results.json",
    "w"
) as f:

    json.dump(
        final_refinement_payload,
        f,
        indent=4
    )

print("\n" + "=" * 72)
print("CELL 7 COMPLETED")
print("=" * 72)

print(
    "Saved:",
    OUTPUT_DIR / "experiment1_timestep_rmse_refinement.png"
)

print(
    "Saved:",
    OUTPUT_DIR / "experiment1_timestep_kl_refinement.png"
)

print(
    "Saved:",
    OUTPUT_DIR / "experiment1_timestep_refinement_results.json"
)
