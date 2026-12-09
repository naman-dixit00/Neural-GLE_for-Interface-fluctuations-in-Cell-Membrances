# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [6]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 6 ----------------
# CELL 4
# EXPERIMENT 1:
# RAW EM / MILSTEIN STABILITY AUDIT
# +
# COEFFICIENT-TAMED EM / MILSTEIN COMPARISON
#
# Source equation: Khiangte et al. (2026), Eq. (35)
# Coefficients: Eqs. (36)-(41)
# L = 70

import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

# ------------------------------------------------------------
# PART A — NUMERICAL CONFIGURATION
# ------------------------------------------------------------

DT_FINE = 1.0e-5
DT_COARSE = 2.0e-4

AGGREGATION_RATIO = int(round(DT_COARSE / DT_FINE))

T_TOTAL = 20.0
BURN_IN = 2.0

RAW_AUDIT_HORIZON = 2.0
RAW_AUDIT_REPLICATES = 5

# This is a diagnostic stopping threshold.
# It does NOT clip or modify the trajectory.
RAW_FAILURE_THRESHOLD = 1.0e12

assert L == 70.0
assert AGGREGATION_RATIO == 20
assert np.isclose(
    AGGREGATION_RATIO * DT_FINE,
    DT_COARSE
)

assert sigma_min > 0.0, (
    "The following diffusion-taming derivative assumes "
    "the quadratic diffusion remains strictly positive."
)

print("=" * 72)
print("EXPERIMENT 1 — NUMERICAL CONFIGURATION")
print("=" * 72)

print(f"L                   : {L}")
print(f"Fine time step      : {DT_FINE:.2e}")
print(f"Coarse time step    : {DT_COARSE:.2e}")
print(f"Aggregation ratio   : {AGGREGATION_RATIO}")
print(f"Total simulation    : {T_TOTAL}")
print(f"Burn-in duration    : {BURN_IN}")
print(f"Raw audit horizon   : {RAW_AUDIT_HORIZON}")
print(f"Audit replicates    : {RAW_AUDIT_REPLICATES}")


# ------------------------------------------------------------
# PART B — INITIAL CONDITION
# ------------------------------------------------------------

# Use the real deterministic fixed point of the published
# drift polynomial as the common initial condition.
#
# This is an explicit initialization convention.
# It is not claimed to be a DNS-sampled initial condition.

drift_roots = np.roots([
    c3,
    0.0,
    c1,
    c0
])

real_roots = drift_roots[
    np.abs(drift_roots.imag) < 1.0e-10
].real

assert len(real_roots) == 1, (
    "Expected exactly one real fixed point of the drift."
)

A_INITIAL = float(real_roots[0])

assert np.isfinite(A_INITIAL)
assert abs(float(drift(A_INITIAL))) < 1.0e-8

print("\nInitial condition")
print("-----------------")
print(f"a(0) = {A_INITIAL:.12f}")
print(f"b(a(0)) = {float(drift(A_INITIAL)):.4e}")


# ------------------------------------------------------------
# PART C — RAW, UNMODIFIED EXPLICIT SCHEMES
# ------------------------------------------------------------

def run_raw_explicit_audit(
    dW,
    dt,
    a_initial,
    scheme,
    failure_threshold=RAW_FAILURE_THRESHOLD
):
    """
    Run the original, untamed explicit EM or scalar Milstein
    update.

    No clipping, taming, projection, or rejection is applied.

    The diagnostic stops when:
      1. the state becomes non-finite, or
      2. abs(a) exceeds the declared diagnostic threshold.

    Returns the first failure information, or reports survival
    over the supplied Brownian path.
    """

    if scheme not in ("EM", "Milstein"):
        raise ValueError("scheme must be 'EM' or 'Milstein'")

    a = float(a_initial)

    for step, dW_n in enumerate(dW, start=1):

        b_n = float(drift(a))
        sigma_n = float(diffusion(a))

        # Original Euler–Maruyama increment
        increment = (
            b_n * dt
            + sigma_n * dW_n
        )

        # Original scalar Milstein Itô correction
        if scheme == "Milstein":

            sigma_prime_n = float(
                diffusion_derivative(a)
            )

            increment += (
                0.5
                * sigma_n
                * sigma_prime_n
                * (dW_n**2 - dt)
            )

        a_next = a + increment

        # Stop without clipping or altering the state
        if not np.isfinite(a_next):

            return {
                "scheme": scheme,
                "failed": True,
                "reason": "non-finite state",
                "step": step,
                "time": step * dt,
                "state": a_next,
            }

        if abs(a_next) > failure_threshold:

            return {
                "scheme": scheme,
                "failed": True,
                "reason": "diagnostic threshold exceeded",
                "step": step,
                "time": step * dt,
                "state": a_next,
            }

        a = a_next

    return {
        "scheme": scheme,
        "failed": False,
        "reason": "survived audit horizon",
        "step": len(dW),
        "time": len(dW) * dt,
        "state": a,
    }


# ------------------------------------------------------------
# Run paired raw audits at both time steps.
#
# Within each replicate, EM and Milstein receive the EXACT
# same Brownian increments.
# ------------------------------------------------------------

raw_audit_results = []

print("\n" + "=" * 72)
print("PART 1 — RAW UNMODIFIED EM / MILSTEIN STABILITY AUDIT")
print("=" * 72)

for dt in (DT_COARSE, DT_FINE):

    n_audit_steps = int(
        round(RAW_AUDIT_HORIZON / dt)
    )

    print(f"\nTime step: {dt:.2e}")
    print("-" * 65)

    for replicate in range(RAW_AUDIT_REPLICATES):

        audit_seed = (
            RANDOM_SEED
            + int(round(dt * 1.0e9))
            + replicate * 1009
        )

        audit_rng = np.random.default_rng(audit_seed)

        # Generate one Brownian path shared by EM and Milstein
        dW_audit = audit_rng.normal(
            loc=0.0,
            scale=np.sqrt(dt),
            size=n_audit_steps
        )

        for scheme in ("EM", "Milstein"):

            result = run_raw_explicit_audit(
                dW=dW_audit,
                dt=dt,
                a_initial=A_INITIAL,
                scheme=scheme
            )

            result["dt"] = dt
            result["replicate"] = replicate + 1

            raw_audit_results.append(result)

            if result["failed"]:

                print(
                    f"Replicate {replicate + 1:02d} | "
                    f"{scheme:8s} | "
                    f"FAILURE at step {result['step']:7d} | "
                    f"time = {result['time']:.6g} | "
                    f"state = {result['state']:.4e} | "
                    f"{result['reason']}"
                )

            else:

                print(
                    f"Replicate {replicate + 1:02d} | "
                    f"{scheme:8s} | "
                    f"SURVIVED | "
                    f"steps = {result['step']} | "
                    f"final state = {result['state']:.6g}"
                )


# ------------------------------------------------------------
# Raw audit summary
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("RAW AUDIT SUMMARY")
print("=" * 72)

for dt in (DT_COARSE, DT_FINE):

    for scheme in ("EM", "Milstein"):

        selected = [
            r for r in raw_audit_results
            if r["dt"] == dt and r["scheme"] == scheme
        ]

        failures = [
            r for r in selected
            if r["failed"]
        ]

        failure_rate = len(failures) / len(selected)

        print(
            f"dt={dt:.2e} | "
            f"{scheme:8s} | "
            f"failures={len(failures)}/{len(selected)} | "
            f"failure rate={failure_rate:.2%}"
        )

        if failures:

            failure_steps = [
                r["step"] for r in failures
            ]

            print(
                "    Median first-failure step:",
                int(np.median(failure_steps))
            )


# Important:
# This finite-ensemble audit is a numerical diagnostic.
# It is not a mathematical proof of divergence for all paths.


# ------------------------------------------------------------
# PART D — COEFFICIENT-TAMED SCHEMES
# ------------------------------------------------------------

def simulate_coefficient_tamed(
    dW,
    dt,
    a_initial,
    method
):
    """
    Step-dependent coefficient-tamed EM / Milstein variant.

    Tamed drift:
        b_h(a) = b(a) / (1 + h*abs(b(a)))

    Tamed diffusion:
        sigma_h(a) = sigma(a) / (1 + sqrt(h)*sigma(a))

    Since sigma(a) is strictly positive for L=70, its exact
    derivative is:

        sigma_h'(a) =
            sigma'(a) / (1 + sqrt(h)*sigma(a))**2

    Milstein correction:
        0.5*sigma_h*sigma_h'*(dW**2 - h)

    This is explicitly a modified, stabilized numerical
    comparison. It is NOT the unmodified published SDE.
    """

    if method not in ("Tamed EM", "Tamed Milstein"):
        raise ValueError(
            "method must be 'Tamed EM' or 'Tamed Milstein'"
        )

    n_steps = len(dW)

    path = np.empty(n_steps + 1, dtype=np.float64)
    path[0] = float(a_initial)

    sqrt_dt = np.sqrt(dt)

    for n in range(n_steps):

        a_n = path[n]

        b_n = float(drift(a_n))
        sigma_n = float(diffusion(a_n))
        sigma_prime_n = float(
            diffusion_derivative(a_n)
        )

        # No absolute value is required for sigma_n because
        # the verified quadratic diffusion is positive globally.
        if sigma_n <= 0.0:
            raise FloatingPointError(
                "Diffusion positivity assumption violated."
            )

        # Tamed drift
        b_tamed = (
            b_n / (1.0 + dt * abs(b_n))
        )

        # Tamed diffusion
        denominator = (
            1.0 + sqrt_dt * sigma_n
        )

        sigma_tamed = (
            sigma_n / denominator
        )

        # Exact derivative of the tamed diffusion
        sigma_tamed_prime = (
            sigma_prime_n / denominator**2
        )

        dW_n = dW[n]

        increment = (
            b_tamed * dt
            + sigma_tamed * dW_n
        )

        if method == "Tamed Milstein":

            increment += (
                0.5
                * sigma_tamed
                * sigma_tamed_prime
                * (dW_n**2 - dt)
            )

        a_next = a_n + increment

        # Safety validation only; no clipping or correction.
        if (
            not np.isfinite(a_next)
            or abs(a_next) > RAW_FAILURE_THRESHOLD
        ):
            raise FloatingPointError(
                f"{method} became numerically unstable at "
                f"step {n + 1}, state={a_next}"
            )

        path[n + 1] = a_next

    return path


# ------------------------------------------------------------
# PART E — COMMON BROWNIAN PATH CONSTRUCTION
# ------------------------------------------------------------

print("\n" + "=" * 72)
print("PART 2 — COEFFICIENT-TAMED EM vs. MILSTEIN")
print("=" * 72)

N_FINE = int(round(T_TOTAL / DT_FINE))
N_COARSE = int(round(T_TOTAL / DT_COARSE))

assert N_FINE * DT_FINE == T_TOTAL
assert N_COARSE * DT_COARSE == T_TOTAL
assert N_FINE == N_COARSE * AGGREGATION_RATIO

# A separate, reproducible random stream for the tamed comparison
TAMED_SEED = RANDOM_SEED + 200
tamed_rng = np.random.default_rng(TAMED_SEED)

# Generate fine-resolution Brownian increments
dW_fine = tamed_rng.normal(
    loc=0.0,
    scale=np.sqrt(DT_FINE),
    size=N_FINE
)

# Brownian aggregation:
# The sum of 20 fine increments is the corresponding
# coarse Brownian increment over the same time interval.
dW_coarse = dW_fine.reshape(
    N_COARSE,
    AGGREGATION_RATIO
).sum(axis=1)

assert len(dW_coarse) == N_COARSE

print("Fine Brownian increments:", len(dW_fine))
print("Coarse Brownian increments:", len(dW_coarse))
print("Shared Brownian path: VERIFIED")

# ------------------------------------------------------------
# PART F — FINE-STEP TAMED MILSTEIN REFERENCE
# ------------------------------------------------------------

start_time = perf_counter()

reference_tamed_milstein_path = simulate_coefficient_tamed(
    dW=dW_fine,
    dt=DT_FINE,
    a_initial=A_INITIAL,
    method="Tamed Milstein"
)

reference_runtime = perf_counter() - start_time

print("\nFine-step tamed Milstein reference generated.")
print(f"Reference steps: {N_FINE:,}")
print(f"Reference runtime: {reference_runtime:.3f} seconds")


# ------------------------------------------------------------
# PART G — COARSE TAMED EM AND TAMED MILSTEIN
# ------------------------------------------------------------

start_time = perf_counter()

tamed_em_path = simulate_coefficient_tamed(
    dW=dW_coarse,
    dt=DT_COARSE,
    a_initial=A_INITIAL,
    method="Tamed EM"
)

tamed_em_runtime = perf_counter() - start_time


start_time = perf_counter()

tamed_milstein_path = simulate_coefficient_tamed(
    dW=dW_coarse,
    dt=DT_COARSE,
    a_initial=A_INITIAL,
    method="Tamed Milstein"
)

tamed_milstein_runtime = perf_counter() - start_time


# Map the fine reference onto the coarse time grid.
reference_coarse_grid = reference_tamed_milstein_path[
    ::AGGREGATION_RATIO
]

assert len(reference_coarse_grid) == len(tamed_em_path)
assert len(reference_coarse_grid) == len(tamed_milstein_path)

print("\nCoarse simulations completed.")
print(f"Tamed EM runtime:       {tamed_em_runtime:.3f} seconds")
print(f"Tamed Milstein runtime: {tamed_milstein_runtime:.3f} seconds")


# ------------------------------------------------------------
# PART H — BURN-IN AND COMPARABLE SAMPLES
# ------------------------------------------------------------

BURN_INDEX = int(round(BURN_IN / DT_COARSE))

assert BURN_INDEX < N_COARSE

reference_samples = reference_coarse_grid[BURN_INDEX:]
tamed_em_samples = tamed_em_path[BURN_INDEX:]
tamed_milstein_samples = tamed_milstein_path[BURN_INDEX:]

# All arrays are sampled at the same coarse-grid times.
assert len(reference_samples) == len(tamed_em_samples)
assert len(reference_samples) == len(tamed_milstein_samples)

for name, samples in {
    "Reference": reference_samples,
    "Tamed EM": tamed_em_samples,
    "Tamed Milstein": tamed_milstein_samples,
}.items():

    assert np.all(np.isfinite(samples)), (
        f"Non-finite samples detected in {name}"
    )

    print(
        f"{name:18s} | "
        f"N={len(samples):,} | "
        f"mean={np.mean(samples): .6f} | "
        f"std={np.std(samples): .6f} | "
        f"range=({np.min(samples): .5f}, {np.max(samples): .5f})"
    )


# ------------------------------------------------------------
# PART I — COMMON-BIN PDF AND KL DIVERGENCE
# ------------------------------------------------------------

# A common histogram support is essential for a fair comparison.
all_samples = np.concatenate([
    reference_samples,
    tamed_em_samples,
    tamed_milstein_samples
])

global_min = float(np.min(all_samples))
global_max = float(np.max(all_samples))

assert global_max > global_min

N_HISTOGRAM_BINS = 160

histogram_edges = np.linspace(
    global_min,
    global_max,
    N_HISTOGRAM_BINS + 1
)

bin_widths = np.diff(histogram_edges)
bin_centers = 0.5 * (
    histogram_edges[:-1] + histogram_edges[1:]
)

# Jeffreys-style half-count regularization.
# This avoids undefined log ratios in empty histogram bins.
PSEUDOCOUNT = 0.5


def histogram_probability(samples, edges, pseudocount=0.5):
    counts, _ = np.histogram(
        samples,
        bins=edges
    )

    counts = counts.astype(np.float64) + pseudocount

    pmf = counts / np.sum(counts)

    return pmf


p_reference = histogram_probability(
    reference_samples,
    histogram_edges,
    PSEUDOCOUNT
)

p_tamed_em = histogram_probability(
    tamed_em_samples,
    histogram_edges,
    PSEUDOCOUNT
)

p_tamed_milstein = histogram_probability(
    tamed_milstein_samples,
    histogram_edges,
    PSEUDOCOUNT
)


def discrete_kl_divergence(p, q):
    """
    D_KL(P || Q), in nats.
    Both inputs must be normalized probability vectors.
    """

    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    assert np.all(p > 0.0)
    assert np.all(q > 0.0)

    assert np.isclose(np.sum(p), 1.0)
    assert np.isclose(np.sum(q), 1.0)

    return float(np.sum(p * np.log(p / q)))


KL_REFERENCE_TO_TAMED_EM = discrete_kl_divergence(
    p_reference,
    p_tamed_em
)

KL_REFERENCE_TO_TAMED_MILSTEIN = discrete_kl_divergence(
    p_reference,
    p_tamed_milstein
)

print("\n" + "=" * 72)
print("HISTOGRAM-BASED DISTRIBUTIONAL COMPARISON")
print("=" * 72)

print(
    "D_KL(reference || Tamed EM)       = "
    f"{KL_REFERENCE_TO_TAMED_EM:.8f} nats"
)

print(
    "D_KL(reference || Tamed Milstein) = "
    f"{KL_REFERENCE_TO_TAMED_MILSTEIN:.8f} nats"
)

if KL_REFERENCE_TO_TAMED_EM > 0.0:

    relative_kl_reduction = (
        1.0
        - KL_REFERENCE_TO_TAMED_MILSTEIN
        / KL_REFERENCE_TO_TAMED_EM
    ) * 100.0

    print(
        "Milstein KL reduction relative to EM = "
        f"{relative_kl_reduction:.3f}%"
    )


# ------------------------------------------------------------
# PART J — PDF COMPARISON FIGURE
# ------------------------------------------------------------

pdf_reference = p_reference / bin_widths
pdf_tamed_em = p_tamed_em / bin_widths
pdf_tamed_milstein = p_tamed_milstein / bin_widths

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(
    bin_centers,
    pdf_reference,
    linewidth=2.0,
    label="Fine-step tamed Milstein reference"
)

ax.plot(
    bin_centers,
    pdf_tamed_em,
    linewidth=1.7,
    linestyle="--",
    label="Coarse-step tamed EM"
)

ax.plot(
    bin_centers,
    pdf_tamed_milstein,
    linewidth=1.7,
    linestyle="-.",
    label="Coarse-step tamed Milstein"
)

ax.set_xlabel(r"Droplet acceleration $a_x$")
ax.set_ylabel(r"Probability density $P(a_x)$")

ax.set_title(
    r"Coefficient-Tamed Numerical Comparison at $L=70$"
)

ax.legend(frameon=True)
ax.grid(alpha=0.25)

fig.tight_layout()

pdf_png = OUTPUT_DIR / "experiment1_tamed_pdf_comparison.png"
pdf_vector = OUTPUT_DIR / "experiment1_tamed_pdf_comparison.pdf"

fig.savefig(pdf_png, dpi=300, bbox_inches="tight")
fig.savefig(pdf_vector, bbox_inches="tight")

plt.show()

# ------------------------------------------------------------
# PART K — SAVE REPRODUCIBLE OUTPUTS
# ------------------------------------------------------------

coarse_time = np.arange(N_COARSE + 1) * DT_COARSE

np.savez_compressed(
    OUTPUT_DIR / "experiment1_tamed_comparison.npz",

    time=coarse_time,

    reference_tamed_milstein=reference_coarse_grid,
    tamed_em=tamed_em_path,
    tamed_milstein=tamed_milstein_path,

    reference_samples=reference_samples,
    tamed_em_samples=tamed_em_samples,
    tamed_milstein_samples=tamed_milstein_samples,

    dt_fine=DT_FINE,
    dt_coarse=DT_COARSE,
    L=L,

    K0=K0,
    K1=K1,
    K2=K2,

    c0=c0,
    c1=c1,
    c3=c3,

    kl_reference_to_tamed_em=KL_REFERENCE_TO_TAMED_EM,
    kl_reference_to_tamed_milstein=KL_REFERENCE_TO_TAMED_MILSTEIN,

    random_seed=RANDOM_SEED,
    tamed_seed=TAMED_SEED
)

print("\n" + "=" * 72)
print("CELL 4 COMPLETED")
print("=" * 72)

print("Raw audit records:", len(raw_audit_results))
print("Fine reference steps:", N_FINE)
print("Coarse comparison steps:", N_COARSE)
print("Comparable post-burn-in samples:", len(reference_samples))

print("\nSaved files:")
print(pdf_png)
print(pdf_vector)
print(OUTPUT_DIR / "experiment1_tamed_comparison.npz")

print("\nIMPORTANT INTERPRETATION:")
print(
    "The raw audit tests the unmodified explicit schemes. "
    "The PDF/KL comparison uses separately defined coefficient-tamed schemes."
)

print(
    "The fine-step reference is a tamed Milstein numerical reference, "
    "not DNS ground truth."
)

print(
    "The reported KL values are descriptive single-path estimates. "
    "They are not yet uncertainty-quantified evidence of general superiority."
)
