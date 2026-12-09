# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): ['34:Euler-Maruyama rollout']
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# This is the original notebook's EM rollout block, not a standalone function.
# It depends on variables initialized by the Markovian SLR experiment in models/markovian_slr.py.

# 10. EULER–MARUYAMA STOCHASTIC ROLLOUT
# ============================================================================

# Same test initialization as Cell 12:
# q[38] is the last observed state before the test targets.
#
# Euler–Maruyama:
#
# q[n+1] = q[n] + f(q[n])*DT + sigma*dW
#
# dW ~ Normal(0, DT)
#
# The baseline has independent noise for each mode.

rng_slr = np.random.default_rng(SEED)

slr_rollouts = np.full(
    (N_ROLLOUTS, len(Y_test) + 1, DIM),
    np.nan,
    dtype=np.float64
)

failed_rollout_paths = []

for r in range(N_ROLLOUTS):

    current = q[38].copy()

    slr_rollouts[r, 0, :] = current

    path_failed = False

    for step in range(len(Y_test)):

        dW = (
            rng_slr.standard_normal(DIM)
            * np.sqrt(DT)
        )

        drift = np.zeros(DIM)

        for m in range(DIM):

            a0, a1, a3 = slr_coefficients[m]

            x = current[m]

            drift[m] = (
                a0
                + a1 * x
                + a3 * x**3
            )

        # Exact, untamed Euler–Maruyama update.
        # No clipping or artificial stabilization is applied.
        with np.errstate(
            over="ignore",
            invalid="ignore",
            divide="ignore"
        ):

            next_state = (
                current
                + drift * DT
                + slr_sigmas * dW
            )

        if not np.all(np.isfinite(next_state)):

            path_failed = True
            failed_rollout_paths.append(r)
            break

        slr_rollouts[r, step + 1, :] = next_state

        current = next_state
