# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [5]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 5 ----------------
# CELL 3: Exact evaluation of published coefficient relations
# Droplet radius specified in the implementation plan
L = 70.0

# ------------------------------------------------------------
# Stochastic coefficients: Eqs. (36)-(38)
# ------------------------------------------------------------

K0 = 2.6e-2 * L**2 - 7.0 * L + 565.4

K1 = -5.2e-2 * L**2 + 14.8 * L - 1137.8

K2 = 2.5e-2 * L**2 - 7.3 * L + 565.2


# ------------------------------------------------------------
# Drift coefficients: Eqs. (39)-(41)
# ------------------------------------------------------------

c0 = 1.23 * L + 123.75

c1 = -1.62 * L - 95.51

c3 = -0.33 * L + 7.63


# Store coefficients
COEFFICIENTS = {
    "L": L,
    "K0": K0,
    "K1": K1,
    "K2": K2,
    "c0": c0,
    "c1": c1,
    "c3": c3,
}

# ------------------------------------------------------------
# Define drift, diffusion, and diffusion derivative
# ------------------------------------------------------------

def drift(a):
    """Published cubic drift term."""
    a = np.asarray(a, dtype=float)
    return c0 + c1 * a + c3 * a**3


def diffusion(a):
    """Published quadratic diffusion amplitude."""
    a = np.asarray(a, dtype=float)
    return K0 + K1 * a + K2 * a**2


def diffusion_derivative(a):
    """Derivative of the scalar diffusion amplitude."""
    a = np.asarray(a, dtype=float)
    return K1 + 2.0 * K2 * a


# ------------------------------------------------------------
# Basic coefficient verification
# ------------------------------------------------------------

assert L == 70.0

np.testing.assert_allclose(K0, 202.8, rtol=1e-10)
np.testing.assert_allclose(K1, -356.6, rtol=1e-10)
np.testing.assert_allclose(K2, 176.7, rtol=1e-10)

np.testing.assert_allclose(c0, 209.85, rtol=1e-10)
np.testing.assert_allclose(c1, -208.91, rtol=1e-10)
np.testing.assert_allclose(c3, -15.47, rtol=1e-10)


# ------------------------------------------------------------
# Report
# ------------------------------------------------------------

print("=" * 58)
print("PUBLISHED EQS. (36)-(41): COEFFICIENTS AT L = 70")
print("=" * 58)

for name, value in COEFFICIENTS.items():
    print(f"{name:>5s} = {value: .10f}")

print("\nDrift at a = 0:", float(drift(0.0)))
print("Diffusion at a = 0:", float(diffusion(0.0)))
print("Diffusion derivative at a = 0:",
      float(diffusion_derivative(0.0)))

# Quadratic diffusion minimum
a_diffusion_min = -K1 / (2.0 * K2)
sigma_min = float(diffusion(a_diffusion_min))

print("\nDiffusion minimum location:", a_diffusion_min)
print("Minimum diffusion amplitude:", sigma_min)

assert np.isfinite(sigma_min)
assert sigma_min > 0.0

print("\nCoefficient verification: PASSED")
