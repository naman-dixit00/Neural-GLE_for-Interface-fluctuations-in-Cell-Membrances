import os
from pathlib import Path

try:
    _ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    _ROOT_DIR = Path("/content")

os.chdir(_ROOT_DIR)
import json
import time
import random
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.optimize import lsq_linear

# ============================================================================
# ADDED SETUP: RESTORE TRAINING STATE BEFORE TEST EXECUTION
# ============================================================================

try:
    import cloudpickle
except ImportError as exc:
    raise ImportError(
        "Checkpoint transfer requires cloudpickle. "
        "Install it using: %pip install cloudpickle"
    ) from exc


_TRANSFER_FILE = os.path.join(
    "neural_gle_nsc_results",
    "prony_transfer_state.pkl"
)


if not os.path.isfile(_TRANSFER_FILE):

    raise FileNotFoundError(
        f"Training checkpoint not found: {_TRANSFER_FILE}. "
        "Run the matching train script first."
    )


with open(_TRANSFER_FILE, "rb") as _stream:

    _TRANSFER_STATE = cloudpickle.load(_stream)


_REQUIRED_TRANSFER_NAMES = ('ACTIVE_MODES', 'DT', 'INPUT_FILE', 'N_PRONY', 'N_ROLLOUTS', 'OUT_DIR', 'ROLLOUT_SEED', 'SEED', 'STATE_DIM', 'TEST_TRANSITIONS', 'TRAIN_TRANSITIONS', 'TT', 'VAL_TRANSITIONS', '_assert_file', 'best_epoch', 'best_val', 'learned_B', 'learned_C', 'learned_Lambda', 'learned_gamma', 'learned_omega', 'model', 'ou_discrete_parameters', 'q', 'run_q_only_filter', 'time_all', 'slr_coefficients', 'slr_sigma')


_MISSING_TRANSFER_NAMES = sorted(
    set(_REQUIRED_TRANSFER_NAMES) - set(_TRANSFER_STATE)
)


if _MISSING_TRANSFER_NAMES:

    raise RuntimeError(
        "Training checkpoint is incomplete. "
        f"Missing variables: {_MISSING_TRANSFER_NAMES}"
    )


# Restore the training variables, functions and model instance.

globals().update(_TRANSFER_STATE)


print(
    "Training checkpoint restored:",
    _TRANSFER_FILE
)


del (
    _TRANSFER_STATE,
    _REQUIRED_TRANSFER_NAMES,
    _MISSING_TRANSFER_NAMES,
    _TRANSFER_FILE,
    _stream
)

# ============================================================================
# END CHECKPOINT LOAD
# ============================================================================

# ------------------------- One-step predictions ------------------------------
train_fit = run_q_only_filter(q, TRAIN_TRANSITIONS, int(TRAIN_TRANSITIONS[-1]))
val_fit = run_q_only_filter(q, VAL_TRANSITIONS, int(VAL_TRANSITIONS[-1]))
test_fit = run_q_only_filter(q, TEST_TRANSITIONS, int(TEST_TRANSITIONS[-1]))

prony_results = {
    "train": (TRAIN_TRANSITIONS, train_fit),
    "validation": (VAL_TRANSITIONS, val_fit),
    "test": (TEST_TRANSITIONS, test_fit),
}


def _stack_predictions(transitions, fit_result):
    return np.stack([
        fit_result["predictions"][int(t)].detach().cpu().numpy()
        for t in transitions
    ])


def _metric_pair(actual, predicted):
    e = np.asarray(actual) - np.asarray(predicted)
    return float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e)))


prony_predictions = {}
prony_metrics = {}
for split, (transitions, fit_result) in prony_results.items():
    pred = _stack_predictions(transitions, fit_result)
    target = q[transitions + 1]
    prony_predictions[split] = pred
    prony_metrics[split] = _metric_pair(target, pred)



def slr_drift(qv):
    out = np.empty(STATE_DIM, dtype=np.float64)
    for i in range(STATE_DIM):
        a0, a1, a3 = slr_coefficients[i]
        out[i] = a0 + a1 * qv[i] + a3 * qv[i] ** 3
    return out


def slr_predict(transitions):
    return np.stack([
        q[t] + DT * slr_drift(q[t]) for t in transitions
    ])

slr_predictions = {
    "train": slr_predict(TRAIN_TRANSITIONS),
    "validation": slr_predict(VAL_TRANSITIONS),
    "test": slr_predict(TEST_TRANSITIONS),
}
slr_metrics = {
    split: _metric_pair(q[transitions + 1], slr_predictions[split])
    for split, transitions in [
        ("train", TRAIN_TRANSITIONS),
        ("validation", VAL_TRANSITIONS),
        ("test", TEST_TRANSITIONS),
    ]
}

# SLR Euler-Maruyama test rollout, 30 paths from the exact same q[38] start.
rng_slr = np.random.default_rng(SEED + 202)
slr_rollouts = np.zeros((N_ROLLOUTS, 8, STATE_DIM), dtype=np.float64)
for r in range(N_ROLLOUTS):
    current = q[38].copy()
    slr_rollouts[r, 0] = current
    for step in range(7):
        dW = np.sqrt(DT) * rng_slr.standard_normal(STATE_DIM)
        current = current + DT * slr_drift(current) + slr_sigma * dW
        if not np.all(np.isfinite(current)) or np.max(np.abs(current)) > 1e6:
            raise FloatingPointError(f"SLR EM path {r} diverged at test step {step}.")
        slr_rollouts[r, step + 1] = current
slr_rollout_mean = slr_rollouts[:, 1:, :].mean(axis=0)
slr_rollout_std = slr_rollouts[:, 1:, :].std(axis=0)
slr_rollout_metrics = _metric_pair(q[39:46], slr_rollout_mean)

# --------------------- Direct Neural GLE + Milstein --------------------------
# Cell 12 trained three modes [4,1,2]. Compare its same-mode projection [4,1]
# rather than mixing a three-dimensional aggregate with this two-mode model.
ngle_pred_file = os.path.join(OUT_DIR, "cell12_predictions.csv")
ngle_roll_file = os.path.join(OUT_DIR, "cell12_milstein_rollouts.npz")
_assert_file(ngle_pred_file, "Cell 12 one-step predictions")
_assert_file(ngle_roll_file, "Cell 12 Milstein rollout archive")

ngle_df = pd.read_csv(ngle_pred_file)
ngle_predictions = {}
ngle_metrics = {}
for split in ["train", "validation", "test"]:
    part = ngle_df[ngle_df["split"] == split].copy()
    expected = {"train": 30, "validation": 7, "test": 7}[split]
    if len(part) != expected:
        raise ValueError(f"Cell 12 {split} rows: expected {expected}, got {len(part)}")
    target = np.column_stack([
        part[f"mode_{mode}_target"].to_numpy(dtype=float)
        for mode in ACTIVE_MODES
    ])
    pred = np.column_stack([
        part[f"mode_{mode}_prediction"].to_numpy(dtype=float)
        for mode in ACTIVE_MODES
    ])
    transitions = {
        "train": TRAIN_TRANSITIONS,
        "validation": VAL_TRANSITIONS,
        "test": TEST_TRANSITIONS,
    }[split]
    if not np.allclose(target, q[transitions + 1], atol=1e-6):
        raise ValueError(f"Cell 12 {split} targets do not align with selected modes.")
    ngle_predictions[split] = pred
    ngle_metrics[split] = _metric_pair(target, pred)

with np.load(ngle_roll_file, allow_pickle=False) as ngle_archive:
    ngle_rollouts_all = np.asarray(ngle_archive["rollouts"], dtype=np.float64)
    ngle_observed = np.asarray(ngle_archive["observed_test"], dtype=np.float64)

if ngle_rollouts_all.ndim != 3 or ngle_rollouts_all.shape[1] != 8:
    raise ValueError(f"Unexpected Cell 12 rollout shape: {ngle_rollouts_all.shape}")
if ngle_rollouts_all.shape[2] < 2:
    raise ValueError("Cell 12 rollout archive has fewer than two modes.")
if not np.allclose(ngle_observed[:, :2], q[39:46], atol=1e-6):
    raise ValueError("Cell 12 rollout observed test does not align with modes [4,1].")
ngle_rollouts = ngle_rollouts_all[:, :, :2]
ngle_rollout_mean = ngle_rollouts[:, 1:, :].mean(axis=0)
ngle_rollout_std = ngle_rollouts[:, 1:, :].std(axis=0)
ngle_rollout_metrics = _metric_pair(q[39:46], ngle_rollout_mean)

# ----------------------- Q-only Prony Milstein rollout -----------------------
# Filter all observations through transition 37. This yields the eta prior and
# q-history Prony states at t=38 without looking at test targets q[39:46].
initial_state = run_q_only_filter(q, [], 37)
eta_mean0 = initial_state["eta_mean_next"].detach().cpu().numpy()
eta_cov0 = initial_state["eta_cov_next"].detach().cpu().numpy()
zc0 = initial_state["zc_next"].detach().cpu().numpy()
zs0 = initial_state["zs_next"].detach().cpu().numpy()

with torch.no_grad():
    Fm_t, Qd_t, _ = ou_discrete_parameters(model)
    Fm_np = Fm_t.detach().cpu().numpy()
    Qd_np = Qd_t.detach().cpu().numpy()
    Qd_np = 0.5 * (Qd_np + Qd_np.T) + 1e-10 * np.eye(STATE_DIM)
    chol_Qd = np.linalg.cholesky(Qd_np)


def prony_numpy_components(qv):
    qt = TT(qv)
    # Derivatives are required for the genuine diagonal Milstein term.
    with torch.enable_grad():
        sig_t, sigp_t = model.sigma_w_and_prime(qt, create_graph=False)
    with torch.no_grad():
        zt = TT(zc_runtime)
        f0 = model.q_drift_without_eta(qt, zt).detach().cpu().numpy()
        Sc = model.sigma_c(qt).detach().cpu().numpy()
        sig = sig_t.detach().cpu().numpy()
        sigp = sigp_t.detach().cpu().numpy()
    return f0, Sc, sig, sigp


rng_prony = np.random.default_rng(ROLLOUT_SEED)
prony_rollouts = np.zeros((N_ROLLOUTS, 8, STATE_DIM), dtype=np.float64)

for r in range(N_ROLLOUTS):
    current = q[38].copy()
    zc_runtime = zc0.copy()
    zs_runtime = zs0.copy()
    eta_runtime = rng_prony.multivariate_normal(eta_mean0, eta_cov0)
    prony_rollouts[r, 0] = current

    for step in range(7):
        f0, Sc, sigma, sigma_prime = prony_numpy_components(current)
        C_force = np.einsum("kij,kj->i", learned_C, zc_runtime)
        drift = f0 + Sc @ eta_runtime

        dW1 = np.sqrt(DT) * rng_prony.standard_normal(STATE_DIM)
        q_next = (
            current + drift * DT + sigma * dW1
            + 0.5 * sigma * sigma_prime * (dW1 ** 2 - DT)
        )

        # Exact frozen-q paired Prony update.
        for k in range(N_PRONY):
            g = learned_gamma[k]
            w = learned_omega[k]
            decay = np.exp(-g * DT)
            cy, sy = np.cos(w * DT), np.sin(w * DT)
            den = g * g + w * w
            jc = (g + decay * (-g * cy + w * sy)) / den
            js = (w + decay * (-g * sy - w * cy)) / den
            old_zc = zc_runtime[k].copy()
            old_zs = zs_runtime[k].copy()
            zc_runtime[k] = decay * (cy * old_zc - sy * old_zs) + jc * current
            zs_runtime[k] = decay * (sy * old_zc + cy * old_zs) + js * current

        dW2 = rng_prony.standard_normal(STATE_DIM)
        eta_runtime = Fm_np @ eta_runtime + chol_Qd @ dW2
        current = q_next
        if not np.all(np.isfinite(current)) or np.max(np.abs(current)) > 1e6:
            raise FloatingPointError(f"Prony Milstein rollout path {r} diverged at step {step}.")
        prony_rollouts[r, step + 1] = current

prony_rollout_mean = prony_rollouts[:, 1:, :].mean(axis=0)
prony_rollout_std = prony_rollouts[:, 1:, :].std(axis=0)
prony_rollout_metrics = _metric_pair(q[39:46], prony_rollout_mean)

# ----------------------------- Metrics table ---------------------------------
models = {
    "Markovian SLR + EM": {
        "one_step": slr_metrics,
        "rollout": slr_rollout_metrics,
    },
    "Direct Neural GLE + Milstein (3-mode fit, [4,1] projection)": {
        "one_step": ngle_metrics,
        "rollout": ngle_rollout_metrics,
    },
    "Q-only L1-Prony Neural GLE + Milstein": {
        "one_step": prony_metrics,
        "rollout": prony_rollout_metrics,
    },
}

rows = []
for model_name, values in models.items():
    for split in ["train", "validation", "test"]:
        r, a = values["one_step"][split]
        rows.append({"Model": model_name, "Window": split, "RMSE": r, "MAE": a})
    r, a = values["rollout"]
    rows.append({"Model": model_name, "Window": "test_rollout_7_steps", "RMSE": r, "MAE": a})

comparison = pd.DataFrame(rows)
comparison.to_csv(
    os.path.join(OUT_DIR, "cell13_real_qonly_comparison.csv"), index=False
)
print("\n" + "=" * 120)
print("REAL-DATA COMPARISON — MODES [4,1], DT=20 s, TRANSITIONS 30/7/7")
print("=" * 120)
print(comparison.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

# ---------------------- Residual ACF diagnostic -------------------------------
def acf_direct(x, max_lag):
    x = np.asarray(x, dtype=np.float64)
    x = x - np.mean(x)
    denom = np.dot(x, x)
    if denom <= 1e-14:
        return np.full(max_lag + 1, np.nan)
    return np.asarray([
        np.dot(x[:len(x)-lag] if lag else x, x[lag:]) / denom
        for lag in range(max_lag + 1)
    ])

acf_lag = min(6, len(TRAIN_TRANSITIONS) - 2)
acf_rows = []
for mode_i, mode in enumerate(ACTIVE_MODES):
    for model_name, pred in [
        ("Markovian SLR + EM", slr_predictions["train"]),
        ("Direct Neural GLE + Milstein", ngle_predictions["train"]),
        ("Q-only L1-Prony Neural GLE + Milstein", prony_predictions["train"]),
    ]:
        resid = q[TRAIN_TRANSITIONS + 1, mode_i] - pred[:, mode_i]
        ac = acf_direct(resid, acf_lag)
        for lag, value in enumerate(ac):
            acf_rows.append({"mode": mode, "model": model_name,
                             "lag_steps": lag, "lag_seconds": lag * DT,
                             "residual_acf": float(value)})
acf_df = pd.DataFrame(acf_rows)
acf_df.to_csv(
    os.path.join(OUT_DIR, "cell13_real_qonly_train_residual_acf.csv"), index=False
)

# ------------------------------ Figures --------------------------------------
# Figure 1: RMSE and MAE by split.
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
model_names = list(models.keys())
splits = ["train", "validation", "test", "test_rollout_7_steps"]
labels = ["Train", "Validation", "Test", "Test rollout"]
xpos = np.arange(len(splits))
width = 0.24
for j, (ax, metric) in enumerate(zip(axes, ["RMSE", "MAE"])):
    for mi, name in enumerate(model_names):
        vals = []
        for split in splits:
            row = comparison[(comparison["Model"] == name) &
                             (comparison["Window"] == split)]
            vals.append(float(row.iloc[0][metric]))
        ax.bar(xpos + (mi - 1) * width, vals, width, label=name)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7)
fig.suptitle("Real Drosophila NSC interface — modes [4,1]")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "cell13_real_qonly_metrics.png"), dpi=220,
            bbox_inches="tight")
plt.show()

# Figure 2: seven-step test rollouts, both selected modes.
test_times = time_all[39:46]
fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
rollout_series = [
    ("SLR + EM", slr_rollout_mean, slr_rollout_std, "#d9534f"),
    ("Direct Neural GLE + Milstein", ngle_rollout_mean, ngle_rollout_std, "#2b6cb0"),
    ("Q-only L1-Prony Neural GLE + Milstein", prony_rollout_mean, prony_rollout_std, "#2f855a"),
]
for i, mode in enumerate(ACTIVE_MODES):
    ax = axes[i]
    ax.plot(test_times, q[39:46, i], color="black", marker="o",
            linewidth=2, label="Observed")
    for name, mean, sd, color in rollout_series:
        ax.plot(test_times, mean[:, i], linestyle="--", marker=".",
                color=color, label=name)
        ax.fill_between(test_times, mean[:, i] - sd[:, i],
                        mean[:, i] + sd[:, i], color=color, alpha=0.10)
    ax.set_ylabel(f"DCT mode {mode}")
    ax.grid(alpha=0.25)
    if i == 0:
        ax.legend(fontsize=7, ncol=2)
axes[-1].set_xlabel("Time (seconds)")
fig.suptitle("Seven-step test rollout — all models initialized at observed q[38]")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "cell13_real_qonly_rollouts.png"), dpi=220,
            bbox_inches="tight")
plt.show()

# Figure 3: training one-step residual ACF; descriptive only (short sample).
fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for i, mode in enumerate(ACTIVE_MODES):
    ax = axes[i]
    sub = acf_df[acf_df["mode"] == mode]
    for name in sub["model"].unique():
        part = sub[sub["model"] == name]
        ax.plot(part["lag_seconds"], part["residual_acf"], marker="o",
                label=name)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"Mode {mode}")
    ax.set_xlabel("Lag (seconds)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)
axes[0].set_ylabel("Training residual ACF")
fig.suptitle("Residual autocorrelation diagnostic (30 training transitions)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "cell13_real_qonly_residual_acf.png"), dpi=220,
            bbox_inches="tight")
plt.show()

# ------------------------------- Save artifacts -------------------------------
coeff_rows = []
for k in range(N_PRONY):
    for i in range(STATE_DIM):
        for j in range(STATE_DIM):
            coeff_rows.append({
                "prony_term": k,
                "row_mode": ACTIVE_MODES[i],
                "column_mode": ACTIVE_MODES[j],
                "C_ij": learned_C[k, i, j],
                "gamma_per_second": learned_gamma[k],
                "omega_per_second": learned_omega[k],
            })
pd.DataFrame(coeff_rows).to_csv(
    os.path.join(OUT_DIR, "cell13_real_qonly_prony_parameters.csv"), index=False
)

np.savez_compressed(
    os.path.join(OUT_DIR, "cell13_real_qonly_rollouts.npz"),
    prony_rollouts=prony_rollouts,
    slr_rollouts=slr_rollouts,
    direct_ngle_rollouts=ngle_rollouts,
    observed_test=q[39:46],
    active_modes=np.asarray(ACTIVE_MODES),
    dt=np.asarray(DT),
)

report = {
    "experiment": 2,
    "dataset": INPUT_FILE,
    "dataset_type": "real Drosophila neural stem-cell membrane interface modal trajectory",
    "training_information": "q-only; no oracle latent labels or simulator component targets",
    "active_dct_modes": ACTIVE_MODES,
    "state_dimension": STATE_DIM,
    "prony_terms": N_PRONY,
    "dt_seconds": DT,
    "transition_indices": {
        "train": TRAIN_TRANSITIONS.tolist(),
        "validation": VAL_TRANSITIONS.tolist(),
        "test": TEST_TRANSITIONS.tolist(),
    },
    "best_epoch": int(best_epoch),
    "best_validation_objective": float(best_val),
    "learned_C": learned_C.tolist(),
    "learned_gamma_per_second": learned_gamma.tolist(),
    "learned_omega_per_second": learned_omega.tolist(),
    "learned_Lambda_per_second": learned_Lambda.tolist(),
    "learned_B": learned_B.tolist(),
    "slr_coefficients_a0_a1_a3": slr_coefficients.tolist(),
    "slr_constant_sigma": slr_sigma.tolist(),
    "metrics": {
        name: {
            split: {"RMSE": float(vals[0]), "MAE": float(vals[1])}
            for split, vals in value["one_step"].items()
        } | {
            "test_rollout": {
                "RMSE": float(value["rollout"][0]),
                "MAE": float(value["rollout"][1]),
            }
        }
        for name, value in models.items()
    },
    "comparison_caveats": [
        "Two-mode Prony and SLR models use DCT modes [4,1].",
        "Direct Neural GLE is the existing three-mode Cell 12 fit projected onto [4,1]; it was not retrained as a two-mode model.",
        "One-step metrics are sequential filtered one-step predictions using only observations available before each predicted transition.",
        "Test rollouts use the observed q[38] initial state; the Prony model initializes its hidden colored-noise state from q-only filtering through q[38].",
        "A 46-frame single biological recording is too short to make a defensible stationary PDF or stationary KL claim; no stationary D_KL is reported.",
        "The 30-transition training set cannot robustly identify all neural drift, two Prony matrices, decay/frequency rates, colored OU parameters and both diffusion functions. Treat parameters as exploratory, not biological ground truth.",
    ],
}
with open(os.path.join(OUT_DIR, "cell13_real_qonly_report.json"), "w") as f:
    json.dump(report, f, indent=2)

# Predictions CSV with model values aligned to targets.
pred_rows = []
for split, transitions in [
    ("train", TRAIN_TRANSITIONS),
    ("validation", VAL_TRANSITIONS),
    ("test", TEST_TRANSITIONS),
]:
    for ri, t in enumerate(transitions):
        row = {"split": split, "transition_index": int(t),
               "target_time_seconds": float(time_all[t + 1])}
        for j, mode in enumerate(ACTIVE_MODES):
            row[f"mode_{mode}_target"] = float(q[t + 1, j])
            row[f"mode_{mode}_prony_qonly"] = float(prony_predictions[split][ri, j])
            row[f"mode_{mode}_slr"] = float(slr_predictions[split][ri, j])
            row[f"mode_{mode}_direct_ngle_projection"] = float(ngle_predictions[split][ri, j])
        pred_rows.append(row)
pd.DataFrame(pred_rows).to_csv(
    os.path.join(OUT_DIR, "cell13_real_qonly_predictions.csv"), index=False
)

print("\n" + "=" * 82)
print("CELL 13 FINISHED — REAL DATA, STRICT Q-ONLY FIT")
print("=" * 82)
print("Architecture: coupled drift + full 2x2 L1-Prony matrices + OU eta filter")
print("Integrator: diagonal Milstein for q; exact linear OU transition")
print("Latent labels used: NONE")
print("Modes:", ACTIVE_MODES, "| dt:", DT)
print("Train/validation/test transitions: 30/7/7")
print("Best epoch:", best_epoch)
print("Test RMSEs:")
for name, vals in models.items():
    print(f"  {name}: one-step={vals['one_step']['test'][0]:.6f}; "
          f"7-step rollout={vals['rollout'][0]:.6f}")
print("\nSaved outputs:")
for filename in [
    "cell13_qonly_training_history.csv",
    "cell13_qonly_structured_prony_gle.pt",
    "cell13_real_qonly_comparison.csv",
    "cell13_real_qonly_predictions.csv",
    "cell13_real_qonly_prony_parameters.csv",
    "cell13_real_qonly_rollouts.npz",
    "cell13_real_qonly_report.json",
    "cell13_real_qonly_metrics.png",
    "cell13_real_qonly_rollouts.png",
    "cell13_real_qonly_residual_acf.png",
]:
    print(" -", os.path.join(OUT_DIR, filename))
print("\nSCIENTIFIC LIMIT: short single-trajectory q-only inference is underdetermined;")
print("do not interpret fitted kernel/noise parameters as validated biological estimates.")
print("=" * 82)

