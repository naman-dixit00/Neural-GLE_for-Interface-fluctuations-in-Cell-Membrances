import os
from pathlib import Path

try:
    _ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    _ROOT_DIR = Path("/content")

os.chdir(_ROOT_DIR)
import json
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    "cell12_transfer_state.pkl"
)


if not os.path.isfile(_TRANSFER_FILE):

    raise FileNotFoundError(
        f"Training checkpoint not found: {_TRANSFER_FILE}. "
        "Run the matching train script first."
    )


with open(_TRANSFER_FILE, "rb") as _stream:

    _TRANSFER_STATE = cloudpickle.load(_stream)


_REQUIRED_TRANSFER_NAMES = ('ACTIVE_MODES', 'DEVICE', 'DIM', 'DT', 'H_test', 'H_train', 'H_val', 'MEMORY_LAGS', 'N_ROLLOUTS', 'OUT_DIR', 'SEED', 'X_test', 'X_train', 'X_val', 'Y_test', 'Y_train', 'Y_val', 'best_epoch', 'best_val', 'make_history', 'model', 'q', 'q_test', 'sigma_init', 'tensor', 'test_transition_indices', 'time_all', 'train_transition_indices', 'training_history', 'val_transition_indices')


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

def rmse(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))

def mae(a, b):
    return float(np.mean(np.abs(a-b)))

def predict_mean(model, X, H):

    model.eval()

    with torch.no_grad():

        b, sigma = model.drift_and_diffusion(
            tensor(X), tensor(H)
        )

        pred = tensor(X) + DT * b

    return pred.cpu().numpy(), sigma.cpu().numpy()


pred_train, sigma_train = predict_mean(
    model, X_train, H_train
)

pred_val, sigma_val = predict_mean(
    model, X_val, H_val
)

pred_test, sigma_test = predict_mean(
    model, X_test, H_test
)

metrics = {}

for name, pred, target in [
    ("train", pred_train, Y_train),
    ("validation", pred_val, Y_val),
    ("test", pred_test, Y_test)
]:

    metrics[f"{name}_rmse"] = rmse(pred, target)
    metrics[f"{name}_mae"] = mae(pred, target)

    metrics[f"{name}_per_mode_rmse"] = (
        np.sqrt(np.mean((pred-target)**2, axis=0)).tolist()
    )

print("\nONE-STEP CONDITIONAL-MEAN PREDICTION")
print("-" * 65)

for split in ["train", "validation", "test"]:

    print(
        f"{split:12s} | "
        f"RMSE={metrics[split+'_rmse']:.6f} | "
        f"MAE={metrics[split+'_mae']:.6f}"
    )

# -------------------------- MILSTEIN -----------------------------------------

def milstein_step(model, q_now, history, dt, dW):

    """
    Diagonal Milstein:

       q_next = q + b dt + sigma dW
                + 0.5 sigma (d sigma/dq)
                  [(dW)^2 - dt]

    Statewise derivative for each independent diagonal noise component.
    """

    q_grad = q_now.detach().clone().requires_grad_(True)

    b, sigma = model.drift_and_diffusion(
        q_grad, history
    )

    derivatives = []

    for i in range(DIM):

        grad_full = torch.autograd.grad(
            sigma[:, i].sum(),
            q_grad,
            retain_graph=(i < DIM - 1),
            create_graph=False
        )[0]

        derivatives.append(grad_full[:, i])

    sigma_prime = torch.stack(
        derivatives, dim=1
    )

    milstein_correction = (
        0.5 * sigma * sigma_prime
        * (dW.square() - dt)
    )

    q_next = (
        q_now
        + b.detach() * dt
        + sigma.detach() * dW
        + milstein_correction.detach()
    )

    return q_next.detach()


# ----------------------- STOCHASTIC ROLLOUT ---------------------------------

def stochastic_rollout(
    model,
    initial_history,
    steps,
    dt,
    seed
):

    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)

    history = tensor(initial_history).unsqueeze(0)

    # Current state = most recent observation.
    q_current = history[:, 0, :].clone()

    states = [
        q_current.squeeze(0).cpu().numpy()
    ]

    for _ in range(steps):

        dW = torch.randn(
            (1, DIM),
            generator=generator,
            device=DEVICE
        ) * np.sqrt(dt)

        q_next = milstein_step(
            model,
            q_current,
            history,
            dt,
            dW
        )

        history = torch.cat(
            [q_next.unsqueeze(1), history[:, :-1, :]],
            dim=1
        )

        q_current = q_next

        states.append(
            q_next.squeeze(0).cpu().numpy()
        )

    return np.asarray(states)


# Initialize test rollout using observations before the test boundary.
initial_test_history = make_history(
    q, 38, MEMORY_LAGS
)

rollouts = []

for r in range(N_ROLLOUTS):

    result = stochastic_rollout(
        model=model,
        initial_history=initial_test_history,
        steps=len(q_test),
        dt=DT,
        seed=SEED + r + 1
    )

    rollouts.append(result)

rollouts = np.asarray(rollouts)

rollout_mean = rollouts.mean(axis=0)
rollout_std = rollouts.std(axis=0)

rollout_test_mean = rollout_mean[1:]
rollout_test_std = rollout_std[1:]

rollout_rmse = rmse(
    rollout_test_mean[:len(q_test)],
    q_test[:len(rollout_test_mean)]
)

print("\nMILSTEIN ROLLOUT")
print("-" * 65)
print("Number of independent trajectories:", N_ROLLOUTS)
print("Test rollout RMSE:", rollout_rmse)

# ----------------------- DIAGNOSTIC PLOTS ------------------------------------

log_df = pd.DataFrame(training_history)

# Plot 1: Loss curves.
plt.figure(figsize=(9, 5))

plt.plot(
    log_df["epoch"],
    log_df["train_loss"],
    label="Train"
)

plt.plot(
    log_df["epoch"],
    log_df["validation_loss"],
    label="Validation"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Cell 12 — Neural GLE Training")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    os.path.join(OUT_DIR, "cell12_training_curve.png"),
    dpi=200
)

plt.show()

# Plot 2: One-step prediction.
fig, axes = plt.subplots(
    DIM, 1, figsize=(11, 8), sharex=True
)

for i, mode in enumerate(ACTIVE_MODES):

    ax = axes[i]

    ax.plot(
        time_all,
        q[:, i],
        color="black",
        linewidth=1.2,
        label="Observed"
    )

    ax.scatter(
        time_all[train_transition_indices+1],
        pred_train[:, i],
        label="Train prediction",
        s=20
    )

    ax.scatter(
        time_all[val_transition_indices+1],
        pred_val[:, i],
        marker="x",
        label="Validation"
    )

    ax.scatter(
        time_all[test_transition_indices+1],
        pred_test[:, i],
        marker="^",
        label="Test"
    )

    ax.axvline(time_all[32], linestyle="--", alpha=0.5)
    ax.axvline(time_all[39], linestyle="--", alpha=0.5)

    ax.set_ylabel(f"Mode {mode}")
    ax.grid(alpha=0.25)

axes[-1].set_xlabel("Time (seconds)")
axes[0].legend(fontsize=8, ncol=2)

fig.suptitle("Cell 12 — One-Step Conditional-Mean Predictions")
fig.tight_layout()

plt.savefig(
    os.path.join(OUT_DIR, "cell12_one_step_predictions.png"),
    dpi=200
)

plt.show()

# Plot 3: Stochastic Milstein rollout.
fig, axes = plt.subplots(
    DIM, 1, figsize=(11, 8), sharex=True
)

test_times = time_all[39:46]

for i, mode in enumerate(ACTIVE_MODES):

    ax = axes[i]

    ax.plot(
        test_times,
        q_test[:, i],
        linewidth=2,
        label="Observed test"
    )

    ax.plot(
        test_times[:len(rollout_test_mean)],
        rollout_test_mean[:, i],
        linestyle="--",
        label="Milstein rollout mean"
    )

    ax.fill_between(
        test_times[:len(rollout_test_mean)],
        rollout_test_mean[:, i]-rollout_test_std[:, i],
        rollout_test_mean[:, i]+rollout_test_std[:, i],
        alpha=0.2,
        label="±1 SD"
    )

    ax.set_ylabel(f"Mode {mode}")
    ax.grid(alpha=0.25)

axes[-1].set_xlabel("Time (seconds)")
axes[0].legend(fontsize=8)

fig.suptitle("Cell 12 — Stochastic Neural GLE Milstein Rollout")
fig.tight_layout()

plt.savefig(
    os.path.join(OUT_DIR, "cell12_milstein_rollout.png"),
    dpi=200
)

plt.show()

# Plot 4: Diffusion audit.
sigma_all = np.vstack([
    sigma_train,
    sigma_val,
    sigma_test
])

plt.figure(figsize=(8, 5))

for i, mode in enumerate(ACTIVE_MODES):

    plt.hist(
        sigma_all[:, i],
        bins=15,
        alpha=0.5,
        label=f"Mode {mode}"
    )

plt.xlabel("Diffusion coefficient")
plt.ylabel("Frequency")
plt.title("Cell 12 — Learned State-Dependent Diffusion")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    os.path.join(OUT_DIR, "cell12_diffusion_audit.png"),
    dpi=200
)

plt.show()

# Plot 5: Rollout ensemble spread.
plt.figure(figsize=(8, 5))

for i, mode in enumerate(ACTIVE_MODES):

    plt.plot(
        test_times[:len(rollout_test_mean)],
        rollout_test_std[:, i],
        marker="o",
        label=f"Mode {mode}"
    )

plt.xlabel("Time (seconds)")
plt.ylabel("Ensemble standard deviation")
plt.title("Cell 12 — Milstein Ensemble Uncertainty")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    os.path.join(OUT_DIR, "cell12_rollout_uncertainty.png"),
    dpi=200
)

plt.show()

# ----------------------- SAVE RESULTS -----------------------------------------

log_df.to_csv(
    os.path.join(OUT_DIR, "cell12_training_history.csv"),
    index=False
)

prediction_df = pd.DataFrame({
    "split": (
        ["train"] * len(Y_train)
        + ["validation"] * len(Y_val)
        + ["test"] * len(Y_test)
)
})

for i, mode in enumerate(ACTIVE_MODES):

    prediction_df[f"mode_{mode}_target"] = np.concatenate([
        Y_train[:, i], Y_val[:, i], Y_test[:, i]
    ])

    prediction_df[f"mode_{mode}_prediction"] = np.concatenate([
        pred_train[:, i], pred_val[:, i], pred_test[:, i]
    ])

prediction_df.to_csv(
    os.path.join(OUT_DIR, "cell12_predictions.csv"),
    index=False
)

metrics.update({
    "experiment": 1,
    "model": "Direct Neural GLE with diagonal Milstein",
    "active_modes": ACTIVE_MODES,
    "memory_lags": MEMORY_LAGS,
    "best_epoch": int(best_epoch),
    "best_validation_loss": float(best_val),
    "milstein_rollout_rmse": float(rollout_rmse),
    "rollout_repetitions": N_ROLLOUTS,
    "dt_seconds": DT,
    "train_transitions": int(len(Y_train)),
    "validation_transitions": int(len(Y_val)),
    "test_transitions": int(len(Y_test)),
    "residual_diffusion_initialization": sigma_init.tolist(),
    "scientific_status": (
        "Exploratory stochastic model. Short single-trajectory data "
        "limits robust drift, memory and diffusion identification."
    )
})

with open(
    os.path.join(OUT_DIR, "cell12_report.json"),
    "w"
) as f:

    json.dump(metrics, f, indent=2)

torch.save(
    model.state_dict(),
    os.path.join(OUT_DIR, "cell12_direct_neural_gle_milstein.pt")
)

np.savez_compressed(
    os.path.join(OUT_DIR, "cell12_milstein_rollouts.npz"),
    rollouts=rollouts,
    rollout_mean=rollout_mean,
    rollout_std=rollout_std,
    observed_test=q_test,
    active_modes=np.asarray(ACTIVE_MODES)
)

# ----------------------- FINAL -----------------------------------------------

print("\n" + "=" * 75)
print("CELL 12 COMPLETED")
print("=" * 75)

print("Experiment:", 1)
print("Model: Direct Neural GLE")
print("Integrator: Diagonal Milstein")
print("Modes:", ACTIVE_MODES)
print("Direct memory lags:", MEMORY_LAGS)
print("Train transitions:", len(Y_train))
print("Validation transitions:", len(Y_val))
print("Test transitions:", len(Y_test))

print("\nOne-step RMSE")
print("Train:", metrics["train_rmse"])
print("Validation:", metrics["validation_rmse"])
print("Test:", metrics["test_rmse"])

print("\nMilstein rollout RMSE:", rollout_rmse)

print("\nArtifacts saved in:", OUT_DIR)
print("Training curve")
print("One-step predictions")
print("Milstein rollout")
print("Diffusion audit")
print("Rollout uncertainty")

print("\nEXPERIMENT 1 ONLY")
print("No Prony expansion.")
print("No colored noise eta(t).")
print("No Experiment 2.")
# ============================================================================
