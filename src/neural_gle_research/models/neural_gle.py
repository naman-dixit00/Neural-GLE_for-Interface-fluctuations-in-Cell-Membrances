# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [31]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 31 ----------------
# ============================================================================
# CELL 12 — EXPERIMENT 1: DIRECT NEURAL GLE + MILSTEIN
# ============================================================================
# Model:
#   dq = [f_theta(q) + direct_memory(history)]dt
#        + sigma(q)dW
#
# Includes:
#   Neural drift
#   Direct finite-lag memory
#   Residual-calibrated state-dependent diffusion
#   Genuine diagonal Milstein integration
#   Validation/test evaluation
#
# EXCLUDES:
#   Prony expansion
#   Auxiliary Prony states
#   Latent colored noise eta(t)
#   Experiment 2
# ============================================================================

import os
import json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------- CONFIG ----------------------------------------

SEED = 20261330

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUT_DIR = "neural_gle_nsc_results"
INPUT_FILE = os.path.join(
    OUT_DIR, "cell11_modal_training_data.npz"
)

DT = 20.0
ACTIVE_MODES = [4, 1, 2]
DIM = 3

MEMORY_LAGS = 2
HIDDEN = 8

MAX_EPOCHS = 400
PATIENCE = 50
LR = 5e-4
WEIGHT_DECAY = 1e-3

MEMORY_REG = 5e-3
GRAD_CLIP = 1.0

SIGMA_MIN = 1e-5
SIGMA_MAX = 0.05

N_ROLLOUTS = 30

os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------- LOAD ARCHIVE ----------------------------------

with np.load(INPUT_FILE, allow_pickle=False) as data:

    print("=" * 75)
    print("CELL 12 — DIRECT NEURAL GLE + MILSTEIN")
    print("=" * 75)

    print("Archive keys:", data.files)

    q_all = np.asarray(data["q_standardized"], dtype=np.float64)
    q_train_saved = np.asarray(data["q_train"], dtype=np.float64)
    q_val_saved = np.asarray(data["q_validation"], dtype=np.float64)
    q_test_saved = np.asarray(data["q_test"], dtype=np.float64)

    time_all = np.asarray(data["time_seconds"], dtype=np.float64)
    active_modes_saved = np.asarray(
        data["active_mode_indices"], dtype=int
    )

    train_indices = np.asarray(
        data["training_indices"], dtype=int
    )
    val_indices = np.asarray(
        data["validation_indices"], dtype=int
    )
    test_indices = np.asarray(
        data["test_indices"], dtype=int
    )

# Verify archive structure.
assert q_all.shape == (46, 8), q_all.shape
assert q_train_saved.shape == (32, 8), q_train_saved.shape
assert q_val_saved.shape == (7, 8), q_val_saved.shape
assert q_test_saved.shape == (7, 8), q_test_saved.shape

assert len(time_all) == 46
assert np.allclose(np.diff(time_all), DT), (
    "Unexpected time interval in archive."
)

print("\nArchive loaded successfully.")
print("Full modal state:", q_all.shape)
print("Train:", q_train_saved.shape)
print("Validation:", q_val_saved.shape)
print("Test:", q_test_saved.shape)
print("Sampling interval:", DT, "seconds")

# Select modes using the original 8-mode DCT indexing.
q = q_all[:, ACTIVE_MODES]

q_train = q[:32]
q_val = q[32:39]
q_test = q[39:46]

assert q_train.shape == (32, DIM)
assert q_val.shape == (7, DIM)
assert q_test.shape == (7, DIM)

print("\nSelected DCT modes:", ACTIVE_MODES)
print("Reduced state shape:", q.shape)

# --------------------------- HISTORY -----------------------------------------

def make_history(series, t, n_lags):
    """
    Most recent state first:
    [q(t), q(t-1), ..., q(t-n_lags+1)]
    """
    return series[t-n_lags+1:t+1][::-1].copy()


def build_transitions(series, transition_indices, n_lags):
    X, H, Y = [], [], []

    for t in transition_indices:
        X.append(series[t])
        H.append(make_history(series, t, n_lags))
        Y.append(series[t+1])

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(H, dtype=np.float32),
        np.asarray(Y, dtype=np.float32)
    )

# Training transitions: target indices 1..30
# because the direct history needs two available states.
train_transition_indices = np.arange(
    MEMORY_LAGS - 1, 31
)

# Validation transitions: 31..37 (targets 32..38)
val_transition_indices = np.arange(31, 38)

# Test transitions: 38..44 (targets 39..45)
test_transition_indices = np.arange(38, 45)

X_train, H_train, Y_train = build_transitions(
    q, train_transition_indices, MEMORY_LAGS
)

X_val, H_val, Y_val = build_transitions(
    q, val_transition_indices, MEMORY_LAGS
)

X_test, H_test, Y_test = build_transitions(
    q, test_transition_indices, MEMORY_LAGS
)

print("\nTransition shapes")
print("Train:", X_train.shape, H_train.shape, Y_train.shape)
print("Validation:", X_val.shape, H_val.shape, Y_val.shape)
print("Test:", X_test.shape, H_test.shape, Y_test.shape)

# ---------------------------- TENSORS ----------------------------------------

def tensor(x):
    return torch.tensor(
        x, dtype=torch.float32, device=DEVICE
    )

X_train_t = tensor(X_train)
H_train_t = tensor(H_train)
Y_train_t = tensor(Y_train)

X_val_t = tensor(X_val)
H_val_t = tensor(H_val)
Y_val_t = tensor(Y_val)

X_test_t = tensor(X_test)
H_test_t = tensor(H_test)
Y_test_t = tensor(Y_test)

# ----------------------------- MODEL -----------------------------------------

class DirectNeuralGLE(nn.Module):

    def __init__(self, dim, hidden, n_lags):
        super().__init__()

        self.dim = dim
        self.n_lags = n_lags

        self.drift_net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dim)
        )

        self.memory_net = nn.Sequential(
            nn.Linear(dim * n_lags, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dim)
        )

        # Explicit direct lag weights.
        self.lag_weights = nn.Parameter(
            torch.zeros(n_lags, dim)
        )

        # State-dependent diffusion network.
        self.diffusion_net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, dim)
        )

    def drift(self, q_now):
        return self.drift_net(q_now)

    def memory_force(self, history):
        batch = history.shape[0]

        weighted_history = (
            history * self.lag_weights.unsqueeze(0)
        ).sum(dim=1)

        nonlinear_history = self.memory_net(
            history.reshape(batch, -1)
        )

        return weighted_history + nonlinear_history

    def diffusion(self, q_now):
        raw = self.diffusion_net(q_now)

        return SIGMA_MIN + (
            SIGMA_MAX - SIGMA_MIN
        ) * torch.sigmoid(raw)

    def drift_and_diffusion(self, q_now, history):

        b = self.drift(q_now) + self.memory_force(history)
        sigma = self.diffusion(q_now)

        return b, sigma


model = DirectNeuralGLE(
    DIM, HIDDEN, MEMORY_LAGS
).to(DEVICE)

# ------------------------ TRAINING --------------------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

def compute_loss(model, X, H, Y):

    b, sigma = model.drift_and_diffusion(X, H)

    # Conditional-mean one-step prediction.
    predicted_increment = DT * b
    observed_increment = Y - X

    data_loss = F.mse_loss(
        predicted_increment, observed_increment
    )

    memory_penalty = (
        model.lag_weights.square().mean()
        + model.memory_net[-1].weight.square().mean()
    )

    total_loss = data_loss + MEMORY_REG * memory_penalty

    return total_loss, data_loss, memory_penalty


best_val = float("inf")
best_epoch = 0
best_state = None
patience_counter = 0

training_history = []

print("\nTraining...")
print("Device:", DEVICE)

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()
    optimizer.zero_grad()

    train_loss, train_data_loss, train_mem_penalty = compute_loss(
        model, X_train_t, H_train_t, Y_train_t
    )

    train_loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), GRAD_CLIP
    )

    optimizer.step()

    model.eval()

    with torch.no_grad():

        val_loss, val_data_loss, val_mem_penalty = compute_loss(
            model, X_val_t, H_val_t, Y_val_t
        )

    train_value = float(train_loss.item())
    val_value = float(val_loss.item())

    training_history.append({
        "epoch": epoch,
        "train_loss": train_value,
        "train_data_loss": float(train_data_loss.item()),
        "validation_loss": val_value,
        "validation_data_loss": float(val_data_loss.item())
    })

    if val_value < best_val:

        best_val = val_value
        best_epoch = epoch

        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

        patience_counter = 0

    else:
        patience_counter += 1

    if epoch == 1 or epoch % 20 == 0:

        print(
            f"Epoch {epoch:3d} | "
            f"Train={train_value:.6f} | "
            f"Val={val_value:.6f} | "
            f"Best={best_val:.6f}"
        )

    if patience_counter >= PATIENCE:

        print(
            f"Early stopping at epoch {epoch}; "
            f"best epoch = {best_epoch}"
        )

        break

if best_state is None:
    raise RuntimeError("No valid training checkpoint was produced.")

model.load_state_dict(best_state)
model.eval()

print("\nTraining completed.")
print("Best epoch:", best_epoch)
print("Best validation loss:", best_val)

# ----------------------- RESIDUAL-BASED DIFFUSION ----------------------------

# Estimate per-mode residual scales using training transitions only.
# This prevents held-out test data from calibrating diffusion.

with torch.no_grad():

    b_train, _ = model.drift_and_diffusion(
        X_train_t, H_train_t
    )

    drift_increments = DT * b_train.cpu().numpy()

train_residuals = Y_train - X_train - drift_increments

residual_std = np.std(
    train_residuals, axis=0, ddof=1
)

# Residual scale is converted into a per-sqrt-second diffusion scale.
sigma_init = residual_std / np.sqrt(DT)

sigma_init = np.clip(
    sigma_init, SIGMA_MIN, SIGMA_MAX
)

print("\nTraining residual-based diffusion initialization")
print("Residual SD:", residual_std)
print("Diffusion initialization:", sigma_init)

# ---------------------- DIFFUSION CALIBRATION -------------------------------

# Calibrate diffusion network to residual magnitude.
# This stage uses training residuals only.
#
# The state-dependent network is retained, but small data cannot
# reliably identify an arbitrary nonlinear diffusion surface.

sigma_target = tensor(
    np.tile(sigma_init, (len(X_train), 1))
)

diff_optimizer = torch.optim.Adam(
    model.diffusion_net.parameters(),
    lr=1e-3
)

for _ in range(150):

    diff_optimizer.zero_grad()

    sigma_pred = model.diffusion(X_train_t)

    diffusion_loss = F.mse_loss(
        sigma_pred, sigma_target
    )

    diffusion_loss.backward()
    diff_optimizer.step()

# -------------------------- METRICS ------------------------------------------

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
