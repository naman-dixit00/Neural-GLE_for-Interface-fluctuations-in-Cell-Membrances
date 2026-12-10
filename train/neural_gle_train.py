import os
from pathlib import Path

try:
    _ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    _ROOT_DIR = Path("/content")

os.chdir(_ROOT_DIR)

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



# ============================================================================
# ADDED SETUP: SAVE TRAINING STATE FOR SEPARATE TEST PROCESS
# ============================================================================

try:
    import cloudpickle
except ImportError as exc:
    raise ImportError(
        "Checkpoint transfer requires cloudpickle. "
        "Install it using: %pip install cloudpickle"
    ) from exc


_REQUIRED_TRANSFER_NAMES = ('ACTIVE_MODES', 'DEVICE', 'DIM', 'DT', 'H_test', 'H_train', 'H_val', 'MEMORY_LAGS', 'N_ROLLOUTS', 'OUT_DIR', 'SEED', 'X_test', 'X_train', 'X_val', 'Y_test', 'Y_train', 'Y_val', 'best_epoch', 'best_val', 'make_history', 'model', 'q', 'q_test', 'sigma_init', 'tensor', 'test_transition_indices', 'time_all', 'train_transition_indices', 'training_history', 'val_transition_indices')


_MISSING_TRANSFER_NAMES = sorted(
    set(_REQUIRED_TRANSFER_NAMES) - set(globals())
)

if _MISSING_TRANSFER_NAMES:

    raise RuntimeError(
        "Cannot create test checkpoint. "
        f"Missing training variables: {_MISSING_TRANSFER_NAMES}"
    )


_TRANSFER_STATE = {
    name: globals()[name]
    for name in _REQUIRED_TRANSFER_NAMES
}


_TRANSFER_FILE = os.path.join(
    OUT_DIR,
    "cell12_transfer_state.pkl"
)


with open(_TRANSFER_FILE, "wb") as _stream:

    cloudpickle.dump(
        _TRANSFER_STATE,
        _stream
    )


# Verify that the checkpoint can be loaded again.

with open(_TRANSFER_FILE, "rb") as _stream:

    _TRANSFER_VERIFY = cloudpickle.load(_stream)


if set(_TRANSFER_VERIFY) != set(_REQUIRED_TRANSFER_NAMES):

    raise RuntimeError(
        "Checkpoint round-trip verification failed."
    )


print(
    "\nTraining checkpoint saved and verified:",
    _TRANSFER_FILE
)


del (
    _TRANSFER_STATE,
    _TRANSFER_VERIFY,
    _REQUIRED_TRANSFER_NAMES,
    _MISSING_TRANSFER_NAMES,
    _TRANSFER_FILE,
    _stream
)

# ============================================================================
# END CHECKPOINT SAVE
# ============================================================================
