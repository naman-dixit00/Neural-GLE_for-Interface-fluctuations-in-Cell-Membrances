import os
from pathlib import Path

try:
    _ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:
    _ROOT_DIR = Path("/content")

os.chdir(_ROOT_DIR)
# ============================================================================
# CELL 13 — REAL DROSOPHILA DATA: Q-ONLY COUPLED L1-PRONY NEURAL GLE + MILSTEIN
# Compared with:
#   (1) Uncoupled Markovian cubic SLR + Euler-Maruyama (Cell 12B formulation)
#   (2) Direct Neural GLE + diagonal Milstein (Cell 12 formulation)
#
# DATA:
#   neural_gle_nsc_results/cell11_modal_training_data.npz
#   Standardized DCT modes [4, 1] (two highest-energy modes in Cell 11)
#   dt = 20 seconds
#   Exact Cell 12/12B transitions:
#       train: t=1..30  (30 transitions; targets q[2]..q[31])
#       val:   t=31..37 (7 transitions; targets q[32]..q[38])
#       test:  t=38..44 (7 transitions; targets q[39]..q[45])
#
# STRICT Q-ONLY TRAINING:
#   No zc, zs, eta, f(q), Sigma_c(q), Sigma_w(q), C, gamma, omega, Lambda,
#   or B labels are read from the dataset or used as supervision.
#   zc/zs are recursively constructed from observed q history.
#   eta is inferred online with a Kalman filter from q-increment innovations.
#   The q transition likelihood jointly estimates the model parameters.
#
# NUMERICAL NOTE:
#   q uses componentwise diagonal Milstein. The colored OU filter is advanced
#   with its exact linear-Gaussian discrete transition. The paired Prony states
#   use the exact frozen-q exponential update over dt for numerical stability.
#
# IMPORTANT:
#   46 frames / 30 training transitions are very limited for this many latent
#   parameters. Treat fitted kernel/noise parameters as exploratory and inspect
#   identifiability / uncertainty before physical interpretation.
# ============================================================================

import os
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

# ------------------------------ Configuration -------------------------------
SEED = 20261202
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
except Exception:
    pass

OUT_DIR = "neural_gle_nsc_results"
INPUT_FILE = os.path.join(OUT_DIR, "cell11_modal_training_data.npz")

# Same three-mode archive as Cells 12/12B. Experiment 2 is explicitly two-mode.
# Cell 11 training energy ranks: mode 4 > mode 1 > mode 2; use top two [4, 1].
ACTIVE_MODES = [4, 1]
STATE_DIM = 2
N_PRONY = 2
DT = 20.0

# Exact Cell 12/12B transition indices.
TRAIN_TRANSITIONS = np.arange(1, 31)   # 30 transitions
VAL_TRANSITIONS = np.arange(31, 38)    # 7 transitions
TEST_TRANSITIONS = np.arange(38, 45)   # 7 transitions

# q-only estimation settings.
EPOCHS = 100
PATIENCE = 20
LEARNING_RATE = 8e-4
WEIGHT_DECAY = 2e-3
L1_WEIGHT = 2e-3
DRIFT_REG = 2e-4
NOISE_NET_REG = 2e-4
GRAD_CLIP = 2.0

# Bounded rate ranges are in inverse seconds. The upper limit keeps the
# continuous rates interpretable and the exact propagators numerically stable.
RATE_MIN = 1.0e-4
RATE_MAX = 4.0e-2

N_ROLLOUTS = 30
ROLLOUT_SEED = SEED + 500

os.makedirs(OUT_DIR, exist_ok=True)


def _assert_file(path, description):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Missing {description}: {path}. Run the preceding Cell 11/12/12B first."
        )


# ------------------------------- Load data -----------------------------------
_assert_file(INPUT_FILE, "Cell 11 modal archive")

with np.load(INPUT_FILE, allow_pickle=False) as archive:
    required = {
        "q_standardized", "time_seconds", "active_mode_indices",
        "training_indices", "validation_indices", "test_indices"
    }
    missing = required.difference(archive.files)
    if missing:
        raise KeyError(f"Cell 11 archive is missing keys: {sorted(missing)}")

    q_all_8 = np.asarray(archive["q_standardized"], dtype=np.float64)
    time_all = np.asarray(archive["time_seconds"], dtype=np.float64)
    archive_train_idx = np.asarray(archive["training_indices"], dtype=int)
    archive_val_idx = np.asarray(archive["validation_indices"], dtype=int)
    archive_test_idx = np.asarray(archive["test_indices"], dtype=int)

if q_all_8.shape != (46, 8):
    raise ValueError(f"Expected q_standardized shape (46, 8), got {q_all_8.shape}")
if time_all.shape != (46,) or not np.all(np.isfinite(time_all)):
    raise ValueError("time_seconds must be a finite vector with 46 entries.")
if not np.allclose(np.diff(time_all), DT, atol=1e-8):
    raise ValueError(f"Expected dt={DT} seconds throughout; found {np.diff(time_all)}")
if not np.all(np.isfinite(q_all_8)):
    raise ValueError("q_standardized contains NaN or infinite values.")
if not np.array_equal(archive_train_idx, np.arange(32)):
    raise ValueError("Unexpected Cell 11 training frame indices.")
if not np.array_equal(archive_val_idx, np.arange(32, 39)):
    raise ValueError("Unexpected Cell 11 validation frame indices.")
if not np.array_equal(archive_test_idx, np.arange(39, 46)):
    raise ValueError("Unexpected Cell 11 test frame indices.")

q = q_all_8[:, ACTIVE_MODES].copy()
assert q.shape == (46, STATE_DIM)

# These are transition indices, not frame indices.
assert len(TRAIN_TRANSITIONS) == 30
assert len(VAL_TRANSITIONS) == 7
assert len(TEST_TRANSITIONS) == 7

print("=" * 82)
print("CELL 13 — REAL DROSOPHILA Q-ONLY COUPLED L1-PRONY NEURAL GLE")
print("=" * 82)
print("Archive:", INPUT_FILE)
print("Modes:", ACTIVE_MODES, "| dt:", DT, "seconds")
print("State shape:", q.shape)
print("Transitions train/validation/test:",
      len(TRAIN_TRANSITIONS), len(VAL_TRANSITIONS), len(TEST_TRANSITIONS))
print("Training mode: q-only latent-state inference; no oracle latent labels.")

# ----------------------------- Torch helpers ---------------------------------
def TT(x, *, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)


def _logit(p):
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return np.log(p / (1.0 - p))


# ------------------------------ Model ----------------------------------------
class QOnlyStructuredPronyGLE(nn.Module):
    """Two-mode form of proposal Eqs. (1)-(3), (6)-(7), with q-only fitting."""

    def __init__(self):
        super().__init__()

        # Coupled nonlinear instantaneous drift f_theta(q).
        self.f_net = nn.Sequential(
            nn.Linear(STATE_DIM, 12),
            nn.Tanh(),
            nn.Linear(12, 12),
            nn.Tanh(),
            nn.Linear(12, STATE_DIM),
        )
        nn.init.zeros_(self.f_net[-1].weight)
        nn.init.zeros_(self.f_net[-1].bias)

        # Full 2x2 memory matrices C_k; off-diagonal entries are allowed.
        self.C = nn.Parameter(0.008 * torch.randn(N_PRONY, STATE_DIM, STATE_DIM))

        # Positive decay rates and oscillation frequencies (inverse seconds).
        init_gamma = [0.010, 0.020]
        init_omega = [0.006, 0.012]
        self.raw_gamma = nn.Parameter(TT([
            _logit((v - RATE_MIN) / (RATE_MAX - RATE_MIN)) for v in init_gamma
        ]))
        self.raw_omega = nn.Parameter(TT([
            _logit((v - RATE_MIN) / (RATE_MAX - RATE_MIN)) for v in init_omega
        ]))

        # State-dependent colored-noise coupling Sigma_c(q), full 2x2.
        self.sigma_c_net = nn.Sequential(
            nn.Linear(STATE_DIM, 8), nn.Tanh(),
            nn.Linear(8, 4)
        )
        nn.init.zeros_(self.sigma_c_net[-1].weight)
        init_sc = np.array([0.08, 0.01, -0.01, 0.08])
        with torch.no_grad():
            self.sigma_c_net[-1].bias.copy_(TT(np.arctanh(init_sc / 0.30)))

        # State-dependent diagonal white diffusion. Each component is a
        # bounded logistic-affine function of its own q_i, so sigma_i(q_i)
        # and its scalar derivative are available analytically.
        self.raw_sigma_slope = nn.Parameter(TT([0.0, 0.0]))
        self.raw_sigma_bias = nn.Parameter(TT([
            _logit((0.035 - 0.003) / 0.147),
            _logit((0.035 - 0.003) / 0.147)
        ]))

        # Stable lower-triangular colored OU drift Lambda.
        self.raw_lambda_diag = nn.Parameter(TT([
            _logit((0.012 - RATE_MIN) / (RATE_MAX - RATE_MIN)),
            _logit((0.018 - RATE_MIN) / (RATE_MAX - RATE_MIN))
        ]))
        self.raw_lambda_offdiag = nn.Parameter(TT(0.0))

        # Lower-triangular B for a valid covariance B B^T.
        self.raw_B_diag = nn.Parameter(TT([_logit(0.10), _logit(0.10)]))
        self.raw_B_offdiag = nn.Parameter(TT(0.0))

    @property
    def gamma(self):
        return RATE_MIN + (RATE_MAX - RATE_MIN) * torch.sigmoid(self.raw_gamma)

    @property
    def omega(self):
        return RATE_MIN + (RATE_MAX - RATE_MIN) * torch.sigmoid(self.raw_omega)

    def Lambda(self):
        d = RATE_MIN + (RATE_MAX - RATE_MIN) * torch.sigmoid(self.raw_lambda_diag)
        c = 0.01 * torch.tanh(self.raw_lambda_offdiag)
        zero = d[0] * 0.0
        return torch.stack([
            torch.stack([d[0], zero]),
            torch.stack([c, d[1]])
        ])

    def B(self):
        d = 1e-4 + 0.10 * torch.sigmoid(self.raw_B_diag)
        c = 0.05 * torch.tanh(self.raw_B_offdiag)
        zero = d[0] * 0.0
        return torch.stack([
            torch.stack([d[0], zero]),
            torch.stack([c, d[1]])
        ])

    def f(self, qv):
        return self.f_net(qv)

    def sigma_c(self, qv):
        return 0.30 * torch.tanh(self.sigma_c_net(qv)).reshape(2, 2)

    def sigma_w_and_prime(self, qv, create_graph=True):
        slope = 0.25 * torch.tanh(self.raw_sigma_slope)
        logits = slope * qv + self.raw_sigma_bias
        probability = torch.sigmoid(logits)
        sigma = 0.003 + 0.147 * probability
        sigma_prime = 0.147 * probability * (1.0 - probability) * slope
        return sigma, sigma_prime

    def q_drift_without_eta(self, qv, zc):
        memory = torch.einsum("kij,kj->i", self.C, zc)
        return self.f(qv) - memory


model = QOnlyStructuredPronyGLE().to(DEVICE)
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
)

# ------------------------ Exact OU and Prony updates -------------------------
def stationary_ou_covariance_torch(Lambda, B):
    """Analytic continuous Lyapunov solution for 2x2 lower-triangular Lambda."""
    D = B @ B.T
    a = Lambda[0, 0]
    c = Lambda[1, 0]
    d = Lambda[1, 1]
    p11 = D[0, 0] / (2.0 * a)
    p12 = (D[0, 1] - c * p11) / (a + d)
    p22 = (D[1, 1] - 2.0 * c * p12) / (2.0 * d)
    return torch.stack([
        torch.stack([p11, p12]),
        torch.stack([p12, p22])
    ])


def ou_discrete_parameters(model):
    Lambda = model.Lambda()
    B = model.B()
    Fm = torch.matrix_exp(-Lambda * DT)
    Pinf = stationary_ou_covariance_torch(Lambda, B)
    Qd = Pinf - Fm @ Pinf @ Fm.T
    Qd = 0.5 * (Qd + Qd.T) + 1e-9 * torch.eye(STATE_DIM, device=DEVICE)
    Pinf = 0.5 * (Pinf + Pinf.T) + 1e-9 * torch.eye(STATE_DIM, device=DEVICE)
    return Fm, Qd, Pinf


def update_prony_states(model, qv, zc, zs):
    """Exact frozen-q update for paired cosine/sine auxiliary states."""
    gamma = model.gamma
    omega = model.omega
    x = gamma * DT
    y = omega * DT
    decay = torch.exp(-x)
    cy = torch.cos(y)
    sy = torch.sin(y)
    den = gamma.square() + omega.square()

    # Integrals of exp(-gamma*s) cos(omega*s) and sin(omega*s), 0..DT.
    jc = (gamma + decay * (-gamma * cy + omega * sy)) / den
    js = (omega + decay * (-gamma * sy - omega * cy)) / den

    zc_next = decay[:, None] * (
        cy[:, None] * zc - sy[:, None] * zs
    ) + jc[:, None] * qv[None, :]

    zs_next = decay[:, None] * (
        sy[:, None] * zc + cy[:, None] * zs
    ) + js[:, None] * qv[None, :]

    return zc_next, zs_next


# ----------------------------- q-only Kalman filter --------------------------
def run_q_only_filter(q_np, score_transitions, upto_transition, training=False):
    """Sequential q-only likelihood and filtered hidden-state inference.

    At transition t, eta_t prior is based only on q[0:t+1]. The q[t+1]
    observation is used only after its one-step prediction has been formed.
    zc/zs are deterministic q-history filters, not latent labels.
    """
    score_set = set(int(v) for v in score_transitions)
    Fm, Qd, Pinf = ou_discrete_parameters(model)
    eta_mean = torch.zeros(STATE_DIM, device=DEVICE)
    eta_cov = Pinf
    zc = torch.zeros(N_PRONY, STATE_DIM, device=DEVICE)
    zs = torch.zeros_like(zc)

    nll_values = []
    predictions = {}
    innovations = {}

    eye = torch.eye(STATE_DIM, device=DEVICE)

    for t in range(upto_transition + 1):
        qv = TT(q_np[t])
        qnext = TT(q_np[t + 1])

        base_drift = model.q_drift_without_eta(qv, zc)
        Sc = model.sigma_c(qv)
        H = DT * Sc
        sigma, sigma_prime = model.sigma_w_and_prime(
            qv, create_graph=training
        )

        # Conditional mean: q_t + dt*[f(q_t)-C zc_t + Sigma_c(q_t) E(eta_t|past)].
        q_pred = qv + DT * base_drift + H @ eta_mean
        delta = qnext - qv
        innovation = delta - DT * base_drift - H @ eta_mean

        # Covariance of diagonal white increment plus the scalar Milstein term.
        white_var = DT * sigma.square()
        milstein_var = 0.5 * (sigma * sigma_prime).square() * (DT ** 2)
        R = torch.diag(white_var + milstein_var + 1e-8)

        S = H @ eta_cov @ H.T + R
        S = 0.5 * (S + S.T) + 1e-8 * eye
        chol = torch.linalg.cholesky(S)
        solved = torch.cholesky_solve(innovation[:, None], chol)
        nll = 0.5 * (
            2.0 * np.log(2.0 * np.pi)
            + 2.0 * torch.log(torch.diagonal(chol)).sum()
            + (innovation[None, :] @ solved).squeeze()
        )

        if t in score_set:
            nll_values.append(nll)
            predictions[t] = q_pred
            innovations[t] = innovation

        # Kalman measurement update for eta_t, then exact OU propagation to t+1.
        K = torch.cholesky_solve((eta_cov @ H.T).T, chol).T
        eta_post = eta_mean + K @ innovation
        IKH = eye - K @ H
        cov_post = IKH @ eta_cov @ IKH.T + K @ R @ K.T
        cov_post = 0.5 * (cov_post + cov_post.T) + 1e-9 * eye

        eta_mean = Fm @ eta_post
        eta_cov = Fm @ cov_post @ Fm.T + Qd
        eta_cov = 0.5 * (eta_cov + eta_cov.T) + 1e-9 * eye

        # Advance deterministic memory states using observed q_t only.
        zc, zs = update_prony_states(model, qv, zc, zs)

    if nll_values:
        mean_nll = torch.stack(nll_values).mean()
    else:
        mean_nll = torch.zeros((), device=DEVICE)

    return {
        "nll": mean_nll,
        "predictions": predictions,
        "innovations": innovations,
        "eta_mean_next": eta_mean,
        "eta_cov_next": eta_cov,
        "zc_next": zc,
        "zs_next": zs,
    }


def regularization_loss():
    c_penalty = model.C.abs().sum()
    f_penalty = sum(p.square().sum() for p in model.f_net.parameters())
    sc_penalty = sum(p.square().sum() for p in model.sigma_c_net.parameters())
    sw_penalty = model.raw_sigma_slope.square().sum() + model.raw_sigma_bias.square().sum()
    return (
        L1_WEIGHT * c_penalty
        + DRIFT_REG * f_penalty
        + NOISE_NET_REG * (sc_penalty + sw_penalty)
    )


# ------------------------------ Fit q-only model -----------------------------
print("\nFitting q-only latent-state likelihood (no latent labels)...")
best_val = np.inf
best_state = None
best_epoch = 0
wait = 0
history = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    train_result = run_q_only_filter(
        q, TRAIN_TRANSITIONS, int(TRAIN_TRANSITIONS[-1]), training=True
    )
    train_objective = train_result["nll"] + regularization_loss()

    if not torch.isfinite(train_objective):
        raise FloatingPointError(f"Non-finite q-only training objective at epoch {epoch}.")

    train_objective.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_result = run_q_only_filter(
            q, VAL_TRANSITIONS, int(VAL_TRANSITIONS[-1]), training=False
        )
        val_objective = float((val_result["nll"] + regularization_loss()).cpu())
    train_value = float(train_objective.detach().cpu())

    history.append({
        "epoch": epoch,
        "train_objective": train_value,
        "train_q_nll": float(train_result["nll"].detach().cpu()),
        "validation_objective": val_objective,
        "validation_q_nll": float(val_result["nll"].detach().cpu()),
    })

    if val_objective < best_val - 1e-7:
        best_val = val_objective
        best_epoch = epoch
        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }
        wait = 0
    else:
        wait += 1

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Epoch {epoch:3d} | train={train_value:.6f} "
            f"| val={val_objective:.6f} | best={best_val:.6f}"
        )

    if wait >= PATIENCE:
        print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
        break

if best_state is None:
    raise RuntimeError("q-only training did not produce a valid checkpoint.")

model.load_state_dict(best_state)
model.eval()

pd.DataFrame(history).to_csv(
    os.path.join(OUT_DIR, "cell13_qonly_training_history.csv"), index=False
)
torch.save(
    model.state_dict(),
    os.path.join(OUT_DIR, "cell13_qonly_structured_prony_gle.pt")
)

# --------------------------- Extract parameters ------------------------------
with torch.no_grad():
    learned_C = model.C.detach().cpu().numpy()
    learned_gamma = model.gamma.detach().cpu().numpy()
    learned_omega = model.omega.detach().cpu().numpy()
    learned_Lambda = model.Lambda().detach().cpu().numpy()
    learned_B = model.B().detach().cpu().numpy()

print("\nLearned q-only parameters")
print("gamma (1/s):", learned_gamma)
print("omega (1/s):", learned_omega)
print("C matrices:")
for k in range(N_PRONY):
    print(f"C[{k}] =\n{learned_C[k]}")
print("Lambda =\n", learned_Lambda)
print("B =\n", learned_B)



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


_REQUIRED_TRANSFER_NAMES = ('ACTIVE_MODES', 'DT', 'INPUT_FILE', 'N_PRONY', 'N_ROLLOUTS', 'OUT_DIR', 'ROLLOUT_SEED', 'SEED', 'STATE_DIM', 'TEST_TRANSITIONS', 'TRAIN_TRANSITIONS', 'TT', 'VAL_TRANSITIONS', '_assert_file', 'best_epoch', 'best_val', 'learned_B', 'learned_C', 'learned_Lambda', 'learned_gamma', 'learned_omega', 'model', 'ou_discrete_parameters', 'q', 'run_q_only_filter', 'time_all', 'slr_coefficients', 'slr_sigma')


# ---------------------- Refit matching 2-mode SLR + EM ------------------------
# Same per-mode cubic drift constraints and train transition indices as Cell 12B.
Xtr = q[TRAIN_TRANSITIONS]
Ytr = q[TRAIN_TRANSITIONS + 1]
slr_coefficients = []
slr_sigma = []

for i in range(STATE_DIM):
    x = Xtr[:, i]
    rate = (Ytr[:, i] - x) / DT
    lib = np.column_stack([np.ones_like(x), x, x ** 3])
    fit = lsq_linear(
        lib, rate,
        bounds=([-np.inf, -np.inf, -np.inf], [np.inf, 0.0, 0.0]),
        max_iter=1000,
    )
    if not fit.success:
        raise RuntimeError(f"SLR fit failed for mode {ACTIVE_MODES[i]}: {fit.message}")
    residual = (Ytr[:, i] - x) - (lib @ fit.x) * DT
    slr_coefficients.append(fit.x)
    slr_sigma.append(float(np.std(residual, ddof=1) / np.sqrt(DT)))

slr_coefficients = np.asarray(slr_coefficients)
slr_sigma = np.asarray(slr_sigma)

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
    "prony_transfer_state.pkl"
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
