# ============================================================
# EXTRACTED FROM Exp_Notebook_1.ipynb
# Original notebook cell(s): [35]
# Source-faithful extraction. Review dependencies before import.
# ============================================================

# ---------------- NOTEBOOK CELL 35 ----------------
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
