"""Domain constants, stochastic dynamics, and economic parameters for the Microgrid MDP.

This module defines state/action dimensions, human-readable labels, exogenous
transition matrices, and calibrated economic reward/cost parameters used to
construct the Microgrid BESS Markov Decision Process.
"""

from typing import Final

import numpy as np

# --- Environment Dimensions ---
# State space is the Cartesian product of battery charge levels and grid regimes
# (total size N_S = N_B * N_G = 20), indexed consistently across transition tensors.
N_B: Final[int] = 5
N_G: Final[int] = 4
N_A: Final[int] = 5
N_S: Final[int] = N_B * N_G

# --- Action & State Semantics ---
# Action deltas represent discrete charge/discharge steps before applying stochastic noise;
# ordering must stay aligned with ACTION_LABELS and DEGRADATION_COSTS.
ACTION_DELTAS: Final[tuple[int, ...]] = (2, 1, 0, -1, -2)
ACTION_LABELS: Final[tuple[str, ...]] = (
    "Charge +2",
    "Charge +1",
    "Hold (0)",
    "Discharge -1",
    "Discharge -2",
)
BATTERY_LABELS: Final[tuple[str, ...]] = ("0%", "25%", "50%", "75%", "100%")
GRID_LABELS: Final[tuple[str, ...]] = (
    "Surplus",
    "Off-Peak",
    "Mid-Peak",
    "On-Peak",
)

# --- Exogenous Grid Dynamics ---
# Row i -> Column j gives P(g_{t+1} = j | g_t = i). Grid evolution is independent
# of agent actions; diagonal dominance reflects persistence and near-neighbor steps.
P_GRID: Final[np.ndarray] = np.array(
    [
        [0.60, 0.30, 0.08, 0.02],
        [0.20, 0.50, 0.25, 0.05],
        [0.05, 0.25, 0.50, 0.20],
        [0.02, 0.08, 0.30, 0.60],
    ],
    dtype=np.float64,
)

# --- Internal Charge Noise ---
# Uncontrolled additive perturbations applied to battery transitions alongside action deltas.
NOISE_VALUES: Final[np.ndarray] = np.array([-1, 0, 1], dtype=np.int64)
NOISE_PROBS: Final[np.ndarray] = np.array([0.20, 0.60, 0.20], dtype=np.float64)

# --- Economic & Reward Parameters (Phase 2) ---
# Discount factor calibrated to P_GRID persistence (~2-2.5 step regime dwell time),
# yielding an effective planning horizon H_eff = 1 / (1 - GAMMA) = 20 steps.
GAMMA: Final[float] = 0.95

# Normalized energy volume exchanged per discrete SoC step (|delta_b| = 1).
ENERGY_PER_STEP: Final[float] = 1.0

# Electricity tariff per energy unit across grid regimes (aligned with GRID_LABELS):
# Surplus (0.5) < Off-Peak (1.5) < Mid-Peak (3.0) < On-Peak (5.5).
GRID_TARIFFS: Final[np.ndarray] = np.array(
    [0.50, 1.50, 3.00, 5.50],
    dtype=np.float64,
)

# Super-linear (quadratic) cycle degradation cost per action (aligned with ACTION_DELTAS):
# C_deg(a) = 0.35 * |delta_b(a)|^2 -> fast +/-2 cycling costs 4x normal +/-1 cycling,
# discouraging aggressive cycling unless the price spread is large.
DEGRADATION_COSTS: Final[np.ndarray] = np.array(
    [1.40, 0.35, 0.00, 0.35, 1.40],
    dtype=np.float64,
)

# Safety penalty incurred whenever the post-transition battery reaches 0% (b_{t+1} == 0).
DEPLETION_PENALTY: Final[float] = 6.00

# Freeze constant arrays in place so downstream simulation code cannot mutate
# shared probability distributions or economic parameters accidentally.
P_GRID.setflags(write=False)
NOISE_VALUES.setflags(write=False)
NOISE_PROBS.setflags(write=False)
GRID_TARIFFS.setflags(write=False)
DEGRADATION_COSTS.setflags(write=False)