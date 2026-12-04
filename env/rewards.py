"""Economic reward decomposition and reward tensor construction for the Microgrid MDP.

This module computes single-transition rewards R(s, a, next_s), constructs the
full 3D reward tensor R of shape (N_S, N_A, N_S) via vectorized NumPy broadcasting,
and derives expected state-action rewards R(s, a) = E[R_{t+1} | s_t = s, a_t = a].
"""

from typing import Any

import numpy as np
from config.params import (
    ACTION_DELTAS,
    DEGRADATION_COSTS,
    DEPLETION_PENALTY,
    ENERGY_PER_STEP,
    GRID_TARIFFS,
    N_A,
    N_B,
    N_G,
    N_S,
)

from env.dynamics import index_to_state


# --- Domain Validation Helpers ---
def _is_valid_bounded_int(value: Any, upper_bound: int) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and 0 <= int(value) < upper_bound
    )


def _is_valid_action(action: Any) -> bool:
    return _is_valid_bounded_int(action, N_A)


def _resolve_state(state: tuple[int, int] | int) -> tuple[int, int]:
    """Validate and normalize either a (battery_state, grid_state) tuple or flat index."""
    if _is_valid_bounded_int(state, N_S):
        return index_to_state(int(state))

    if isinstance(state, tuple) and len(state) == 2:
        battery_state, grid_state = state
        if _is_valid_bounded_int(battery_state, N_B) and _is_valid_bounded_int(
            grid_state, N_G
        ):
            return (int(battery_state), int(grid_state))

    raise ValueError(
        f"Invalid state {state!r} (type={type(state).__name__}). "
        f"Expected either an integer index in [0, {N_S - 1}] or a "
        f"(battery_state, grid_state) tuple with 0 <= battery_state < {N_B} "
        f"and 0 <= grid_state < {N_G}."
    )


# --- Physical Energy Exchange Helper ---
def compute_effective_action_delta(battery_state: int, action: int) -> int:
    """Compute physically realizable battery charge/discharge delta within [0, N_B - 1].

    Prevents phantom energy sales when the battery is empty (b = 0) or phantom
    energy purchases when the battery is already full (b = N_B - 1).
    """
    raw_target = int(battery_state) + int(ACTION_DELTAS[action])
    clamped_target = min(max(raw_target, 0), N_B - 1)
    return clamped_target - int(battery_state)


# --- Economic Reward Sub-Components ---
def _compute_trade_reward(battery_state: int, grid_state: int, action: int) -> float:
    """Compute physical grid energy arbitrage cashflow (-effective_delta * energy_step * tariff)."""
    effective_delta = compute_effective_action_delta(battery_state, action)
    tariff = float(GRID_TARIFFS[grid_state])
    return -float(effective_delta) * ENERGY_PER_STEP * tariff


def _compute_degradation_cost(action: int) -> float:
    """Return non-linear battery cycle wear cost associated with action."""
    return float(DEGRADATION_COSTS[action])


def _compute_depletion_penalty(next_battery_state: int) -> float:
    """Return safety penalty if the next battery level hits empty (0%)."""
    return float(DEPLETION_PENALTY) if next_battery_state == 0 else 0.0


# --- Public Reward API ---
def compute_step_reward(
    state: tuple[int, int] | int,
    action: int,
    next_state: tuple[int, int] | int,
) -> float:
    """Compute scalar transition reward R(s, a, next_s).

    The reward balances three economic and operational terms:
      R(s, a, next_s) = R_trade(b, g, a) - C_deg(a) - C_dep(next_b)

    Args:
        state: Current state as ``(battery_state, grid_state)`` or flat index ``s``.
        action: Discrete action index ``a`` in ``[0, N_A - 1]``.
        next_state: Next state as ``(next_battery, next_grid)`` or flat index ``next_s``.

    Returns:
        Real-valued transition reward as a Python ``float``.

    Raises:
        ValueError: If ``state``, ``action``, or ``next_state`` is out of bounds.
    """
    battery_state, grid_state = _resolve_state(state)
    next_battery_state, _ = _resolve_state(next_state)

    if not _is_valid_action(action):
        raise ValueError(
            f"Invalid action {action!r} (type={type(action).__name__}). "
            f"Expected an integer with 0 <= action < {N_A}."
        )

    action_idx = int(action)
    trade_reward = _compute_trade_reward(battery_state, grid_state, action_idx)
    degradation_cost = _compute_degradation_cost(action_idx)
    depletion_penalty = _compute_depletion_penalty(next_battery_state)

    return trade_reward - degradation_cost - depletion_penalty


def build_reward_tensor() -> np.ndarray:
    """Construct the full MDP reward tensor R of shape (N_S, N_A, N_S) via broadcasting.

    Returns:
        3D ``float64`` array where ``R[s, a, next_s] = R(s, a, next_s)``.

    Raises:
        ValueError: If the resulting tensor shape is invalid or contains non-finite values.
    """
    state_indices = np.arange(N_S, dtype=np.int64)
    battery_states = state_indices // N_G
    grid_states = state_indices % N_G
    next_battery_states = state_indices // N_G

    action_deltas = np.asarray(ACTION_DELTAS, dtype=np.int64)
    raw_targets = battery_states[:, None] + action_deltas[None, :]
    clamped_targets = np.clip(raw_targets, 0, N_B - 1)
    effective_deltas = (clamped_targets - battery_states[:, None]).astype(np.float64)

    # Axis 0: current state s (depends on battery_state b and grid_state g)
    # Axis 1: action a (depends on effective_delta and degradation_cost)
    # Axis 2: next state next_s (depends on next_battery_state == 0)
    trade_component = (
        -effective_deltas[:, :, None]
        * ENERGY_PER_STEP
        * GRID_TARIFFS[grid_states][:, None, None]
    )
    degradation_component = DEGRADATION_COSTS[None, :, None]
    depletion_component = np.where(
        next_battery_states == 0, DEPLETION_PENALTY, 0.0
    )[None, None, :]

    reward_tensor = np.broadcast_to(
        trade_component - degradation_component - depletion_component,
        (N_S, N_A, N_S),
    ).astype(np.float64, copy=True)

    if reward_tensor.shape != (N_S, N_A, N_S) or not np.all(np.isfinite(reward_tensor)):
        raise ValueError(
            f"Reward tensor must have shape {(N_S, N_A, N_S)} with finite entries."
        )

    return reward_tensor


def compute_expected_reward_matrix(
    transition_tensor: np.ndarray,
    reward_tensor: np.ndarray,
) -> np.ndarray:
    """Compute expected state-action rewards R(s, a) = sum_{s'} P(s' | s, a) R(s, a, s').

    Args:
        transition_tensor: 3D probability tensor ``P`` of shape ``(N_S, N_A, N_S)``.
        reward_tensor: 3D reward tensor ``R`` of shape ``(N_S, N_A, N_S)``.

    Returns:
        2D ``float64`` array of shape ``(N_S, N_A)`` containing ``R(s, a)``.

    Raises:
        ValueError: If input tensors do not match shape ``(N_S, N_A, N_S)``.
    """
    expected_shape = (N_S, N_A, N_S)
    if transition_tensor.shape != expected_shape or reward_tensor.shape != expected_shape:
        raise ValueError(
            f"Expected transition and reward tensors of shape {expected_shape}, "
            f"got {transition_tensor.shape} and {reward_tensor.shape}."
        )

    return np.einsum("san,san->sa", transition_tensor, reward_tensor, optimize=True)