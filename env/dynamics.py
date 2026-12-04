"""State-index mapping and Markov transition dynamics for the Microgrid MDP environment.

This module provides strict domain validation, bijective state-to-index encoding,
stochastic battery transition distributions, and construction of the full joint
transition tensor T[s, a, next_s] = P(s_{t+1} = next_s | s_t = s, a_t = a).
"""

from typing import Any

import numpy as np
from config.params import (
    ACTION_DELTAS,
    N_A,
    N_B,
    N_G,
    N_S,
    NOISE_PROBS,
    NOISE_VALUES,
    P_GRID,
)


# --- Domain Validation Helpers ---
# Enforce non-boolean integers (including NumPy integer scalars) within half-open
# bounds [0, upper_bound - 1]. Rejecting `bool` prevents `True`/`False` from passing
# `isinstance(..., int)` checks, and rejecting negatives prevents silent Python/NumPy
# negative-index wraparound.
def _is_valid_bounded_int(value: Any, upper_bound: int) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and 0 <= int(value) < upper_bound
    )


def _is_valid_grid_state(grid_state: Any) -> bool:
    return _is_valid_bounded_int(grid_state, N_G)


def _is_valid_battery_state(battery_state: Any) -> bool:
    return _is_valid_bounded_int(battery_state, N_B)


def _is_valid_state(state: Any) -> bool:
    if not isinstance(state, tuple) or len(state) != 2:
        return False
    battery_state, grid_state = state
    return _is_valid_battery_state(battery_state) and _is_valid_grid_state(grid_state)


def _is_valid_action(action: Any) -> bool:
    return _is_valid_bounded_int(action, N_A)


def _is_valid_state_index(index: Any) -> bool:
    return _is_valid_bounded_int(index, N_S)


# --- State-Index Bijection ---
# States (battery_state, grid_state) are flattened in row-major order
# (index = battery_state * N_G + grid_state), with battery level as the outer
# dimension and grid regime as the inner dimension, matching N_S = N_B * N_G.
def state_to_index(state: tuple[int, int]) -> int:
    """Encode a 2D discrete state (battery_state, grid_state) into a flat index.

    Args:
        state: Tuple ``(battery_state, grid_state)`` with ``0 <= battery_state < N_B``
            and ``0 <= grid_state < N_G``.

    Returns:
        Flat state index ``s = battery_state * N_G + grid_state`` in ``[0, N_S - 1]``.

    Raises:
        ValueError: If ``state`` is not a valid in-bounds integer pair.
    """
    if not _is_valid_state(state):
        raise ValueError(
            f"Invalid state {state!r} (type={type(state).__name__}). "
            f"Expected a (battery_state, grid_state) integer tuple with "
            f"0 <= battery_state < {N_B} and 0 <= grid_state < {N_G}."
        )
    battery_state, grid_state = state
    return int(battery_state) * N_G + int(grid_state)


def index_to_state(index: int) -> tuple[int, int]:
    """Decode a flat state index back into its (battery_state, grid_state) tuple.

    Args:
        index: Flat state index ``s`` in ``[0, N_S - 1]``.

    Returns:
        Tuple ``(battery_state, grid_state)`` computed via ``divmod(index, N_G)``.

    Raises:
        ValueError: If ``index`` is outside ``[0, N_S - 1]`` or not an integer.
    """
    if not _is_valid_state_index(index):
        raise ValueError(
            f"Invalid state index {index!r} (type={type(index).__name__}). "
            f"Expected an integer with 0 <= index < {N_S}."
        )
    battery_state, grid_state = divmod(int(index), N_G)
    return (battery_state, grid_state)


# --- Stochastic Battery Dynamics ---
# Battery evolution follows b_{t+1} = clip(b_t + delta(a_t) + noise_t, 0, N_B - 1),
# independent of the exogenous grid regime g_t.
def get_battery_transition_probs(state: tuple[int, int], action: int) -> np.ndarray:
    """Compute next-battery probability distribution P(b_{t+1} | b_t, a_t).

    Args:
        state: Current state tuple ``(battery_state, grid_state)``.
        action: Discrete action index ``a`` in ``[0, N_A - 1]``.

    Returns:
        1D ``float64`` array of shape ``(N_B,)`` summing to ``1.0``, where entry
        ``next_battery`` is ``P(b_{t+1} = next_battery | b_t = battery_state, a_t = action)``.

    Raises:
        ValueError: If ``state`` or ``action`` is outside valid domain bounds.
    """
    if not _is_valid_state(state):
        raise ValueError(
            f"Invalid state {state!r} (type={type(state).__name__}). "
            f"Expected a (battery_state, grid_state) integer tuple with "
            f"0 <= battery_state < {N_B} and 0 <= grid_state < {N_G}."
        )
    if not _is_valid_action(action):
        raise ValueError(
            f"Invalid action {action!r} (type={type(action).__name__}). "
            f"Expected an integer with 0 <= action < {N_A}."
        )

    battery_state, _ = state
    next_battery_probs = np.zeros(shape=(N_B,), dtype=np.float64)
    action_delta = int(ACTION_DELTAS[int(action)])

    # Accumulate (+=) rather than overwrite (=) because boundary clamping at 0
    # or N_B - 1 (or duplicate entries in NOISE_VALUES) can map multiple noise
    # outcomes onto the same next battery level.
    for noise, prob in zip(NOISE_VALUES, NOISE_PROBS):
        raw_next_battery = int(battery_state) + action_delta + int(noise)
        clipped_next_battery = min(max(raw_next_battery, 0), N_B - 1)
        next_battery_probs[clipped_next_battery] += float(prob)

    return next_battery_probs


# --- Joint MDP Transition Tensor ---
# Because battery noise and exogenous grid transitions are conditionally independent
# given (b_t, g_t, a_t), the joint transition probability factors cleanly as:
#   P(b_{t+1}, g_{t+1} | b_t, g_t, a_t) = P(b_{t+1} | b_t, a_t) * P_GRID[g_t, g_{t+1}].
def build_transition_tensor() -> np.ndarray:
    """Construct the full MDP transition tensor T of shape (N_S, N_A, N_S).

    Returns:
        3D ``float64`` array where ``T[s, a, next_s] = P(s_{t+1} = next_s | s_t = s, a_t = a)``.

    Raises:
        ValueError: If transition probabilities for any ``(s, a)`` pair fail to sum to ``1.0``.
    """
    transition_tensor = np.zeros(shape=(N_S, N_A, N_S), dtype=np.float64)

    for s in range(N_S):
        battery_state, grid_state = index_to_state(s)
        for a in range(N_A):
            next_battery_probs = get_battery_transition_probs(
                (battery_state, grid_state), a
            )
            for next_s in range(N_S):
                next_battery, next_grid = index_to_state(next_s)
                transition_tensor[s, a, next_s] = (
                    next_battery_probs[next_battery] * P_GRID[grid_state, next_grid]
                )

    # Fail fast if numerical drift or misconfigured parameters break stochasticity
    # across any (current_state, action) distribution.
    row_sums = np.sum(transition_tensor, axis=-1)
    if not np.allclose(row_sums, 1.0, atol=1e-8):
        max_deviation = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(
            f"Transition tensor rows must sum to 1.0 across next states "
            f"(max deviation: {max_deviation:.3e})."
        )

    return transition_tensor