"""Unified Markov Decision Process environment for the Microgrid BESS problem.

This module exposes ``MicrogridEnv``, providing both:
  1. Model-based access to immutable transition tensor ``P``, reward tensor ``R``,
     and expected reward matrix ``expected_rewards`` for Dynamic Programming.
  2. Model-free interaction via ``reset()`` and ``step(action)`` for Temporal
     Difference and Reinforcement Learning agents.
"""

from typing import Any

import numpy as np
from config.params import (
    ACTION_LABELS,
    BATTERY_LABELS,
    GAMMA,
    GRID_LABELS,
    N_A,
    N_B,
    N_G,
    N_S,
)

from env.dynamics import (
    build_transition_tensor,
    index_to_state,
    state_to_index,
)
from env.rewards import (
    build_reward_tensor,
    compute_expected_reward_matrix,
)


def _is_valid_bounded_int(value: Any, upper_bound: int) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and 0 <= int(value) < upper_bound
    )


class MicrogridEnv:
    """Discrete-time stochastic environment for smart microgrid battery control.

    Attributes:
        n_states: Total number of discrete states ``N_S = N_B * N_G`` (20).
        n_actions: Total number of discrete charge/discharge actions ``N_A`` (5).
        gamma: Discount factor ``GAMMA`` in ``(0, 1)``.
    """

    def __init__(
        self,
        seed: int | None = None,
        max_steps: int | None = None,
    ) -> None:
        """Initialize the Microgrid MDP environment and precompute immutable tensors.

        Args:
            seed: Optional random seed for reproducible initial-state and transition sampling.
            max_steps: Optional episode horizon; when reached, ``step()`` sets
                ``truncated=True``. Keep ``None`` for continuing infinite-horizon tasks.

        Raises:
            ValueError: If ``max_steps`` is provided and is not a positive integer.
        """
        if max_steps is not None and (
            not isinstance(max_steps, (int, np.integer))
            or isinstance(max_steps, bool)
            or int(max_steps) <= 0
        ):
            raise ValueError(
                f"max_steps must be a positive integer or None, got {max_steps!r}."
            )

        self.n_states: int = N_S
        self.n_actions: int = N_A
        self.gamma: float = GAMMA
        self._max_steps: int | None = int(max_steps) if max_steps is not None else None

        self._P: np.ndarray = build_transition_tensor()
        self._R: np.ndarray = build_reward_tensor()
        self._R_sa: np.ndarray = compute_expected_reward_matrix(self._P, self._R)

        # Lock MDP tensors in place so downstream solvers cannot mutate model dynamics.
        self._P.setflags(write=False)
        self._R.setflags(write=False)
        self._R_sa.setflags(write=False)

        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._state: int | None = None
        self._step_count: int = 0

    @property
    def P(self) -> np.ndarray:
        """Read-only transition probability tensor of shape ``(N_S, N_A, N_S)``."""
        return self._P

    @property
    def R(self) -> np.ndarray:
        """Read-only transition reward tensor of shape ``(N_S, N_A, N_S)``."""
        return self._R

    @property
    def expected_rewards(self) -> np.ndarray:
        """Read-only expected reward matrix ``R(s, a)`` of shape ``(N_S, N_A)``."""
        return self._R_sa

    @property
    def state(self) -> int | None:
        """Current flat state index in ``[0, N_S - 1]``, or ``None`` before ``reset()``."""
        return self._state

    @property
    def state_tuple(self) -> tuple[int, int] | None:
        """Current state decoded as ``(battery_state, grid_state)``, or ``None``."""
        if self._state is None:
            return None
        return index_to_state(self._state)

    @property
    def step_count(self) -> int:
        """Number of steps taken since the most recent ``reset()`` call."""
        return self._step_count

    @property
    def max_steps(self) -> int | None:
        """Optional episode step limit triggering truncation."""
        return self._max_steps

    def encode_state(self, state: tuple[int, int]) -> int:
        """Encode ``(battery_state, grid_state)`` into flat state index ``s``."""
        return state_to_index(state)

    def decode_state(self, index: int) -> tuple[int, int]:
        """Decode flat state index ``s`` into ``(battery_state, grid_state)``."""
        return index_to_state(index)

    def sample_action(self) -> int:
        """Sample a uniformly random valid action index in ``[0, N_A - 1]``."""
        return int(self._rng.integers(0, self.n_actions))

    def _normalize_start_state(self, start_state: tuple[int, int] | int) -> int:
        if _is_valid_bounded_int(start_state, self.n_states):
            return int(start_state)
        if isinstance(start_state, tuple) and len(start_state) == 2:
            battery_state, grid_state = start_state
            if _is_valid_bounded_int(battery_state, N_B) and _is_valid_bounded_int(
                grid_state, N_G
            ):
                return state_to_index((int(battery_state), int(grid_state)))
        raise ValueError(
            f"Invalid start_state {start_state!r} (type={type(start_state).__name__}). "
            f"Expected an integer index in [0, {self.n_states - 1}] or a valid "
            f"(battery_state, grid_state) tuple."
        )

    def reset(
        self,
        seed: int | None = None,
        start_state: tuple[int, int] | int | None = None,
    ) -> int:
        """Reset the environment to an initial state and return its flat state index.

        Args:
            seed: Optional new random seed; when provided, re-initializes the internal RNG.
            start_state: Optional explicit initial state as flat index ``s`` or
                ``(battery_state, grid_state)`` tuple. When ``None``, samples uniformly
                across all ``N_S`` states.

        Returns:
            Initial flat state index ``s_0`` in ``[0, N_S - 1]``.

        Raises:
            ValueError: If ``start_state`` is outside valid domain bounds.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if start_state is None:
            self._state = int(self._rng.integers(0, self.n_states))
        else:
            self._state = self._normalize_start_state(start_state)

        self._step_count = 0
        return self._state

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Advance the environment by one time step under ``action``.

        Args:
            action: Discrete action index in ``[0, N_A - 1]``.

        Returns:
            Tuple ``(next_state, reward, terminated, truncated, info)`` following the
            standard Gymnasium step convention.

        Raises:
            RuntimeError: If ``step()`` is called before ``reset()``.
            ValueError: If ``action`` is not an integer within ``[0, N_A - 1]``.
        """
        if self._state is None:
            raise RuntimeError(
                "Environment state is uninitialized. Call reset() before calling step()."
            )

        if not _is_valid_bounded_int(action, self.n_actions):
            raise ValueError(
                f"Invalid action {action!r} (type={type(action).__name__}). "
                f"Expected an integer with 0 <= action < {self.n_actions}."
            )

        prev_state = self._state
        action_idx = int(action)

        transition_probs = self._P[prev_state, action_idx]
        next_state = int(self._rng.choice(self.n_states, p=transition_probs))
        reward = float(self._R[prev_state, action_idx, next_state])

        self._state = next_state
        self._step_count += 1

        # The Microgrid BESS is formulated as a continuing task without terminal absorbing
        # states; episode termination only occurs via step-limit truncation when configured.
        terminated = False
        truncated = bool(
            self._max_steps is not None and self._step_count >= self._max_steps
        )

        prev_battery, prev_grid = index_to_state(prev_state)
        next_battery, next_grid = index_to_state(next_state)

        info: dict[str, Any] = {
            "prev_state": prev_state,
            "prev_state_tuple": (prev_battery, prev_grid),
            "next_state_tuple": (next_battery, next_grid),
            "action_label": ACTION_LABELS[action_idx],
            "battery_label": BATTERY_LABELS[next_battery],
            "grid_label": GRID_LABELS[next_grid],
            "depleted": next_battery == 0,
            "step_count": self._step_count,
        }

        return next_state, reward, terminated, truncated, info

    def __repr__(self) -> str:
        return (
            f"MicrogridEnv(n_states={self.n_states}, n_actions={self.n_actions}, "
            f"gamma={self.gamma}, state={self._state}, max_steps={self._max_steps})"
        )