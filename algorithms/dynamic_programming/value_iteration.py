"""Value Iteration solver for the Microgrid BESS Markov Decision Process."""

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from env.microgrid_env import MicrogridEnv


@dataclass(frozen=True)
class ValueIterationResult:
    """Immutable container storing outputs and diagnostics from Value Iteration."""

    V: np.ndarray
    Q: np.ndarray
    policy: np.ndarray
    iterations: int
    converged: bool
    delta_history: tuple[float, ...]
    elapsed_seconds: float
    bellman_residual: float = 0.0
    termination_reason: str = "converged"
    policy_history: tuple[np.ndarray, ...] = ()


# --- Input Validation Helpers ---
def _is_positive_int(value: Any) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and int(value) > 0
    )


# --- Public Value Iteration Solver ---
def solve_value_iteration(
    env: MicrogridEnv,
    theta: float = 1e-10,
    max_iterations: int = 10_000,
    track_policy_history: bool = False,
) -> ValueIterationResult:
    """Compute optimal state values V*, action values Q*, and optimal policy pi*.

    Iteratively applies the Bellman optimality backup:
        Q_{k}(s, a) = R(s, a) + gamma * sum_{s'} P(s' | s, a) V_{k-1}(s')
        V_{k}(s)    = max_a Q_{k}(s, a)

    until ``delta_k = sup_s |V_{k}(s) - V_{k-1}(s)| < theta`` or ``max_iterations``
    is exhausted.

    Consistency & residual semantics:
      - ``Q`` is always computed as the exact 1-step Bellman lookahead from the
        returned ``V``: ``Q = R_sa + gamma * (P @ V)``.
      - ``policy`` is always strictly greedy with respect to ``Q`` using
        deterministic lowest-index tie-breaking via ``np.argmax(Q, axis=1)``.
      - ``delta_history[-1]`` records the final iterate step size
        ``||V_K - V_{K-1}||_inf``, while ``bellman_residual`` records the exact
        Bellman optimality residual of the returned ``V``:
        ``||max_a Q(., a) - V||_inf <= gamma * delta_history[-1]``.
      - If ``max_iterations`` is reached without ``delta < theta``, returned
        ``(V, Q, policy)`` are approximate and flagged via ``converged=False``
        and ``termination_reason="max_iterations_reached"``.

    Args:
        env: Initialized ``MicrogridEnv`` instance exposing ``P``, ``expected_rewards``,
            and ``gamma``.
        theta: Strictly positive Bellman residual convergence threshold.
        max_iterations: Maximum allowed Bellman backup sweeps.
        track_policy_history: If ``True``, record the greedy policy ``pi_k`` extracted
            at every Bellman backup iteration ``k = 1..K`` in ``policy_history`` for
            Policy Discovery analysis. Defaults to ``False`` to avoid overhead during
            timed benchmarks.

    Returns:
        ``ValueIterationResult`` containing ``V``, ``Q``, ``policy``, iteration count,
        convergence flag, residual history, Bellman residual of returned ``V``,
        termination status, optional per-iteration greedy policy history, and runtime.

    Raises:
        ValueError: If ``theta``, ``max_iterations``, or ``env.gamma`` are invalid.
        TypeError: If ``track_policy_history`` is not a boolean.
    """
    if isinstance(theta, bool) or not np.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"theta must be a finite positive float, got {theta!r}.")
    if not _is_positive_int(max_iterations):
        raise ValueError(
            f"max_iterations must be a positive non-boolean integer, "
            f"got {max_iterations!r}."
        )
    if not isinstance(track_policy_history, bool):
        raise TypeError(
            f"track_policy_history must be a bool, got {track_policy_history!r}."
        )

    gamma = float(env.gamma)
    if not np.isfinite(gamma) or not (0.0 <= gamma < 1.0):
        raise ValueError(
            f"env.gamma must lie in [0.0, 1.0) for Value Iteration, got {gamma!r}."
        )

    start_time = time.perf_counter()

    P = env.P  # shape: (N_S, N_A, N_S)
    R_sa = env.expected_rewards  # shape: (N_S, N_A)

    V = np.zeros(env.n_states, dtype=np.float64)
    delta_history: list[float] = []
    policy_history: list[np.ndarray] = []
    converged = False

    for _ in range(1, int(max_iterations) + 1):
        # P @ V computes expected next-state values of shape (N_S, N_A) via BLAS gemv
        Q = R_sa + gamma * (P @ V)
        if track_policy_history:
            policy_history.append(np.argmax(Q, axis=1).astype(np.int64))

        V_next = np.max(Q, axis=1)
        delta = float(np.max(np.abs(V_next - V)))
        delta_history.append(delta)
        V = V_next

        if delta < theta:
            converged = True
            break

    termination_reason = "converged" if converged else "max_iterations_reached"

    # Recompute exact 1-step lookahead Q from final V and extract greedy deterministic policy
    Q_final = R_sa + gamma * (P @ V)
    greedy_policy = np.argmax(Q_final, axis=1).astype(np.int64)
    bellman_residual = float(np.max(np.abs(np.max(Q_final, axis=1) - V)))

    elapsed = time.perf_counter() - start_time

    return ValueIterationResult(
        V=V,
        Q=Q_final,
        policy=greedy_policy,
        iterations=len(delta_history),
        converged=converged,
        delta_history=tuple(delta_history),
        elapsed_seconds=elapsed,
        bellman_residual=bellman_residual,
        termination_reason=termination_reason,
        policy_history=tuple(policy_history),
    )
