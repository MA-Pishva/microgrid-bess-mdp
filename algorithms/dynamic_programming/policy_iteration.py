"""Policy Iteration solver for the Microgrid BESS Markov Decision Process."""

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from env.microgrid_env import MicrogridEnv

# Tie-stability margin preventing floating-point cycling between equal-value actions.
_POLICY_IMPROVEMENT_TOL: float = 1e-12


@dataclass(frozen=True)
class PolicyIterationResult:
    """Immutable container storing outputs and diagnostics from Policy Iteration."""

    V: np.ndarray
    Q: np.ndarray
    policy: np.ndarray
    iterations: int
    total_eval_sweeps: int
    converged: bool
    eval_residual_history: tuple[float, ...]
    elapsed_seconds: float
    eval_method: Literal["iterative", "exact"] = "iterative"
    eval_converged: bool = True
    termination_reason: str = "converged"
    policy_changes_history: tuple[int, ...] = ()
    value_history: tuple[np.ndarray, ...] = ()


# --- Input Validation Helpers ---
def _is_positive_int(value: Any) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and int(value) > 0
    )


def _is_valid_action_index(value: Any, n_actions: int) -> bool:
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and 0 <= int(value) < n_actions
    )


def _validate_and_resolve_initial_policy(
    initial_policy: np.ndarray | None,
    initial_action: int,
    n_states: int,
    n_actions: int,
) -> np.ndarray:
    """Validate and return a writable int64 copy of the starting deterministic policy."""
    if initial_policy is not None:
        policy_arr = np.asarray(initial_policy)
        if policy_arr.ndim != 1 or policy_arr.shape != (n_states,):
            raise ValueError(
                f"initial_policy must be a 1D array of shape ({n_states},), "
                f"got shape {policy_arr.shape}."
            )
        if policy_arr.dtype == np.bool_ or not np.issubdtype(
            policy_arr.dtype, np.integer
        ):
            raise ValueError(
                f"initial_policy must have a non-boolean integer dtype, "
                f"got dtype={policy_arr.dtype}."
            )
        if np.any(policy_arr < 0) or np.any(policy_arr >= n_actions):
            raise ValueError(
                f"initial_policy entries must lie in [0, {n_actions - 1}], "
                f"got min={int(np.min(policy_arr))}, max={int(np.max(policy_arr))}."
            )
        return policy_arr.astype(np.int64, copy=True)

    if not _is_valid_action_index(initial_action, n_actions):
        raise ValueError(
            f"initial_action must be a non-boolean integer in [0, {n_actions - 1}], "
            f"got {initial_action!r}."
        )
    return np.full(n_states, fill_value=int(initial_action), dtype=np.int64)


# --- Policy Evaluation Kernels ---
def _evaluate_policy_iterative(
    P: np.ndarray,
    R_sa: np.ndarray,
    policy: np.ndarray,
    V_init: np.ndarray,
    gamma: float,
    theta: float,
    max_sweeps: int,
) -> tuple[np.ndarray, int, float, bool]:
    """Iteratively evaluate V^pi for a fixed deterministic policy."""
    state_indices = np.arange(policy.shape[0])
    P_pi = P[state_indices, policy]  # shape: (N_S, N_S)
    R_pi = R_sa[state_indices, policy]  # shape: (N_S,)

    V = V_init.copy()
    final_delta = 0.0

    for sweep in range(1, max_sweeps + 1):
        V_next = R_pi + gamma * (P_pi @ V)
        final_delta = float(np.max(np.abs(V_next - V)))
        V = V_next
        if final_delta < theta:
            return V, sweep, final_delta, True

    return V, max_sweeps, final_delta, False


def _evaluate_policy_exact(
    P: np.ndarray,
    R_sa: np.ndarray,
    policy: np.ndarray,
    gamma: float,
    theta: float,
) -> tuple[np.ndarray, int, float, bool]:
    """Solve (I - gamma * P^pi) V^pi = R^pi directly via dense linear algebra.

    Because P^pi is row-stochastic and 0 <= gamma < 1, (I - gamma * P^pi) is
    strictly diagonally dominant and therefore guaranteed non-singular.
    """
    n_states = policy.shape[0]
    state_indices = np.arange(n_states)
    P_pi = P[state_indices, policy]  # shape: (N_S, N_S)
    R_pi = R_sa[state_indices, policy]  # shape: (N_S,)

    system_matrix = np.eye(n_states, dtype=np.float64) - gamma * P_pi
    V = np.linalg.solve(system_matrix, R_pi).astype(np.float64, copy=False)
    residual = float(np.max(np.abs((R_pi + gamma * (P_pi @ V)) - V)))
    eval_converged = bool(np.all(np.isfinite(V)) and residual <= max(theta, 1e-10))
    return V, 1, residual, eval_converged


def _evaluate_policy(
    P: np.ndarray,
    R_sa: np.ndarray,
    policy: np.ndarray,
    V_init: np.ndarray,
    gamma: float,
    theta: float,
    max_sweeps: int,
    eval_method: Literal["iterative", "exact"],
) -> tuple[np.ndarray, int, float, bool]:
    """Dispatch policy evaluation to either iterative sweeps or exact linear solve."""
    if eval_method == "exact":
        return _evaluate_policy_exact(
            P=P,
            R_sa=R_sa,
            policy=policy,
            gamma=gamma,
            theta=theta,
        )
    return _evaluate_policy_iterative(
        P=P,
        R_sa=R_sa,
        policy=policy,
        V_init=V_init,
        gamma=gamma,
        theta=theta,
        max_sweeps=max_sweeps,
    )


# --- Public Policy Iteration Solver ---
def solve_policy_iteration(
    env: MicrogridEnv,
    theta: float = 1e-10,
    max_iterations: int = 1_000,
    eval_max_sweeps: int = 10_000,
    initial_action: int = 2,
    eval_method: Literal["iterative", "exact"] = "iterative",
    initial_policy: np.ndarray | None = None,
) -> PolicyIterationResult:
    """Compute optimal policy pi* and value function V* via Howard Policy Iteration.

    Alternates between policy evaluation (computing V^pi via iterative Bellman
    expectation sweeps or exact linear solve) and greedy policy improvement until
    the policy stabilizes across all states.

    Guarantees mutual consistency of returned ``(V, Q, policy)`` even under
    premature termination:
      - If ``max_iterations`` is exhausted after improving ``policy``, a final
        synchronization evaluation of that updated ``policy`` is performed before
        computing ``Q = R_sa + gamma * (P @ V)``, while keeping ``converged=False``.
      - If iterative evaluation hits ``eval_max_sweeps`` without achieving
        ``final_delta < theta``, iteration halts immediately before modifying
        ``policy`` and reports ``converged=False`` and ``eval_converged=False``.

    Args:
        env: Initialized ``MicrogridEnv`` instance.
        theta: Strictly positive convergence threshold for iterative policy evaluation.
        max_iterations: Maximum outer policy-improvement iterations.
        eval_max_sweeps: Maximum Bellman expectation sweeps per iterative evaluation.
        initial_action: Default action index assigned to all states when
            ``initial_policy`` is ``None`` (defaults to ``2``, i.e., ``Hold (0)``).
        eval_method: Policy evaluation backend: ``"iterative"`` for Bellman expectation
            sweeps or ``"exact"`` for direct linear solve ``(I - gamma * P^pi) V = R^pi``.
        initial_policy: Optional 1D integer array of shape ``(env.n_states,)`` giving
            a custom starting deterministic policy. Overrides ``initial_action``.

    Returns:
        ``PolicyIterationResult`` containing mutually consistent ``V``, ``Q``, and
        ``policy``, along with iteration counts, convergence flags, termination status,
        per-iteration state-action change counts, and value snapshots.

    Raises:
        ValueError: If thresholds, iteration bounds, discount factor, ``eval_method``,
            ``initial_action``, or ``initial_policy`` are invalid.
    """
    if isinstance(theta, bool) or not np.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"theta must be a finite positive float, got {theta!r}.")
    if not _is_positive_int(max_iterations) or not _is_positive_int(eval_max_sweeps):
        raise ValueError(
            "max_iterations and eval_max_sweeps must be positive non-boolean integers."
        )
    if eval_method not in ("iterative", "exact"):
        raise ValueError(
            f"eval_method must be 'iterative' or 'exact', got {eval_method!r}."
        )

    gamma = float(env.gamma)
    if not np.isfinite(gamma) or not (0.0 <= gamma < 1.0):
        raise ValueError(
            f"env.gamma must lie in [0.0, 1.0) for Policy Iteration, got {gamma!r}."
        )

    n_states = env.n_states
    n_actions = env.n_actions
    policy = _validate_and_resolve_initial_policy(
        initial_policy=initial_policy,
        initial_action=initial_action,
        n_states=n_states,
        n_actions=n_actions,
    )

    start_time = time.perf_counter()

    P = env.P
    R_sa = env.expected_rewards
    state_indices = np.arange(n_states)

    V = np.zeros(n_states, dtype=np.float64)
    total_eval_sweeps = 0
    eval_residuals: list[float] = []
    policy_changes: list[int] = []
    value_history: list[np.ndarray] = []

    converged = False
    eval_converged = True
    termination_reason = "running"
    outer_iterations = 0

    for iteration in range(1, int(max_iterations) + 1):
        outer_iterations = iteration

        # 1. Policy Evaluation
        V, sweeps, residual, step_eval_converged = _evaluate_policy(
            P=P,
            R_sa=R_sa,
            policy=policy,
            V_init=V,
            gamma=gamma,
            theta=float(theta),
            max_sweeps=int(eval_max_sweeps),
            eval_method=eval_method,
        )
        total_eval_sweeps += sweeps
        eval_residuals.append(residual)
        value_history.append(V.copy())

        if not step_eval_converged:
            eval_converged = False
            converged = False
            termination_reason = "eval_max_sweeps_reached"
            break

        # 2. Policy Improvement (with tie-stability guard against floating-point cycling)
        Q = R_sa + gamma * (P @ V)
        candidate_policy = np.argmax(Q, axis=1).astype(np.int64)

        current_q = Q[state_indices, policy]
        best_q = Q[state_indices, candidate_policy]
        strictly_better = (best_q - current_q) > _POLICY_IMPROVEMENT_TOL
        improved_policy = np.where(strictly_better, candidate_policy, policy)

        n_changed = int(np.sum(improved_policy != policy))
        policy_changes.append(n_changed)

        if n_changed == 0:
            converged = True
            termination_reason = "converged"
            break

        policy = improved_policy

    # Synchronize V and Q with the final updated policy when max_iterations is exhausted
    if not converged and termination_reason == "running":
        termination_reason = "max_iterations_reached"
        V, sweeps, residual, step_eval_converged = _evaluate_policy(
            P=P,
            R_sa=R_sa,
            policy=policy,
            V_init=V,
            gamma=gamma,
            theta=float(theta),
            max_sweeps=int(eval_max_sweeps),
            eval_method=eval_method,
        )
        total_eval_sweeps += sweeps
        eval_residuals.append(residual)
        value_history.append(V.copy())
        if not step_eval_converged:
            eval_converged = False

    Q_final = R_sa + gamma * (P @ V)
    elapsed = time.perf_counter() - start_time

    return PolicyIterationResult(
        V=V,
        Q=Q_final,
        policy=policy,
        iterations=outer_iterations,
        total_eval_sweeps=total_eval_sweeps,
        converged=converged,
        eval_residual_history=tuple(eval_residuals),
        elapsed_seconds=elapsed,
        eval_method=eval_method,
        eval_converged=eval_converged,
        termination_reason=termination_reason,
        policy_changes_history=tuple(policy_changes),
        value_history=tuple(value_history),
    )