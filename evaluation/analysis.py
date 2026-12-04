"""Extended Dynamic Programming diagnostics, CRN rollouts, and sensitivity analyses.

This module provides deterministic, model-consistent analysis routines for:
  1. Common Random Numbers (CRN) multi-policy trajectory rollouts.
  2. Policy Iteration initial-policy sensitivity and convergence invariance.
  3. Value Iteration Policy Discovery curves and tolerance stopping markers.
  4. Optimal action-value margin (Q-advantage) computation across the 5x4 grid.
  5. Discount factor (gamma) sensitivity sweeps without mutating config/params.py.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from algorithms.dynamic_programming import (
    solve_policy_iteration,
    solve_value_iteration,
)
from config.params import (
    ACTION_DELTAS,
    GRID_TARIFFS,
    N_A,
    N_B,
    N_G,
    N_S,
    NOISE_PROBS,
    NOISE_VALUES,
    P_GRID,
)
from env.dynamics import index_to_state, state_to_index
from env.microgrid_env import MicrogridEnv

from evaluation.compare import build_baseline_policies, evaluate_policy_monte_carlo

# Default controller subset highlighted in the CRN trajectory comparison plot.
_CRN_DEFAULT_POLICY_NAMES: tuple[str, ...] = (
    "Optimal DP (π*)",
    "Myopic Greedy (γ=0)",
    "Rule-Based Heuristic",
)


# --- Immutable Analysis Result Containers ---
@dataclass(frozen=True)
class PolicyTrajectory:
    """Single-policy trajectory recorded under shared CRN stochastic realizations."""

    policy_name: str
    battery_levels: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    cumulative_discounted_returns: np.ndarray
    depleted_steps: np.ndarray
    depletion_count: int
    total_discounted_return: float


@dataclass(frozen=True)
class CRNTrajectoryComparison:
    """Coupled multi-policy rollout sharing exogenous grid regimes and battery noise."""

    horizon: int
    seed: int
    start_state: tuple[int, int]
    gamma: float
    grid_regimes: np.ndarray
    grid_tariffs: np.ndarray
    battery_noise: np.ndarray
    trajectories: tuple[PolicyTrajectory, ...]


@dataclass(frozen=True)
class PIInitSensitivityRun:
    """Policy Iteration convergence trace from a single starting policy."""

    label: str
    initial_policy: np.ndarray
    outer_iterations: int
    total_eval_sweeps: int
    converged: bool
    matches_optimal_policy: bool
    policy_changes_history: tuple[int, ...]
    value_error_history: tuple[float, ...]


@dataclass(frozen=True)
class PIInitSensitivityReport:
    """Summary of PI convergence invariance across diverse starting policies."""

    reference_V: np.ndarray
    reference_policy: np.ndarray
    eval_method: Literal["iterative", "exact"]
    runs: tuple[PIInitSensitivityRun, ...]
    all_converged_to_unique_optimum: bool


@dataclass(frozen=True)
class ToleranceStoppingMarker:
    """Exact Value Iteration stopping point for a given Bellman residual tolerance."""

    theta: float
    iteration: int
    delta: float


@dataclass(frozen=True)
class VIPolicyDiscoveryReport:
    """Per-iteration Hamming distance and Bellman residual trajectory for Value Iteration."""

    iterations: np.ndarray
    delta_history: tuple[float, ...]
    hamming_distances: tuple[int, ...]
    discovery_iteration: int
    converged: bool
    final_policy: np.ndarray
    tolerance_markers: tuple[ToleranceStoppingMarker, ...]


@dataclass(frozen=True)
class QAdvantageReport:
    """Optimal action-value gap delta_Q*(s) = Q*(s, a*_1) - Q*(s, a*_2) across states."""

    margins: np.ndarray
    margin_grid: np.ndarray
    best_actions: np.ndarray
    second_best_actions: np.ndarray
    min_margin: float
    max_margin: float
    mean_margin: float


@dataclass(frozen=True)
class GammaSensitivityRow:
    """Optimal policy action composition and depletion risk at discount factor gamma."""

    gamma: float
    optimal_policy: np.ndarray
    analytical_mean_value: float
    charge_share_pct: float
    hold_share_pct: float
    discharge_share_pct: float
    analytical_depletion_rate_pct: float
    mc_depletion_rate_pct: float
    mc_mean_step_reward: float


@dataclass(frozen=True)
class GammaSensitivityReport:
    """Container for discount-factor sensitivity sweep results."""

    rows: tuple[GammaSensitivityRow, ...]
    horizon: int
    n_episodes: int


@dataclass(frozen=True)
class ExtendedAnalysisBundle:
    """Aggregated container bundling all extended diagnostic and sensitivity outputs."""

    crn_trajectories: CRNTrajectoryComparison
    pi_sensitivity: PIInitSensitivityReport
    vi_policy_discovery: VIPolicyDiscoveryReport
    q_advantage: QAdvantageReport
    gamma_sensitivity: GammaSensitivityReport


# --- Common Random Numbers (CRN) Trajectory Rollout Comparison ---
def _resolve_start_state_tuple(start_state: tuple[int, int] | int) -> tuple[int, int]:
    """Normalize a flat index or (battery, grid) tuple into a validated tuple."""
    if isinstance(start_state, (int, np.integer)) and not isinstance(start_state, bool):
        return index_to_state(int(start_state))
    if isinstance(start_state, tuple) and len(start_state) == 2:
        flat_idx = state_to_index((int(start_state[0]), int(start_state[1])))
        return index_to_state(flat_idx)
    raise ValueError(
        f"Invalid start_state {start_state!r}. Expected a valid flat index "
        f"or (battery_state, grid_state) tuple."
    )


def simulate_crn_trajectories(
    env: MicrogridEnv,
    optimal_policy: np.ndarray,
    horizon: int = 40,
    start_state: tuple[int, int] | int = (2, 1),
    seed: int = 2026,
    policies: dict[str, np.ndarray] | None = None,
) -> CRNTrajectoryComparison:
    """Simulate coupled multi-policy rollouts using Common Random Numbers (CRN).

    Samples one exogenous grid-regime trajectory from ``P_GRID`` and one battery
    noise sequence from ``(NOISE_VALUES, NOISE_PROBS)``, then evaluates each
    deterministic policy along those identical realizations.

    Args:
        env: Initialized ``MicrogridEnv`` instance supplying ``R`` and ``gamma``.
        optimal_policy: Optimal deterministic policy array of shape ``(N_S,)``.
        horizon: Number of control steps to simulate (defaults to ``40``).
        start_state: Initial ``(battery_state, grid_state)`` tuple or flat index
            (defaults to ``(2, 1)``, i.e., 50% SoC in Off-Peak regime).
        seed: Random seed controlling the shared CRN exogenous realizations.
        policies: Optional explicit mapping ``{policy_name: deterministic_policy}``.
            When ``None``, compares ``Optimal DP (π*)``, ``Myopic Greedy (γ=0)``,
            and ``Rule-Based Heuristic``.

    Returns:
        ``CRNTrajectoryComparison`` containing shared exogenous paths and per-policy
        battery SoC, action, reward, depletion, and discounted return trajectories.

    Raises:
        ValueError: If ``horizon <= 0``, ``start_state`` is out of bounds, or any
            provided policy is not a valid 1D deterministic array of shape ``(N_S,)``.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}.")

    init_battery, init_grid = _resolve_start_state_tuple(start_state)
    steps = int(horizon)
    gamma = float(env.gamma)

    if policies is None:
        all_baselines = build_baseline_policies(env, optimal_policy)
        selected_policies = {
            name: all_baselines[name] for name in _CRN_DEFAULT_POLICY_NAMES
        }
    else:
        if len(policies) == 0:
            raise ValueError("policies mapping must contain at least one policy.")
        selected_policies = policies

    # Pre-sample shared exogenous grid regimes g_0..g_T and battery noise eps_0..eps_{T-1}
    rng = np.random.default_rng(seed)
    grid_regimes = np.empty(steps + 1, dtype=np.int64)
    grid_regimes[0] = init_grid
    for t in range(steps):
        grid_regimes[t + 1] = int(rng.choice(N_G, p=P_GRID[grid_regimes[t]]))

    battery_noise = rng.choice(NOISE_VALUES, size=steps, p=NOISE_PROBS).astype(np.int64)
    grid_tariffs = GRID_TARIFFS[grid_regimes].astype(np.float64, copy=True)

    trajectories: list[PolicyTrajectory] = []
    for name, policy in selected_policies.items():
        pol_arr = np.asarray(policy)
        if pol_arr.ndim != 1 or pol_arr.shape != (N_S,):
            raise ValueError(
                f"CRN rollout requires 1D deterministic policies of shape ({N_S},), "
                f"got shape {pol_arr.shape} for {name!r}."
            )
        pol_int = pol_arr.astype(np.int64, copy=False)

        battery_levels = np.empty(steps + 1, dtype=np.int64)
        actions = np.empty(steps, dtype=np.int64)
        rewards = np.empty(steps, dtype=np.float64)
        cumulative_returns = np.empty(steps, dtype=np.float64)
        depleted_steps = np.empty(steps, dtype=np.bool_)

        battery_levels[0] = init_battery
        discount = 1.0
        running_return = 0.0

        for t in range(steps):
            curr_b = int(battery_levels[t])
            curr_g = int(grid_regimes[t])
            curr_s = state_to_index((curr_b, curr_g))

            action = int(pol_int[curr_s])
            raw_next_b = curr_b + int(ACTION_DELTAS[action]) + int(battery_noise[t])
            next_b = min(max(raw_next_b, 0), N_B - 1)
            next_g = int(grid_regimes[t + 1])
            next_s = state_to_index((next_b, next_g))

            step_reward = float(env.R[curr_s, action, next_s])
            running_return += discount * step_reward

            actions[t] = action
            battery_levels[t + 1] = next_b
            rewards[t] = step_reward
            cumulative_returns[t] = running_return
            depleted_steps[t] = next_b == 0
            discount *= gamma

        trajectories.append(
            PolicyTrajectory(
                policy_name=name,
                battery_levels=battery_levels,
                actions=actions,
                rewards=rewards,
                cumulative_discounted_returns=cumulative_returns,
                depleted_steps=depleted_steps,
                depletion_count=int(np.sum(depleted_steps)),
                total_discounted_return=float(running_return),
            )
        )

    return CRNTrajectoryComparison(
        horizon=steps,
        seed=seed,
        start_state=(init_battery, init_grid),
        gamma=gamma,
        grid_regimes=grid_regimes,
        grid_tariffs=grid_tariffs,
        battery_noise=battery_noise,
        trajectories=tuple(trajectories),
    )


# --- Policy Iteration Initial Policy Sensitivity ---
def analyze_pi_initial_policy_sensitivity(
    env: MicrogridEnv,
    theta: float = 1e-10,
    eval_method: Literal["iterative", "exact"] = "exact",
    n_random_policies: int = 5,
    seed: int = 2026,
) -> PIInitSensitivityReport:
    """Test Policy Iteration convergence from structured and random initial policies.

    Evaluates starting from all ``Charge +2``, all ``Hold (0)``, all
    ``Discharge -2``, and ``n_random_policies`` seeded random policies, recording
    per-outer-iteration state-action changes and ``||V^(k) - V*||_inf``.

    Args:
        env: Initialized ``MicrogridEnv`` instance.
        theta: Strictly positive policy evaluation tolerance.
        eval_method: Evaluation backend passed to ``solve_policy_iteration``.
        n_random_policies: Number of seeded random initial policies to evaluate.
        seed: Random seed generating reproducible random starting policies.

    Returns:
        ``PIInitSensitivityReport`` containing per-run convergence histories and
        an invariance flag confirming unique convergence to ``pi*``.

    Raises:
        ValueError: If ``n_random_policies < 0``.
        RuntimeError: If the reference exact-PI solve fails to converge.
    """
    if isinstance(n_random_policies, bool) or n_random_policies < 0:
        raise ValueError(
            f"n_random_policies must be a non-negative integer, got {n_random_policies!r}."
        )

    ref = solve_policy_iteration(env, theta=theta, eval_method="exact")
    if not (ref.converged and ref.eval_converged):
        raise RuntimeError(
            f"Reference Exact PI solve failed to converge: {ref.termination_reason!r}."
        )

    rng = np.random.default_rng(seed)
    starting_specs: list[tuple[str, np.ndarray]] = [
        ("All Charge +2", np.full(env.n_states, 0, dtype=np.int64)),
        ("All Hold (0)", np.full(env.n_states, 2, dtype=np.int64)),
        ("All Discharge -2", np.full(env.n_states, 4, dtype=np.int64)),
    ]
    for idx in range(1, n_random_policies + 1):
        rand_policy = rng.integers(
            0, env.n_actions, size=env.n_states, dtype=np.int64
        )
        starting_specs.append((f"Random Init #{idx}", rand_policy))

    runs: list[PIInitSensitivityRun] = []
    for label, init_policy in starting_specs:
        res = solve_policy_iteration(
            env,
            theta=theta,
            eval_method=eval_method,
            initial_policy=init_policy,
        )
        value_errors = tuple(
            float(np.max(np.abs(v_k - ref.V))) for v_k in res.value_history
        )
        matches_opt = bool(
            res.converged
            and res.eval_converged
            and np.array_equal(res.policy, ref.policy)
        )
        runs.append(
            PIInitSensitivityRun(
                label=label,
                initial_policy=init_policy.copy(),
                outer_iterations=res.iterations,
                total_eval_sweeps=res.total_eval_sweeps,
                converged=bool(res.converged and res.eval_converged),
                matches_optimal_policy=matches_opt,
                policy_changes_history=res.policy_changes_history,
                value_error_history=value_errors,
            )
        )

    all_unique = all(run.matches_optimal_policy for run in runs)
    return PIInitSensitivityReport(
        reference_V=ref.V,
        reference_policy=ref.policy,
        eval_method=eval_method,
        runs=tuple(runs),
        all_converged_to_unique_optimum=all_unique,
    )


# --- Value Iteration Policy Discovery Curve ---
def analyze_vi_policy_discovery(
    env: MicrogridEnv,
    tolerances: tuple[float, ...] = (1e-3, 1e-5, 1e-7, 1e-9, 1e-11),
) -> VIPolicyDiscoveryReport:
    """Compute per-iteration VI policy Hamming distance and tolerance markers.

    Runs Value Iteration with ``track_policy_history=True`` down to
    ``min(tolerances)`` and compares every greedy iterate ``pi_k`` against the
    exact optimal policy ``pi*``.

    Args:
        env: Initialized ``MicrogridEnv`` instance.
        tolerances: Sequence of convergence thresholds ``theta`` for which exact
            stopping iterations are extracted.

    Returns:
        ``VIPolicyDiscoveryReport`` storing iteration indices, Bellman residuals,
        Hamming distances ``sum_s I[pi_k(s) != pi*(s)]``, earliest permanent
        discovery iteration, and per-tolerance stopping markers.

    Raises:
        ValueError: If ``tolerances`` is empty or contains non-positive values.
        RuntimeError: If Value Iteration or reference exact PI fails to converge.
    """
    if len(tolerances) == 0 or any(
        isinstance(t, bool) or not np.isfinite(t) or t <= 0.0 for t in tolerances
    ):
        raise ValueError(
            f"tolerances must be a non-empty tuple of positive floats, got {tolerances!r}."
        )

    min_theta = float(min(tolerances))
    ref = solve_policy_iteration(env, theta=min_theta, eval_method="exact")
    if not (ref.converged and ref.eval_converged):
        raise RuntimeError(
            f"Reference Exact PI failed to converge: {ref.termination_reason!r}."
        )

    vi_res = solve_value_iteration(
        env, theta=min_theta, track_policy_history=True
    )
    if not vi_res.converged:
        raise RuntimeError(
            f"Value Iteration failed to converge at theta={min_theta:.1e} "
            f"(reason={vi_res.termination_reason!r})."
        )

    pi_star = ref.policy
    hamming_distances = tuple(
        int(np.sum(pi_k != pi_star)) for pi_k in vi_res.policy_history
    )

    # Identify earliest 1-indexed iteration after which pi_k == pi* permanently
    discovery_iteration = vi_res.iterations
    if hamming_distances and hamming_distances[-1] == 0:
        idx = len(hamming_distances) - 1
        while idx > 0 and hamming_distances[idx - 1] == 0:
            idx -= 1
        discovery_iteration = idx + 1

    markers: list[ToleranceStoppingMarker] = []
    for tol in sorted(tolerances, reverse=True):
        stop_idx = next(
            i for i, delta in enumerate(vi_res.delta_history) if delta < tol
        )
        markers.append(
            ToleranceStoppingMarker(
                theta=float(tol),
                iteration=stop_idx + 1,
                delta=float(vi_res.delta_history[stop_idx]),
            )
        )

    return VIPolicyDiscoveryReport(
        iterations=np.arange(1, vi_res.iterations + 1, dtype=np.int64),
        delta_history=vi_res.delta_history,
        hamming_distances=hamming_distances,
        discovery_iteration=discovery_iteration,
        converged=vi_res.converged,
        final_policy=vi_res.policy,
        tolerance_markers=tuple(markers),
    )


# --- Action-Value Margin (Q-Advantage) Analysis ---
def compute_q_advantage_margins(Q: np.ndarray) -> QAdvantageReport:
    """Compute optimal action-value margins delta_Q*(s) = Q*(s, a*_1) - Q*(s, a*_2).

    Uses stable descending sorting so ties resolve in lowest action-index order,
    matching ``np.argmax(Q, axis=1)``.

    Args:
        Q: Optimal action-value matrix of shape ``(N_S, N_A)``.

    Returns:
        ``QAdvantageReport`` containing flat margins, reshaped ``(N_B, N_G)``
        margin grid, best and second-best action indices, and summary statistics.

    Raises:
        ValueError: If ``Q`` does not have shape ``(N_S, N_A)`` or has non-finite values.
    """
    q_arr = np.asarray(Q, dtype=np.float64)
    if q_arr.shape != (N_S, N_A) or not np.all(np.isfinite(q_arr)):
        raise ValueError(
            f"Q must be a finite array of shape {(N_S, N_A)}, got shape {q_arr.shape}."
        )

    state_idx = np.arange(N_S)
    sorted_indices = np.argsort(-q_arr, axis=1, kind="stable")
    best_actions = sorted_indices[:, 0].astype(np.int64)
    second_best_actions = sorted_indices[:, 1].astype(np.int64)

    margins = np.maximum(
        q_arr[state_idx, best_actions] - q_arr[state_idx, second_best_actions],
        0.0,
    ).astype(np.float64)
    margin_grid = margins.reshape(N_B, N_G).copy()

    return QAdvantageReport(
        margins=margins,
        margin_grid=margin_grid,
        best_actions=best_actions,
        second_best_actions=second_best_actions,
        min_margin=float(np.min(margins)),
        max_margin=float(np.max(margins)),
        mean_margin=float(np.mean(margins)),
    )


# --- Discount Factor (Gamma) Sensitivity Sweep ---
def _compute_exact_finite_horizon_depletion_rate(
    env: MicrogridEnv,
    policy: np.ndarray,
    horizon: int,
) -> float:
    """Compute exact expected percentage of steps reaching b'=0 over a finite horizon."""
    state_idx = np.arange(env.n_states)
    P_pi = env.P[state_idx, policy]
    state_dist = np.full(env.n_states, 1.0 / env.n_states, dtype=np.float64)

    cumulative_depletion_prob = 0.0
    for _ in range(horizon):
        state_dist = state_dist @ P_pi
        # Flat indices 0..N_G-1 correspond to battery_state == 0 across all grid regimes
        cumulative_depletion_prob += float(np.sum(state_dist[:N_G]))

    return 100.0 * (cumulative_depletion_prob / horizon)


def analyze_gamma_sensitivity(
    gammas: tuple[float, ...] = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99),
    theta: float = 1e-10,
    n_episodes: int = 200,
    horizon: int = 100,
    seed: int = 2026,
) -> GammaSensitivityReport:
    """Sweep discount factor gamma locally without mutating ``config/params.py``.

    For each ``gamma`` in ``gammas``, constructs a local ``MicrogridEnv`` instance,
    sets ``local_env.gamma = gamma``, solves via Exact Policy Iteration, and
    records optimal action-type shares (Charge, Hold, Discharge) alongside exact
    and Monte Carlo battery depletion risk.

    Args:
        gammas: Sequence of discount factors in ``[0.0, 1.0)``.
        theta: Strictly positive tolerance passed to Exact Policy Iteration.
        n_episodes: Number of Monte Carlo episodes per discount factor.
        horizon: Episode length for both analytical and Monte Carlo depletion risk.
        seed: Random seed for reproducible local environments and rollouts.

    Returns:
        ``GammaSensitivityReport`` containing per-gamma sensitivity rows.

    Raises:
        ValueError: If ``gammas`` is empty, contains values outside ``[0.0, 1.0)``,
            or if ``n_episodes <= 0`` / ``horizon <= 0``.
        RuntimeError: If Exact Policy Iteration fails to converge for any ``gamma``.
    """
    if len(gammas) == 0:
        raise ValueError("gammas must be a non-empty tuple of floats in [0.0, 1.0).")
    if isinstance(n_episodes, bool) or n_episodes <= 0:
        raise ValueError(f"n_episodes must be a positive integer, got {n_episodes!r}.")
    if isinstance(horizon, bool) or horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}.")

    action_deltas_arr = np.asarray(ACTION_DELTAS, dtype=np.int64)
    rows: list[GammaSensitivityRow] = []

    for g_val in gammas:
        if isinstance(g_val, bool) or not np.isfinite(g_val) or not (0.0 <= g_val < 1.0):
            raise ValueError(
                f"Every gamma must lie in [0.0, 1.0), got {g_val!r}."
            )

        local_env = MicrogridEnv(seed=seed)
        local_env.gamma = float(g_val)

        pi_res = solve_policy_iteration(
            local_env, theta=theta, eval_method="exact"
        )
        if not (pi_res.converged and pi_res.eval_converged):
            raise RuntimeError(
                f"Exact PI failed to converge at gamma={g_val!r}: "
                f"{pi_res.termination_reason!r}."
            )

        chosen_deltas = action_deltas_arr[pi_res.policy]
        charge_share_pct = 100.0 * float(np.mean(chosen_deltas > 0))
        hold_share_pct = 100.0 * float(np.mean(chosen_deltas == 0))
        discharge_share_pct = 100.0 * float(np.mean(chosen_deltas < 0))

        exact_depl_pct = _compute_exact_finite_horizon_depletion_rate(
            env=local_env,
            policy=pi_res.policy,
            horizon=horizon,
        )
        mc_eval = evaluate_policy_monte_carlo(
            env=local_env,
            policy_name=f"gamma={g_val:.2f}",
            policy=pi_res.policy,
            n_episodes=n_episodes,
            horizon=horizon,
            seed=seed,
        )

        rows.append(
            GammaSensitivityRow(
                gamma=float(g_val),
                optimal_policy=pi_res.policy.copy(),
                analytical_mean_value=float(np.mean(pi_res.V)),
                charge_share_pct=charge_share_pct,
                hold_share_pct=hold_share_pct,
                discharge_share_pct=discharge_share_pct,
                analytical_depletion_rate_pct=exact_depl_pct,
                mc_depletion_rate_pct=mc_eval.mc_depletion_rate_pct,
                mc_mean_step_reward=mc_eval.mc_mean_step_reward,
            )
        )

    return GammaSensitivityReport(
        rows=tuple(rows),
        horizon=horizon,
        n_episodes=n_episodes,
    )


# --- End-to-End Extended Analysis Runner ---
def run_extended_analyses(
    env: MicrogridEnv,
    optimal_Q: np.ndarray,
    optimal_policy: np.ndarray,
    tolerances: tuple[float, ...] = (1e-3, 1e-5, 1e-7, 1e-9, 1e-11),
    gammas: tuple[float, ...] = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99),
    crn_horizon: int = 40,
    crn_start_state: tuple[int, int] | int = (2, 1),
    seed: int = 2026,
) -> ExtendedAnalysisBundle:
    """Execute all extended diagnostic and sensitivity analyses and return an immutable bundle."""
    crn_trajectories = simulate_crn_trajectories(
        env=env,
        optimal_policy=optimal_policy,
        horizon=crn_horizon,
        start_state=crn_start_state,
        seed=seed,
    )
    pi_sensitivity = analyze_pi_initial_policy_sensitivity(
        env=env,
        theta=1e-10,
        eval_method="exact",
        n_random_policies=5,
        seed=seed,
    )
    vi_policy_discovery = analyze_vi_policy_discovery(
        env=env,
        tolerances=tolerances,
    )
    q_advantage = compute_q_advantage_margins(optimal_Q)
    gamma_sensitivity = analyze_gamma_sensitivity(
        gammas=gammas,
        theta=1e-10,
        n_episodes=200,
        horizon=100,
        seed=seed,
    )

    return ExtendedAnalysisBundle(
        crn_trajectories=crn_trajectories,
        pi_sensitivity=pi_sensitivity,
        vi_policy_discovery=vi_policy_discovery,
        q_advantage=q_advantage,
        gamma_sensitivity=gamma_sensitivity,
    )