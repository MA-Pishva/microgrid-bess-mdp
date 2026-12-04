"""Dynamic Programming solver benchmarking and baseline policy comparison utilities.

This module benchmarks Value Iteration, Iterative Policy Iteration, and
Exact-Solve Policy Iteration across convergence tolerances, and evaluates the
optimal DP policy against domain baselines using both exact linear policy
evaluation V^pi = (I - gamma * P^pi)^{-1} R^pi and Monte Carlo rollouts inside
MicrogridEnv.

Run standalone:
    python -m evaluation.compare
"""

import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from algorithms.dynamic_programming import (
    solve_policy_iteration,
    solve_value_iteration,
)
from config.params import (
    DEGRADATION_COSTS,
    DEPLETION_PENALTY,
    ENERGY_PER_STEP,
    GRID_TARIFFS,
    N_A,
    N_S,
)
from env.dynamics import index_to_state
from env.microgrid_env import MicrogridEnv
from env.rewards import compute_effective_action_delta


# --- Immutable Benchmark & Evaluation Containers ---
@dataclass(frozen=True)
class SolverBenchmarkRow:
    """3-way DP solver benchmark metrics at convergence tolerance theta."""

    theta: float
    vi_iterations: int
    vi_time_ms: float
    pi_outer_iterations: int
    pi_total_sweeps: int
    pi_time_ms: float
    max_value_diff: float
    policy_agreement: bool
    pi_exact_outer_iterations: int = 0
    pi_exact_total_sweeps: int = 0
    pi_exact_time_ms: float = 0.0
    max_value_diff_exact: float = 0.0
    all_converged: bool = True


@dataclass(frozen=True)
class PolicyEvaluationRow:
    """Analytical and Monte Carlo economic metrics for a stationary control policy."""

    policy_name: str
    analytical_mean_value: float
    analytical_min_value: float
    analytical_max_value: float
    mc_mean_discounted_return: float
    mc_std_discounted_return: float
    mc_mean_step_reward: float
    mc_mean_episode_trade_profit: float
    mc_mean_episode_degradation: float
    mc_depletion_rate_pct: float
    mc_mean_episode_depletion_penalty: float = 0.0


@dataclass(frozen=True)
class BenchmarkComparisonReport:
    """Complete container for DP solver benchmarks and baseline policy evaluations."""

    solver_benchmarks: tuple[SolverBenchmarkRow, ...]
    policy_evaluations: tuple[PolicyEvaluationRow, ...]


# --- Exact Policy Evaluation & Baseline Construction ---
def _policy_to_distribution(policy: np.ndarray) -> np.ndarray:
    """Convert either a 1D deterministic policy (N_S,) or 2D stochastic matrix (N_S, N_A)."""
    if policy.ndim == 2:
        if policy.shape != (N_S, N_A):
            raise ValueError(
                f"Expected stochastic policy shape {(N_S, N_A)}, got {policy.shape}."
            )
        return policy.astype(np.float64, copy=False)

    if policy.ndim == 1 and policy.shape == (N_S,):
        dist = np.zeros((N_S, N_A), dtype=np.float64)
        dist[np.arange(N_S), policy.astype(np.int64)] = 1.0
        return dist

    raise ValueError(f"Unsupported policy shape {policy.shape}.")


def evaluate_policy_analytically(env: MicrogridEnv, policy: np.ndarray) -> np.ndarray:
    """Solve the exact Bellman expectation system (I - gamma * P^pi) V^pi = R^pi."""
    pi_dist = _policy_to_distribution(policy)
    P_pi = np.einsum("sa,san->sn", pi_dist, env.P, optimize=True)
    R_pi = np.einsum("sa,sa->s", pi_dist, env.expected_rewards, optimize=True)

    identity = np.eye(env.n_states, dtype=np.float64)
    system_matrix = identity - env.gamma * P_pi
    return np.linalg.solve(system_matrix, R_pi)


def build_baseline_policies(
    env: MicrogridEnv,
    optimal_policy: np.ndarray,
) -> dict[str, np.ndarray]:
    """Construct stationary policies for comparing optimal DP control against baselines."""
    # 1. Myopic Greedy: maximizes immediate expected reward without future lookahead
    myopic_policy = np.argmax(env.expected_rewards, axis=1).astype(np.int64)

    # 2. Rule-Based Heuristic: domain-engineered threshold controller with b=1 safety buffer
    heuristic_policy = np.full(
        env.n_states, fill_value=2, dtype=np.int64
    )  # default Hold (0)
    for s in range(env.n_states):
        b, g = index_to_state(s)
        if g == 0:  # Surplus: fast charge if low, normal charge if mid-high
            if b <= 2:
                heuristic_policy[s] = 0  # Charge +2
            elif b == 3:
                heuristic_policy[s] = 1  # Charge +1
        elif g == 1:  # Off-Peak: gentle charge if room available
            if b <= 2:
                heuristic_policy[s] = 1  # Charge +1
        elif g == 3:  # On-Peak: discharge while keeping b >= 2 buffer against -1 noise
            if b >= 3:
                heuristic_policy[s] = 4  # Discharge -2
            elif b == 2:
                heuristic_policy[s] = 3  # Discharge -1

    # 3. Always Hold: passive no-storage baseline
    always_hold_policy = np.full(env.n_states, fill_value=2, dtype=np.int64)

    # 4. Uniform Random: stochastic 1/N_A policy
    uniform_random_policy = np.full(
        (env.n_states, env.n_actions), 1.0 / env.n_actions, dtype=np.float64
    )

    return {
        "Optimal DP (π*)": optimal_policy.astype(np.int64),
        "Rule-Based Heuristic": heuristic_policy,
        "Myopic Greedy (γ=0)": myopic_policy,
        "Always Hold (0)": always_hold_policy,
        "Uniform Random": uniform_random_policy,
    }


# --- Monte Carlo Policy Evaluation ---
def evaluate_policy_monte_carlo(
    env: MicrogridEnv,
    policy_name: str,
    policy: np.ndarray,
    n_episodes: int = 500,
    horizon: int = 100,
    seed: int = 2026,
) -> PolicyEvaluationRow:
    """Evaluate a stationary policy via both exact linear solve and Monte Carlo rollouts.

    Args:
        env: Initialized ``MicrogridEnv`` instance.
        policy_name: Human-readable policy label.
        policy: Either a 1D deterministic action array ``(N_S,)`` or 2D stochastic
            action distribution ``(N_S, N_A)``.
        n_episodes: Number of simulated evaluation episodes.
        horizon: Number of steps per episode.
        seed: Random seed governing episode RNG stream.

    Returns:
        ``PolicyEvaluationRow`` containing exact analytical values and Monte Carlo
        economic decomposition (trade profit, degradation cost, depletion penalty,
        and depletion frequency).
    """
    V_exact = evaluate_policy_analytically(env, policy)
    pi_dist = _policy_to_distribution(policy)
    is_deterministic = policy.ndim == 1

    rng = np.random.default_rng(seed)
    gamma = env.gamma

    discounted_returns = np.zeros(n_episodes, dtype=np.float64)
    episode_rewards = np.zeros(n_episodes, dtype=np.float64)
    episode_trade_profits = np.zeros(n_episodes, dtype=np.float64)
    episode_degradations = np.zeros(n_episodes, dtype=np.float64)
    episode_depletion_penalties = np.zeros(n_episodes, dtype=np.float64)
    total_depletions = 0

    for ep in range(n_episodes):
        # Cycle deterministically across all 20 initial states for low-variance comparison
        init_state = ep % env.n_states
        state = env.reset(
            seed=int(rng.integers(0, 2**31 - 1)), start_state=init_state
        )

        discount = 1.0
        ep_disc_ret = 0.0
        ep_raw_ret = 0.0
        ep_trade = 0.0
        ep_deg = 0.0
        ep_depl_penalty = 0.0

        for _ in range(horizon):
            if is_deterministic:
                action = int(policy[state])
            else:
                action = int(rng.choice(env.n_actions, p=pi_dist[state]))

            battery_state, grid_state = index_to_state(state)
            next_state, reward, _, _, info = env.step(action)

            effective_delta = compute_effective_action_delta(battery_state, action)
            trade_cf = (
                -float(effective_delta)
                * ENERGY_PER_STEP
                * float(GRID_TARIFFS[grid_state])
            )
            deg_cost = float(DEGRADATION_COSTS[action])
            depl_penalty = float(DEPLETION_PENALTY) if info["depleted"] else 0.0

            ep_disc_ret += discount * reward
            ep_raw_ret += reward
            ep_trade += trade_cf
            ep_deg += deg_cost
            ep_depl_penalty += depl_penalty
            if info["depleted"]:
                total_depletions += 1

            discount *= gamma
            state = next_state

        discounted_returns[ep] = ep_disc_ret
        episode_rewards[ep] = ep_raw_ret
        episode_trade_profits[ep] = ep_trade
        episode_degradations[ep] = ep_deg
        episode_depletion_penalties[ep] = ep_depl_penalty

    total_steps = n_episodes * horizon
    depletion_rate_pct = 100.0 * (total_depletions / total_steps)

    return PolicyEvaluationRow(
        policy_name=policy_name,
        analytical_mean_value=float(np.mean(V_exact)),
        analytical_min_value=float(np.min(V_exact)),
        analytical_max_value=float(np.max(V_exact)),
        mc_mean_discounted_return=float(np.mean(discounted_returns)),
        mc_std_discounted_return=float(np.std(discounted_returns)),
        mc_mean_step_reward=float(np.mean(episode_rewards) / horizon),
        mc_mean_episode_trade_profit=float(np.mean(episode_trade_profits)),
        mc_mean_episode_degradation=float(np.mean(episode_degradations)),
        mc_depletion_rate_pct=float(depletion_rate_pct),
        mc_mean_episode_depletion_penalty=float(np.mean(episode_depletion_penalties)),
    )


# --- 3-Way DP Solver Benchmarking ---
def benchmark_dp_solvers(
    env: MicrogridEnv,
    tolerances: tuple[float, ...] = (1e-3, 1e-5, 1e-7, 1e-9, 1e-11),
    n_repeats: int = 25,
) -> tuple[SolverBenchmarkRow, ...]:
    """Benchmark VI, Iterative PI, and Exact-Solve PI across convergence tolerances.

    Args:
        env: Initialized ``MicrogridEnv`` instance.
        tolerances: Sequence of strictly positive convergence thresholds ``theta``.
        n_repeats: Number of timed repetitions per solver and tolerance.

    Returns:
        Tuple of ``SolverBenchmarkRow`` entries covering all three DP solvers.

    Raises:
        ValueError: If ``tolerances`` is empty or ``n_repeats <= 0``.
        RuntimeError: If any benchmarked solver run fails to converge.
    """
    if len(tolerances) == 0:
        raise ValueError("tolerances must be a non-empty tuple of positive floats.")
    if isinstance(n_repeats, bool) or n_repeats <= 0:
        raise ValueError(f"n_repeats must be a positive integer, got {n_repeats!r}.")

    # Warm up NumPy BLAS / LAPACK routines before timing
    _ = solve_value_iteration(env, theta=1e-6)
    _ = solve_policy_iteration(env, theta=1e-6, eval_method="iterative")
    _ = solve_policy_iteration(env, theta=1e-6, eval_method="exact")

    rows: list[SolverBenchmarkRow] = []
    for theta in tolerances:
        # 1. Value Iteration
        t0 = time.perf_counter()
        vi_res = None
        for _ in range(n_repeats):
            vi_res = solve_value_iteration(env, theta=theta)
            if not vi_res.converged:
                raise RuntimeError(
                    f"Value Iteration failed to converge at theta={theta:.1e} "
                    f"(reason={vi_res.termination_reason!r})."
                )
        vi_avg_ms = ((time.perf_counter() - t0) / n_repeats) * 1e3

        # 2. Iterative Policy Iteration
        t1 = time.perf_counter()
        pi_iter_res = None
        for _ in range(n_repeats):
            pi_iter_res = solve_policy_iteration(
                env, theta=theta, eval_method="iterative"
            )
            if not (pi_iter_res.converged and pi_iter_res.eval_converged):
                raise RuntimeError(
                    f"Iterative Policy Iteration failed to converge at theta={theta:.1e} "
                    f"(reason={pi_iter_res.termination_reason!r})."
                )
        pi_iter_avg_ms = ((time.perf_counter() - t1) / n_repeats) * 1e3

        # 3. Exact-Solve Policy Iteration
        t2 = time.perf_counter()
        pi_exact_res = None
        for _ in range(n_repeats):
            pi_exact_res = solve_policy_iteration(
                env, theta=theta, eval_method="exact"
            )
            if not (pi_exact_res.converged and pi_exact_res.eval_converged):
                raise RuntimeError(
                    f"Exact Policy Iteration failed to converge at theta={theta:.1e} "
                    f"(reason={pi_exact_res.termination_reason!r})."
                )
        pi_exact_avg_ms = ((time.perf_counter() - t2) / n_repeats) * 1e3

        assert (
            vi_res is not None
            and pi_iter_res is not None
            and pi_exact_res is not None
        )
        max_v_diff = float(np.max(np.abs(vi_res.V - pi_iter_res.V)))
        max_v_diff_exact = float(np.max(np.abs(vi_res.V - pi_exact_res.V)))
        policy_match = bool(
            np.array_equal(vi_res.policy, pi_iter_res.policy)
            and np.array_equal(pi_iter_res.policy, pi_exact_res.policy)
        )
        all_converged = bool(
            vi_res.converged
            and pi_iter_res.converged
            and pi_iter_res.eval_converged
            and pi_exact_res.converged
            and pi_exact_res.eval_converged
        )

        rows.append(
            SolverBenchmarkRow(
                theta=theta,
                vi_iterations=vi_res.iterations,
                vi_time_ms=vi_avg_ms,
                pi_outer_iterations=pi_iter_res.iterations,
                pi_total_sweeps=pi_iter_res.total_eval_sweeps,
                pi_time_ms=pi_iter_avg_ms,
                max_value_diff=max_v_diff,
                policy_agreement=policy_match,
                pi_exact_outer_iterations=pi_exact_res.iterations,
                pi_exact_total_sweeps=pi_exact_res.total_eval_sweeps,
                pi_exact_time_ms=pi_exact_avg_ms,
                max_value_diff_exact=max_v_diff_exact,
                all_converged=all_converged,
            )
        )

    return tuple(rows)


# --- CSV Exports & Console Reporting ---
def export_benchmark_csvs(
    report: BenchmarkComparisonReport,
    output_dir: str | Path = "results",
) -> list[Path]:
    """Export solver benchmark and policy comparison tables to CSV files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    solver_csv = out_dir / "dp_solver_benchmark.csv"
    with solver_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "theta",
            "vi_iterations",
            "vi_time_ms",
            "pi_outer_iterations",
            "pi_total_sweeps",
            "pi_time_ms",
            "pi_exact_outer_iterations",
            "pi_exact_total_sweeps",
            "pi_exact_time_ms",
            "max_value_diff",
            "max_value_diff_exact",
            "policy_agreement",
            "all_converged",
        ])
        for row in report.solver_benchmarks:
            writer.writerow([
                f"{row.theta:.1e}",
                row.vi_iterations,
                f"{row.vi_time_ms:.4f}",
                row.pi_outer_iterations,
                row.pi_total_sweeps,
                f"{row.pi_time_ms:.4f}",
                row.pi_exact_outer_iterations,
                row.pi_exact_total_sweeps,
                f"{row.pi_exact_time_ms:.4f}",
                f"{row.max_value_diff:.3e}",
                f"{row.max_value_diff_exact:.3e}",
                row.policy_agreement,
                row.all_converged,
            ])

    policy_csv = out_dir / "policy_comparison_metrics.csv"
    with policy_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "policy_name",
            "analytical_mean_value",
            "analytical_min_value",
            "analytical_max_value",
            "mc_mean_discounted_return",
            "mc_std_discounted_return",
            "mc_mean_step_reward",
            "mc_mean_episode_trade_profit",
            "mc_mean_episode_degradation",
            "mc_mean_episode_depletion_penalty",
            "mc_depletion_rate_pct",
        ])
        for row in report.policy_evaluations:
            writer.writerow([
                row.policy_name,
                f"{row.analytical_mean_value:.4f}",
                f"{row.analytical_min_value:.4f}",
                f"{row.analytical_max_value:.4f}",
                f"{row.mc_mean_discounted_return:.4f}",
                f"{row.mc_std_discounted_return:.4f}",
                f"{row.mc_mean_step_reward:.4f}",
                f"{row.mc_mean_episode_trade_profit:.4f}",
                f"{row.mc_mean_episode_degradation:.4f}",
                f"{row.mc_mean_episode_depletion_penalty:.4f}",
                f"{row.mc_depletion_rate_pct:.2f}",
            ])

    return [solver_csv, policy_csv]


def run_benchmark_comparison(
    env: MicrogridEnv,
    optimal_policy: np.ndarray,
    n_episodes: int = 500,
    horizon: int = 100,
    output_dir: str | Path = "results",
) -> tuple[BenchmarkComparisonReport, list[Path]]:
    """Run full 3-way DP solver benchmarks, baseline comparisons, and CSV exports."""
    solver_rows = benchmark_dp_solvers(env)
    baselines = build_baseline_policies(env, optimal_policy)

    eval_rows = tuple(
        evaluate_policy_monte_carlo(
            env=env,
            policy_name=name,
            policy=pol,
            n_episodes=n_episodes,
            horizon=horizon,
        )
        for name, pol in baselines.items()
    )

    report = BenchmarkComparisonReport(
        solver_benchmarks=solver_rows,
        policy_evaluations=eval_rows,
    )
    saved_csvs = export_benchmark_csvs(report, output_dir=output_dir)
    return report, saved_csvs


def print_benchmark_summary(report: BenchmarkComparisonReport) -> None:
    """Print formatted ASCII tables for 3-way DP benchmarks and policy comparisons."""
    width_a = 114
    print("\n" + "=" * width_a)
    print(
        "3-Way Dynamic Programming Solver Benchmark "
        "(VI vs. Iterative PI vs. Exact-Solve PI)"
    )
    print("=" * width_a)
    header_a = (
        f"{'Theta':<9} | {'VI Iters':>8} | {'VI (ms)':>9} | "
        f"{'PI-It Out':>9} | {'PI-It Swp':>9} | {'PI-It(ms)':>9} | "
        f"{'PI-Ex Out':>9} | {'PI-Ex(ms)':>9} | {'|V_vi-V_ex|':>11} | {'Agree':>5}"
    )
    print(header_a)
    print("-" * width_a)
    for r in report.solver_benchmarks:
        print(
            f"{r.theta:<9.1e} | {r.vi_iterations:>8d} | {r.vi_time_ms:>9.4f} | "
            f"{r.pi_outer_iterations:>9d} | {r.pi_total_sweeps:>9d} | "
            f"{r.pi_time_ms:>9.4f} | {r.pi_exact_outer_iterations:>9d} | "
            f"{r.pi_exact_time_ms:>9.4f} | {r.max_value_diff_exact:>11.3e} | "
            f"{r.policy_agreement!s:>5}"
        )
    print("=" * width_a)

    width_b = 110
    print("\n" + "=" * width_b)
    print("Optimal Policy π* vs. Baseline Controllers (Analytical & Monte Carlo)")
    print("=" * width_b)
    header_b = (
        f"{'Policy':<22} | {'Exact E[V^π]':>12} | {'MC Return':>10} | "
        f"{'Step Rew':>8} | {'Trade Gain':>10} | {'Wear Cost':>9} | "
        f"{'Depl Pen':>9} | {'Depl %':>7}"
    )
    print(header_b)
    print("-" * width_b)
    for r in report.policy_evaluations:
        print(
            f"{r.policy_name:<22} | {r.analytical_mean_value:>12.3f} | "
            f"{r.mc_mean_discounted_return:>10.3f} | {r.mc_mean_step_reward:>8.3f} | "
            f"{r.mc_mean_episode_trade_profit:>10.2f} | "
            f"{r.mc_mean_episode_degradation:>9.2f} | "
            f"{r.mc_mean_episode_depletion_penalty:>9.2f} | "
            f"{r.mc_depletion_rate_pct:>6.2f}%"
        )
    print("=" * width_b)


if __name__ == "__main__":
    test_env = MicrogridEnv(seed=42)
    pi_solution = solve_policy_iteration(test_env, theta=1e-10, eval_method="exact")
    if not (pi_solution.converged and pi_solution.eval_converged):
        raise RuntimeError(
            f"Policy Iteration did not converge: {pi_solution.termination_reason!r}."
        )
    comparison_report, csv_paths = run_benchmark_comparison(
        test_env, pi_solution.policy
    )
    print_benchmark_summary(comparison_report)
    print("\nSaved CSV reports:")
    for p in csv_paths:
        print(f"  - {p}")
    sys.exit(0)