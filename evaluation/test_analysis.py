"""Comprehensive pytest suite for DP benchmarking, diagnostic analyses, and plotting.

Run via pytest:
    pytest evaluation/test_analysis.py -v
"""

import csv
from pathlib import Path

import numpy as np
import pytest
from algorithms.dynamic_programming import (
    solve_policy_iteration,
    solve_value_iteration,
)
from config import params
from config.params import (
    ACTION_DELTAS,
    DEPLETION_PENALTY,
    GRID_TARIFFS,
    N_A,
    N_B,
    N_G,
    N_S,
)
from env.dynamics import state_to_index
from env.microgrid_env import MicrogridEnv
from visualization.plotter import generate_all_plots

from evaluation.analysis import (
    analyze_gamma_sensitivity,
    analyze_pi_initial_policy_sensitivity,
    analyze_vi_policy_discovery,
    compute_q_advantage_margins,
    run_extended_analyses,
    simulate_crn_trajectories,
)
from evaluation.compare import (
    benchmark_dp_solvers,
    build_baseline_policies,
    evaluate_policy_monte_carlo,
    run_benchmark_comparison,
)


# --- Depletion Penalty Accumulation & Economic Accounting ---
def test_mc_depletion_penalty_accumulation_and_accounting() -> None:
    """Verify depletion penalty accumulates cleanly and closes episode reward accounting."""
    env = MicrogridEnv(seed=42)
    pi_res = solve_policy_iteration(env, theta=1e-10, eval_method="exact")
    baselines = build_baseline_policies(env, pi_res.policy)

    horizon = 100
    for name, pol in baselines.items():
        row = evaluate_policy_monte_carlo(
            env=env,
            policy_name=name,
            policy=pol,
            n_episodes=60,
            horizon=horizon,
            seed=2026,
        )

        # Depletion penalty must match exact step count * DEPLETION_PENALTY
        expected_depl_pen = (
            (row.mc_depletion_rate_pct / 100.0) * horizon * DEPLETION_PENALTY
        )
        assert np.isclose(
            row.mc_mean_episode_depletion_penalty, expected_depl_pen, atol=1e-9
        ), f"Depletion penalty mismatch for {name!r}."

        # Exact economic balance: sum(r_t) = trade_profit - degradation - depletion_penalty
        mean_episode_reward = row.mc_mean_step_reward * horizon
        reconstructed_reward = (
            row.mc_mean_episode_trade_profit
            - row.mc_mean_episode_degradation
            - row.mc_mean_episode_depletion_penalty
        )
        assert np.isclose(mean_episode_reward, reconstructed_reward, atol=1e-9), (
            f"Economic decomposition mismatch for {name!r}: "
            f"{mean_episode_reward} vs {reconstructed_reward}."
        )


# --- 3-Way DP Solver Benchmark & CSV Export ---
def test_three_way_solver_benchmark_and_csv_export(tmp_path: Path) -> None:
    """Verify 3-way solver benchmark (VI, Iterative PI, Exact PI) and CSV schemas."""
    env = MicrogridEnv(seed=42)
    tolerances = (1e-3, 1e-5, 1e-7, 1e-9, 1e-11)

    rows = benchmark_dp_solvers(env, tolerances=tolerances, n_repeats=3)
    assert len(rows) == len(tolerances)

    for row, expected_theta in zip(rows, tolerances):
        assert np.isclose(row.theta, expected_theta)
        assert row.all_converged is True
        assert row.policy_agreement is True
        assert row.vi_iterations > 0
        assert row.pi_outer_iterations > 0
        assert row.pi_total_sweeps >= row.pi_outer_iterations
        assert row.pi_exact_outer_iterations == row.pi_outer_iterations
        assert row.pi_exact_total_sweeps == row.pi_exact_outer_iterations
        assert row.vi_time_ms > 0.0
        assert row.pi_time_ms > 0.0
        assert row.pi_exact_time_ms > 0.0

        # By Banach's contraction bound, stopping VI at ||V_k - V_{k-1}||_inf < theta
        # guarantees ||V_k - V*||_inf <= (gamma / (1 - gamma)) * theta.
        vi_error_bound = (env.gamma / (1.0 - env.gamma)) * row.theta + 1e-12
        assert row.max_value_diff_exact <= vi_error_bound
        assert row.max_value_diff <= 2.0 * vi_error_bound

    # Tightest tolerance must achieve sub-1e-9 agreement with Exact PI
    assert rows[-1].max_value_diff_exact < 1e-9

    # Verify CSV export columns include exact-PI metrics and depletion penalty
    pi_res = solve_policy_iteration(env, theta=1e-10, eval_method="exact")
    _, saved_csvs = run_benchmark_comparison(
        env=env,
        optimal_policy=pi_res.policy,
        n_episodes=40,
        horizon=50,
        output_dir=tmp_path,
    )
    assert len(saved_csvs) == 2

    with (tmp_path / "dp_solver_benchmark.csv").open("r", encoding="utf-8") as f:
        solver_rows = list(csv.DictReader(f))
    assert len(solver_rows) == 5
    assert "pi_exact_time_ms" in solver_rows[0]
    assert "max_value_diff_exact" in solver_rows[0]
    assert "all_converged" in solver_rows[0]

    with (tmp_path / "policy_comparison_metrics.csv").open("r", encoding="utf-8") as f:
        policy_rows = list(csv.DictReader(f))
    assert len(policy_rows) == 5
    assert "mc_mean_episode_depletion_penalty" in policy_rows[0]


# --- Common Random Numbers (CRN) Trajectory Rollouts ---
def test_crn_trajectory_rollout_coupling_and_dynamics() -> None:
    """Verify CRN rollouts share exogenous grid/noise paths and match MDP rewards."""
    env = MicrogridEnv(seed=42)
    pi_res = solve_policy_iteration(env, theta=1e-10, eval_method="exact")

    crn = simulate_crn_trajectories(
        env=env,
        optimal_policy=pi_res.policy,
        horizon=40,
        start_state=(2, 1),
        seed=2026,
    )

    assert crn.horizon == 40
    assert crn.start_state == (2, 1)
    assert crn.grid_regimes.shape == (41,)
    assert crn.grid_tariffs.shape == (41,)
    assert crn.battery_noise.shape == (40,)
    assert np.allclose(crn.grid_tariffs, GRID_TARIFFS[crn.grid_regimes])
    assert len(crn.trajectories) == 3

    policy_names = [traj.policy_name for traj in crn.trajectories]
    assert policy_names == [
        "Optimal DP (π*)",
        "Myopic Greedy (γ=0)",
        "Rule-Based Heuristic",
    ]

    # Step-by-step transition & reward consistency against shared CRN streams
    for traj in crn.trajectories:
        assert traj.battery_levels.shape == (41,)
        assert traj.actions.shape == (40,)
        assert traj.rewards.shape == (40,)
        assert traj.cumulative_discounted_returns.shape == (40,)
        assert traj.depleted_steps.shape == (40,)
        assert int(traj.battery_levels[0]) == crn.start_state[0]
        assert traj.depletion_count == int(np.sum(traj.depleted_steps))
        assert np.isclose(
            traj.total_discounted_return,
            traj.cumulative_discounted_returns[-1],
            atol=1e-12,
        )

        discount = 1.0
        running = 0.0
        for t in range(crn.horizon):
            b_t = int(traj.battery_levels[t])
            g_t = int(crn.grid_regimes[t])
            a_t = int(traj.actions[t])
            expected_b_next = min(
                max(b_t + int(ACTION_DELTAS[a_t]) + int(crn.battery_noise[t]), 0),
                N_B - 1,
            )
            assert int(traj.battery_levels[t + 1]) == expected_b_next
            assert bool(traj.depleted_steps[t]) is (expected_b_next == 0)

            s_t = state_to_index((b_t, g_t))
            s_next = state_to_index((expected_b_next, int(crn.grid_regimes[t + 1])))
            expected_r = float(env.R[s_t, a_t, s_next])
            assert np.isclose(traj.rewards[t], expected_r, atol=1e-12)
            running += discount * expected_r
            assert np.isclose(traj.cumulative_discounted_returns[t], running, atol=1e-12)
            discount *= env.gamma

    # Reproducibility check for identical seed
    crn_repeat = simulate_crn_trajectories(
        env=env,
        optimal_policy=pi_res.policy,
        horizon=40,
        start_state=(2, 1),
        seed=2026,
    )
    assert np.array_equal(crn.grid_regimes, crn_repeat.grid_regimes)
    assert np.array_equal(crn.battery_noise, crn_repeat.battery_noise)


# --- PI Initial Policy Sensitivity ---
def test_pi_initial_policy_sensitivity_unique_convergence() -> None:
    """Verify PI converges to unique pi* from structured and random initializations."""
    env = MicrogridEnv(seed=42)
    report = analyze_pi_initial_policy_sensitivity(
        env=env,
        theta=1e-10,
        eval_method="exact",
        n_random_policies=5,
        seed=2026,
    )

    assert report.all_converged_to_unique_optimum is True
    assert len(report.runs) == 8  # 3 structured + 5 random
    assert [r.label for r in report.runs[:3]] == [
        "All Charge +2",
        "All Hold (0)",
        "All Discharge -2",
    ]

    for run in report.runs:
        assert run.converged is True
        assert run.matches_optimal_policy is True
        assert run.policy_changes_history[-1] == 0
        assert len(run.value_error_history) == run.outer_iterations
        assert run.value_error_history[-1] < 1e-10


# --- VI Policy Discovery Curve ---
def test_vi_policy_discovery_curve_and_markers() -> None:
    """Verify VI Hamming distance converges to 0 and markers match standalone VI."""
    env = MicrogridEnv(seed=42)
    tolerances = (1e-3, 1e-5, 1e-7, 1e-9, 1e-11)
    report = analyze_vi_policy_discovery(env=env, tolerances=tolerances)

    assert report.converged is True
    assert len(report.iterations) == len(report.delta_history)
    assert len(report.hamming_distances) == len(report.delta_history)
    assert report.hamming_distances[0] > 0  # Myopic step-1 policy differs from pi*
    assert report.hamming_distances[-1] == 0
    assert 1 <= report.discovery_iteration <= len(report.hamming_distances)
    assert all(
        d == 0 for d in report.hamming_distances[report.discovery_iteration - 1 :]
    )

    # Every tolerance marker must match standalone solve_value_iteration iteration count
    assert len(report.tolerance_markers) == len(tolerances)
    for marker in report.tolerance_markers:
        standalone = solve_value_iteration(env, theta=marker.theta)
        assert marker.iteration == standalone.iterations
        assert marker.delta < marker.theta


# --- Q-Advantage Margin Analysis ---
def test_q_advantage_margins_non_negative_and_aligned() -> None:
    """Verify Q-advantage margins are non-negative and match Q*(s, a1) - Q*(s, a2)."""
    env = MicrogridEnv(seed=42)
    pi_res = solve_policy_iteration(env, theta=1e-10, eval_method="exact")
    qa = compute_q_advantage_margins(pi_res.Q)

    assert qa.margins.shape == (N_S,)
    assert qa.margin_grid.shape == (N_B, N_G)
    assert np.all(qa.margins >= 0.0)
    assert np.array_equal(qa.best_actions, np.argmax(pi_res.Q, axis=1))
    assert np.all(qa.best_actions != qa.second_best_actions)
    assert np.allclose(qa.margin_grid, qa.margins.reshape(N_B, N_G))
    assert np.isclose(qa.min_margin, float(np.min(qa.margins)))
    assert np.isclose(qa.max_margin, float(np.max(qa.margins)))
    assert np.isclose(qa.mean_margin, float(np.mean(qa.margins)))

    state_idx = np.arange(N_S)
    expected = (
        pi_res.Q[state_idx, qa.best_actions]
        - pi_res.Q[state_idx, qa.second_best_actions]
    )
    assert np.allclose(qa.margins, expected, atol=1e-12)


# --- Discount Factor Sensitivity & Config Immutability ---
def test_gamma_sensitivity_sweep_and_immutable_params() -> None:
    """Verify gamma sweep behavior and guarantee config.params.GAMMA is never mutated."""
    original_gamma = params.GAMMA
    gammas = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99)

    report = analyze_gamma_sensitivity(
        gammas=gammas,
        theta=1e-10,
        n_episodes=60,
        horizon=80,
        seed=2026,
    )

    assert params.GAMMA == original_gamma
    assert len(report.rows) == len(gammas)

    # gamma=0.0 must match myopic greedy policy exactly
    env_ref = MicrogridEnv(seed=42)
    expected_myopic = np.argmax(env_ref.expected_rewards, axis=1).astype(np.int64)
    assert np.array_equal(report.rows[0].optimal_policy, expected_myopic)

    for row, expected_g in zip(report.rows, gammas):
        assert np.isclose(row.gamma, expected_g)
        total_share = (
            row.charge_share_pct + row.hold_share_pct + row.discharge_share_pct
        )
        assert np.isclose(total_share, 100.0, atol=1e-9)
        assert 0.0 <= row.analytical_depletion_rate_pct <= 100.0
        assert 0.0 <= row.mc_depletion_rate_pct <= 100.0
        assert abs(row.analytical_depletion_rate_pct - row.mc_depletion_rate_pct) < 6.0


# --- End-to-End Extended Analysis & Plotting Smoke Tests ---
def test_extended_analysis_and_plotter_suite(tmp_path: Path) -> None:
    """Verify extended analyses and all 11 figures render cleanly to disk."""
    env = MicrogridEnv(seed=42)
    vi_res = solve_value_iteration(env, theta=1e-10)
    pi_res = solve_policy_iteration(env, theta=1e-10, eval_method="exact")

    report, _ = run_benchmark_comparison(
        env=env,
        optimal_policy=pi_res.policy,
        n_episodes=30,
        horizon=40,
        output_dir=tmp_path,
    )
    bundle = run_extended_analyses(
        env=env,
        optimal_Q=pi_res.Q,
        optimal_policy=pi_res.policy,
    )

    assert bundle.crn_trajectories.horizon == 40
    assert bundle.pi_sensitivity.all_converged_to_unique_optimum is True
    assert bundle.vi_policy_discovery.hamming_distances[-1] == 0
    assert bundle.q_advantage.margin_grid.shape == (N_B, N_G)
    assert len(bundle.gamma_sensitivity.rows) == 6
    assert params.GAMMA == 0.95

    # Core plots without extended_analysis
    core_dir = tmp_path / "core_plots"
    core_paths = generate_all_plots(
        vi_result=vi_res,
        pi_result=pi_res,
        comparison_report=report,
        output_dir=core_dir,
    )
    assert len(core_paths) == 6
    assert all(p.exists() and p.stat().st_size > 0 for p in core_paths)

    # Full 11-figure diagnostic suite with extended_analysis
    full_dir = tmp_path / "full_plots"
    full_paths = generate_all_plots(
        vi_result=vi_res,
        pi_result=pi_res,
        comparison_report=report,
        output_dir=full_dir,
        extended_analysis=bundle,
    )
    expected_filenames = {
        "optimal_policy_grid.png",
        "optimal_value_heatmap.png",
        "value_iteration_convergence.png",
        "policy_comparison.png",
        "dp_solver_benchmark.png",
        "economic_breakdown.png",
        "trajectory_comparison.png",
        "pi_initial_policy_sensitivity.png",
        "vi_policy_discovery.png",
        "q_advantage_heatmap.png",
        "parameter_sensitivity.png",
    }
    assert {p.name for p in full_paths} == expected_filenames
    assert all(p.exists() and p.stat().st_size > 0 for p in full_paths)

    with pytest.raises(ValueError):
        compute_q_advantage_margins(np.zeros((N_S, N_A - 1)))