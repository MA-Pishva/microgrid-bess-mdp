"""End-to-end entry point for Microgrid BESS MDP validation, DP solving, and benchmarking."""

import sys

import numpy as np
from algorithms.dynamic_programming import (
    PolicyIterationResult,
    ValueIterationResult,
    solve_policy_iteration,
    solve_value_iteration,
)
from config import (
    ACTION_LABELS,
    BATTERY_LABELS,
    GRID_LABELS,
    N_B,
    N_G,
)
from env.dynamics import state_to_index
from env.microgrid_env import MicrogridEnv
from evaluation.analysis import (
    ExtendedAnalysisBundle,
    run_extended_analyses,
)
from evaluation.compare import print_benchmark_summary, run_benchmark_comparison
from evaluation.sanity_checks import run_all_sanity_checks
from visualization.plotter import generate_all_plots


# --- Solver Validation Helpers ---
def _validate_dp_solutions(
    vi_result: ValueIterationResult,
    pi_iter_result: PolicyIterationResult,
    pi_exact_result: PolicyIterationResult,
    value_tol: float = 1e-7,
) -> tuple[bool, float, float]:
    """Verify explicit convergence and cross-solver agreement across all DP solvers.

    Args:
        vi_result: Output from ``solve_value_iteration``.
        pi_iter_result: Output from ``solve_policy_iteration(..., eval_method="iterative")``.
        pi_exact_result: Output from ``solve_policy_iteration(..., eval_method="exact")``.
        value_tol: Maximum acceptable infinity-norm discrepancy against exact ``V*``.

    Returns:
        Tuple ``(policies_identical, max_vi_exact_diff, max_iter_exact_diff)``.

    Raises:
        RuntimeError: If any solver failed to converge or if solutions disagree.
    """
    if not vi_result.converged:
        raise RuntimeError(
            "Value Iteration did not converge: "
            f"reason={vi_result.termination_reason!r}, "
            f"iterations={vi_result.iterations}, "
            f"bellman_residual={vi_result.bellman_residual:.3e}."
        )
    if not (pi_iter_result.converged and pi_iter_result.eval_converged):
        raise RuntimeError(
            "Iterative Policy Iteration did not converge: "
            f"converged={pi_iter_result.converged}, "
            f"eval_converged={pi_iter_result.eval_converged}, "
            f"reason={pi_iter_result.termination_reason!r}."
        )
    if not (pi_exact_result.converged and pi_exact_result.eval_converged):
        raise RuntimeError(
            "Exact-Solve Policy Iteration did not converge: "
            f"converged={pi_exact_result.converged}, "
            f"eval_converged={pi_exact_result.eval_converged}, "
            f"reason={pi_exact_result.termination_reason!r}."
        )

    policies_identical = bool(
        np.array_equal(vi_result.policy, pi_iter_result.policy)
        and np.array_equal(pi_iter_result.policy, pi_exact_result.policy)
    )
    max_vi_exact_diff = float(np.max(np.abs(vi_result.V - pi_exact_result.V)))
    max_iter_exact_diff = float(np.max(np.abs(pi_iter_result.V - pi_exact_result.V)))

    if (
        not policies_identical
        or max_vi_exact_diff > value_tol
        or max_iter_exact_diff > value_tol
    ):
        raise RuntimeError(
            f"DP solver disagreement detected: policies_identical={policies_identical}, "
            f"max_|V_vi - V_exact|={max_vi_exact_diff:.3e}, "
            f"max_|V_pi_iter - V_exact|={max_iter_exact_diff:.3e}."
        )

    return policies_identical, max_vi_exact_diff, max_iter_exact_diff


# --- Console ASCII Summary Printers ---
def _print_dp_solver_summary(
    vi_result: ValueIterationResult,
    pi_iter_result: PolicyIterationResult,
    pi_exact_result: PolicyIterationResult,
    policies_identical: bool,
    max_vi_exact_diff: float,
    max_iter_exact_diff: float,
) -> None:
    """Print formatted convergence, work, residual, and agreement metrics for DP solvers."""
    width = 96
    print("\n" + "=" * width)
    print("Microgrid BESS MDP — Dynamic Programming Solver Summary (θ = 1.0e-10)")
    print("=" * width)
    print(
        f"Value Iteration     | converged={vi_result.converged:<5} | "
        f"iters={vi_result.iterations:>4d} | "
        f"bellman_res={vi_result.bellman_residual:.3e} | "
        f"time={vi_result.elapsed_seconds * 1e3:>6.2f} ms"
    )
    print(
        f"Iterative PI        | converged={pi_iter_result.converged:<5} "
        f"(eval={pi_iter_result.eval_converged}) | "
        f"outer={pi_iter_result.iterations:>2d} "
        f"(sweeps={pi_iter_result.total_eval_sweeps:>4d}) | "
        f"time={pi_iter_result.elapsed_seconds * 1e3:>6.2f} ms"
    )
    print(
        f"Exact-Solve PI      | converged={pi_exact_result.converged:<5} "
        f"(eval={pi_exact_result.eval_converged}) | "
        f"outer={pi_exact_result.iterations:>2d} "
        f"(solves={pi_exact_result.total_eval_sweeps:>4d}) | "
        f"time={pi_exact_result.elapsed_seconds * 1e3:>6.2f} ms"
    )
    print("-" * width)
    print(
        f"3-Way Agreement     | exact_policy_match={policies_identical} | "
        f"|V_vi - V_ex|={max_vi_exact_diff:.3e} | "
        f"|V_pi_it - V_ex|={max_iter_exact_diff:.3e}"
    )
    print("=" * width)


def _print_5x4_policy_and_value_table(policy: np.ndarray, V: np.ndarray) -> None:
    """Print a structured 5x4 ASCII table of optimal actions pi*(b, g) and values V*(b, g)."""
    col_width = 22
    header_cells = [f"{f'g={g} ({GRID_LABELS[g]})':^{col_width}}" for g in range(N_G)]
    separator = "+" + "+".join(["-" * 14] + ["-" * col_width for _ in range(N_G)]) + "+"

    print("\nOptimal Policy π*(b, g) & State Value V*(b, g) — 5x4 Grid:")
    print(separator)
    print(f"| {'Battery SoC':^12} |" + "|".join(header_cells) + "|")
    print(separator)

    for b in reversed(range(N_B)):
        row_label = f"b={b} ({BATTERY_LABELS[b]})"
        row_cells: list[str] = []
        for g in range(N_G):
            s = state_to_index((b, g))
            action_name = ACTION_LABELS[int(policy[s])]
            val = float(V[s])
            cell_str = f"{action_name} [{val:6.2f}]"
            row_cells.append(f"{cell_str:^{col_width}}")
        print(f"| {row_label:<12} |" + "|".join(row_cells) + "|")
        print(separator)


def _print_extended_analysis_summary(bundle: ExtendedAnalysisBundle) -> None:
    """Print compact ASCII summaries for all extended diagnostic and sensitivity analyses."""
    width = 96
    crn = bundle.crn_trajectories
    pi_sens = bundle.pi_sensitivity
    vi_disc = bundle.vi_policy_discovery
    qa = bundle.q_advantage
    gamma_rep = bundle.gamma_sensitivity

    print("\n" + "=" * width)
    print("Microgrid BESS MDP — Extended Diagnostics & Sensitivity Summary")
    print("=" * width)

    # 1. CRN Trajectory Rollout Comparison
    print(
        f"\n[1] Common Random Numbers (CRN) Rollout "
        f"(H={crn.horizon}, start=b{crn.start_state[0]},g{crn.start_state[1]}, seed={crn.seed})"
    )
    print("-" * 74)
    print(f"{'Policy':<24} | {'Discounted Return':>18} | {'Depletions (b\'=0)':>18}")
    print("-" * 74)
    for traj in crn.trajectories:
        print(
            f"{traj.policy_name:<24} | {traj.total_discounted_return:>18.3f} | "
            f"{traj.depletion_count:>18d}"
        )
    print("-" * 74)

    # 2. PI Initial Policy Sensitivity
    outer_counts = [r.outer_iterations for r in pi_sens.runs]
    print(
        f"\n[2] PI Initialization Sensitivity ({pi_sens.eval_method} eval, "
        f"{len(pi_sens.runs)} starting policies): "
        f"unique_optimum={pi_sens.all_converged_to_unique_optimum} | "
        f"outer_iters_range=[{min(outer_counts)}, {max(outer_counts)}]"
    )

    # 3. VI Policy Discovery Curve
    tightest_marker = vi_disc.tolerance_markers[-1]
    print(
        f"[3] VI Policy Discovery: exact π* discovered at k={vi_disc.discovery_iteration} "
        f"vs. k={tightest_marker.iteration} to reach θ={tightest_marker.theta:.1e} "
        f"(initial Hamming dist={vi_disc.hamming_distances[0]}, "
        f"final={vi_disc.hamming_distances[-1]})"
    )

    # 4. Q-Advantage Margin Summary
    print(
        f"[4] Q-Advantage Margin ΔQ*(s) = Q*(s, a*_1) - Q*(s, a*_2): "
        f"min={qa.min_margin:.4f} | mean={qa.mean_margin:.4f} | max={qa.max_margin:.4f}"
    )

    # 5. Discount Factor Sensitivity Table
    print(
        f"\n[5] Discount Factor (γ) Sensitivity Sweep "
        f"(H={gamma_rep.horizon}, MC episodes={gamma_rep.n_episodes})"
    )
    print("-" * width)
    print(
        f"{'Gamma':<7} | {'Exact E[V*]':>11} | {'Charge %':>8} | {'Hold %':>7} | "
        f"{'Disch %':>8} | {'Exact Depl%':>11} | {'MC Depl%':>9} | {'MC Step Rew':>11}"
    )
    print("-" * width)
    for row in gamma_rep.rows:
        print(
            f"{row.gamma:<7.2f} | {row.analytical_mean_value:>11.3f} | "
            f"{row.charge_share_pct:>7.1f}% | {row.hold_share_pct:>6.1f}% | "
            f"{row.discharge_share_pct:>7.1f}% | "
            f"{row.analytical_depletion_rate_pct:>10.2f}% | "
            f"{row.mc_depletion_rate_pct:>8.2f}% | {row.mc_mean_step_reward:>11.3f}"
        )
    print("=" * width)


# --- Main CLI Entry Point ---
def main() -> int:
    """Run sanity checks, 3-way DP solving, benchmarking, extended analyses, and export."""
    if not run_all_sanity_checks():
        print("Aborting execution due to failed sanity checks.")
        return 1

    env = MicrogridEnv(seed=42)
    theta = 1e-10

    vi_result = solve_value_iteration(env, theta=theta)
    pi_iter_result = solve_policy_iteration(env, theta=theta, eval_method="iterative")
    pi_exact_result = solve_policy_iteration(env, theta=theta, eval_method="exact")

    policies_identical, max_vi_exact_diff, max_iter_exact_diff = _validate_dp_solutions(
        vi_result=vi_result,
        pi_iter_result=pi_iter_result,
        pi_exact_result=pi_exact_result,
    )

    _print_dp_solver_summary(
        vi_result=vi_result,
        pi_iter_result=pi_iter_result,
        pi_exact_result=pi_exact_result,
        policies_identical=policies_identical,
        max_vi_exact_diff=max_vi_exact_diff,
        max_iter_exact_diff=max_iter_exact_diff,
    )
    _print_5x4_policy_and_value_table(pi_exact_result.policy, pi_exact_result.V)

    comparison_report, saved_csvs = run_benchmark_comparison(
        env=env,
        optimal_policy=pi_exact_result.policy,
        n_episodes=500,
        horizon=100,
        output_dir="results",
    )
    print_benchmark_summary(comparison_report)

    extended_bundle = run_extended_analyses(
        env=env,
        optimal_Q=pi_exact_result.Q,
        optimal_policy=pi_exact_result.policy,
        tolerances=(1e-3, 1e-5, 1e-7, 1e-9, 1e-11),
        gammas=(0.0, 0.5, 0.8, 0.9, 0.95, 0.99),
        crn_horizon=40,
        crn_start_state=(2, 1),
        seed=2026,
    )
    _print_extended_analysis_summary(extended_bundle)

    saved_plots = generate_all_plots(
        vi_result=vi_result,
        pi_result=pi_exact_result,
        comparison_report=comparison_report,
        output_dir="results",
        extended_analysis=extended_bundle,
    )

    print("\nSaved CSV reports:")
    for path in saved_csvs:
        print(f"  - {path}")

    print("\nSaved diagnostic and comparison figures:")
    for path in saved_plots:
        print(f"  - {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())