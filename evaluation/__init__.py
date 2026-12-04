"""Evaluation, mathematical sanity checks, DP benchmarking, and diagnostic analyses."""

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BenchmarkComparisonReport": ("evaluation.compare", "BenchmarkComparisonReport"),
    "PolicyEvaluationRow": ("evaluation.compare", "PolicyEvaluationRow"),
    "SolverBenchmarkRow": ("evaluation.compare", "SolverBenchmarkRow"),
    "benchmark_dp_solvers": ("evaluation.compare", "benchmark_dp_solvers"),
    "build_baseline_policies": ("evaluation.compare", "build_baseline_policies"),
    "evaluate_policy_analytically": ("evaluation.compare", "evaluate_policy_analytically"),
    "evaluate_policy_monte_carlo": ("evaluation.compare", "evaluate_policy_monte_carlo"),
    "export_benchmark_csvs": ("evaluation.compare", "export_benchmark_csvs"),
    "print_benchmark_summary": ("evaluation.compare", "print_benchmark_summary"),
    "run_benchmark_comparison": ("evaluation.compare", "run_benchmark_comparison"),
    "CRNTrajectoryComparison": ("evaluation.analysis", "CRNTrajectoryComparison"),
    "ExtendedAnalysisBundle": ("evaluation.analysis", "ExtendedAnalysisBundle"),
    "GammaSensitivityReport": ("evaluation.analysis", "GammaSensitivityReport"),
    "GammaSensitivityRow": ("evaluation.analysis", "GammaSensitivityRow"),
    "PIInitSensitivityReport": ("evaluation.analysis", "PIInitSensitivityReport"),
    "PIInitSensitivityRun": ("evaluation.analysis", "PIInitSensitivityRun"),
    "PolicyTrajectory": ("evaluation.analysis", "PolicyTrajectory"),
    "QAdvantageReport": ("evaluation.analysis", "QAdvantageReport"),
    "ToleranceStoppingMarker": ("evaluation.analysis", "ToleranceStoppingMarker"),
    "VIPolicyDiscoveryReport": ("evaluation.analysis", "VIPolicyDiscoveryReport"),
    "analyze_gamma_sensitivity": ("evaluation.analysis", "analyze_gamma_sensitivity"),
    "analyze_pi_initial_policy_sensitivity": (
        "evaluation.analysis",
        "analyze_pi_initial_policy_sensitivity",
    ),
    "analyze_vi_policy_discovery": ("evaluation.analysis", "analyze_vi_policy_discovery"),
    "compute_q_advantage_margins": ("evaluation.analysis", "compute_q_advantage_margins"),
    "run_extended_analyses": ("evaluation.analysis", "run_extended_analyses"),
    "simulate_crn_trajectories": ("evaluation.analysis", "simulate_crn_trajectories"),
    "run_all_sanity_checks": ("evaluation.sanity_checks", "run_all_sanity_checks"),
}

__all__ = [
    "BenchmarkComparisonReport",
    "CRNTrajectoryComparison",
    "ExtendedAnalysisBundle",
    "GammaSensitivityReport",
    "GammaSensitivityRow",
    "PIInitSensitivityReport",
    "PIInitSensitivityRun",
    "PolicyEvaluationRow",
    "PolicyTrajectory",
    "QAdvantageReport",
    "SolverBenchmarkRow",
    "ToleranceStoppingMarker",
    "VIPolicyDiscoveryReport",
    "analyze_gamma_sensitivity",
    "analyze_pi_initial_policy_sensitivity",
    "analyze_vi_policy_discovery",
    "benchmark_dp_solvers",
    "build_baseline_policies",
    "compute_q_advantage_margins",
    "evaluate_policy_analytically",
    "evaluate_policy_monte_carlo",
    "export_benchmark_csvs",
    "print_benchmark_summary",
    "run_all_sanity_checks",
    "run_benchmark_comparison",
    "run_extended_analyses",
    "simulate_crn_trajectories",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve public symbols so ``python -m evaluation.<module>`` runs without runpy warnings."""
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")