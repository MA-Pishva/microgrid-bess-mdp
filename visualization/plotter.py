"""Visualization utilities for the 5x4 Microgrid MDP policy, value landscape, and benchmarks."""

from pathlib import Path

import matplotlib

# Use a non-interactive backend so headless and Wayland environments render cleanly to disk.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from algorithms.dynamic_programming.policy_iteration import PolicyIterationResult
from algorithms.dynamic_programming.value_iteration import ValueIterationResult
from config.params import (
    ACTION_DELTAS,
    ACTION_LABELS,
    BATTERY_LABELS,
    DEPLETION_PENALTY,
    GAMMA,
    GRID_LABELS,
    GRID_TARIFFS,
    N_A,
    N_B,
    N_G,
)
from env.dynamics import state_to_index
from evaluation.analysis import (
    CRNTrajectoryComparison,
    ExtendedAnalysisBundle,
    GammaSensitivityReport,
    PIInitSensitivityReport,
    QAdvantageReport,
    ToleranceStoppingMarker,
    VIPolicyDiscoveryReport,
)
from evaluation.compare import BenchmarkComparisonReport
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# --- Shared Color Palettes & Compact Labels ---
# Distinct, colorblind-friendly palette aligned with ACTION_LABELS:
# [Charge +2, Charge +1, Hold (0), Discharge -1, Discharge -2]
_ACTION_COLORS: tuple[str, ...] = (
    "#1d4ed8",  # Charge +2 (Deep Blue)
    "#0284c7",  # Charge +1 (Sky Teal)
    "#64748b",  # Hold (0)  (Neutral Slate)
    "#ea580c",  # Discharge -1 (Warm Amber-Orange)
    "#b91c1c",  # Discharge -2 (Crimson)
)

# Compact action tags used inside dense 5x4 heatmap cells.
_SHORT_ACTION_LABELS: tuple[str, ...] = (
    "Chg +2",
    "Chg +1",
    "Hold 0",
    "Dis -1",
    "Dis -2",
)

# Policy styling for multi-trajectory CRN rollout plots.
_POLICY_LINE_STYLES: dict[str, tuple[str, str, str, float]] = {
    "Optimal DP (π*)": ("#1d4ed8", "-", "o", 2.4),
    "Myopic Greedy (γ=0)": ("#dc2626", "--", "s", 2.0),
    "Rule-Based Heuristic": ("#16a34a", "-.", "^", 2.0),
}


# --- Core Policy & Value Landscape Figures ---
def plot_optimal_policy_grid(
    policy: np.ndarray,
    V: np.ndarray,
    save_path: str | Path,
) -> Path:
    """Render the 5x4 (Battery SoC vs. Grid Regime) optimal policy and value grid."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    policy_grid = policy.reshape(N_B, N_G)[::-1, :]
    value_grid = V.reshape(N_B, N_G)[::-1, :]

    cmap = ListedColormap(_ACTION_COLORS)
    bounds = np.arange(N_A + 1) - 0.5
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(11, 7.2), dpi=300)
    ax.imshow(policy_grid, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(np.arange(-0.5, N_G, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N_B, 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=2.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(N_G))
    ax.set_xticklabels(
        [f"g={g}\n{GRID_LABELS[g]}" for g in range(N_G)],
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_yticks(np.arange(N_B))
    ax.set_yticklabels(
        [f"b={b} ({BATTERY_LABELS[b]})" for b in reversed(range(N_B))],
        fontsize=10.5,
        fontweight="bold",
    )

    for row_idx, b in enumerate(reversed(range(N_B))):
        for col_idx, g in enumerate(range(N_G)):
            action_idx = int(policy_grid[row_idx, col_idx])
            val = float(value_grid[row_idx, col_idx])
            s_idx = state_to_index((b, g))

            cell_text = (
                f"s={s_idx} ({b},{g})\n"
                f"{ACTION_LABELS[action_idx]}\n"
                f"V* = {val:.2f}"
            )
            ax.text(
                col_idx,
                row_idx,
                cell_text,
                ha="center",
                va="center",
                color="#ffffff",
                fontsize=9.5,
                fontweight="bold",
                linespacing=1.35,
            )

    legend_handles = [
        Patch(facecolor=_ACTION_COLORS[a], edgecolor="#ffffff", label=ACTION_LABELS[a])
        for a in range(N_A)
    ]
    ax.legend(
        handles=legend_handles,
        title="Optimal Action π*(b, g)",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=N_A,
        frameon=True,
        fontsize=9.5,
        title_fontsize=10,
    )

    ax.set_xlabel(
        "Grid & Renewables Regime (g)", fontsize=11.5, fontweight="bold", labelpad=10
    )
    ax.set_ylabel(
        "Battery State of Charge (b)", fontsize=11.5, fontweight="bold", labelpad=10
    )
    ax.set_title(
        "Microgrid BESS — Optimal Policy π*(b, g) & State Value Function V*(b, g)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_value_heatmap(
    V: np.ndarray,
    save_path: str | Path,
) -> Path:
    """Render a continuous 5x4 heatmap of the optimal state-value function V*(b, g)."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    value_grid = V.reshape(N_B, N_G)[::-1, :]

    fig, ax = plt.subplots(figsize=(9.5, 6.4), dpi=300)
    im = ax.imshow(value_grid, cmap="viridis", aspect="auto")

    ax.set_xticks(np.arange(-0.5, N_G, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N_B, 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(N_G))
    ax.set_xticklabels(
        [f"g={g} ({GRID_LABELS[g]})" for g in range(N_G)],
        fontsize=10,
        fontweight="bold",
    )
    ax.set_yticks(np.arange(N_B))
    ax.set_yticklabels(
        [f"b={b} ({BATTERY_LABELS[b]})" for b in reversed(range(N_B))],
        fontsize=10,
        fontweight="bold",
    )

    midpoint = 0.5 * (float(np.min(value_grid)) + float(np.max(value_grid)))
    for row_idx, b in enumerate(reversed(range(N_B))):
        for col_idx, g in enumerate(range(N_G)):
            val = float(value_grid[row_idx, col_idx])
            text_color = "#0f172a" if val > midpoint else "#ffffff"
            ax.text(
                col_idx,
                row_idx,
                f"s={state_to_index((b, g))}\n{val:.3f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Optimal State Value V*(s)", fontsize=10.5, fontweight="bold")

    ax.set_xlabel(
        "Grid & Renewables Regime (g)", fontsize=11, fontweight="bold", labelpad=8
    )
    ax.set_ylabel(
        "Battery State of Charge (b)", fontsize=11, fontweight="bold", labelpad=8
    )
    ax.set_title(
        "Microgrid BESS — Optimal State-Value Landscape V*(b, g)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_q_advantage_heatmap(
    q_advantage: QAdvantageReport,
    save_path: str | Path,
) -> Path:
    """Render a 5x4 heatmap of action-value margins delta_Q*(s) = Q*(s, a*_1) - Q*(s, a*_2).

    Args:
        q_advantage: Computed ``QAdvantageReport`` from ``compute_q_advantage_margins``.
        save_path: Destination image path.

    Returns:
        Path to the saved PNG figure.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    margin_grid = q_advantage.margin_grid[::-1, :]
    best_grid = q_advantage.best_actions.reshape(N_B, N_G)[::-1, :]
    second_grid = q_advantage.second_best_actions.reshape(N_B, N_G)[::-1, :]

    fig, ax = plt.subplots(figsize=(10.6, 6.8), dpi=300)
    im = ax.imshow(margin_grid, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(np.arange(-0.5, N_G, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, N_B, 1), minor=True)
    ax.grid(which="minor", color="#ffffff", linestyle="-", linewidth=2.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xticks(np.arange(N_G))
    ax.set_xticklabels(
        [f"g={g}\n{GRID_LABELS[g]}" for g in range(N_G)],
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_yticks(np.arange(N_B))
    ax.set_yticklabels(
        [f"b={b} ({BATTERY_LABELS[b]})" for b in reversed(range(N_B))],
        fontsize=10.5,
        fontweight="bold",
    )

    midpoint = 0.5 * (float(np.min(margin_grid)) + float(np.max(margin_grid)))
    for row_idx, b in enumerate(reversed(range(N_B))):
        for col_idx, g in enumerate(range(N_G)):
            margin = float(margin_grid[row_idx, col_idx])
            a1 = int(best_grid[row_idx, col_idx])
            a2 = int(second_grid[row_idx, col_idx])
            s_idx = state_to_index((b, g))
            text_color = "#ffffff" if margin > midpoint else "#0f172a"

            cell_text = (
                f"s={s_idx} ({b},{g})\n"
                f"ΔQ* = {margin:.3f}\n"
                f"{_SHORT_ACTION_LABELS[a1]} > {_SHORT_ACTION_LABELS[a2]}"
            )
            ax.text(
                col_idx,
                row_idx,
                cell_text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.0,
                fontweight="bold",
                linespacing=1.3,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(
        r"Action-Value Margin $\Delta Q^*(s) = Q^*(s, a^*_1) - Q^*(s, a^*_2)$",
        fontsize=10.5,
        fontweight="bold",
    )

    ax.set_xlabel(
        "Grid & Renewables Regime (g)", fontsize=11, fontweight="bold", labelpad=8
    )
    ax.set_ylabel(
        "Battery State of Charge (b)", fontsize=11, fontweight="bold", labelpad=8
    )
    ax.set_title(
        f"Optimal Action-Value Margin Heatmap ΔQ*(b, g) "
        f"(min={q_advantage.min_margin:.3f}, mean={q_advantage.mean_margin:.3f}, "
        f"max={q_advantage.max_margin:.3f})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


# --- Convergence, Policy Discovery & Solver Benchmark Figures ---
def plot_vi_convergence(
    delta_history: tuple[float, ...] | list[float],
    save_path: str | Path,
    tolerance_markers: tuple[ToleranceStoppingMarker, ...] | None = None,
) -> Path:
    """Plot semi-log Bellman residuals across Value Iteration with optional theta markers.

    Args:
        delta_history: Sequence of per-iteration Bellman step residuals.
        save_path: Destination image path.
        tolerance_markers: Optional benchmark stopping markers drawn as horizontal
            dashed threshold lines and exact stopping-iteration callouts.

    Returns:
        Path to the saved PNG figure.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    iterations = np.arange(1, len(delta_history) + 1)
    residuals = np.maximum(np.asarray(delta_history, dtype=np.float64), 1e-16)

    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=300)
    ax.plot(
        iterations,
        residuals,
        color="#1d4ed8",
        linewidth=2.2,
        label=r"Bellman Step Residual $\|V_k - V_{k-1}\|_\infty$",
        zorder=3,
    )

    if tolerance_markers:
        marker_colors = (
            "#0f766e",
            "#0284c7",
            "#7c3aed",
            "#ea580c",
            "#dc2626",
            "#be185d",
        )
        max_iter = len(delta_history)
        sorted_markers = sorted(tolerance_markers, key=lambda m: m.theta, reverse=True)
        for idx, marker in enumerate(sorted_markers):
            color = marker_colors[idx % len(marker_colors)]
            ax.axhline(
                marker.theta,
                color=color,
                linestyle="--",
                linewidth=1.1,
                alpha=0.72,
                zorder=2,
            )
            if 1 <= marker.iteration <= max_iter:
                y_val = max(marker.delta, 1e-16)
                ax.scatter(
                    [marker.iteration],
                    [y_val],
                    color=color,
                    edgecolor="#ffffff",
                    s=54,
                    zorder=5,
                )
                # Alternate vertical offset gently to keep callouts uncluttered
                y_offset = 10 if idx % 2 == 0 else -16
                x_offset = -52 if marker.iteration > 0.85 * max_iter else 8
                ax.annotate(
                    f"θ={marker.theta:.0e} (k={marker.iteration})",
                    xy=(marker.iteration, y_val),
                    xytext=(x_offset, y_offset),
                    textcoords="offset points",
                    fontsize=8.5,
                    fontweight="bold",
                    color=color,
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "#ffffff",
                        "edgecolor": color,
                        "alpha": 0.9,
                    },
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9},
                    zorder=6,
                )

    ax.set_yscale("log")
    y_min = float(np.min(residuals))
    if tolerance_markers:
        y_min = min(y_min, min(m.theta for m in tolerance_markers))
    ax.set_ylim(max(y_min * 0.15, 1e-16), float(np.max(residuals)) * 4.0)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)

    ax.set_xlabel("Bellman Backup Iteration (k)", fontsize=11, fontweight="bold")
    ax.set_ylabel(
        r"Bellman Residual $\max_s |V_k(s) - V_{k-1}(s)|$",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_title(
        f"Value Iteration Convergence & Tolerance Stopping Markers (γ = {GAMMA:.2f})",
        fontsize=12.2,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="upper right", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_vi_policy_discovery(
    discovery: VIPolicyDiscoveryReport,
    save_path: str | Path,
) -> Path:
    """Plot VI Policy Discovery Hamming distance alongside semi-log Bellman residual.

    Args:
        discovery: ``VIPolicyDiscoveryReport`` from ``analyze_vi_policy_discovery``.
        save_path: Destination image path.

    Returns:
        Path to the saved PNG figure.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    iters = discovery.iterations
    hamming = np.asarray(discovery.hamming_distances, dtype=np.int64)
    residuals = np.maximum(np.asarray(discovery.delta_history, dtype=np.float64), 1e-16)

    fig, ax_ham = plt.subplots(figsize=(10.6, 5.4), dpi=300)
    ax_res = ax_ham.twinx()

    line_ham = ax_ham.step(
        iters,
        hamming,
        where="post",
        color="#1d4ed8",
        linewidth=2.3,
        label=r"Policy Hamming Distance $\sum_s \mathbb{I}[\pi_k(s) \neq \pi^*(s)]$",
        zorder=4,
    )
    line_res = ax_res.plot(
        iters,
        residuals,
        color="#ea580c",
        linewidth=1.9,
        linestyle="--",
        alpha=0.9,
        label=r"Bellman Residual $\|V_k - V_{k-1}\|_\infty$ (log scale)",
        zorder=3,
    )

    k_disc = discovery.discovery_iteration
    disc_line = ax_ham.axvline(
        k_disc,
        color="#16a34a",
        linestyle=":",
        linewidth=2.2,
        label=f"Exact π* Discovered (k = {k_disc})",
        zorder=5,
    )

    y_annot = max(int(np.max(hamming)) * 0.62, 2.0)
    x_annot_offset = 14 if k_disc < 0.72 * len(iters) else -160
    ax_ham.annotate(
        f"Exact π* locked in at k = {k_disc}\n"
        f"(vs. {len(iters)} iters for θ = {discovery.tolerance_markers[-1].theta:.0e})",
        xy=(k_disc, 0.0),
        xytext=(x_annot_offset, 48),
        textcoords="offset points",
        fontsize=9.0,
        fontweight="bold",
        color="#15803d",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#f0fdf4",
            "edgecolor": "#16a34a",
            "alpha": 0.95,
        },
        arrowprops={"arrowstyle": "->", "color": "#16a34a", "lw": 1.4},
        zorder=6,
    )

    ax_ham.set_ylim(-0.6, max(int(np.max(hamming)) + 1.8, y_annot + 1.0))
    ax_ham.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_ham.set_xlabel("Bellman Backup Iteration (k)", fontsize=11, fontweight="bold")
    ax_ham.set_ylabel(
        "Disagreeing States vs. π* (Hamming Distance)",
        fontsize=10.5,
        fontweight="bold",
        color="#1d4ed8",
    )
    ax_ham.tick_params(axis="y", labelcolor="#1d4ed8")
    ax_ham.grid(True, linestyle="--", alpha=0.38)

    ax_res.set_yscale("log")
    ax_res.set_ylabel(
        r"Bellman Residual $\max_s |V_k(s) - V_{k-1}(s)|$",
        fontsize=10.5,
        fontweight="bold",
        color="#ea580c",
    )
    ax_res.tick_params(axis="y", labelcolor="#ea580c")

    handles = [*line_ham, *line_res, disc_line]
    labels = [str(h.get_label()) for h in handles]
    ax_ham.legend(handles, labels, loc="upper right", frameon=True, fontsize=9.0)

    ax_ham.set_title(
        "Value Iteration Policy Discovery Curve (π_k → π*) vs. Residual Decay",
        fontsize=12.2,
        fontweight="bold",
        pad=12,
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_pi_initial_policy_sensitivity(
    sensitivity: PIInitSensitivityReport,
    save_path: str | Path,
) -> Path:
    """Plot PI outer-iteration policy changes and value errors across starting policies.

    Args:
        sensitivity: ``PIInitSensitivityReport`` from
            ``analyze_pi_initial_policy_sensitivity``.
        save_path: Destination image path.

    Returns:
        Path to the saved PNG figure.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    structured_styles: dict[str, tuple[str, str, str, float]] = {
        "All Charge +2": ("#1d4ed8", "-", "o", 2.3),
        "All Hold (0)": ("#16a34a", "-", "s", 2.3),
        "All Discharge -2": ("#dc2626", "-", "^", 2.3),
    }
    random_palette = ("#7c3aed", "#0284c7", "#d97706", "#0f766e", "#be185d", "#64748b")

    fig, (ax_chg, ax_err) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=300)

    rand_idx = 0
    for run in sensitivity.runs:
        if run.label in structured_styles:
            color, ls, marker, lw = structured_styles[run.label]
            alpha = 0.95
            zorder = 4
        else:
            color = random_palette[rand_idx % len(random_palette)]
            ls, marker, lw, alpha, zorder = "--", "D", 1.5, 0.78, 3
            rand_idx += 1

        k_chg = np.arange(1, len(run.policy_changes_history) + 1)
        ax_chg.plot(
            k_chg,
            run.policy_changes_history,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=5.5,
            alpha=alpha,
            label=f"{run.label} ({run.outer_iterations} iters)",
            zorder=zorder,
        )

        k_err = np.arange(1, len(run.value_error_history) + 1)
        err_vals = np.maximum(np.asarray(run.value_error_history, dtype=np.float64), 1e-16)
        ax_err.plot(
            k_err,
            err_vals,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=5.5,
            alpha=alpha,
            label=run.label,
            zorder=zorder,
        )

    ax_chg.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_chg.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_chg.set_ylim(bottom=-0.5)
    ax_chg.set_xlabel("Outer Policy-Improvement Iteration (k)", fontsize=10.5, fontweight="bold")
    ax_chg.set_ylabel("States Changing Action", fontsize=10.5, fontweight="bold")
    ax_chg.set_title("State-Action Updates per Outer Iteration", fontsize=11.5, fontweight="bold")
    ax_chg.grid(True, linestyle="--", alpha=0.45)
    ax_chg.legend(frameon=True, fontsize=8.3, loc="upper right")

    ax_err.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_err.set_yscale("log")
    ax_err.set_xlabel("Outer Policy-Improvement Iteration (k)", fontsize=10.5, fontweight="bold")
    ax_err.set_ylabel(r"Value Error $\|V^{(k)} - V^*\|_\infty$ (log scale)", fontsize=10.5, fontweight="bold")
    ax_err.set_title("Convergence to Unique Optimal Value V*", fontsize=11.5, fontweight="bold")
    ax_err.grid(True, which="both", linestyle="--", alpha=0.4)

    status_tag = (
        "All Initializations Converged to Identical π*"
        if sensitivity.all_converged_to_unique_optimum
        else "Convergence Discrepancy Detected"
    )
    fig.suptitle(
        f"Policy Iteration Initialization Sensitivity ({sensitivity.eval_method.title()} Eval) — {status_tag}",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_dp_solver_benchmark(
    report: BenchmarkComparisonReport,
    save_path: str | Path,
) -> Path:
    """Plot 3-way runtime and sweep/solve count for VI, Iterative PI, and Exact-Solve PI."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = report.solver_benchmarks
    labels = [f"{r.theta:.0e}" for r in rows]
    vi_ms = [r.vi_time_ms for r in rows]
    pi_iter_ms = [r.pi_time_ms for r in rows]
    pi_exact_ms = [r.pi_exact_time_ms for r in rows]

    vi_sweeps = [r.vi_iterations for r in rows]
    pi_iter_sweeps = [r.pi_total_sweeps for r in rows]
    pi_exact_solves = [max(r.pi_exact_total_sweeps, 1) for r in rows]

    x = np.arange(len(labels))
    width = 0.26

    fig, (ax_time, ax_sweeps) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300)

    # Panel 1: Mean Wall-Clock Runtime (ms)
    bars_t_vi = ax_time.bar(
        x - width, vi_ms, width, label="Value Iteration", color="#1d4ed8"
    )
    bars_t_pi = ax_time.bar(
        x, pi_iter_ms, width, label="Iterative Policy Iteration", color="#ea580c"
    )
    bars_t_ex = ax_time.bar(
        x + width, pi_exact_ms, width, label="Exact-Solve Policy Iteration", color="#16a34a"
    )
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax_time.set_xlabel("Convergence Tolerance (θ)", fontsize=10.5, fontweight="bold")
    ax_time.set_ylabel("Mean Wall-Clock Runtime (ms)", fontsize=10.5, fontweight="bold")
    ax_time.set_title("3-Way DP Solver Runtime Comparison", fontsize=11.5, fontweight="bold")
    ax_time.grid(axis="y", linestyle="--", alpha=0.45)
    ax_time.legend(frameon=True, fontsize=9.0, loc="upper left")

    max_ms = max((*vi_ms, *pi_iter_ms, *pi_exact_ms, 0.1))
    ax_time.set_ylim(0.0, max_ms * 1.18)
    for bar in (*bars_t_vi, *bars_t_pi, *bars_t_ex):
        h = bar.get_height()
        ax_time.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_ms * 0.015,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
        )

    # Panel 2: Bellman Sweeps / Linear System Solves (log scale for cross-order visibility)
    bars_s_vi = ax_sweeps.bar(
        x - width, vi_sweeps, width, label="Value Iteration (Bellman Sweeps)", color="#1d4ed8"
    )
    bars_s_pi = ax_sweeps.bar(
        x,
        pi_iter_sweeps,
        width,
        label="Iterative PI (Total Eval Sweeps)",
        color="#ea580c",
    )
    bars_s_ex = ax_sweeps.bar(
        x + width,
        pi_exact_solves,
        width,
        label="Exact-Solve PI (Linear Solves)",
        color="#16a34a",
    )
    ax_sweeps.set_yscale("log")
    ax_sweeps.set_xticks(x)
    ax_sweeps.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax_sweeps.set_xlabel("Convergence Tolerance (θ)", fontsize=10.5, fontweight="bold")
    ax_sweeps.set_ylabel("Sweeps / Linear Solves (log scale)", fontsize=10.5, fontweight="bold")
    ax_sweeps.set_title("3-Way DP Computational Work Comparison", fontsize=11.5, fontweight="bold")
    ax_sweeps.grid(axis="y", which="both", linestyle="--", alpha=0.4)
    ax_sweeps.legend(frameon=True, fontsize=8.8, loc="upper left")

    max_sweeps = max((*vi_sweeps, *pi_iter_sweeps, *pi_exact_solves, 10))
    ax_sweeps.set_ylim(0.6, max_sweeps * 3.8)
    for bar, true_val in (
        *zip(bars_s_vi, vi_sweeps),
        *zip(bars_s_pi, pi_iter_sweeps),
        *zip(bars_s_ex, [r.pi_exact_total_sweeps for r in rows]),
    ):
        h = bar.get_height()
        ax_sweeps.text(
            bar.get_x() + bar.get_width() / 2,
            h * 1.15,
            f"{true_val}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


# --- Policy Economic Comparisons & Rollout Trajectories ---
def plot_policy_comparison(
    report: BenchmarkComparisonReport,
    save_path: str | Path,
) -> Path:
    """Plot analytical value and battery depletion rate across DP optimal and baseline policies."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = report.policy_evaluations
    names = [r.policy_name for r in rows]
    exact_values = [r.analytical_mean_value for r in rows]
    mc_returns = [r.mc_mean_discounted_return for r in rows]
    depletion_rates = [r.mc_depletion_rate_pct for r in rows]

    x = np.arange(len(names))
    width = 0.36

    fig, (ax_val, ax_dep) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    # Panel 1: Exact Analytical E[V^pi] vs Empirical Monte Carlo Return
    bars_exact = ax_val.bar(
        x - width / 2,
        exact_values,
        width,
        label="Exact Analytical E[V^π]",
        color="#1d4ed8",
    )
    bars_mc = ax_val.bar(
        x + width / 2,
        mc_returns,
        width,
        label="Monte Carlo Return",
        color="#0284c7",
    )
    ax_val.axhline(0.0, color="#334155", linewidth=1.0)
    ax_val.set_xticks(x)
    ax_val.set_xticklabels(
        names, rotation=18, ha="right", fontsize=9.5, fontweight="bold"
    )
    ax_val.set_ylabel("Expected Discounted Return", fontsize=10.5, fontweight="bold")
    ax_val.set_title(
        "Economic Performance: Optimal DP vs. Baselines", fontsize=11.5, fontweight="bold"
    )
    ax_val.grid(axis="y", linestyle="--", alpha=0.45)
    ax_val.legend(frameon=True, fontsize=9)

    for bar in (*bars_exact, *bars_mc):
        h = bar.get_height()
        offset = 0.35 if h >= 0 else -1.1
        ax_val.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            f"{h:.1f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8,
            fontweight="bold",
        )

    # Panel 2: Battery Depletion Rate (%)
    bar_colors = ["#16a34a" if i == 0 else "#dc2626" for i in range(len(names))]
    bars_dep = ax_dep.bar(x, depletion_rates, width=0.52, color=bar_colors)
    ax_dep.set_xticks(x)
    ax_dep.set_xticklabels(
        names, rotation=18, ha="right", fontsize=9.5, fontweight="bold"
    )
    ax_dep.set_ylabel(
        "Empty Battery Frequency (% of steps at b'=0)", fontsize=10.5, fontweight="bold"
    )
    ax_dep.set_title(
        "Operational Reliability: Battery Depletion Risk", fontsize=11.5, fontweight="bold"
    )
    ax_dep.grid(axis="y", linestyle="--", alpha=0.45)

    for bar in bars_dep:
        h = bar.get_height()
        ax_dep.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.4,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_economic_breakdown(
    report: BenchmarkComparisonReport,
    save_path: str | Path,
) -> Path:
    """Plot positive Trade Profit vs. negative Degradation Cost and Depletion Penalty.

    Args:
        report: ``BenchmarkComparisonReport`` containing Monte Carlo economic components.
        save_path: Destination image path.

    Returns:
        Path to the saved PNG figure.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = report.policy_evaluations
    names = [r.policy_name for r in rows]
    trade_profit = np.array([r.mc_mean_episode_trade_profit for r in rows], dtype=np.float64)
    neg_degradation = np.array([-r.mc_mean_episode_degradation for r in rows], dtype=np.float64)
    neg_depletion = np.array(
        [-r.mc_mean_episode_depletion_penalty for r in rows], dtype=np.float64
    )
    net_episode_return = trade_profit + neg_degradation + neg_depletion

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12.2, 5.8), dpi=300)

    bars_trade = ax.bar(
        x - width,
        trade_profit,
        width,
        label="Energy Arbitrage Trade Profit (+)",
        color="#16a34a",
    )
    bars_deg = ax.bar(
        x,
        neg_degradation,
        width,
        label="Battery Degradation Cost (-)",
        color="#f59e0b",
    )
    bars_dep = ax.bar(
        x + width,
        neg_depletion,
        width,
        label="Depletion Safety Penalty (-)",
        color="#dc2626",
    )

    ax.scatter(
        x,
        net_episode_return,
        color="#0f172a",
        edgecolor="#ffffff",
        marker="D",
        s=72,
        zorder=6,
        label="Net Mean Episode Return",
    )

    ax.axhline(0.0, color="#1e293b", linewidth=1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    y_top = float(max(np.max(trade_profit), np.max(net_episode_return), 20.0))
    y_bot = float(
        min(
            np.min(neg_depletion),
            np.min(neg_degradation),
            np.min(net_episode_return),
            -20.0,
        )
    )
    y_span = max(y_top - y_bot, 1.0)
    ax.set_ylim(y_bot - 0.14 * y_span, y_top + 0.14 * y_span)

    for bar in (*bars_trade, *bars_deg, *bars_dep):
        h = bar.get_height()
        if abs(h) < 1e-6:
            continue
        offset = 0.015 * y_span if h >= 0 else -0.018 * y_span
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            f"{h:+.1f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=7.6,
            fontweight="bold",
            color="#1e293b",
        )

    for idx, net_val in enumerate(net_episode_return):
        ax.annotate(
            f"Net: {net_val:+.1f}",
            xy=(idx, net_val),
            xytext=(0, 10 if net_val >= 0 else -16),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "#f8fafc",
                "edgecolor": "#475569",
                "alpha": 0.92,
            },
            zorder=7,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        names, rotation=16, ha="right", fontsize=9.8, fontweight="bold"
    )
    ax.set_ylabel("Mean Episode Economic Value (per 100 steps)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Episode Economic Decomposition: Arbitrage Profit vs. Degradation & Depletion Costs",
        fontsize=12.2,
        fontweight="bold",
        pad=12,
    )
    ax.legend(frameon=True, fontsize=9.2, ncol=2, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_trajectory_comparison(
    crn_comparison: CRNTrajectoryComparison,
    save_path: str | Path,
) -> Path:
    """Render a 4-panel Common Random Numbers (CRN) rollout comparison figure.

    Panels:
      1. Exogenous grid regime & electricity tariff g_t.
      2. Battery SoC b_t highlighting depletion events (b'=0, penalty = 6.0).
      3. Selected charge/discharge actions a_t.
      4. Cumulative discounted return sum_{tau <= t} gamma^tau r_tau.

    Args:
        crn_comparison: ``CRNTrajectoryComparison`` from ``simulate_crn_trajectories``.
        save_path: Destination image path.

    Returns:
        Path to the saved PNG figure.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    horizon = crn_comparison.horizon
    t_states = np.arange(0, horizon + 1)
    t_actions = np.arange(0, horizon)
    t_returns = np.arange(1, horizon + 1)

    fig, (ax_grid, ax_soc, ax_act, ax_ret) = plt.subplots(
        4, 1, figsize=(12.6, 12.2), dpi=300, sharex=True
    )

    # Panel 1: Exogenous Grid Regime & Tariff g_t
    ax_grid.step(
        t_states,
        crn_comparison.grid_tariffs,
        where="post",
        color="#334155",
        linewidth=2.2,
        label="Grid Tariff ($/step)",
    )
    ax_grid.fill_between(
        t_states,
        0.0,
        crn_comparison.grid_tariffs,
        step="post",
        color="#cbd5e1",
        alpha=0.35,
    )
    ax_grid.set_yticks(GRID_TARIFFS)
    ax_grid.set_yticklabels(
        [f"{GRID_LABELS[g]} ({GRID_TARIFFS[g]:.1f})" for g in range(N_G)],
        fontsize=8.8,
        fontweight="bold",
    )
    ax_grid.set_ylim(0.0, float(np.max(GRID_TARIFFS)) + 0.8)
    ax_grid.set_ylabel("Grid Regime & Tariff", fontsize=10.2, fontweight="bold")
    ax_grid.set_title(
        f"40-Step Common Random Numbers (CRN) Rollout Comparison "
        f"(seed={crn_comparison.seed}, start=b{crn_comparison.start_state[0]},g{crn_comparison.start_state[1]})",
        fontsize=12.6,
        fontweight="bold",
        pad=10,
    )
    ax_grid.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Battery SoC b_t & Depletion Events
    ax_soc.axhspan(
        -0.28,
        0.28,
        color="#fecaca",
        alpha=0.45,
        label=f"Depletion Zone (b'=0, Penalty = {DEPLETION_PENALTY:.1f})",
    )
    ax_soc.axhline(0.0, color="#b91c1c", linestyle=":", linewidth=1.2)

    fallback_palette = ("#7c3aed", "#0284c7", "#d97706")
    action_deltas_arr = np.asarray(ACTION_DELTAS, dtype=np.int64)

    for idx, traj in enumerate(crn_comparison.trajectories):
        if traj.policy_name in _POLICY_LINE_STYLES:
            color, ls, marker, lw = _POLICY_LINE_STYLES[traj.policy_name]
        else:
            color = fallback_palette[idx % len(fallback_palette)]
            ls, marker, lw = "-", "o", 1.9

        ax_soc.plot(
            t_states,
            traj.battery_levels,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=lw,
            markersize=4.5,
            alpha=0.92,
            label=f"{traj.policy_name} (depletions={traj.depletion_count})",
            zorder=4,
        )

        # Highlight exact empty-battery transitions with crisp red X markers
        depl_indices = np.flatnonzero(traj.depleted_steps) + 1
        if depl_indices.size > 0:
            ax_soc.scatter(
                depl_indices,
                np.zeros_like(depl_indices),
                color="#991b1b",
                marker="x",
                s=56,
                linewidths=2.0,
                zorder=6,
            )

        # Panel 3: Selected Action Deltas (Charge +2 .. Discharge -2)
        chosen_deltas = action_deltas_arr[traj.actions]
        ax_act.step(
            t_actions,
            chosen_deltas,
            where="post",
            color=color,
            linestyle=ls,
            linewidth=lw * 0.9,
            alpha=0.88,
            label=traj.policy_name,
        )

        # Panel 4: Cumulative Discounted Return
        ax_ret.plot(
            t_returns,
            traj.cumulative_discounted_returns,
            color=color,
            linestyle=ls,
            marker=marker,
            markevery=4,
            linewidth=lw,
            markersize=4.8,
            label=f"{traj.policy_name} (G_T = {traj.total_discounted_return:+.2f})",
        )

    ax_soc.set_yticks(np.arange(N_B))
    ax_soc.set_yticklabels(
        [f"b={b} ({BATTERY_LABELS[b]})" for b in range(N_B)],
        fontsize=8.8,
        fontweight="bold",
    )
    ax_soc.set_ylim(-0.35, N_B - 0.6)
    ax_soc.set_ylabel("Battery SoC (b_t)", fontsize=10.2, fontweight="bold")
    ax_soc.grid(True, linestyle="--", alpha=0.4)
    ax_soc.legend(loc="upper right", frameon=True, fontsize=8.6, ncol=2)

    ax_act.axhline(0.0, color="#64748b", linewidth=0.9, linestyle=":")
    ax_act.set_yticks([-2, -1, 0, 1, 2])
    ax_act.set_yticklabels(
        ["Discharge -2", "Discharge -1", "Hold (0)", "Charge +1", "Charge +2"],
        fontsize=8.8,
        fontweight="bold",
    )
    ax_act.set_ylim(-2.4, 2.4)
    ax_act.set_ylabel("Control Action (a_t)", fontsize=10.2, fontweight="bold")
    ax_act.grid(True, linestyle="--", alpha=0.4)
    ax_act.legend(loc="upper right", frameon=True, fontsize=8.6, ncol=3)

    ax_ret.axhline(0.0, color="#334155", linewidth=1.0)
    ax_ret.set_xlim(0, horizon)
    ax_ret.set_xlabel("Control Time Step (t)", fontsize=11, fontweight="bold")
    ax_ret.set_ylabel(
        r"Cumulative Return $\sum_{\tau=0}^{t-1} \gamma^\tau r_\tau$",
        fontsize=10.2,
        fontweight="bold",
    )
    ax_ret.grid(True, linestyle="--", alpha=0.4)
    ax_ret.legend(loc="upper left", frameon=True, fontsize=8.8)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


# --- Parameter Sensitivity Figures ---
def plot_parameter_sensitivity(
    gamma_report: GammaSensitivityReport,
    save_path: str | Path,
) -> Path:
    """Plot optimal action-type shares and depletion risk across discount factors gamma.

    Args:
        gamma_report: ``GammaSensitivityReport`` from ``analyze_gamma_sensitivity``.
        save_path: Destination image path.

    Returns:
        Path to the saved PNG figure.
    """
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = gamma_report.rows
    gammas = [r.gamma for r in rows]
    labels = [f"γ = {g:.2f}" for g in gammas]
    x = np.arange(len(rows))

    charge_shares = np.array([r.charge_share_pct for r in rows], dtype=np.float64)
    hold_shares = np.array([r.hold_share_pct for r in rows], dtype=np.float64)
    discharge_shares = np.array([r.discharge_share_pct for r in rows], dtype=np.float64)

    exact_depl = np.array([r.analytical_depletion_rate_pct for r in rows], dtype=np.float64)
    mc_depl = np.array([r.mc_depletion_rate_pct for r in rows], dtype=np.float64)

    fig, (ax_act, ax_risk) = plt.subplots(1, 2, figsize=(13.4, 5.4), dpi=300)

    # Panel 1: Stacked Optimal Policy Action-Type Shares (%)
    width = 0.56
    ax_act.bar(x, charge_shares, width, label="Charge (+1 / +2)", color="#1d4ed8")
    ax_act.bar(
        x,
        hold_shares,
        width,
        bottom=charge_shares,
        label="Hold (0)",
        color="#64748b",
    )
    ax_act.bar(
        x,
        discharge_shares,
        width,
        bottom=charge_shares + hold_shares,
        label="Discharge (-1 / -2)",
        color="#ea580c",
    )

    for idx in range(len(rows)):
        segments = (
            (charge_shares[idx], charge_shares[idx] / 2.0),
            (hold_shares[idx], charge_shares[idx] + hold_shares[idx] / 2.0),
            (
                discharge_shares[idx],
                charge_shares[idx] + hold_shares[idx] + discharge_shares[idx] / 2.0,
            ),
        )
        for pct, y_center in segments:
            if pct >= 8.0:
                ax_act.text(
                    idx,
                    y_center,
                    f"{pct:.0f}%",
                    ha="center",
                    va="center",
                    color="#ffffff",
                    fontsize=8.6,
                    fontweight="bold",
                )

    ax_act.set_xticks(x)
    ax_act.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax_act.set_ylim(0.0, 108.0)
    ax_act.set_xlabel("Discount Factor (γ)", fontsize=10.5, fontweight="bold")
    ax_act.set_ylabel("Optimal Policy Action Share (% of states)", fontsize=10.5, fontweight="bold")
    ax_act.set_title("Policy Structure Shift Across Planning Horizons", fontsize=11.5, fontweight="bold")
    ax_act.grid(axis="y", linestyle="--", alpha=0.4)
    ax_act.legend(frameon=True, fontsize=8.8, loc="upper right")

    # Panel 2: Analytical vs. Monte Carlo Battery Depletion Risk
    ax_risk.plot(
        x,
        exact_depl,
        color="#dc2626",
        linestyle="-",
        marker="o",
        linewidth=2.3,
        markersize=6.5,
        label=f"Exact Markov Depletion Risk (H={gamma_report.horizon})",
    )
    ax_risk.plot(
        x,
        mc_depl,
        color="#0284c7",
        linestyle="--",
        marker="s",
        linewidth=2.0,
        markersize=5.8,
        label=f"Monte Carlo Depletion Risk (N={gamma_report.n_episodes})",
    )

    # Mark baseline GAMMA (0.95) if included in the sweep
    baseline_matches = [i for i, g in enumerate(gammas) if np.isclose(g, GAMMA)]
    if baseline_matches:
        b_idx = baseline_matches[0]
        ax_risk.axvline(
            b_idx,
            color="#16a34a",
            linestyle=":",
            linewidth=1.8,
            label=f"Baseline γ = {GAMMA:.2f}",
        )

    max_risk = float(max(np.max(exact_depl), np.max(mc_depl), 5.0))
    ax_risk.set_ylim(0.0, max_risk * 1.18)
    for idx, val in enumerate(exact_depl):
        ax_risk.text(
            idx,
            val + max_risk * 0.03,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#991b1b",
        )

    ax_risk.set_xticks(x)
    ax_risk.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax_risk.set_xlabel("Discount Factor (γ)", fontsize=10.5, fontweight="bold")
    ax_risk.set_ylabel("Empty Battery Frequency (% of steps at b'=0)", fontsize=10.5, fontweight="bold")
    ax_risk.set_title("Depletion Risk vs. Lookahead Discount Factor", fontsize=11.5, fontweight="bold")
    ax_risk.grid(True, linestyle="--", alpha=0.45)
    ax_risk.legend(frameon=True, fontsize=8.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


# --- End-to-End Plot Suite Generator ---
def generate_all_plots(
    vi_result: ValueIterationResult,
    pi_result: PolicyIterationResult,
    comparison_report: BenchmarkComparisonReport,
    output_dir: str | Path = "results",
    extended_analysis: ExtendedAnalysisBundle | None = None,
) -> list[Path]:
    """Generate and save all core and extended diagnostic figures to disk.

    Args:
        vi_result: Converged ``ValueIterationResult``.
        pi_result: Converged ``PolicyIterationResult``.
        comparison_report: ``BenchmarkComparisonReport`` with 3-way benchmarks and baselines.
        output_dir: Directory where PNG figures will be written.
        extended_analysis: Optional ``ExtendedAnalysisBundle`` enabling tolerance
            markers on VI convergence plus all extended diagnostic plots.

    Returns:
        Ordered list of ``Path`` objects for every generated PNG figure.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    vi_deltas = (
        extended_analysis.vi_policy_discovery.delta_history
        if extended_analysis is not None
        else vi_result.delta_history
    )
    vi_markers = (
        extended_analysis.vi_policy_discovery.tolerance_markers
        if extended_analysis is not None
        else None
    )

    saved_paths: list[Path] = [
        plot_optimal_policy_grid(
            policy=pi_result.policy,
            V=pi_result.V,
            save_path=out_path / "optimal_policy_grid.png",
        ),
        plot_value_heatmap(
            V=vi_result.V,
            save_path=out_path / "optimal_value_heatmap.png",
        ),
        plot_vi_convergence(
            delta_history=vi_deltas,
            save_path=out_path / "value_iteration_convergence.png",
            tolerance_markers=vi_markers,
        ),
        plot_policy_comparison(
            report=comparison_report,
            save_path=out_path / "policy_comparison.png",
        ),
        plot_dp_solver_benchmark(
            report=comparison_report,
            save_path=out_path / "dp_solver_benchmark.png",
        ),
        plot_economic_breakdown(
            report=comparison_report,
            save_path=out_path / "economic_breakdown.png",
        ),
    ]

    if extended_analysis is not None:
        saved_paths.extend(
            [
                plot_trajectory_comparison(
                    crn_comparison=extended_analysis.crn_trajectories,
                    save_path=out_path / "trajectory_comparison.png",
                ),
                plot_pi_initial_policy_sensitivity(
                    sensitivity=extended_analysis.pi_sensitivity,
                    save_path=out_path / "pi_initial_policy_sensitivity.png",
                ),
                plot_vi_policy_discovery(
                    discovery=extended_analysis.vi_policy_discovery,
                    save_path=out_path / "vi_policy_discovery.png",
                ),
                plot_q_advantage_heatmap(
                    q_advantage=extended_analysis.q_advantage,
                    save_path=out_path / "q_advantage_heatmap.png",
                ),
                plot_parameter_sensitivity(
                    gamma_report=extended_analysis.gamma_sensitivity,
                    save_path=out_path / "parameter_sensitivity.png",
                ),
            ]
        )

    return saved_paths