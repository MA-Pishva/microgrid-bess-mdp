"""Comprehensive pytest suite for Dynamic Programming solvers (VI and PI).

Run via pytest:
    pytest evaluation/test_dp_solvers.py -v
"""

import numpy as np
import pytest
from algorithms.dynamic_programming import (
    solve_policy_iteration,
    solve_value_iteration,
)
from env.microgrid_env import MicrogridEnv


# --- Local Analytical Helper ---
def _exact_policy_value(env: MicrogridEnv, policy: np.ndarray) -> np.ndarray:
    """Solve (I - gamma * P^pi) V^pi = R^pi independently for consistency assertions."""
    state_idx = np.arange(env.n_states)
    P_pi = env.P[state_idx, policy]
    R_pi = env.expected_rewards[state_idx, policy]
    system = np.eye(env.n_states, dtype=np.float64) - env.gamma * P_pi
    return np.linalg.solve(system, R_pi)


# --- Normal Convergence & Cross-Solver Agreement ---
def test_vi_and_pi_normal_convergence_and_exact_agreement() -> None:
    """Verify VI, iterative PI, and exact PI converge to identical (V*, Q*, pi*)."""
    env = MicrogridEnv(seed=42)
    theta = 1e-10
    state_idx = np.arange(env.n_states)

    vi_res = solve_value_iteration(env, theta=theta)
    pi_iter = solve_policy_iteration(env, theta=theta, eval_method="iterative")
    pi_exact = solve_policy_iteration(env, theta=theta, eval_method="exact")

    assert vi_res.converged is True
    assert vi_res.termination_reason == "converged"
    assert vi_res.delta_history[-1] < theta
    assert vi_res.bellman_residual <= env.gamma * vi_res.delta_history[-1] + 1e-14

    assert pi_iter.converged is True
    assert pi_iter.eval_converged is True
    assert pi_iter.eval_method == "iterative"
    assert pi_iter.termination_reason == "converged"
    assert pi_iter.policy_changes_history[-1] == 0
    assert len(pi_iter.value_history) == pi_iter.iterations

    assert pi_exact.converged is True
    assert pi_exact.eval_converged is True
    assert pi_exact.eval_method == "exact"
    assert pi_exact.termination_reason == "converged"
    assert pi_exact.total_eval_sweeps == pi_exact.iterations
    assert pi_exact.policy_changes_history[-1] == 0
    assert len(pi_exact.value_history) == pi_exact.iterations

    # Exact policy agreement and tight numerical agreement on V* and Q*
    assert np.array_equal(vi_res.policy, pi_iter.policy)
    assert np.array_equal(pi_iter.policy, pi_exact.policy)
    assert np.allclose(vi_res.V, pi_exact.V, atol=1e-7)
    assert np.allclose(pi_iter.V, pi_exact.V, atol=1e-7)
    assert np.allclose(vi_res.Q, pi_exact.Q, atol=1e-7)
    assert np.allclose(pi_iter.Q, pi_exact.Q, atol=1e-7)

    # Bellman optimality equations hold for all three solvers
    for res in (vi_res, pi_iter, pi_exact):
        recomputed_q = env.expected_rewards + env.gamma * (env.P @ res.V)
        assert np.allclose(res.Q, recomputed_q, atol=1e-12)
        assert np.allclose(res.V, np.max(res.Q, axis=1), atol=1e-7)
        assert np.allclose(res.V, res.Q[state_idx, res.policy], atol=1e-7)


def test_pi_exact_vs_iterative_equivalence() -> None:
    """Verify exact and iterative PI follow equivalent policy improvement paths."""
    env = MicrogridEnv(seed=42)
    pi_iter = solve_policy_iteration(env, theta=1e-11, eval_method="iterative")
    pi_exact = solve_policy_iteration(env, theta=1e-11, eval_method="exact")

    assert pi_iter.converged is True
    assert pi_exact.converged is True
    assert pi_iter.iterations == pi_exact.iterations
    assert pi_iter.policy_changes_history == pi_exact.policy_changes_history
    assert np.array_equal(pi_iter.policy, pi_exact.policy)
    assert np.allclose(pi_iter.V, pi_exact.V, atol=1e-9)
    assert np.allclose(pi_iter.Q, pi_exact.Q, atol=1e-9)

    for v_iter, v_exact in zip(pi_iter.value_history, pi_exact.value_history):
        assert np.allclose(v_iter, v_exact, atol=1e-9)


# --- Custom Initial Policy & Input Validation ---
def test_pi_custom_initial_policy_convergence_and_non_mutation() -> None:
    """Verify PI reaches unique (V*, pi*) from diverse initial policies without mutation."""
    env = MicrogridEnv(seed=42)
    ref = solve_policy_iteration(env, theta=1e-10, eval_method="exact")

    rng = np.random.default_rng(12345)
    starting_policies = [
        np.full(env.n_states, 0, dtype=np.int64),  # All Charge +2
        np.full(env.n_states, 2, dtype=np.int64),  # All Hold (0)
        np.full(env.n_states, 4, dtype=np.int64),  # All Discharge -2
        rng.integers(0, env.n_actions, size=env.n_states, dtype=np.int64),
        rng.integers(0, env.n_actions, size=env.n_states, dtype=np.int64),
    ]

    for start_pi in starting_policies:
        snapshot = start_pi.copy()
        res_iter = solve_policy_iteration(
            env, theta=1e-10, eval_method="iterative", initial_policy=start_pi
        )
        res_exact = solve_policy_iteration(
            env, theta=1e-10, eval_method="exact", initial_policy=start_pi
        )

        # Caller's input policy array must remain untouched
        assert np.array_equal(start_pi, snapshot)

        assert res_iter.converged is True
        assert res_exact.converged is True
        assert np.array_equal(res_iter.policy, ref.policy)
        assert np.array_equal(res_exact.policy, ref.policy)
        assert np.allclose(res_iter.V, ref.V, atol=1e-7)
        assert np.allclose(res_exact.V, ref.V, atol=1e-12)


def test_pi_already_optimal_initial_policy_converges_in_one_iteration() -> None:
    """Starting from pi* must verify optimality in 1 outer iteration even at max_iterations=1."""
    env = MicrogridEnv(seed=42)
    ref = solve_policy_iteration(env, theta=1e-10, eval_method="exact")

    res = solve_policy_iteration(
        env,
        theta=1e-10,
        max_iterations=1,
        eval_method="exact",
        initial_policy=ref.policy,
    )
    assert res.converged is True
    assert res.eval_converged is True
    assert res.termination_reason == "converged"
    assert res.iterations == 1
    assert res.policy_changes_history == (0,)
    assert np.array_equal(res.policy, ref.policy)
    assert np.allclose(res.V, ref.V, atol=1e-12)


@pytest.mark.parametrize(
    "bad_policy",
    [
        np.zeros(5, dtype=np.int64),  # Wrong length
        np.zeros((4, 5), dtype=np.int64),  # Wrong ndim
        np.full(20, -1, dtype=np.int64),  # Negative action
        np.full(20, 5, dtype=np.int64),  # Action >= N_A
        np.zeros(20, dtype=np.float64),  # Float dtype
        np.zeros(20, dtype=np.bool_),  # Boolean dtype
    ],
)
def test_pi_invalid_initial_policy_raises_value_error(bad_policy: np.ndarray) -> None:
    """Invalid custom initial policies must fail fast with ValueError."""
    env = MicrogridEnv(seed=42)
    with pytest.raises(ValueError):
        solve_policy_iteration(env, initial_policy=bad_policy)


def test_solver_invalid_hyperparameters_raise_value_error() -> None:
    """Invalid thresholds, iteration limits, booleans, and eval_method must fail fast."""
    env = MicrogridEnv(seed=42)

    with pytest.raises(ValueError):
        solve_value_iteration(env, theta=0.0)
    with pytest.raises(ValueError):
        solve_value_iteration(env, theta=float("nan"))
    with pytest.raises(ValueError):
        solve_value_iteration(env, theta=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        solve_value_iteration(env, max_iterations=0)
    with pytest.raises(ValueError):
        solve_value_iteration(env, max_iterations=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        solve_policy_iteration(env, theta=-1e-5)
    with pytest.raises(ValueError):
        solve_policy_iteration(env, max_iterations=0)
    with pytest.raises(ValueError):
        solve_policy_iteration(env, eval_max_sweeps=0)
    with pytest.raises(ValueError):
        solve_policy_iteration(env, initial_action=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        solve_policy_iteration(env, initial_action=env.n_actions)
    with pytest.raises(ValueError):
        solve_policy_iteration(env, eval_method="invalid")  # type: ignore[arg-type]


# --- Premature Termination & Mutual (V, Q, policy) Consistency ---
@pytest.mark.parametrize("eval_method", ["iterative", "exact"])
@pytest.mark.parametrize("max_iterations", [1, 2])
def test_pi_premature_max_iterations_consistency(
    eval_method: str,
    max_iterations: int,
) -> None:
    """Verify PI reports converged=False and returns mutually consistent (V, Q, policy)."""
    env = MicrogridEnv(seed=42)
    theta = 1e-10
    state_idx = np.arange(env.n_states)

    res = solve_policy_iteration(
        env,
        theta=theta,
        max_iterations=max_iterations,
        eval_method=eval_method,  # type: ignore[arg-type]
        initial_action=2,
    )

    assert res.converged is False
    assert res.eval_converged is True
    assert res.termination_reason == "max_iterations_reached"
    assert res.iterations == max_iterations
    assert len(res.policy_changes_history) == max_iterations
    assert all(changes > 0 for changes in res.policy_changes_history)
    # One evaluation per outer iteration plus the final synchronization evaluation
    assert len(res.value_history) == max_iterations + 1
    assert np.array_equal(res.value_history[-1], res.V)

    # Strict mutual consistency: V must equal V^{returned policy} and Q must equal Q^{returned policy}
    v_exact_returned = _exact_policy_value(env, res.policy)
    v_tol = 1e-12 if eval_method == "exact" else 1e-7
    assert np.allclose(res.V, v_exact_returned, atol=v_tol)

    q_expected = env.expected_rewards + env.gamma * (env.P @ res.V)
    assert np.allclose(res.Q, q_expected, atol=1e-12)
    assert np.allclose(res.V, res.Q[state_idx, res.policy], atol=1e-9)


def test_pi_unconverged_inner_eval_max_sweeps() -> None:
    """Verify eval_max_sweeps=1 never silently reports converged and preserves consistency."""
    env = MicrogridEnv(seed=42)
    theta = 1e-10
    initial_action = 2

    res = solve_policy_iteration(
        env,
        theta=theta,
        max_iterations=1_000,
        eval_max_sweeps=1,
        initial_action=initial_action,
        eval_method="iterative",
    )

    assert res.converged is False
    assert res.eval_converged is False
    assert res.termination_reason == "eval_max_sweeps_reached"
    assert res.iterations == 1
    assert res.total_eval_sweeps == 1
    assert len(res.eval_residual_history) == 1
    assert res.eval_residual_history[0] >= theta
    assert res.policy_changes_history == ()

    # Policy must remain the evaluated initial policy; V must equal 1-sweep R^pi
    expected_policy = np.full(env.n_states, initial_action, dtype=np.int64)
    expected_v_1sweep = env.expected_rewards[np.arange(env.n_states), expected_policy]
    expected_q = env.expected_rewards + env.gamma * (env.P @ res.V)

    assert np.array_equal(res.policy, expected_policy)
    assert np.allclose(res.V, expected_v_1sweep, atol=1e-12)
    assert np.allclose(res.Q, expected_q, atol=1e-12)


@pytest.mark.parametrize("max_iterations", [1, 5, 20])
def test_vi_premature_max_iterations_consistency(max_iterations: int) -> None:
    """Verify VI flags approximate solutions and preserves exact Q/policy/residual links."""
    env = MicrogridEnv(seed=42)
    theta = 1e-10

    res = solve_value_iteration(
        env,
        theta=theta,
        max_iterations=max_iterations,
        track_policy_history=True,
    )

    assert res.converged is False
    assert res.termination_reason == "max_iterations_reached"
    assert res.iterations == max_iterations
    assert len(res.delta_history) == max_iterations
    assert res.delta_history[-1] >= theta
    assert len(res.policy_history) == max_iterations

    # Q is exact 1-step lookahead from V, policy is strictly greedy w.r.t. Q
    expected_q = env.expected_rewards + env.gamma * (env.P @ res.V)
    assert np.allclose(res.Q, expected_q, atol=1e-12)
    assert np.array_equal(res.policy, np.argmax(res.Q, axis=1))

    # Bellman residual of returned V matches ||max_a Q(., a) - V||_inf <= gamma * delta_K
    expected_residual = float(np.max(np.abs(np.max(res.Q, axis=1) - res.V)))
    assert np.isclose(res.bellman_residual, expected_residual, atol=1e-14)
    assert res.bellman_residual <= env.gamma * res.delta_history[-1] + 1e-12


# --- Policy Discovery History & Zero-Discount Edge Case ---
def test_vi_policy_history_tracking() -> None:
    """Verify optional policy_history tracks pi_1 (myopic) through pi* cleanly."""
    env = MicrogridEnv(seed=42)

    res_default = solve_value_iteration(env, theta=1e-10)
    assert res_default.policy_history == ()

    res_tracked = solve_value_iteration(
        env, theta=1e-10, track_policy_history=True
    )
    assert res_tracked.converged is True
    assert len(res_tracked.policy_history) == res_tracked.iterations

    # First Bellman backup from V_0 = 0 yields the myopic greedy policy
    expected_myopic = np.argmax(env.expected_rewards, axis=1).astype(np.int64)
    assert np.array_equal(res_tracked.policy_history[0], expected_myopic)
    assert np.array_equal(res_tracked.policy_history[-1], res_tracked.policy)

    for pi_k in res_tracked.policy_history:
        assert pi_k.shape == (env.n_states,)
        assert pi_k.dtype == np.int64


def test_zero_discount_myopic_boundary_case() -> None:
    """Verify VI, iterative PI, and exact PI all recover myopic greedy when gamma = 0."""
    env = MicrogridEnv(seed=42)
    env.gamma = 0.0  # Local instance override; config/params.py remains untouched

    expected_v = np.max(env.expected_rewards, axis=1)
    expected_pi = np.argmax(env.expected_rewards, axis=1).astype(np.int64)

    vi_res = solve_value_iteration(env, theta=1e-10)
    pi_iter = solve_policy_iteration(env, theta=1e-10, eval_method="iterative")
    pi_exact = solve_policy_iteration(env, theta=1e-10, eval_method="exact")

    for res in (vi_res, pi_iter, pi_exact):
        assert res.converged is True
        assert np.allclose(res.V, expected_v, atol=1e-12)
        assert np.allclose(res.Q, env.expected_rewards, atol=1e-12)
        assert np.array_equal(res.policy, expected_pi)