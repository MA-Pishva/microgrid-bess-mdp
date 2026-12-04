"""Automated mathematical, boundary, economic, and rollout sanity checks for the Microgrid MDP.

Run as a standalone CLI module:
    python -m evaluation.sanity_checks

Or execute via pytest:
    pytest evaluation/sanity_checks.py -v
"""

import sys
from collections.abc import Callable

import numpy as np
from config.params import (
    DEGRADATION_COSTS,
    DEPLETION_PENALTY,
    GRID_TARIFFS,
    N_A,
    N_B,
    N_G,
    N_S,
    NOISE_PROBS,
    NOISE_VALUES,
    P_GRID,
)
from env.dynamics import (
    build_transition_tensor,
    get_battery_transition_probs,
    index_to_state,
    state_to_index,
)
from env.microgrid_env import MicrogridEnv
from env.rewards import (
    build_reward_tensor,
    compute_effective_action_delta,
    compute_expected_reward_matrix,
    compute_step_reward,
)


def _assert_raises_value_error(fn: Callable[..., object], *args: object) -> None:
    """Assert that calling ``fn(*args)`` raises a ``ValueError``."""
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError(
        f"Expected ValueError when calling {fn.__name__} with args={args!r}, "
        f"but no exception was raised."
    )


def test_grid_markov_chain() -> None:
    """Verify P_GRID shape, non-negativity, row stochasticity, and immutability."""
    assert P_GRID.shape == (N_G, N_G), (
        f"Expected P_GRID shape {(N_G, N_G)}, got {P_GRID.shape}."
    )
    assert not P_GRID.flags.writeable, "P_GRID must be read-only (write=False)."
    assert np.all(np.isfinite(P_GRID)), "P_GRID contains non-finite values."
    assert np.all(P_GRID >= 0.0), "P_GRID contains negative probabilities."

    row_sums = np.sum(P_GRID, axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-12), (
        f"Every row of P_GRID must sum to 1.0, got row sums {row_sums}."
    )


def test_state_index_bijection() -> None:
    """Verify lossless bijection between (battery, grid) tuples and flat indices."""
    seen_indices: set[int] = set()

    for battery_state in range(N_B):
        for grid_state in range(N_G):
            flat_idx = state_to_index((battery_state, grid_state))
            assert isinstance(flat_idx, int), (
                f"Expected Python int index, got {type(flat_idx).__name__}."
            )
            assert 0 <= flat_idx < N_S, (
                f"State index {flat_idx} out of bounds [0, {N_S - 1}]."
            )
            seen_indices.add(flat_idx)

            recovered = index_to_state(flat_idx)
            assert recovered == (battery_state, grid_state), (
                f"Bijection mismatch: ({battery_state}, {grid_state}) -> "
                f"{flat_idx} -> {recovered}."
            )

    assert len(seen_indices) == N_S, (
        f"Expected {N_S} unique state indices, got {len(seen_indices)}."
    )

    # Ensure invalid types, booleans, and out-of-range values fail fast
    _assert_raises_value_error(state_to_index, (-1, 0))
    _assert_raises_value_error(state_to_index, (N_B, 0))
    _assert_raises_value_error(state_to_index, (0, N_G))
    _assert_raises_value_error(state_to_index, (True, 0))
    _assert_raises_value_error(index_to_state, -1)
    _assert_raises_value_error(index_to_state, N_S)
    _assert_raises_value_error(index_to_state, False)


def test_transition_probability_axioms() -> None:
    """Verify P[s, a, :] axioms and marginal grid independence across all (s, a)."""
    P = build_transition_tensor()

    assert P.shape == (N_S, N_A, N_S), (
        f"Expected transition tensor shape {(N_S, N_A, N_S)}, got {P.shape}."
    )
    assert P.dtype == np.float64, f"Expected float64 dtype, got {P.dtype}."
    assert np.all(np.isfinite(P)), "Transition tensor contains non-finite values."
    assert np.all(P >= 0.0), "Transition tensor contains negative probabilities."

    row_sums = np.sum(P, axis=-1)
    assert np.allclose(row_sums, 1.0, atol=1e-10), (
        f"All P[s, a, :] distributions must sum to 1.0; max deviation = "
        f"{np.max(np.abs(row_sums - 1.0)):.3e}."
    )

    # Marginalizing over next_battery must recover exogenous P_GRID[g, next_g]
    P_reshaped = P.reshape(N_B, N_G, N_A, N_B, N_G)
    marginal_grid = np.sum(P_reshaped, axis=3)  # shape: (N_B, N_G, N_A, N_G)
    for b in range(N_B):
        for a in range(N_A):
            assert np.allclose(marginal_grid[b, :, a, :], P_GRID, atol=1e-10), (
                f"Marginal grid transition at b={b}, a={a} deviates from P_GRID."
            )


def test_battery_boundary_clipping() -> None:
    """Verify battery probability mass clamps cleanly at 0% (b=0) and 100% (b=N_B-1)."""
    max_battery = N_B - 1

    # Lower boundary: b = 0 with Discharge -2 (action 4) must clamp 100% of mass to b' = 0
    probs_empty = get_battery_transition_probs((0, 0), action=4)
    assert probs_empty.shape == (N_B,)
    assert np.isclose(probs_empty[0], 1.0, atol=1e-12), (
        f"Expected all probability mass at b'=0 from b=0 with a=4, got {probs_empty}."
    )
    assert np.allclose(probs_empty[1:], 0.0, atol=1e-12)

    # Upper boundary: b = 4 with Charge +2 (action 0) must clamp 100% of mass to b' = 4
    probs_full_charge = get_battery_transition_probs((max_battery, 0), action=0)
    assert probs_full_charge.shape == (N_B,)
    assert np.isclose(probs_full_charge[max_battery], 1.0, atol=1e-12), (
        f"Expected all probability mass at b'={max_battery} from b={max_battery} "
        f"with a=0, got {probs_full_charge}."
    )
    assert np.allclose(probs_full_charge[:max_battery], 0.0, atol=1e-12)

    # Upper boundary accumulation: b = 4 with Hold (action 2) merges noise 0 and +1
    probs_full_hold = get_battery_transition_probs((max_battery, 0), action=2)
    expected_top_mass = float(np.sum(NOISE_PROBS[NOISE_VALUES >= 0]))
    expected_below_mass = float(np.sum(NOISE_PROBS[NOISE_VALUES == -1]))
    assert np.isclose(probs_full_hold[max_battery], expected_top_mass, atol=1e-12), (
        f"Expected accumulated top mass {expected_top_mass}, "
        f"got {probs_full_hold[max_battery]}."
    )
    assert np.isclose(probs_full_hold[max_battery - 1], expected_below_mass, atol=1e-12)


def test_economic_monotonicity_and_calibration() -> None:
    """Verify tariff monotonicity, physical boundary clamping, degradation, and R tensor."""
    P = build_transition_tensor()
    R = build_reward_tensor()
    R_sa = compute_expected_reward_matrix(P, R)

    assert R.shape == (N_S, N_A, N_S)
    assert R_sa.shape == (N_S, N_A)
    assert np.all(np.isfinite(R))
    assert np.all(np.isfinite(R_sa))

    # 1. Tariffs must strictly increase from Surplus (0) to On-Peak (3)
    assert np.all(np.diff(GRID_TARIFFS) > 0.0), (
        f"GRID_TARIFFS must be strictly increasing, got {GRID_TARIFFS}."
    )

    # 2. Degradation cost must be zero at Hold and super-linear for fast cycling (+/-2)
    assert np.isclose(DEGRADATION_COSTS[2], 0.0, atol=1e-12)
    assert DEGRADATION_COSTS[0] > 2.0 * DEGRADATION_COSTS[1], (
        "Fast charge (+2) degradation must exceed 2x normal charge (+1)."
    )
    assert DEGRADATION_COSTS[4] > 2.0 * DEGRADATION_COSTS[3], (
        "Fast discharge (-2) degradation must exceed 2x normal discharge (-1)."
    )

    # 3. Physical boundary clamping check: no phantom energy trade at b=0 or b=N_B-1
    assert compute_effective_action_delta(0, 4) == 0
    assert compute_effective_action_delta(N_B - 1, 0) == 0
    for g in range(N_G):
        for dis_action in (3, 4):
            r_empty_dis = compute_step_reward((0, g), dis_action, (1, g))
            assert np.isclose(r_empty_dis, -DEGRADATION_COSTS[dis_action], atol=1e-12), (
                f"Discharging at b=0 must yield zero trade revenue, got {r_empty_dis}."
            )
        for chg_action in (0, 1):
            r_full_chg = compute_step_reward((N_B - 1, g), chg_action, (N_B - 1, g))
            assert np.isclose(r_full_chg, -DEGRADATION_COSTS[chg_action], atol=1e-12), (
                f"Charging at b={N_B - 1} must yield zero trade cost, got {r_full_chg}."
            )

    # 4. Economic monotonicity across grid tariff regimes (g_low < g_high)
    for b in range(N_B):
        for next_s in range(N_S):
            for g_low in range(N_G - 1):
                g_high = g_low + 1
                s_low = state_to_index((b, g_low))
                s_high = state_to_index((b, g_high))

                for a in range(N_A):
                    effective_delta = compute_effective_action_delta(b, a)
                    r_low = R[s_low, a, next_s]
                    r_high = R[s_high, a, next_s]

                    if effective_delta < 0:
                        # Realizable discharging earns strictly more when grid tariff is higher
                        assert r_high > r_low, (
                            f"Discharge reward must increase with grid tariff: "
                            f"b={b}, a={a}, g={g_low}->{g_high}: {r_low} vs {r_high}."
                        )
                    elif effective_delta > 0:
                        # Realizable charging costs strictly more when grid tariff is higher
                        assert r_high < r_low, (
                            f"Charging reward must decrease (higher cost) with grid tariff: "
                            f"b={b}, a={a}, g={g_low}->{g_high}: {r_low} vs {r_high}."
                        )
                    else:
                        # Hold or boundary-clamped actions have zero energy exchange
                        assert np.isclose(r_high, r_low, atol=1e-12)

    # 5. Depletion penalty check: next_b == 0 incurs exact DEPLETION_PENALTY
    for s in range(N_S):
        for a in range(N_A):
            r_depleted = R[s, a, state_to_index((0, 0))]
            r_safe = R[s, a, state_to_index((1, 0))]
            assert np.isclose(r_safe - r_depleted, DEPLETION_PENALTY, atol=1e-12), (
                f"Depletion penalty mismatch at s={s}, a={a}: "
                f"expected diff {DEPLETION_PENALTY}, got {r_safe - r_depleted}."
            )

    # 6. Exact equivalence between vectorized R tensor and scalar compute_step_reward
    for s in range(N_S):
        for a in range(N_A):
            for next_s in range(N_S):
                scalar_r = compute_step_reward(s, a, next_s)
                assert np.isclose(R[s, a, next_s], scalar_r, atol=1e-12), (
                    f"Mismatch at (s={s}, a={a}, next_s={next_s}): "
                    f"tensor={R[s, a, next_s]} vs scalar={scalar_r}."
                )

    # 7. Expected reward matrix R(s, a) consistency
    manual_expected = np.sum(P * R, axis=-1)
    assert np.allclose(R_sa, manual_expected, atol=1e-12)


def test_environment_rollout_and_empirical_dynamics() -> None:
    """Verify MicrogridEnv API safety, rollout bounds, and empirical transition match."""
    env = MicrogridEnv(seed=123, max_steps=10)

    assert not env.P.flags.writeable, "env.P must be immutable."
    assert not env.R.flags.writeable, "env.R must be immutable."
    assert not env.expected_rewards.flags.writeable, (
        "env.expected_rewards must be immutable."
    )

    # Stepping before reset() must raise RuntimeError
    try:
        env.step(0)
    except RuntimeError:
        pass
    else:
        raise AssertionError(
            "Expected RuntimeError when calling step() before reset()."
        )

    # Verify episode truncation at max_steps
    init_state = env.reset(seed=123)
    assert 0 <= init_state < env.n_states
    for step_idx in range(1, 11):
        next_state, reward, terminated, truncated, info = env.step(env.sample_action())
        assert 0 <= next_state < env.n_states
        assert np.isfinite(reward)
        assert not terminated
        assert truncated is (step_idx == 10)
        assert info["step_count"] == step_idx

    # Monte Carlo empirical transition check against theoretical P[s, a, :]
    continuing_env = MicrogridEnv(seed=999)
    probe_state = state_to_index((2, 1))  # 50% SoC, Off-Peak
    probe_action = 3  # Discharge -1
    n_samples = 20_000

    counts = np.zeros(continuing_env.n_states, dtype=np.float64)
    for _ in range(n_samples):
        continuing_env.reset(start_state=probe_state)
        ns, _, _, _, _ = continuing_env.step(probe_action)
        counts[ns] += 1.0

    empirical_probs = counts / n_samples
    theoretical_probs = continuing_env.P[probe_state, probe_action]
    max_err = float(np.max(np.abs(empirical_probs - theoretical_probs)))
    assert max_err < 0.015, (
        f"Empirical transition distribution diverged from theoretical P "
        f"(max error = {max_err:.4f})."
    )


def run_all_sanity_checks() -> bool:
    """Execute all Phase 4 sanity checks and report pass/fail status."""
    checks: tuple[tuple[str, Callable[[], None]], ...] = (
        ("1. Grid Markov Chain (P_GRID)", test_grid_markov_chain),
        ("2. State-Index Bijection", test_state_index_bijection),
        ("3. Transition Probability Axioms", test_transition_probability_axioms),
        ("4. Battery Boundary Clipping", test_battery_boundary_clipping),
        (
            "5. Economic Monotonicity & Calibration",
            test_economic_monotonicity_and_calibration,
        ),
        (
            "6. MicrogridEnv Rollout & Monte Carlo Match",
            test_environment_rollout_and_empirical_dynamics,
        ),
    )

    print("=" * 68)
    print("Microgrid BESS MDP — Phase 4 Automated Sanity Checks")
    print("=" * 68)

    all_passed = True
    for label, check_fn in checks:
        try:
            check_fn()
            print(f"[PASS] {label}")
        except AssertionError as exc:
            all_passed = False
            print(f"[FAIL] {label}: {exc}")

    print("=" * 68)
    if all_passed:
        print("Result: ALL SANITY CHECKS PASSED (0 failures).")
    else:
        print("Result: SOME SANITY CHECKS FAILED.")
    print("=" * 68)

    return all_passed


if __name__ == "__main__":
    success = run_all_sanity_checks()
    sys.exit(0 if success else 1)