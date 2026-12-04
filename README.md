# Microgrid BESS Markov Decision Process (MDP)

A modular scientific Python framework modeling a **Microgrid Battery Energy Storage System (BESS)** as a continuing, infinite-horizon discrete Markov Decision Process (MDP), solved via exact **Dynamic Programming** and evaluated with comprehensive convergence, economic, and sensitivity diagnostics.

---

## Problem Formulation

The controller operates a grid-connected battery storage unit to perform energy arbitrage across fluctuating electricity tariffs while balancing quadratic battery cycle degradation and a heavy safety penalty for battery depletion.

### 1. State Space, Action Space & Control Loop

![Microgrid BESS MDP — States, Actions & Control Loop](assets/microgrid_bess_mdp_states_actions.jpg)

* **State Space ($\mathcal{S} = \mathcal{B} \times \mathcal{G}$, $\vert{}\mathcal{S}\vert{} = 20$):** Each state $s_t = (b_t, g_t)$ pairs a discrete battery State of Charge (SoC) $b_t \in \{0, 1, 2, 3, 4\}$ (`0%` to `100%` in 25% steps) with an exogenous grid tariff regime $g_t \in \{0, 1, 2, 3\}$ (`Surplus`, `Off-Peak`, `Mid-Peak`, `On-Peak`). Flat indices follow row-major encoding $s = 4 b + g$.
* **Action Space ($\mathcal{A}$, $\vert{}\mathcal{A}\vert{} = 5$):** Discrete charge/discharge commands $\Delta(a) \in \{+2, +1, 0, -1, -2\}$:
  * `a = 0`: **Charge +2** ($\Delta b = +2$, $C_{\text{deg}} = 1.40$)
  * `a = 1`: **Charge +1** ($\Delta b = +1$, $C_{\text{deg}} = 0.35$)
  * `a = 2`: **Hold (0)** ($\Delta b = 0$, $C_{\text{deg}} = 0.00$)
  * `a = 3`: **Discharge -1** ($\Delta b = -1$, $C_{\text{deg}} = 0.35$)
  * `a = 4`: **Discharge -2** ($\Delta b = -2$, $C_{\text{deg}} = 1.40$)
* **Objective:** Continuing infinite-horizon discounted return with $\gamma = 0.95$ (effective planning horizon $H_{\text{eff}} = \frac{1}{1-\gamma} = 20$ steps):
  $$V^*(s) = \max_{\pi} \mathbb{E}_\pi \left[ \sum_{t=0}^{\infty} \gamma^t R(s_t, a_t, s_{t+1}) \,\middle\vert{}\, s_0 = s \right]$$

---

### 2. Factorized Stochastic Transition Dynamics

![Microgrid BESS MDP — Factorized Transition Dynamics](assets/microgrid_bess_mdp_transitions.jpg)

* **Factorized Transition Kernel ($P \in \mathbb{R}^{20 \times 5 \times 20}$):** Because internal battery noise and grid evolution are conditionally independent given $(b_t, g_t, a_t)$, joint transitions factor cleanly:
  $$P(b_{t+1}, g_{t+1} \mid b_t, g_t, a_t) = P(b_{t+1} \mid b_t, a_t) \times P_{\text{grid}}(g_{t+1} \mid g_t)$$
  * **Stochastic Battery Dynamics (Controlled):** $b_{t+1} = \mathrm{clip}\big(b_t + \Delta(a_t) + \varepsilon_t,\; 0,\; 4\big)$, where uncontrolled additive noise $\varepsilon_t \in \{-1, 0, +1\}$ occurs with probabilities $(0.20, 0.60, 0.20)$ and boundary clamping merges overflow/underflow at `0%` and `100%`.
  * **Exogenous Grid Markov Chain ($P_{\text{grid}}$):** Diagonally dominant, persistent 4-state Markov chain independent of agent actions, with tariffs `Surplus ($0.50)`, `Off-Peak ($1.50)`, `Mid-Peak ($3.00)`, and `On-Peak ($5.50)`.

---

### 3. Three-Component Economic Reward Function

![Microgrid BESS MDP — Three-Component Economic Reward Function](assets/microgrid_bess_mdp_rewards.jpg)

* **Reward Tensor ($R \in \mathbb{R}^{20 \times 5 \times 20}$):**
  $$R(s_t, a_t, s_{t+1}) = R_{\text{trade}}(g_t, a_t) - C_{\text{deg}}(a_t) - C_{\text{dep}}(b_{t+1})$$
  * **Energy Arbitrage Cashflow ($+/-$):** $R_{\text{trade}}(g_t, a_t) = -\Delta(a_t) \cdot E_{\text{step}} \cdot \text{Tariff}(g_t)$
  * **Quadratic Cycle Wear ($-$):** $C_{\text{deg}}(a_t) = 0.35 \cdot \vert{}\Delta(a_t)\vert{}^2$ (fast $\pm 2$ cycling incurs $4\times$ the wear of $\pm 1$ cycling)
  * **Depletion Safety Penalty ($-$):** $C_{\text{dep}}(b_{t+1}) = 6.00$ if $b_{t+1} = 0$, else $0.00$ (incentivizes keeping a safety buffer against $\varepsilon_t = -1$ noise)

---

## Implemented Algorithms & Diagnostics

* **Model-Based Dynamic Programming Solvers (`algorithms/dynamic_programming/`):**
  * **Value Iteration (`solve_value_iteration`):** Vectorized Bellman optimality backups with explicit residual tracking, Bellman optimality residual reporting, deterministic lowest-index tie-breaking, and optional per-iteration greedy policy tracking (`track_policy_history`) for Policy Discovery curves.
  * **Howard Policy Iteration (`solve_policy_iteration`):** Supports both **Iterative Bellman Expectation** evaluation (`eval_method="iterative"`) and **Exact Linear System Solve** (`eval_method="exact"`, solving $(I - \gamma P^\pi) V^\pi = R^\pi$), custom `initial_policy`, strict `(V, Q, policy)` synchronization under premature termination, and outer-iteration diagnostics.
* **Benchmarking & Extended Diagnostics (`evaluation/`):**
  * **3-Way DP Solver Benchmark:** Wall-clock timing and computational work comparison of Value Iteration, Iterative PI, and Exact-Solve PI across $\theta \in \{10^{-3}, 10^{-5}, 10^{-7}, 10^{-9}, 10^{-11}\}$.
  * **Baseline Policy Comparison:** Exact analytical evaluation $V^\pi = (I - \gamma P^\pi)^{-1} R^\pi$ paired with 500-episode Monte Carlo rollouts comparing `Optimal DP (π*)`, `Rule-Based Heuristic`, `Myopic Greedy (γ=0)`, `Always Hold (0)`, and `Uniform Random` with full additive economic decomposition (trade profit, degradation, and depletion penalty).
  * **Common Random Numbers (CRN) Rollout:** 40-step coupled trajectories sharing identical grid regime and battery noise sequences.
  * **Initialization & Horizon Sensitivity:** Policy Iteration invariance from structured and random starting policies, Value Iteration Policy Discovery ($\pi_k \to \pi^*$), optimal Q-advantage margins $\Delta Q^*(s) = Q^*(s, a^*_1) - Q^*(s, a^*_2)$, and local discount-factor sweeps across $\gamma \in \{0.0, 0.5, 0.8, 0.9, 0.95, 0.99\}$.

---

## Project Structure

```text
Microgrid_Bess_MDP/
├── algorithms/
│   ├── __init__.py
│   ├── dynamic_programming/
│   │   ├── __init__.py
│   │   ├── policy_iteration.py      # Iterative & Exact-Solve Howard Policy Iteration
│   │   └── value_iteration.py       # Value Iteration with residual & policy-history tracking
│   └── temporal_difference/         # Reserved for model-free RL extensions (SARSA / Q-Learning)
├── assets/
│   ├── microgrid_bess_mdp_states_actions.jpg
│   ├── microgrid_bess_mdp_transitions.jpg
│   └── microgrid_bess_mdp_rewards.jpg
├── config/
│   ├── __init__.py
│   └── params.py                    # Immutable domain dimensions, P_GRID, noise, and tariffs
├── env/
│   ├── __init__.py
│   ├── dynamics.py                  # State-index bijection & factorized transition tensor P
│   ├── microgrid_env.py             # Read-only model tensors + Gymnasium-style reset/step API
│   └── rewards.py                   # Vectorized reward tensor R & expected reward matrix R(s, a)
├── evaluation/
│   ├── __init__.py
│   ├── analysis.py                  # CRN rollouts, PI sensitivity, VI discovery, Q-margin, gamma sweep
│   ├── compare.py                   # 3-way solver benchmarks, analytical & MC baseline evaluation
│   ├── sanity_checks.py             # Mathematical, boundary, economic, rollout & DP sanity checks
│   ├── test_analysis.py             # Pytest suite for benchmarks, analyses & plot generation
│   └── test_dp_solvers.py           # Pytest suite for VI/PI correctness, edge cases & consistency
├── results/                         # Generated CSV reports & 300-DPI diagnostic figures
├── visualization/
│   └── plotter.py                   # Publication-grade Matplotlib (Agg) plotting suite
├── main.py                          # End-to-end validation, solving, analysis & export pipeline
└── README.md
```