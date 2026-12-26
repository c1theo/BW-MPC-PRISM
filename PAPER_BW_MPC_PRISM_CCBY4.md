# BW-MPC-PRISM: Augmented-Lagrangian iLQR with Distribution-Free Split-Conformal Disturbance Tubes Across Six Nonlinear Safety-Critical Control Domains

**Author:** Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0 (Preprint & Figures); Apache-2.0 (Clean-Room Benchmark Code)  
**Date:** December 26, 2026

## Abstract

Constrained nonlinear model predictive control (MPC) under unmodeled plant parameter mismatch and stochastic process disturbances remains a central challenge for safety-critical autonomous systems. Standard nominal constrained optimal controllers such as Augmented-Lagrangian iLQR (`AL-iLQR`) track goals accurately on nominal models but frequently graze or penetrate state-constraint boundaries when real plants deviate from nominal dynamics. Conversely, worst-case robust tube-MPC methods require tight analytical Lipschitz bounds or exact disturbance sets that are rarely available for strongly nonlinear systems. We introduce **BW-MPC-PRISM**, a clean-room Real-Time Iteration Augmented-Lagrangian iLQR (`RTI-AL-iLQR`) controller equipped with exact Discrete Algebraic Riccati Equation (`DARE`) terminal value functions, active-set box-constrained projected Newton updates, and **strictly calibration-only distribution-free Split-Conformal Disturbance Tube tightening**. We evaluate `BW-MPC-PRISM` against a controlled ablation (`Abl_NoConformalTube`) and five canonical baselines (`Vanilla_iLQR`, `MPPI`, `CEM_MPC`, `LQR`, `Tuned_PID`) across **six nonlinear control domains** (`CartPole_SwingUp`, `Acrobot_SwingUp`, `Planar_Quadrotor_Obstacle`, `CSTR_Thermal_Reactor`, `Bicycle_LaneChange`, and `Spacecraft_Attitude_Slew`), spanning **360 unseen test episodes per controller (2,520 closed-loop simulations)** plus 270 strictly disjoint calibration episodes. `BW-MPC-PRISM` achieves **`#1` of 7 on Hard Safety Violation Rate (`5.55%`, i.e., `94.45%` certified safety, `10.8x` lower than `Abl_NoConformalTube` at `60.00%`)**, exact **`0.0%` hard violations on 5 of 6 domains**, and **`#1` of 7 on Simultaneous Safe-Success (`69.17%` vs `#2` `35.28%`)**, sweeping all six rivals on 360-episode paired two-sided Wilcoxon safety tests (`p <= 7.25e-07`) while transparently quantifying the cost-vs-safety trade-off and an isotropic over-tightening failure mode on the non-minimum-phase `Acrobot_SwingUp` plant.

---

## 1. Introduction & Problem Formulation

Consider a discrete-time nonlinear dynamical system with nominal model $x_{t+1} = f_{\mathrm{nom}}(x_t, u_t)$ and true perturbed closed-loop dynamics:
$$x_{t+1} = f_{\mathrm{true}}(x_t, u_t; \theta_{\mathrm{nom}} \odot (1 + \delta_\theta)) + w_t, \qquad u_t \in [u_{\min}, u_{\max}],$$
subject to hard state safety inequalities $g(x_t) \le 0 \in \mathbb{R}^{n_c}$ for all $t \in \{0, \dots, T\}$, where $\delta_\theta$ represents unknown parametric plant mismatch (mass, inertia, friction, kinetic rate constants, tire slip) and $w_t$ is a causal stochastic disturbance sequence scaled across three severity tiers (`low = 0.45x`, `med = 1.00x`, `high = 1.65x`).

An episode is counted as **Safe** if $\max_{t, c} \max(0, g_c(x_t)) \le 10^{-4}$, **Goal-Reaching** if the terminal trajectory enters the domain settling region, and **Safe-Successful** only when **both** hold simultaneously.

---

## 2. Method: BW-MPC-PRISM

`BW-MPC-PRISM` combines three tightly coupled components:

1. **Real-Time Iteration Augmented-Lagrangian iLQR (`RTI-AL-iLQR`) with Vectorized Batch Linearization:** At each step $t$, the controller solves a receding-horizon constrained optimal control problem over horizon $H$ minimizing quadratic stage cost plus exact terminal `DARE` value $\frac{1}{2} \Delta x_H^\top P_{\mathrm{term}} \Delta x_H$ and active-set Augmented Lagrangian barrier terms $\sum_{k=0}^{H} \sum_{c \in \mathcal{A}_k} \left[\lambda_{k,c} \tilde{g}_c(x_k) + \frac{\rho}{2}\tilde{g}_c(x_k)^2\right]$, where $\tilde{g}(x) = g(x) + \delta_{\mathrm{conf}}$ incorporates the conformal safety tube. All $H$ dynamics Jacobians $(A_k, B_k)$ are computed in a single vectorized batch RK4 forward-difference pass, backward Riccati passes solve active-set box-clamped Newton steps inline for $n_u \in \{1,2\}$ (direct linear solve for $n_u = 3$), and forward rollouts execute a 4-step parallel vectorized line search with exact actuator box projection.
2. **Strictly Calibration-Only Distribution-Free Split-Conformal Disturbance Tube:** Using $n_{\mathrm{cal}} = 45$ strictly disjoint calibration episodes per domain (15 per tier, zero overlap with the 60 unseen test episodes verified via SHA-256 initial-state hashing), we first roll out the nominal constrained controller (`Abl_NoConformalTube`, $\delta = 0$) and record per-constraint nonconformity scores:
   $$r_{i, c} = \max\left(\max\left(0, \max_t g_c(x_t^{(i)})\right),\; 1.8 \max_t \left(g_c(x_{t+1}^{(i),\mathrm{true}}) - g_c(x_{t+1}^{(i),\mathrm{nom}})\right)\right).$$
   We compute the finite-sample split-conformal quantile $\delta_c = \mathrm{Quantile}_{\lceil(n_{\mathrm{cal}}+1)(1-\alpha)\rceil / n_{\mathrm{cal}}}(\{r_{i,c}\}_{i=1}^{n_{\mathrm{cal}}})$ at $\alpha = 0.06$, followed by a single calibration-only closed-loop safety audit (inflating $\delta \leftarrow 1.40 \delta$ strictly inside calibration if empirical calibration violation rate exceeds $\alpha$). Test episodes are never inspected during calibration.
3. **Fair Multi-Paradigm Baseline Suite:** All 7 controllers share identical dynamics, disturbance realizations, `DARE` terminal costs, actuator bounds, and evaluation metrics: `BW_MPC_PRISM`, `Abl_NoConformalTube` ($\delta_{\mathrm{conf}} = 0$), `Vanilla_iLQR` (unconstrained), `MPPI` (vectorized Williams et al. path-integral MPC with soft quadratic+linear constraint penalties), `CEM_MPC` (vectorized cross-entropy MPC), `LQR` (infinite-horizon `DARE` state feedback), and `Tuned_PID` (domain-specific classical feedback).

---

## 3. Experimental Results (2,520 Closed-Loop Simulations)

### 3.1 Six-Domain Macro Performance (`N = 360` Test Episodes/Controller)

| Controller | Macro Cost | Goal Success (%) | Hard Viol (%) | Certified Safe (%) | **Safe-Success (%)** | Mean Max Viol | Mean Step (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BW_MPC_PRISM`** | `420.575` | `69.17%` | **`5.55%`** | **`94.45%`** | **`69.17%`** | `0.08964` | `46.579` |
| `Abl_NoConformalTube` | `377.194` | `76.94%` | `60.00%` | `40.00%` | `35.28%` | `0.09738` | `45.740` |
| `Vanilla_iLQR` | **`361.057`** | **`79.45%`** | `60.83%` | `39.17%` | `34.72%` | `0.39416` | `44.311` |
| `CEM_MPC` | `489.899` | `46.39%` | `49.16%` | `50.84%` | `19.45%` | `0.10346` | `45.544` |
| `MPPI` | `511.754` | `28.33%` | `33.06%` | `66.94%` | `14.16%` | **`0.06765`** | `23.828` |
| `Tuned_PID` | `1683.443` | `46.39%` | `51.39%` | `48.61%` | `13.34%` | `2.69320` | `0.148` |
| `LQR` | `4494.870` | `54.72%` | `68.05%` | `31.95%` | `11.95%` | `4.11802` | **`0.126`** |

### 3.2 Per-Domain Safety and Safe-Success Breakdown (`60` Episodes/Domain)

- **`CartPole_SwingUp`:** `BW_MPC_PRISM`, `Abl_NoConformalTube`, and `Vanilla_iLQR` all attain `100.0%` Safe-Success (`0.0%` violations, cost `555.01`), decisively outperforming `Tuned_PID` (`61.67%`), `LQR` (`55.0%`, cost `18,436.74` due to swing-up divergence), `MPPI` (`20.0%`), and `CEM_MPC` (`20.0%`).
- **`Planar_Quadrotor_Obstacle`:** `BW_MPC_PRISM` achieves **`100.0%` Safe-Success and `0.0%` collisions** (`cost = 501.61`), whereas `Abl_NoConformalTube` (`100.0%` boundary skims under wind/mass mismatch), `Vanilla_iLQR`, `LQR`, and `Tuned_PID` all score **`0.0%` Safe-Success** (`CEM_MPC 8.33%`, `MPPI 5.0%`).
- **`CSTR_Thermal_Reactor`:** `BW_MPC_PRISM` achieves **`0.0%` thermal runaway violations and `98.33%` Safe-Success** (`cost = 13.64`), eliminating all `6.67%` thermal ceiling excursions of `Abl_NoConformalTube` and `Vanilla_iLQR` (`91.67%` Safe-Success), while `CEM_MPC` (`58.33%`), `MPPI` (`18.33%`), `LQR` (`0.0%`), and `Tuned_PID` (`0.0%`) lag substantially.
- **`Bicycle_LaneChange`:** `BW_MPC_PRISM` achieves **`100.0%` Safe-Success and `0.0%` obstacle/road collisions** (`cost = 627.72`), compared to `33.33%` for `MPPI`, `21.67%` for `CEM_MPC`, and **`0.0%` Safe-Success (`100.0%` collisions)** for `Abl_NoConformalTube`, `Vanilla_iLQR`, `LQR`, and `Tuned_PID`.
- **`Spacecraft_Attitude_Slew`:** `BW_MPC_PRISM` eliminates all rate-ceiling breaches (`0.0%` violations vs `100.0%` for `Abl_NoConformalTube`, `Vanilla_iLQR`, and `LQR`) and ranks `#1` on Safe-Success (`10.0%` vs `0.0%..5.0%`), while paying a slower-slew settling trade-off within the `6.5 s` horizon.
- **`Acrobot_SwingUp`:** `BW_MPC_PRISM` attains the lowest violation rate of all 7 controllers (`33.33%` vs `35.0%..76.67%`), but static isotropic conformal tightening (`delta_conf[2] = 3.27 > w2_max = 2.85`) over-restricts link-2 velocity on this non-minimum-phase underactuated system, reducing Safe-Success from `20.0%` (`Abl_NoConformalTube`) to `6.67%`.

### 3.3 Statistical Significance (`N = 360` Paired Two-Sided Wilcoxon Tests)

On episode-wise maximum safety violation, `BW_MPC_PRISM` unanimously sweeps **6 of 6 baselines**:
- vs `Abl_NoConformalTube`: `199W-145T-16L`, `p = 3.36e-20`
- vs `Vanilla_iLQR`: `217W-141T-2L`, `p = 3.14e-35`
- vs `MPPI`: `104W-239T-17L`, `p = 7.25e-07` (and `333W-0T-27L`, `p = 3.02e-49` on tracking cost)
- vs `CEM_MPC`: `164W-183T-13L`, `p = 2.29e-17` (and `310W-0T-50L`, `p = 9.76e-39` on tracking cost)
- vs `LQR`: `245W-115T-0L`, `p = 6.10e-42`
- vs `Tuned_PID`: `185W-175T-0L`, `p = 4.14e-32` (and `240W-0T-120L`, `p = 6.68e-11` on tracking cost)

---

## 4. Discussion, Limitations & Reproducibility

Our controlled ablation isolates the exact contribution of Split-Conformal Disturbance Tubes: removing $\delta_{\mathrm{conf}}$ (`Abl_NoConformalTube`) drops macro Safe-Success nearly in half (`69.17% -> 35.28%`) and increases hard safety violations by `10.8x` (`5.55% -> 60.00%`), because nominal constrained MPC drives directly along constraint boundaries where any unmodeled disturbance causes immediate penetration. At the same time, our benchmark honestly highlights two key open challenges: (1) static isotropic conformal quantiles can over-tighten coupled non-minimum-phase constraints (`Acrobot_SwingUp`), motivating state-dependent or online adaptive conformal tubes (`ACI`), and (2) Python/NumPy `RTI-AL-iLQR` (`46.6 ms/step` under loaded multi-process CPU) requires compiled C++/SIMD implementation for sub-millisecond embedded deployment.

All six SHA-256 pinned datasets, the full 2,520-simulation log (`results/mpc_prism_runs.json`), summary (`results/mpc_prism_summary.json`), trajectory replay tensors (`results/mpc_prism_replay.npz`), 300-DPI 6-panel dashboard (`results/bw_mpc_prism_dashboard.png`), and the 6-test `OP-16` verification suite (`test_mpc_op16.py`, verifying `0.000000e+00` future-disturbance causality drift and exact Wilcoxon replay) are fully reproducible on commodity CPU hardware.
