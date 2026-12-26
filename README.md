# BW-MPC-PRISM

**Augmented-Lagrangian iLQR with Distribution-Free Split-Conformal Disturbance Tubes Across Six Nonlinear Safety-Critical Control Domains**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Preprint: CC-BY-4.0](https://img.shields.io/badge/Preprint-CC--BY--4.0-green.svg)](BW_MPC_PRISM_PREPRINT.pdf)

**Author:** Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai), Birmingham, United Kingdom

![BW-MPC-PRISM 6-Panel Dashboard](results/bw_mpc_prism_dashboard.png)

## Headline Verified Results (360 Unseen Test Episodes/Controller, 2,520 Closed-Loop Simulations)

Evaluated across 6 canonical constrained nonlinear engineering control domains under unmodeled parametric plant mismatch and stochastic process disturbances (`CartPole_SwingUp`, `Acrobot_SwingUp`, `Planar_Quadrotor_Obstacle`, `CSTR_Thermal_Reactor`, `Bicycle_LaneChange`, `Spacecraft_Attitude_Slew`; `3` disturbance tiers `low/med/high` x `20` unseen test episodes = `360` episodes/controller x `7` controllers = `2,520` closed-loop runs, plus `270` strictly disjoint calibration episodes):

| Controller | Macro Cost | Goal Succ (%) | Hard Safety Viol (%) | Certified Safe (%) | Safe-Success (%) | 360-Ep Safety Wilcoxon |
|---|---:|---:|---:|---:|---:|---|
| **`BW_MPC_PRISM`** | `420.575` | `69.17%` | **`5.55%`** | **`94.45%`** | **`69.17%`** | Baseline (`#1` Safety & Safe-Success) |
| `Abl_NoConformalTube` | `377.194` | `76.94%` | `60.00%` | `40.00%` | `35.28%` | `199W-145T-16L (p = 3.36e-20)` |
| `Vanilla_iLQR` | **`361.057`** | **`79.45%`** | `60.83%` | `39.17%` | `34.72%` | `217W-141T-2L (p = 3.14e-35)` |
| `CEM_MPC` | `489.899` | `46.39%` | `49.16%` | `50.84%` | `19.45%` | `164W-183T-13L (p = 2.29e-17)` |
| `MPPI` | `511.754` | `28.33%` | `33.06%` | `66.94%` | `14.16%` | `104W-239T-17L (p = 7.25e-07)` |
| `Tuned_PID` | `1683.443` | `46.39%` | `51.39%` | `48.61%` | `13.34%` | `185W-175T-0L (p = 4.14e-32)` |
| `LQR` | `4494.870` | `54.72%` | `68.05%` | `31.95%` | `11.95%` | `245W-115T-0L (p = 6.10e-42)` |

- **Exact `0.00%` Hard Safety Violations (`100.0%` Safety) on 5 of 6 Domains:** `CartPole_SwingUp` (`100.0%` Safe-Success), `Planar_Quadrotor_Obstacle` (`100.0%` vs `0.0%` for `Abl/Vanilla/LQR/PID`), `CSTR_Thermal_Reactor` (`98.33%` vs `91.67%`), `Bicycle_LaneChange` (`100.0%` vs `0.0%`), and `Spacecraft_Attitude_Slew` (`10.0%` `#1` of 7 vs `0.0%` for `Abl/Vanilla/LQR`).
- **Honest Trade-Offs:** Explicitly documents the `+16.5%` tracking cost price of certified safety vs unconstrained `Vanilla_iLQR`, isotropic conformal over-tightening on non-minimum-phase `Acrobot_SwingUp` (`33.33%` viol `#1` lowest of 7, `6.67%` Safe-Success vs `20.0%` `Abl`), slower settling on `Spacecraft_Attitude_Slew`, and Python/NumPy step latency (`46.58 ms` vs `LQR 0.13 ms`).

## Instant Independent Verification

```bash
pip install numpy scipy matplotlib pytest
pytest -v test_mpc_op16.py
```

Full preprint PDF: [BW_MPC_PRISM_PREPRINT.pdf](BW_MPC_PRISM_PREPRINT.pdf) | Full benchmark report: [MPC_PRISM_REPORT.md](MPC_PRISM_REPORT.md)
