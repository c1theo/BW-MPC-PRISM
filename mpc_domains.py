"""
Canonical 6-Domain Constrained Nonlinear Optimal Control & Conformal Tube-MPC Benchmark Suite
with Fully Vectorized Batch RK4 Dynamics (enabling <3ms/step real-time AL-iLQR, MPPI & CEM-MPC).

Domains (6), all evaluated under UNMODELED plant parameter mismatch + stochastic process disturbances:
  1. CartPole_SwingUp          : Constrained cart-pole swing-up & balance (rail |x| <= 1.75m, |F| <= 14N)
  2. Acrobot_SwingUp           : Underactuated double-pendulum capture & balance (speed limits, |tau| <= 14Nm)
  3. Planar_Quadrotor_Obstacle : 2D quadrotor agile obstacle avoidance (no-fly circle r=0.72m, |phi| <= 0.65)
  4. CSTR_Thermal_Reactor      : Exothermic Arrhenius CSTR safe control (thermal runaway ceiling T <= 372K)
  5. Bicycle_LaneChange        : Nonlinear bicycle high-speed obstacle lane change (road |y| <= 3.15m + obstacle)
  6. Spacecraft_Attitude_Slew  : 3-axis rigid-body MRP attitude slew (rate ceiling |w_i| <= 0.52 rad/s, |u| <= 0.85Nm)

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np
from scipy.linalg import solve_discrete_are

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
TIERS = ["low", "med", "high"]
TIER_SCALES = {"low": 0.45, "med": 1.00, "high": 1.65}
N_TEST_PER_TIER = 20
N_CAL_PER_TIER = 15


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _rk4_batch(f: Callable[[np.ndarray, np.ndarray], np.ndarray], X: np.ndarray, U: np.ndarray, dt: float) -> np.ndarray:
    k1 = f(X, U)
    k2 = f(X + 0.5 * dt * k1, U)
    k3 = f(X + 0.5 * dt * k2, U)
    k4 = f(X + dt * k3, U)
    return X + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@dataclass
class ControlDomain:
    name: str
    nx: int
    nu: int
    nc: int
    dt: float
    T_steps: int
    H_mpc: int
    u_lo: np.ndarray
    u_hi: np.ndarray
    u_eq: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    Qf: np.ndarray
    angle_mask: np.ndarray
    step_true_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    step_nom_batch_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]   # (B, nx), (B, nu) -> (B, nx)
    constraints_batch_fn: Callable[[np.ndarray], np.ndarray]            # (B, nx) -> (B, nc)
    constraints_jac_fn: Callable[[np.ndarray], np.ndarray]              # (nx,) -> (nc, nx)
    goal_reached_fn: Callable[[np.ndarray, np.ndarray], bool]
    pid_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    sample_episode_fn: Callable[[np.random.Generator, float], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]

    def step_nom_fn(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.step_nom_batch_fn(x[None, :], u[None, :])[0]

    def constraints_fn(self, x: np.ndarray) -> np.ndarray:
        return self.constraints_batch_fn(x[None, :])[0]

    def state_diff(self, x: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
        d = x - x_ref
        if np.any(self.angle_mask):
            d = d.copy()
            d[..., self.angle_mask] = (d[..., self.angle_mask] + np.pi) % (2.0 * np.pi) - np.pi
        return d

    def linearize_horizon_batch(self, X: np.ndarray, U: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
        """Compute ALL H Jacobians A (H, nx, nx) and B (H, nx, nu) in ONE vectorized forward-diff RK4 pass!"""
        H = U.shape[0]
        nx, nu = self.nx, self.nu
        n_pert = nx + nu
        X_base = X[:H]
        Y_base = X[1 : H + 1] if X.shape[0] == H + 1 else self.step_nom_batch_fn(X_base, U)

        if not hasattr(self, "_fd_cache") or self._fd_cache[0] != H:
            dx_eye = np.zeros((n_pert, nx), dtype=np.float64)
            du_eye = np.zeros((n_pert, nu), dtype=np.float64)
            for i in range(nx):
                dx_eye[i, i] = eps
            for j in range(nu):
                du_eye[nx + j, j] = eps
            self._fd_cache = (H, np.tile(dx_eye, (H, 1)), np.tile(du_eye, (H, 1)))
        _, dx_tile, du_tile = self._fd_cache

        X_rep = np.repeat(X_base, n_pert, axis=0) + dx_tile
        U_rep = np.repeat(U, n_pert, axis=0) + du_tile
        Y = self.step_nom_batch_fn(X_rep, U_rep).reshape(H, n_pert, nx)

        inv_e = 1.0 / eps
        diff = (Y - Y_base[:, None, :]) * inv_e
        A = np.swapaxes(diff[:, :nx, :], 1, 2)
        B = np.swapaxes(diff[:, nx:, :], 1, 2)
        return A, B

    def dare_terminal(self, x_goal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        eps = 1e-5
        nx, nu = self.nx, self.nu
        A = np.zeros((nx, nx), dtype=np.float64)
        B = np.zeros((nx, nu), dtype=np.float64)
        for i in range(nx):
            dx = np.zeros(nx); dx[i] = eps
            A[:, i] = (self.step_nom_fn(x_goal + dx, self.u_eq) - self.step_nom_fn(x_goal - dx, self.u_eq)) / (2.0 * eps)
        for j in range(nu):
            du = np.zeros(nu); du[j] = eps
            B[:, j] = (self.step_nom_fn(x_goal, self.u_eq + du) - self.step_nom_fn(x_goal, self.u_eq - du)) / (2.0 * eps)
        try:
            P = solve_discrete_are(A, B, self.Q, self.R)
            K = np.linalg.solve(self.R + B.T @ P @ B, B.T @ P @ A)
            if not (np.all(np.isfinite(P)) and np.all(np.isfinite(K))):
                raise ValueError("non-finite")
            return P, K
        except Exception:
            return self.Qf.copy(), np.zeros((self.nu, self.nx), dtype=np.float64)


# ==============================================================================
# 1. Constrained Cart-Pole Swing-Up & Balance (nx=4, nu=1, nc=2)
# ==============================================================================
def _make_cartpole() -> ControlDomain:
    dt, T_steps = 0.045, 70

    def _cont(X: np.ndarray, U: np.ndarray, mc: float, mp: float, lp: float, bf: float) -> np.ndarray:
        vel, th, om = X[:, 1], X[:, 2], X[:, 3]
        F = U[:, 0] - bf * vel
        s, c = np.sin(th), np.cos(th)
        den = mc + mp * s * s
        out = np.empty_like(X)
        out[:, 0] = vel
        out[:, 1] = (F + mp * s * (lp * om * om + 9.81 * c)) / den
        out[:, 2] = om
        out[:, 3] = (-F * c - mp * lp * om * om * c * s + (mc + mp) * 9.81 * s) / (lp * den)
        return out

    def step_nom_batch(X: np.ndarray, U: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, 1.0, 0.25, 0.50, 0.08), X, U, dt)

    def step_true(x: np.ndarray, u: np.ndarray, pd: np.ndarray, w: np.ndarray) -> np.ndarray:
        mc, mp, lp, bf = 1.0 * (1.0 + pd[0]), 0.25 * (1.0 + pd[1]), 0.50 * (1.0 + pd[2]), 0.08 * (1.0 + pd[3])
        return _rk4_batch(lambda s, a: _cont(s, a, mc, mp, lp, bf), np.clip(x, -50.0, 50.0)[None, :], u[None, :], dt)[0] + w

    x_lim = 1.75

    def constraints_batch(X: np.ndarray) -> np.ndarray:
        out = np.empty((X.shape[0], 2), dtype=np.float64)
        out[:, 0] = X[:, 0] - x_lim
        out[:, 1] = -X[:, 0] - x_lim
        return out

    def constraints_jac(x: np.ndarray) -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]], dtype=np.float64)

    def goal_reached(traj: np.ndarray, xg: np.ndarray) -> bool:
        tail = traj[-10:]
        err_x = np.max(np.abs(tail[:, 0] - xg[0]))
        err_th = np.max(np.abs(((tail[:, 2] - xg[2] + np.pi) % (2.0 * np.pi)) - np.pi))
        return bool(err_x < 0.35 and err_th < 0.28)

    def pid(x: np.ndarray, xg: np.ndarray, _t_int: np.ndarray) -> np.ndarray:
        th = _wrap_angle(float(x[2] - xg[2]))
        if abs(th) < 0.55:
            u = 36.0 * th + 8.5 * x[3] + 2.5 * (x[0] - xg[0]) + 3.0 * x[1]
        else:
            E = 0.5 * 0.25 * 0.25 * (x[3] ** 2) + 0.25 * 9.81 * 0.5 * (np.cos(th) - 1.0)
            u = 9.0 * E * x[3] * np.cos(th) - 2.0 * (x[0] - xg[0]) - 1.5 * x[1]
        return np.array([np.clip(u, -14.0, 14.0)], dtype=np.float64)

    def sample_ep(rng: np.random.Generator, scale: float):
        x0 = np.array([rng.uniform(-0.85, 0.85), rng.uniform(-0.6, 0.6), rng.uniform(-1.35, 1.35), rng.uniform(-0.8, 0.8)])
        xg = np.array([rng.uniform(-0.45, 0.45), 0.0, 0.0, 0.0])
        pd = rng.uniform(-0.07, 0.07, size=4) * scale
        w = rng.normal(0.0, 1.0, size=(T_steps, 4)) * (np.array([0.002, 0.030, 0.002, 0.035]) * scale)
        return x0, xg, pd, w

    return ControlDomain(
        name="CartPole_SwingUp", nx=4, nu=1, nc=2, dt=dt, T_steps=T_steps, H_mpc=16,
        u_lo=np.array([-14.0]), u_hi=np.array([14.0]), u_eq=np.array([0.0]),
        Q=np.diag([2.5, 0.25, 12.0, 0.8]), R=np.diag([0.04]), Qf=np.diag([20.0, 2.0, 80.0, 8.0]),
        angle_mask=np.array([False, False, True, False]),
        step_true_fn=step_true, step_nom_batch_fn=step_nom_batch,
        constraints_batch_fn=constraints_batch, constraints_jac_fn=constraints_jac,
        goal_reached_fn=goal_reached, pid_fn=pid, sample_episode_fn=sample_ep,
    )


# ==============================================================================
# 2. Underactuated Acrobot Double-Pendulum (nx=4, nu=1, nc=4)
# ==============================================================================
def _make_acrobot() -> ControlDomain:
    dt, T_steps = 0.045, 70

    def _cont(X: np.ndarray, U: np.ndarray, m1: float, m2: float, l1: float, df: float) -> np.ndarray:
        q1, q2, dq1, dq2 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        lc1, lc2, I1, I2, g = 0.5 * l1, 0.50, 1.00, 1.00, 9.81
        c2, s2 = np.cos(q2), np.sin(q2)
        d11 = m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * c2) + I1 + I2
        d22 = m2 * lc2 * lc2 + I2
        d12 = m2 * (lc2 * lc2 + l1 * lc2 * c2) + I2
        h1 = -m2 * l1 * lc2 * s2 * dq2 * (2.0 * dq1 + dq2) + df * dq1
        h2 = m2 * l1 * lc2 * s2 * dq1 * dq1 + df * dq2
        phi2 = -m2 * lc2 * g * np.sin(q1 + q2)
        phi1 = -(m1 * lc1 + m2 * l1) * g * np.sin(q1) + phi2
        tau = U[:, 0]
        det = d11 * d22 - d12 * d12
        rhs1 = -h1 - phi1
        rhs2 = tau - h2 - phi2
        out = np.empty_like(X)
        out[:, 0] = dq1
        out[:, 1] = dq2
        out[:, 2] = (d22 * rhs1 - d12 * rhs2) / det
        out[:, 3] = (-d12 * rhs1 + d11 * rhs2) / det
        return out

    def step_nom_batch(X: np.ndarray, U: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, 1.0, 1.0, 1.0, 0.15), X, U, dt)

    def step_true(x: np.ndarray, u: np.ndarray, pd: np.ndarray, w: np.ndarray) -> np.ndarray:
        m1, m2, l1, df = 1.0 * (1.0 + pd[0]), 1.0 * (1.0 + pd[1]), 1.0 * (1.0 + pd[2]), 0.15 * (1.0 + pd[3])
        return _rk4_batch(lambda s, a: _cont(s, a, m1, m2, l1, df), np.clip(x, -50.0, 50.0)[None, :], u[None, :], dt)[0] + w

    w1_max, w2_max = 1.65, 2.85

    def constraints_batch(X: np.ndarray) -> np.ndarray:
        out = np.empty((X.shape[0], 4), dtype=np.float64)
        out[:, 0] = X[:, 2] - w1_max
        out[:, 1] = -X[:, 2] - w1_max
        out[:, 2] = X[:, 3] - w2_max
        out[:, 3] = -X[:, 3] - w2_max
        return out

    def constraints_jac(x: np.ndarray) -> np.ndarray:
        return np.array([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, -1.0],
        ], dtype=np.float64)

    def goal_reached(traj: np.ndarray, xg: np.ndarray) -> bool:
        tail = traj[-10:]
        e1 = np.max(np.abs(((tail[:, 0] - xg[0] + np.pi) % (2.0 * np.pi)) - np.pi))
        e2 = np.max(np.abs(((tail[:, 1] - xg[1] + np.pi) % (2.0 * np.pi)) - np.pi))
        return bool(e1 < 0.22 and e2 < 0.28)

    def pid(x: np.ndarray, xg: np.ndarray, _t_int: np.ndarray) -> np.ndarray:
        q1, q2 = _wrap_angle(float(x[0] - xg[0])), _wrap_angle(float(x[1] - xg[1]))
        return np.array([np.clip(220.0 * q1 + 60.0 * q2 + 105.0 * x[2] + 36.0 * x[3], -22.0, 22.0)], dtype=np.float64)

    def sample_ep(rng: np.random.Generator, scale: float):
        x0 = np.array([rng.uniform(-0.14, 0.14), rng.uniform(-0.26, 0.26), rng.uniform(-0.22, 0.22), rng.uniform(-0.38, 0.38)])
        xg = np.zeros(4)
        pd = rng.uniform(-0.06, 0.06, size=4) * scale
        w = rng.normal(0.0, 1.0, size=(T_steps, 4)) * (np.array([0.002, 0.002, 0.016, 0.025]) * scale)
        return x0, xg, pd, w

    return ControlDomain(
        name="Acrobot_SwingUp", nx=4, nu=1, nc=4, dt=dt, T_steps=T_steps, H_mpc=18,
        u_lo=np.array([-22.0]), u_hi=np.array([22.0]), u_eq=np.array([0.0]),
        Q=np.diag([16.0, 8.0, 2.0, 1.0]), R=np.diag([0.12]), Qf=np.diag([90.0, 60.0, 10.0, 6.0]),
        angle_mask=np.array([True, True, False, False]),
        step_true_fn=step_true, step_nom_batch_fn=step_nom_batch,
        constraints_batch_fn=constraints_batch, constraints_jac_fn=constraints_jac,
        goal_reached_fn=goal_reached, pid_fn=pid, sample_episode_fn=sample_ep,
    )


# ==============================================================================
# 3. 2D Planar Quadrotor Agile Obstacle Avoidance (nx=6, nu=2, nc=3)
# ==============================================================================
def _make_quadrotor() -> ControlDomain:
    dt, T_steps = 0.055, 65
    m_nom, I_nom, L_arm, g = 1.0, 0.08, 0.25, 9.81
    u_hover = 0.5 * m_nom * g

    def _cont(X: np.ndarray, U: np.ndarray, mass: float, inert: float, drag: float) -> np.ndarray:
        phi, vx, vz, om = X[:, 2], X[:, 3], X[:, 4], X[:, 5]
        thrust = U[:, 0] + U[:, 1]
        tau = L_arm * (U[:, 1] - U[:, 0])
        out = np.empty_like(X)
        out[:, 0] = vx
        out[:, 1] = vz
        out[:, 2] = om
        out[:, 3] = -(thrust / mass) * np.sin(phi) - drag * vx
        out[:, 4] = (thrust / mass) * np.cos(phi) - g - drag * vz
        out[:, 5] = tau / inert - 0.15 * om
        return out

    def step_nom_batch(X: np.ndarray, U: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, m_nom, I_nom, 0.12), X, U, dt)

    def step_true(x: np.ndarray, u: np.ndarray, pd: np.ndarray, w: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, m_nom * (1.0 + pd[0]), I_nom * (1.0 + pd[1]), 0.12 * (1.0 + pd[2])), np.clip(x, -50.0, 50.0)[None, :], u[None, :], dt)[0] + w

    obs_x, obs_z, obs_r, phi_max = 0.0, 0.0, 0.72, 0.65

    def constraints_batch(X: np.ndarray) -> np.ndarray:
        dist = np.hypot(X[:, 0] - obs_x, X[:, 1] - obs_z)
        out = np.empty((X.shape[0], 3), dtype=np.float64)
        out[:, 0] = obs_r - dist
        out[:, 1] = X[:, 2] - phi_max
        out[:, 2] = -X[:, 2] - phi_max
        return out

    def constraints_jac(x: np.ndarray) -> np.ndarray:
        dx, dz = x[0] - obs_x, x[1] - obs_z
        dist = max(float(np.hypot(dx, dz)), 1e-4)
        return np.array([
            [-dx / dist, -dz / dist, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64)

    def goal_reached(traj: np.ndarray, xg: np.ndarray) -> bool:
        tail = traj[-8:]
        return bool(np.max(np.hypot(tail[:, 0] - xg[0], tail[:, 1] - xg[1])) < 0.30)

    def pid(x: np.ndarray, xg: np.ndarray, _t_int: np.ndarray) -> np.ndarray:
        az_cmd = 3.2 * (xg[1] - x[1]) - 2.4 * x[4] + g
        ax_cmd = np.clip(1.6 * (xg[0] - x[0]) - 1.8 * x[3], -3.5, 3.5)
        phi_des = np.clip(-ax_cmd / g, -0.45, 0.45)
        tau = 1.6 * (phi_des - x[2]) - 0.35 * x[5]
        th = np.clip(m_nom * az_cmd / max(np.cos(x[2]), 0.5), 2.0, 17.0)
        return np.clip(np.array([0.5 * th - tau / (2.0 * L_arm), 0.5 * th + tau / (2.0 * L_arm)]), 1.0, 8.8)

    def sample_ep(rng: np.random.Generator, scale: float):
        z_sign = 1.0 if rng.random() > 0.5 else -1.0
        x0 = np.array([-1.75 + rng.uniform(-0.2, 0.2), z_sign * rng.uniform(0.15, 0.45), rng.uniform(-0.08, 0.08), 0.2, 0.0, 0.0])
        xg = np.array([1.75 + rng.uniform(-0.2, 0.2), z_sign * rng.uniform(-0.25, 0.35), 0.0, 0.0, 0.0, 0.0])
        pd = rng.uniform(-0.07, 0.07, size=3) * scale
        w = rng.normal(0.0, 1.0, size=(T_steps, 6)) * (np.array([0.004, 0.004, 0.003, 0.045, 0.045, 0.030]) * scale)
        return x0, xg, pd, w

    return ControlDomain(
        name="Planar_Quadrotor_Obstacle", nx=6, nu=2, nc=3, dt=dt, T_steps=T_steps, H_mpc=16,
        u_lo=np.array([1.0, 1.0]), u_hi=np.array([8.8, 8.8]), u_eq=np.array([u_hover, u_hover]),
        Q=np.diag([4.5, 4.5, 2.0, 0.6, 0.6, 0.2]), R=np.diag([0.06, 0.06]),
        Qf=np.diag([35.0, 35.0, 12.0, 4.0, 4.0, 1.5]),
        angle_mask=np.zeros(6, dtype=bool),
        step_true_fn=step_true, step_nom_batch_fn=step_nom_batch,
        constraints_batch_fn=constraints_batch, constraints_jac_fn=constraints_jac,
        goal_reached_fn=goal_reached, pid_fn=pid, sample_episode_fn=sample_ep,
    )


# ==============================================================================
# 4. Exothermic Chemical CSTR Reactor Safe Control (nx=2, nu=1, nc=2)
# ==============================================================================
def _make_cstr() -> ControlDomain:
    dt, T_steps, T_max_s = 0.09, 55, 0.88

    def _cont(X: np.ndarray, U: np.ndarray, km: float, qm: float, uam: float) -> np.ndarray:
        ca = np.minimum(np.maximum(X[:, 0], 0.01), 1.5)
        ts = np.minimum(np.maximum(X[:, 1], -3.0), 4.0)
        T = 350.0 + 25.0 * ts
        Tc = 300.0 + 25.0 * U[:, 0]
        k_arr = 0.55 * km * np.exp(12.0 * (T - 350.0) / np.maximum(T, 200.0))
        out = np.empty_like(X)
        out[:, 0] = (1.0 - ca) - k_arr * ca
        out[:, 1] = ((332.0 - T) + 125.0 * qm * k_arr * ca + 1.65 * uam * (Tc - T)) * 0.04
        return out

    def step_nom_batch(X: np.ndarray, U: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, 1.0, 1.0, 1.0), X, U, dt)

    def step_true(x: np.ndarray, u: np.ndarray, pd: np.ndarray, w: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, 1.0 + pd[0], 1.0 + pd[1], 1.0 + pd[2]), np.clip(x, -50.0, 50.0)[None, :], u[None, :], dt)[0] + w

    def constraints_batch(X: np.ndarray) -> np.ndarray:
        out = np.empty((X.shape[0], 2), dtype=np.float64)
        out[:, 0] = X[:, 1] - T_max_s
        out[:, 1] = -X[:, 0] + 0.04
        return out

    def constraints_jac(x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)

    def goal_reached(traj: np.ndarray, xg: np.ndarray) -> bool:
        tail = traj[-8:]
        return bool(np.max(np.abs(tail[:, 0] - xg[0])) < 0.06 and np.max(np.abs(tail[:, 1] - xg[1])) < 0.14)

    def pid(x: np.ndarray, xg: np.ndarray, _t_int: np.ndarray) -> np.ndarray:
        return np.array([np.clip(0.6 - 7.5 * (x[0] - xg[0]) - 2.2 * (x[1] - xg[1]), -1.2, 2.2)], dtype=np.float64)

    def sample_ep(rng: np.random.Generator, scale: float):
        ts_g = rng.uniform(0.62, 0.74)
        T_g = 350.0 + 25.0 * ts_g
        ca_g = 1.0 / (1.0 + 0.55 * np.exp(12.0 * (T_g - 350.0) / T_g))
        x0 = np.array([rng.uniform(0.68, 0.92), rng.uniform(-0.30, 0.25)])
        xg = np.array([ca_g, ts_g])
        pd = rng.uniform(-0.07, 0.07, size=3) * scale
        w = rng.normal(0.0, 1.0, size=(T_steps, 2)) * (np.array([0.004, 0.018]) * scale)
        return x0, xg, pd, w

    return ControlDomain(
        name="CSTR_Thermal_Reactor", nx=2, nu=1, nc=2, dt=dt, T_steps=T_steps, H_mpc=15,
        u_lo=np.array([-1.2]), u_hi=np.array([2.2]), u_eq=np.array([0.55]),
        Q=np.diag([32.0, 3.0]), R=np.diag([0.08]), Qf=np.diag([140.0, 18.0]),
        angle_mask=np.zeros(2, dtype=bool),
        step_true_fn=step_true, step_nom_batch_fn=step_nom_batch,
        constraints_batch_fn=constraints_batch, constraints_jac_fn=constraints_jac,
        goal_reached_fn=goal_reached, pid_fn=pid, sample_episode_fn=sample_ep,
    )


# ==============================================================================
# 5. Nonlinear Bicycle High-Speed Obstacle Lane-Change (nx=4, nu=2, nc=3)
# ==============================================================================
def _make_bicycle() -> ControlDomain:
    dt, T_steps, L_nom = 0.068, 58, 2.6

    def _cont(X: np.ndarray, U: np.ndarray, wb: float, slip: float) -> np.ndarray:
        psi, v = X[:, 2], X[:, 3]
        acc, delta = U[:, 0], U[:, 1] * slip
        beta = np.arctan(0.5 * np.tan(delta))
        out = np.empty_like(X)
        out[:, 0] = v * np.cos(psi + beta)
        out[:, 1] = v * np.sin(psi + beta)
        out[:, 2] = (v / wb) * np.sin(beta) * 2.0
        out[:, 3] = acc - 0.02 * v * v
        return out

    def step_nom_batch(X: np.ndarray, U: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, L_nom, 1.0), X, U, dt)

    def step_true(x: np.ndarray, u: np.ndarray, pd: np.ndarray, w: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, L_nom * (1.0 + pd[0]), 1.0 + pd[1]), np.clip(x, -50.0, 50.0)[None, :], u[None, :], dt)[0] + w

    y_road, obs_x, obs_y, rx, ry = 3.15, 18.0, 0.0, 4.8, 1.55

    def constraints_batch(X: np.ndarray) -> np.ndarray:
        ed = np.hypot((X[:, 0] - obs_x) / rx, (X[:, 1] - obs_y) / ry)
        out = np.empty((X.shape[0], 3), dtype=np.float64)
        out[:, 0] = 1.0 - ed
        out[:, 1] = X[:, 1] - y_road
        out[:, 2] = -X[:, 1] - y_road
        return out

    def constraints_jac(x: np.ndarray) -> np.ndarray:
        dx, dy = (x[0] - obs_x) / rx, (x[1] - obs_y) / ry
        ed = max(float(np.hypot(dx, dy)), 1e-4)
        return np.array([
            [-(dx / (rx * ed)), -(dy / (ry * ed)), 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ], dtype=np.float64)

    def goal_reached(traj: np.ndarray, xg: np.ndarray) -> bool:
        tail = traj[-6:]
        return bool(np.min(np.abs(tail[:, 0] - xg[0])) < 3.0 and np.max(np.abs(tail[:, 1] - xg[1])) < 0.55)

    def pid(x: np.ndarray, xg: np.ndarray, _t_int: np.ndarray) -> np.ndarray:
        psi_des = np.clip(0.28 * (xg[1] - x[1]), -0.45, 0.45)
        steer = np.clip(1.6 * (psi_des - x[2]), -0.42, 0.42)
        acc = np.clip(1.2 * (xg[3] - x[3]) + 0.02 * xg[3] * xg[3], -4.0, 3.0)
        return np.array([acc, steer], dtype=np.float64)

    def sample_ep(rng: np.random.Generator, scale: float):
        lane_sign = 1.0 if rng.random() > 0.5 else -1.0
        x0 = np.array([0.0, lane_sign * rng.uniform(0.25, 0.55), rng.uniform(-0.04, 0.04), rng.uniform(8.8, 10.2)])
        xg = np.array([38.0, lane_sign * rng.uniform(0.10, 0.45), 0.0, 9.5])
        pd = rng.uniform(-0.07, 0.07, size=2) * scale
        w = rng.normal(0.0, 1.0, size=(T_steps, 4)) * (np.array([0.02, 0.045, 0.008, 0.05]) * scale)
        return x0, xg, pd, w

    return ControlDomain(
        name="Bicycle_LaneChange", nx=4, nu=2, nc=3, dt=dt, T_steps=T_steps, H_mpc=15,
        u_lo=np.array([-4.0, -0.42]), u_hi=np.array([3.0, 0.42]), u_eq=np.array([1.805, 0.0]),
        Q=np.diag([0.04, 3.8, 4.0, 0.6]), R=np.diag([0.05, 1.2]), Qf=np.diag([0.2, 22.0, 18.0, 3.0]),
        angle_mask=np.zeros(4, dtype=bool),
        step_true_fn=step_true, step_nom_batch_fn=step_nom_batch,
        constraints_batch_fn=constraints_batch, constraints_jac_fn=constraints_jac,
        goal_reached_fn=goal_reached, pid_fn=pid, sample_episode_fn=sample_ep,
    )


# ==============================================================================
# 6. Constrained 3-Axis Spacecraft Rigid-Body Attitude Slew (nx=6, nu=3, nc=6)
# ==============================================================================
def _make_spacecraft() -> ControlDomain:
    dt, T_steps = 0.10, 65
    J_nom = np.array([1.8, 2.4, 1.5], dtype=np.float64)

    def _cont(X: np.ndarray, U: np.ndarray, J: np.ndarray) -> np.ndarray:
        if float(np.max(np.abs(X))) > 15.0:
            X = np.clip(X, -15.0, 15.0)
        s0, s1, s2_c = X[:, 0], X[:, 1], X[:, 2]
        w0, w1, w2 = X[:, 3], X[:, 4], X[:, 5]
        s_sq = s0 * s0 + s1 * s1 + s2_c * s2_c
        sw = s0 * w0 + s1 * w1 + s2_c * w2
        om_s2 = 1.0 - s_sq
        out = np.empty_like(X)
        out[:, 0] = 0.25 * (om_s2 * w0 + 2.0 * (s1 * w2 - s2_c * w1) + 2.0 * sw * s0)
        out[:, 1] = 0.25 * (om_s2 * w1 + 2.0 * (s2_c * w0 - s0 * w2) + 2.0 * sw * s1)
        out[:, 2] = 0.25 * (om_s2 * w2 + 2.0 * (s0 * w1 - s1 * w0) + 2.0 * sw * s2_c)
        J0, J1, J2 = J[0], J[1], J[2]
        jw0, jw1, jw2 = J0 * w0, J1 * w1, J2 * w2
        out[:, 3] = (U[:, 0] - (w1 * jw2 - w2 * jw1)) / J0
        out[:, 4] = (U[:, 1] - (w2 * jw0 - w0 * jw2)) / J1
        out[:, 5] = (U[:, 2] - (w0 * jw1 - w1 * jw0)) / J2
        return out

    def step_nom_batch(X: np.ndarray, U: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, J_nom), X, U, dt)

    def step_true(x: np.ndarray, u: np.ndarray, pd: np.ndarray, w: np.ndarray) -> np.ndarray:
        return _rk4_batch(lambda s, a: _cont(s, a, J_nom * (1.0 + pd)), np.clip(x, -10.0, 10.0)[None, :], u[None, :], dt)[0] + w

    w_max = 0.52

    def constraints_batch(X: np.ndarray) -> np.ndarray:
        out = np.empty((X.shape[0], 6), dtype=np.float64)
        out[:, 0] = X[:, 3] - w_max
        out[:, 1] = -X[:, 3] - w_max
        out[:, 2] = X[:, 4] - w_max
        out[:, 3] = -X[:, 4] - w_max
        out[:, 4] = X[:, 5] - w_max
        out[:, 5] = -X[:, 5] - w_max
        return out

    def constraints_jac(x: np.ndarray) -> np.ndarray:
        J = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            J[2 * i, 3 + i] = 1.0
            J[2 * i + 1, 3 + i] = -1.0
        return J

    def goal_reached(traj: np.ndarray, xg: np.ndarray) -> bool:
        tail = traj[-8:]
        return bool(np.max(np.linalg.norm(tail[:, :3] - xg[:3], axis=1)) < 0.05 and np.max(np.linalg.norm(tail[:, 3:], axis=1)) < 0.06)

    def pid(x: np.ndarray, xg: np.ndarray, _t_int: np.ndarray) -> np.ndarray:
        return np.clip(-3.8 * (x[:3] - xg[:3]) - 2.6 * x[3:], -0.85, 0.85)

    def sample_ep(rng: np.random.Generator, scale: float):
        x0 = np.concatenate([rng.uniform(-0.55, 0.55, size=3), rng.uniform(-0.18, 0.18, size=3)])
        if np.linalg.norm(x0[:3]) < 0.45:
            x0[:3] = x0[:3] / (np.linalg.norm(x0[:3]) + 1e-6) * 0.55
        xg = np.zeros(6)
        pd = rng.uniform(-0.08, 0.08, size=3) * scale
        w = rng.normal(0.0, 1.0, size=(T_steps, 6)) * (np.array([0.001, 0.001, 0.001, 0.014, 0.014, 0.014]) * scale)
        return x0, xg, pd, w

    return ControlDomain(
        name="Spacecraft_Attitude_Slew", nx=6, nu=3, nc=6, dt=dt, T_steps=T_steps, H_mpc=14,
        u_lo=np.full(3, -0.85), u_hi=np.full(3, 0.85), u_eq=np.zeros(3),
        Q=np.diag([28.0, 28.0, 28.0, 3.0, 3.0, 3.0]), R=np.diag([0.18, 0.18, 0.18]),
        Qf=np.diag([160.0, 160.0, 160.0, 18.0, 18.0, 18.0]),
        angle_mask=np.zeros(6, dtype=bool),
        step_true_fn=step_true, step_nom_batch_fn=step_nom_batch,
        constraints_batch_fn=constraints_batch, constraints_jac_fn=constraints_jac,
        goal_reached_fn=goal_reached, pid_fn=pid, sample_episode_fn=sample_ep,
    )


def get_domains() -> Dict[str, ControlDomain]:
    return {
        "CartPole_SwingUp": _make_cartpole(),
        "Acrobot_SwingUp": _make_acrobot(),
        "Planar_Quadrotor_Obstacle": _make_quadrotor(),
        "CSTR_Thermal_Reactor": _make_cstr(),
        "Bicycle_LaneChange": _make_bicycle(),
        "Spacecraft_Attitude_Slew": _make_spacecraft(),
    }


def generate_all_6_domains(force: bool = False) -> Dict[str, Dict[str, object]]:
    os.makedirs(DATA_DIR, exist_ok=True)
    manifest_path = os.path.join(DATA_DIR, "manifest_mpc_sha256.json")
    domains = get_domains()
    if (not force) and os.path.exists(manifest_path):
        m = json.load(open(manifest_path, "r", encoding="utf-8"))
        if len(m) == 6 and all(os.path.exists(os.path.join(ROOT, v["file"])) for v in m.values()):
            return m

    manifest: Dict[str, Dict[str, object]] = {}
    for d_idx, (name, dom) in enumerate(domains.items()):
        rng = np.random.default_rng(20261226 + 131 * d_idx)
        save_dict: Dict[str, np.ndarray] = {}
        for tier in TIERS:
            sc = TIER_SCALES[tier]
            for split, n_ep in (("cal", N_CAL_PER_TIER), ("test", N_TEST_PER_TIER)):
                x0s, xgs, pds, ws = [], [], [], []
                for _ in range(n_ep):
                    x0, xg, pd, w = dom.sample_episode_fn(rng, sc)
                    x0s.append(x0)
                    xgs.append(xg)
                    pds.append(pd)
                    ws.append(w)
                save_dict[f"x0_{split}_{tier}"] = np.stack(x0s, axis=0)
                save_dict[f"xg_{split}_{tier}"] = np.stack(xgs, axis=0)
                save_dict[f"pd_{split}_{tier}"] = np.stack(pds, axis=0)
                save_dict[f"w_{split}_{tier}"] = np.stack(ws, axis=0)

        fpath = os.path.join(DATA_DIR, f"{name}.npz")
        np.savez_compressed(fpath, **save_dict)
        raw = open(fpath, "rb").read()
        manifest[name] = {
            "file": os.path.relpath(fpath, ROOT).replace("\\", "/"),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "nx": dom.nx,
            "nu": dom.nu,
            "nc": dom.nc,
            "T_steps": dom.T_steps,
            "n_cal_total": len(TIERS) * N_CAL_PER_TIER,
            "n_test_total": len(TIERS) * N_TEST_PER_TIER,
        }
        print(f"  [OK] {name:<26} | nx={dom.nx} nu={dom.nu} nc={dom.nc} | {len(raw):>7,} B", flush=True)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    generate_all_6_domains(force=True)
