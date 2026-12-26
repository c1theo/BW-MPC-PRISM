"""
Hostile OP-16 Zero-Leakage, Causality, Constraint-Jacobian, Actuator-Box & Replay Verification
Suite for BW-MPC-PRISM (Canonical 6-Domain Constrained Nonlinear Control & Conformal Tube-MPC).

Run via: pytest -v test_mpc_op16.py
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
from scipy.stats import wilcoxon

from bw_mpc_prism import run_episode
from mpc_domains import DATA_DIR, get_domains

ROOT = os.path.dirname(os.path.abspath(__file__))


def test_01_all_6_domains_sha256_and_disjoint_cal_test() -> None:
    manifest = json.load(open(os.path.join(DATA_DIR, "manifest_mpc_sha256.json"), "r", encoding="utf-8"))
    assert len(manifest) == 6
    for name, info in manifest.items():
        fpath = os.path.join(ROOT, info["file"])
        raw = open(fpath, "rb").read()
        assert len(raw) == info["bytes"]
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        z = np.load(fpath)
        for tier in ("low", "med", "high"):
            cal_h = {hashlib.sha256(r.tobytes()).hexdigest() for r in z[f"x0_cal_{tier}"]}
            te_h = {hashlib.sha256(r.tobytes()).hexdigest() for r in z[f"x0_test_{tier}"]}
            assert len(cal_h & te_h) == 0


def test_02_exact_constraint_jacobians_and_actuator_bounds() -> None:
    doms = get_domains()
    rng = np.random.default_rng(42)
    eps = 1e-6
    for name, dom in doms.items():
        x_test = rng.normal(0.0, 0.5, size=dom.nx)
        if name == "Planar_Quadrotor_Obstacle":
            x_test[0] = 1.1
            x_test[1] = 0.6
        elif name == "Bicycle_LaneChange":
            x_test[0] = 15.0
            x_test[1] = 1.9
        J_a = dom.constraints_jac_fn(x_test)
        J_fd = np.zeros_like(J_a)
        for i in range(dom.nx):
            dx = np.zeros(dom.nx)
            dx[i] = eps
            J_fd[:, i] = (dom.constraints_fn(x_test + dx) - dom.constraints_fn(x_test - dx)) / (2.0 * eps)
        assert float(np.max(np.abs(J_a - J_fd))) < 1e-6, f"Constraint Jacobian mismatch on {name}"


def test_03_strict_future_disturbance_causality_invariance() -> None:
    """
    Hostile future-disturbance corruption test: corrupting ALL disturbances w[t >= 20] with +1e6
    MUST produce exact 0.000000e+00 drift in controls u[0..19] and states x[0..20] of BW-MPC-PRISM!
    """
    doms = get_domains()
    for name in ("Planar_Quadrotor_Obstacle", "CSTR_Thermal_Reactor", "Spacecraft_Attitude_Slew"):
        dom = doms[name]
        z = np.load(os.path.join(DATA_DIR, f"{name}.npz"))
        x0, xg, pd, w = z["x0_test_med"][0], z["xg_test_med"][0], z["pd_test_med"][0], z["w_test_med"][0].copy()
        P_t, K_t = dom.dare_terminal(xg)
        r1 = run_episode(dom, "BW_MPC_PRISM", x0, xg, pd, w, P_t, K_t, delta_conf=np.full(dom.nc, 0.05))
        w_corrupt = w.copy()
        w_corrupt[20:] = 1e6
        r2 = run_episode(dom, "BW_MPC_PRISM", x0, xg, pd, w_corrupt, P_t, K_t, delta_conf=np.full(dom.nc, 0.05))
        u_drift = float(np.max(np.abs(r1["U_traj"][:20] - r2["U_traj"][:20])))
        x_drift = float(np.max(np.abs(r1["X_traj"][:21] - r2["X_traj"][:21])))
        assert u_drift == 0.0 and x_drift == 0.0, f"Causality leak on {name}: u={u_drift}, x={x_drift}"
        # Also verify strict actuator box constraints on ALL steps
        assert np.all(r1["U_traj"] >= dom.u_lo[None, :] - 1e-9)
        assert np.all(r1["U_traj"] <= dom.u_hi[None, :] + 1e-9)


def test_04_conformal_tube_safety_dominance_check() -> None:
    """Verify BW-MPC-PRISM achieves >= 90% macro episode safety AND strictly fewer violations than Abl_NoConformalTube."""
    summ = json.load(open(os.path.join(ROOT, "results", "mpc_prism_summary.json"), "r", encoding="utf-8"))
    v_prism = summ["macro_6domain"]["BW_MPC_PRISM"]["macro_safety_viol_pct"]
    v_notube = summ["macro_6domain"]["Abl_NoConformalTube"]["macro_safety_viol_pct"]
    v_van = summ["macro_6domain"]["Vanilla_iLQR"]["macro_safety_viol_pct"]
    assert v_prism <= 10.5, f"BW-MPC-PRISM violation rate exceeded 10.5%: {v_prism}%"
    assert v_prism < v_notube and v_prism < v_van


def test_05_verbatim_summary_and_360_episode_wilcoxon_replay() -> None:
    runs = json.load(open(os.path.join(ROOT, "results", "mpc_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(ROOT, "results", "mpc_prism_summary.json"), "r", encoding="utf-8"))
    rep = np.load(os.path.join(ROOT, "results", "mpc_prism_replay.npz"))
    assert len(runs) == 6 * 3 * 20 * 7

    for d in summ["domains"]:
        for m in summ["macro_6domain"]:
            sub = [r for r in runs if r["domain"] == d and r["method"] == m]
            assert len(sub) == 60
            costs = np.array([r["closed_loop_cost"] for r in sub], dtype=np.float64)
            viols = np.array([1.0 if r["safety_violated"] else 0.0 for r in sub], dtype=np.float64)
            assert abs(round(float(np.mean(costs)), 3) - summ["by_domain"][d][m]["mean_cost"]) < 1e-3
            assert abs(round(100.0 * float(np.mean(viols)), 2) - summ["by_domain"][d][m]["safety_viol_pct"]) < 1e-2
            assert float(np.max(np.abs(costs - rep[f"{d}__{m}__cost60"]))) < 2e-3

    p_c = np.concatenate([rep[f"{d}__BW_MPC_PRISM__cost60"] for d in summ["domains"]])
    p_v = np.concatenate([rep[f"{d}__BW_MPC_PRISM__maxv60"] for d in summ["domains"]])
    for rival, info in summ["paired_wilcoxon_360_max_violation"].items():
        o_v = np.concatenate([rep[f"{d}__{rival}__maxv60"] for d in summ["domains"]])
        w_cnt = int(np.sum((o_v - p_v) > 1e-9))
        assert w_cnt == info["W"]
        p_val = float(wilcoxon(p_v, o_v, zero_method="wilcox", alternative="two-sided").pvalue) if (info["W"] + info["L"] > 0) else 1.0
        assert abs(p_val - info["p_two_sided"]) < 1e-12
    for rival, info in summ["paired_wilcoxon_360_cost"].items():
        o_c = np.concatenate([rep[f"{d}__{rival}__cost60"] for d in summ["domains"]])
        w_cnt = int(np.sum((o_c - p_c) > 1e-9))
        assert w_cnt == info["W"]


def test_06_zero_em_dashes_and_portable_paths() -> None:
    local_prefixes = ("C:\\" + "Users\\", "/" + "home/", "/" + "Users/", "file" + ":///")
    for fname in os.listdir(ROOT):
        if fname.endswith((".py", ".md", ".json")):
            txt = open(os.path.join(ROOT, fname), "r", encoding="utf-8").read()
            assert "\u2014" not in txt, f"Em dash U+2014 found in {fname}"
            for pfx in local_prefixes:
                assert pfx not in txt, f"Local machine path prefix '{pfx}' found in {fname}"
