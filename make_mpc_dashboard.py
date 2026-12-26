"""
300-DPI 6-Panel Publication Dashboard for BW-MPC-PRISM (Canonical 6-Domain Constrained
Nonlinear Optimal Control & Conformal Tube-MPC Benchmark, 2,520 Closed-Loop Simulations).

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")


def main() -> None:
    with open(os.path.join(RES_DIR, "mpc_prism_summary.json"), "r", encoding="utf-8") as f:
        s = json.load(f)
    z = np.load(os.path.join(RES_DIR, "mpc_prism_replay.npz"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.30, left=0.055, right=0.965, top=0.895, bottom=0.085)

    fig.suptitle(
        "BW-MPC-PRISM: Augmented-Lagrangian iLQR & Split-Conformal Disturbance Tubes Across 6 Nonlinear Control Domains",
        fontsize=12.8, fontweight="bold", color="#0F172A", y=0.962,
    )
    fig.text(
        0.5, 0.928,
        "6 Constrained Nonlinear Systems Under Unmodeled Plant Mismatch & Disturbances | 360 Episodes/Controller (2,520 Closed-Loop Runs)",
        ha="center", fontsize=9.1, color="#475569",
    )

    doms = s["domains"]
    dom_lbls = ["Cart-Pole", "Acrobot", "Quadrotor", "CSTR", "Bicycle", "Spacecraft"]

    # Panel A: Hard Safety Violation Rate (%) across all 6 Domains
    ax1 = fig.add_subplot(gs[0, 0])
    m_plot = ["BW_MPC_PRISM", "Abl_NoConformalTube", "Vanilla_iLQR", "MPPI", "CEM_MPC"]
    m_lbls = ["BW-MPC-PRISM", "Abl: No Tube", "Vanilla iLQR", "MPPI", "CEM-MPC"]
    m_cols = ["#059669", "#14B8A6", "#2563EB", "#D97706", "#7C3AED"]
    x = np.arange(len(doms))
    w = 0.155
    for idx, (m, lb, col) in enumerate(zip(m_plot, m_lbls, m_cols)):
        vals = [s["by_domain"][d][m]["safety_viol_pct"] for d in doms]
        ax1.bar(x + (idx - 2) * w, vals, width=w, label=lb, color=col, alpha=0.92, edgecolor="white", linewidth=0.4)
        if m == "BW_MPC_PRISM":
            for xi, v in enumerate(vals):
                if v == 0.0:
                    ax1.text(xi - 2 * w, 2.2, "0%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#059669")
    ax1.axhline(10.0, color="#DC2626", linestyle="--", linewidth=1.4, label="10% Safety Budget")
    ax1.set_ylim(0, 134)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_lbls, fontsize=8.0, rotation=18, ha="right")
    ax1.set_ylabel("Hard Safety Violation Rate (%)", fontsize=8.5, fontweight="bold")
    ax1.set_title("(A) Safety Violation Rate Across 6 Domains", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax1.legend(fontsize=6.5, ncol=2, loc="upper right", frameon=True, framealpha=0.95)

    # Panel B: Safety-vs-Success Pareto Frontier across ALL 7 Controllers
    ax2 = fig.add_subplot(gs[0, 1])
    methods_all = list(s["macro_6domain"].keys())
    short_names = {
        "BW_MPC_PRISM": "BW-MPC-PRISM",
        "Abl_NoConformalTube": "Abl: No Tube",
        "Vanilla_iLQR": "Vanilla iLQR",
        "MPPI": "MPPI",
        "CEM_MPC": "CEM-MPC",
        "LQR": "LQR",
        "Tuned_PID": "Tuned PID",
    }
    p_cols = ["#059669", "#14B8A6", "#2563EB", "#D97706", "#7C3AED", "#64748B", "#DC2626"]
    offsets = {
        "BW_MPC_PRISM": (-34, 11),
        "Abl_NoConformalTube": (-54, -14),
        "Vanilla_iLQR": (8, 5),
        "MPPI": (8, 2),
        "CEM_MPC": (8, -4),
        "LQR": (8, 2),
        "Tuned_PID": (-56, -4),
    }
    for idx, m in enumerate(methods_all):
        sv = 100.0 - s["macro_6domain"][m]["macro_safety_viol_pct"]
        gs_pct = s["macro_6domain"][m]["macro_goal_success_pct"]
        sz = 185 if m == "BW_MPC_PRISM" else 95
        mk = "*" if m == "BW_MPC_PRISM" else "o"
        ax2.scatter([sv], [gs_pct], s=sz, color=p_cols[idx], marker=mk, edgecolor="#0F172A", linewidth=0.7, zorder=4)
        dx_o, dy_o = offsets[m]
        ax2.annotate(short_names[m], (sv, gs_pct), xytext=(dx_o, dy_o), textcoords="offset points", fontsize=7.4, fontweight="bold" if m == "BW_MPC_PRISM" else "normal")
    ax2.axvline(90.0, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.75)
    ax2.text(88.5, 102.0, "90% Safety", ha="right", va="top", fontsize=7.0, color="#DC2626", fontweight="bold")
    ax2.set_xlim(0, 110)
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("Episode Hard-Safety Rate (% Safe, higher better)", fontsize=8.3, fontweight="bold")
    ax2.set_ylabel("Goal Success Rate (%)", fontsize=8.5, fontweight="bold")
    ax2.set_title("(B) Macro Safety-vs-Success Pareto Frontier", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)

    # Panel C: Safe-AND-Successful Episode Rate (%) across ALL 7 Controllers
    ax3 = fig.add_subplot(gs[0, 2])
    ss_vals = [s["macro_6domain"][m]["macro_safe_success_pct"] for m in methods_all]
    y_pos = np.arange(len(methods_all))
    bars = ax3.barh(y_pos, ss_vals, color=p_cols, alpha=0.92, edgecolor="white")
    for b, val in zip(bars, ss_vals):
        ax3.text(val + 1.5, b.get_y() + b.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=7.6, fontweight="bold")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([short_names[m] for m in methods_all], fontsize=8.0)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 108)
    ax3.set_xlabel("Simultaneously Safe & Goal-Reaching (%)", fontsize=8.3, fontweight="bold")
    ax3.set_title("(C) Macro Safe-Success Rate (All 360 Episodes)", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)

    # Panel D: 2D Planar Quadrotor Obstacle Avoidance Trajectory (Med Tier, Ep 0)
    ax4 = fig.add_subplot(gs[1, 0])
    circ = Circle((0.0, 0.0), 0.72, facecolor="#FEE2E2", edgecolor="#DC2626", linewidth=1.8, label="No-Fly Obstacle (r=0.72)")
    ax4.add_patch(circ)
    for m, lb, col, ls in [
        ("BW_MPC_PRISM", "BW-MPC-PRISM", "#059669", "-"),
        ("Abl_NoConformalTube", "Abl: No Tube", "#14B8A6", "--"),
        ("Vanilla_iLQR", "Vanilla iLQR", "#2563EB", ":"),
        ("MPPI", "MPPI", "#D97706", "-."),
    ]:
        X = z[f"Planar_Quadrotor_Obstacle__{m}__X0"]
        ax4.plot(X[:, 0], X[:, 1], color=col, linestyle=ls, linewidth=2.0 if m == "BW_MPC_PRISM" else 1.4, label=lb)
    xg_q = z["Planar_Quadrotor_Obstacle__xg0"]
    ax4.scatter([xg_q[0]], [xg_q[1]], marker="*", s=120, color="#0F172A", zorder=5, label="Goal")
    ax4.set_xlabel("x position (m)", fontsize=8.5, fontweight="bold")
    ax4.set_ylabel("z altitude (m)", fontsize=8.5, fontweight="bold")
    ax4.set_title("(D) 2D Quadrotor Agile Obstacle Avoidance", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax4.set_aspect("equal", adjustable="datalim")
    ax4.legend(fontsize=6.6, loc="lower left", frameon=True, framealpha=0.95)

    # Panel E: Exothermic Chemical CSTR Thermal Runaway Ceiling (T <= 372 K)
    ax5 = fig.add_subplot(gs[1, 1])
    t_cstr = np.arange(z["CSTR_Thermal_Reactor__BW_MPC_PRISM__X0"].shape[0]) * 0.09
    for m, lb, col, ls in [
        ("BW_MPC_PRISM", "BW-MPC-PRISM", "#059669", "-"),
        ("Abl_NoConformalTube", "Abl: No Tube", "#14B8A6", "--"),
        ("Vanilla_iLQR", "Vanilla iLQR", "#2563EB", ":"),
        ("MPPI", "MPPI", "#D97706", "-."),
    ]:
        X = z[f"CSTR_Thermal_Reactor__{m}__X0"]
        T_K = 350.0 + 25.0 * X[:, 1]
        ax5.plot(t_cstr, T_K, color=col, linestyle=ls, linewidth=2.0 if m == "BW_MPC_PRISM" else 1.4, label=lb)
    ax5.axhline(372.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Thermal Ceiling (372 K)")
    ax5.set_xlabel("Time (s)", fontsize=8.5, fontweight="bold")
    ax5.set_ylabel("Reactor Temperature (K)", fontsize=8.5, fontweight="bold")
    ax5.set_title("(E) CSTR Reactor Safe Thermal Control", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax5.legend(fontsize=6.8, loc="lower right", frameon=True, framealpha=0.95)

    # Panel F: Nonlinear Bicycle High-Speed Obstacle Lane-Change
    ax6 = fig.add_subplot(gs[1, 2])
    ell = Ellipse((18.0, 0.0), width=9.6, height=3.1, facecolor="#FEE2E2", edgecolor="#DC2626", linewidth=1.6, label="Obstacle Vehicle")
    ax6.add_patch(ell)
    ax6.axhline(3.15, color="#0F172A", linestyle="--", linewidth=1.2, label="Road Edge (+/-3.15m)")
    ax6.axhline(-3.15, color="#0F172A", linestyle="--", linewidth=1.2)
    for m, lb, col, ls in [
        ("BW_MPC_PRISM", "BW-MPC-PRISM", "#059669", "-"),
        ("Abl_NoConformalTube", "Abl: No Tube", "#14B8A6", "--"),
        ("Vanilla_iLQR", "Vanilla iLQR", "#2563EB", ":"),
        ("MPPI", "MPPI", "#D97706", "-."),
    ]:
        X = z[f"Bicycle_LaneChange__{m}__X0"]
        ax6.plot(X[:, 0], X[:, 1], color=col, linestyle=ls, linewidth=2.0 if m == "BW_MPC_PRISM" else 1.4, label=lb)
    ax6.set_xlim(-1, 41)
    ax6.set_ylim(-3.6, 3.8)
    ax6.set_xlabel("Longitudinal Position x (m)", fontsize=8.5, fontweight="bold")
    ax6.set_ylabel("Lateral Position y (m)", fontsize=8.5, fontweight="bold")
    ax6.set_title("(F) High-Speed Bicycle Obstacle Lane Change", fontsize=9.8, fontweight="bold", color="#0F172A", pad=7)
    ax6.legend(fontsize=6.4, ncol=2, loc="lower left", frameon=True, framealpha=0.95)

    out_path = os.path.join(RES_DIR, "bw_mpc_prism_dashboard.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {out_path} ({os.path.getsize(out_path):,} B)")


if __name__ == "__main__":
    main()
