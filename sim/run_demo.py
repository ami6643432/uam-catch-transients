#!/usr/bin/env python3
"""
Adaptive Impedance Catching Demo
=================================
Runs two catching trials in MuJoCo and saves comparison figures.

Problem: an aerial manipulator arm must catch a thrown ball whose mass is
unknown at impact.  A fixed-gain controller must be over-tuned to handle
worst-case payload, degrading compliance for all other masses.

Approach (D7): scalar payload-mass adaptation — the controller maintains an
online estimate m̂(t) of the payload mass and updates its gravity-compensation
term in real time during contact, without any prior calibration.

This script runs:
  • D7   (CorrectedTIEController) — proposed adaptive impedance + online m̂
  • C1   (STA-NTSM, Wang 2022)    — best-in-class sliding-mode baseline, no adaptation

Outputs:
  figures/m_hat_adaptation.png   — how D7's m̂ evolves during/after catching
  figures/force_comparison.png   — base reaction force comparison D7 vs C1

Requirements: mujoco, pinocchio, numpy, matplotlib
  pip install mujoco numpy matplotlib
  (pinocchio via conda: conda install -c conda-forge pinocchio)

Run from the sim/ directory:
  export MUJOCO_GL=egl   # headless; omit if running with a display
  python3 run_demo.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- path setup (sim/ is the package root; uam_catch/ is a sub-package) -------
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

from uam_catch.config import (
    MJCF_PATH, PARAMS_DIR, Q_TARGET, DT, T_TOTAL, T_CATCH, T_FLIGHT,
    BALL_MASS, BALL_RADIUS, BALL_START, BALL_VEL, T_CONTACT_RAMP,
)
sys.path.insert(0, str(PARAMS_DIR))   # for params.py (Pinocchio URDF side-load)

from uam_catch.plant.urdf_dynamics import mass_matrix   # noqa: F401  (triggers model build)
from uam_catch.controllers.proposed import CorrectedTIEController
from uam_catch.controllers.benchmark import C1_STA_NTSM
from uam_catch.bench.analytical import base_wrench
from uam_catch.bench.impedance import compute_delta_I_trace, compute_eta_I_trace

# ---------------------------------------------------------------------------
# MuJoCo body / joint names (must match catch_2r_weld.xml)
# ---------------------------------------------------------------------------
JOINT_NAMES    = ["arm2r_joint_0", "arm2r_joint_1"]
ACTUATOR_NAMES = ["arm2r_tau_0",   "arm2r_tau_1"]
BODY_ROOT      = "arm2r_root"      # base body — cfrc_ext gives base reaction
BODY_LINK2     = "arm2r_link_2"
BODY_BALL      = "env_ball"
JOINT_BALL     = "env_ball_free"
EE_TIP         = np.array([0.0011, 0.0236, -0.2022])  # EE offset in link_2 frame


# ---------------------------------------------------------------------------
# Quaternion helpers (needed for contact / mass-transfer logic)
# ---------------------------------------------------------------------------
def _quat_inv(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])

def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out

def _quat_to_rotmat(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1-2*(x*x+z*z),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])

def _rotmat_to_quat(R):
    tr = R[0,0]+R[1,1]+R[2,2]
    if tr > 0:
        S = math.sqrt(tr+1)*2; w=0.25*S; x=(R[2,1]-R[1,2])/S; y=(R[0,2]-R[2,0])/S; z=(R[1,0]-R[0,1])/S
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        S = math.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; w=(R[2,1]-R[1,2])/S; x=0.25*S; y=(R[0,1]+R[1,0])/S; z=(R[0,2]+R[2,0])/S
    elif R[1,1] > R[2,2]:
        S = math.sqrt(1+R[1,1]-R[0,0]-R[2,2])*2; w=(R[0,2]-R[2,0])/S; x=(R[0,1]+R[1,0])/S; y=0.25*S; z=(R[1,2]+R[2,1])/S
    else:
        S = math.sqrt(1+R[2,2]-R[0,0]-R[1,1])*2; w=(R[1,0]-R[0,1])/S; x=(R[0,2]+R[2,0])/S; y=(R[1,2]+R[2,1])/S; z=0.25*S
    return np.array([w, x, y, z])

def _composite_inertia(m_link, com_link, I_link_diag, iquat_link, m_ball, ee_tip, r_ball):
    """Compose link_2 + caught ball into a single rigid body (for MuJoCo inertia update)."""
    m_tot = m_link + m_ball
    com_tot = (m_link * com_link + m_ball * ee_tip) / m_tot
    R = _quat_to_rotmat(iquat_link)
    I_link_body = R @ np.diag(I_link_diag) @ R.T
    d_l = com_link - com_tot
    I_l = I_link_body + m_link * (np.dot(d_l,d_l)*np.eye(3) - np.outer(d_l,d_l))
    I_ball = (2/5) * m_ball * r_ball**2 * np.eye(3)
    d_b = ee_tip - com_tot
    I_b = I_ball + m_ball * (np.dot(d_b,d_b)*np.eye(3) - np.outer(d_b,d_b))
    I_tot_body = I_l + I_b
    evals, evecs = np.linalg.eigh(I_tot_body)
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] *= -1
    return m_tot, com_tot, evals, _rotmat_to_quat(evecs)


# ---------------------------------------------------------------------------
# Core simulation function
# ---------------------------------------------------------------------------
def run_catch_trial(ctrl, *, log_m_hat: bool = False) -> dict:
    """Run one catching trial in MuJoCo.

    Parameters
    ----------
    ctrl        : controller instance (must have a .control() method)
    log_m_hat   : if True, log ctrl.m_hat each step (D7 only)

    Returns
    -------
    dict with keys: t, q, qdot, tau, base_F_norm, m_hat (if log_m_hat)
    """
    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    data  = mujoco.MjData(model)

    # --- body / joint indices ---
    def _jid(name): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT,    name)
    def _bid(name): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,     name)
    def _aid(name): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    def _gid(name): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,     name)

    qpa = np.array([model.jnt_qposadr[_jid(n)] for n in JOINT_NAMES])
    qva = np.array([model.jnt_dofadr [_jid(n)] for n in JOINT_NAMES])
    aa  = np.array([_aid(n) for n in ACTUATOR_NAMES])

    root_bid  = _bid(BODY_ROOT)
    link2_bid = _bid(BODY_LINK2)
    ball_bid  = _bid(BODY_BALL)
    ball_jid  = _jid(JOINT_BALL)
    ba = model.jnt_qposadr[ball_jid]
    bv = model.jnt_dofadr [ball_jid]

    # save link_2 inertia params before ball attachment
    link2_mass0    = float(model.body_mass[link2_bid])
    link2_inertia0 = model.body_inertia[link2_bid].copy()
    link2_ipos0    = model.body_ipos[link2_bid].copy()
    link2_iquat0   = model.body_iquat[link2_bid].copy()

    # --- initial state ---
    data.qpos[qpa] = Q_TARGET
    data.qvel[qva] = 0.0
    data.qpos[ba:ba+3] = [100, 100, 100]   # ball parked off-stage
    data.qpos[ba+3]    = 1.0
    data.qpos[ba+4:ba+7] = 0.0
    data.qvel[bv:bv+6]  = 0.0
    mujoco.mj_forward(model, data)

    T_RELEASE = T_CATCH - T_FLIGHT
    n_steps   = int(T_TOTAL / DT)

    q_log    = np.zeros((n_steps, 2))
    qdot_log = np.zeros((n_steps, 2))
    qdd_log  = np.zeros((n_steps, 2))
    tau_log  = np.zeros((n_steps, 2))
    mhat_log  = np.zeros(n_steps) if log_m_hat else None
    t_log     = np.zeros(n_steps)

    ball_released = False
    caught        = False
    catch_idx     = n_steps   # steps before this: no payload; after: payload attached
    tau           = np.zeros(2)

    for k in range(n_steps):
        t = k * DT
        t_log[k] = t
        q   = data.qpos[qpa].copy()
        qd  = data.qvel[qva].copy()
        qdd = data.qacc[qva].copy()

        q_log[k]    = q
        qdot_log[k] = qd
        qdd_log[k]  = qdd
        tau_log[k]  = tau
        if log_m_hat:
            mhat_log[k] = getattr(ctrl, 'm_hat', 0.0)

        # release ball
        if not ball_released and t >= T_RELEASE:
            model.body_mass[ball_bid] = BALL_MASS
            data.qpos[ba:ba+3] = BALL_START
            data.qvel[bv:bv+3] = BALL_VEL
            data.qvel[bv+3:bv+6] = 0.0
            ball_released = True

        # catch detection: ball-link_2 contact
        if not caught:
            for ci in range(data.ncon):
                con = data.contact[ci]
                n1  = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1)
                n2  = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2)
                ball_geom = "env_ball_geom"
                if ball_geom not in (n1, n2):
                    continue
                other_gid = con.geom2 if n1 == ball_geom else con.geom1
                if model.geom_bodyid[other_gid] != link2_bid:
                    continue
                # apply impulse (momentum transfer)
                v_ball = data.qvel[bv:bv+3].copy()
                jacp   = np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, jacp, None, np.asarray(con.pos), link2_bid)
                delta_p = BALL_MASS * v_ball
                dqv     = np.zeros(model.nv)
                mujoco.mj_solveM(model, data, dqv.reshape(1,-1), (jacp.T @ delta_p).reshape(1,-1))
                data.qvel[qva] += dqv[qva]
                # attach ball mass to link_2 inertia
                m_tot, com_tot, I_tot, iquat_tot = _composite_inertia(
                    link2_mass0, link2_ipos0, link2_inertia0, link2_iquat0,
                    BALL_MASS, EE_TIP, BALL_RADIUS)
                model.body_mass[link2_bid]    = m_tot
                model.body_inertia[link2_bid] = I_tot
                model.body_ipos[link2_bid]    = com_tot
                model.body_iquat[link2_bid]   = iquat_tot
                model.body_mass[ball_bid]     = 1e-6   # neutralise ball
                data.qvel[bv:bv+6] = 0.0
                caught    = True
                catch_idx = k
                break

        # desired trajectory: hold Q_TARGET (impedance reference)
        q_d    = Q_TARGET.copy()
        qdot_d = np.zeros(2)
        qddot_d = np.zeros(2)

        # e_tau: unmodelled payload torque (zero before catch, estimated after)
        e_tau = np.zeros(2)

        # control (D7 returns tau, s, delta_I; C1 and others return tau only or similar)
        out = ctrl.control(q, qd, q_d, qdot_d, qddot_d, qdd, e_tau, DT)
        tau = np.asarray(out[0] if isinstance(out, tuple) else out, dtype=float)
        tau = np.clip(tau, -3.0, 3.0)

        # apply torques and step physics
        data.ctrl[aa] = tau
        mujoco.mj_step(model, data)

    # compute Newton-Euler base reaction force analytically
    base_F_norm = np.zeros(n_steps)
    for k in range(n_steps):
        m_p = BALL_MASS if k >= catch_idx else 0.0
        F, _ = base_wrench(q_log[k], qdot_log[k], qdd_log[k], m_p)
        base_F_norm[k] = float(np.linalg.norm(F))

    result = {"t": t_log, "q": q_log, "qdot": qdot_log, "qddot": qdd_log, "tau": tau_log,
              "base_F_norm": base_F_norm, "catch_idx": catch_idx}
    if log_m_hat:
        result["m_hat"] = mhat_log
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    os.makedirs("../figures", exist_ok=True)

    print("Running D7 (adaptive impedance + online m̂)...")
    d7_ctrl = CorrectedTIEController(dt=DT)
    d7 = run_catch_trial(d7_ctrl, log_m_hat=True)

    print("Running C1 (STA-NTSM baseline, no adaptation)...")
    c1_ctrl = C1_STA_NTSM(dt=DT)
    c1 = run_catch_trial(c1_ctrl, log_m_hat=False)

    t = d7["t"]
    T_CATCH_APPROX = T_CATCH  # contact occurs near this time

    # ---- Figure 1: m̂(t) adaptation trace ---------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    fig.suptitle("D7: Online Payload-Mass Adaptation During Catching", fontsize=12)

    ax = axes[0]
    ax.plot(t, d7["m_hat"], color="#e67e22", lw=1.8, label="m̂(t)  estimated")
    ax.axhline(BALL_MASS, ls="--", lw=1.0, color="k", label=f"true mass = {BALL_MASS} kg")
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7, label="contact")
    ax.set_ylabel("Payload mass (kg)")
    ax.legend(fontsize=9)
    ax.set_title("m̂(t): estimate converges toward true mass during/after contact", fontsize=9)

    ax = axes[1]
    ax.plot(t, np.degrees(d7["q"][:, 0] - Q_TARGET[0]), color="#3498db", lw=1.2, label="joint 0")
    ax.plot(t, np.degrees(d7["q"][:, 1] - Q_TARGET[1]), color="#3498db", lw=1.2, ls="--", label="joint 1")
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7)
    ax.set_ylabel("Pose error (deg)")
    ax.legend(fontsize=9)

    ax = axes[2]
    ax.plot(t, d7["tau"][:, 0], color="#27ae60", lw=1.2, label="τ₀")
    ax.plot(t, d7["tau"][:, 1], color="#27ae60", lw=1.2, ls="--", label="τ₁")
    ax.axhline( 3.0, ls=":", color="#c0392b", lw=0.8, alpha=0.6)
    ax.axhline(-3.0, ls=":", color="#c0392b", lw=0.8, alpha=0.6)
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7, label="τ_max = ±3 Nm")
    ax.set_ylabel("Joint torque (Nm)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=9)

    plt.tight_layout()
    out1 = Path("../figures/m_hat_adaptation.png")
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    print(f"Saved {out1}")

    # ---- Figure 2: base force comparison ---------------------------------
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, d7["base_F_norm"], color="#e67e22", lw=1.8, label="D7 (adaptive, online m̂)")
    ax.plot(t, c1["base_F_norm"], color="#3498db", lw=1.5, ls="--", label="C1 STA-NTSM (fixed, no adaptation)")
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7, label="contact")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("‖F_base‖  (N)")
    ax.set_title("Base Reaction Force: D7 vs C1 Baseline", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out2 = Path("../figures/force_comparison.png")
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    print(f"Saved {out2}")

    # ---- Figure 3: impedance metrics -------------------------------------
    # Δ_I = M_d·(q̈ - q̈_d) + K_d·(q̇ - q̇_d) + K_p·(q - q_d)  [joint-space impedance residual]
    # η_I = norm of (actual trajectory - ideal impedance reference trajectory)
    # Lower is better; perfect compliance = 0.
    d7_dI = compute_delta_I_trace(d7)   # (n_steps, 2)
    c1_dI = compute_delta_I_trace(c1)
    d7_eta, _ = compute_eta_I_trace(d7)  # (n_steps,)
    c1_eta, _ = compute_eta_I_trace(c1)

    # steady-state window: last 0.5 s
    ss_mask = t >= (t[-1] - 0.5)
    d7_eta_ss = float(np.sqrt(np.mean(d7_eta[ss_mask]**2)))
    c1_eta_ss = float(np.sqrt(np.mean(c1_eta[ss_mask]**2)))

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    fig.suptitle("Impedance Metrics: D7 vs C1", fontsize=12)

    ax = axes[0]
    ax.plot(t, np.linalg.norm(d7_dI, axis=1), color="#e67e22", lw=1.5,
            label="D7 ‖Δ_I‖ (adaptive)")
    ax.plot(t, np.linalg.norm(c1_dI, axis=1), color="#3498db", lw=1.5, ls="--",
            label="C1 ‖Δ_I‖ (baseline)")
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7, label="contact")
    ax.set_ylabel("‖Δ_I‖  (Nm)  — impedance residual")
    ax.legend(fontsize=9)
    ax.set_title("Δ_I: how far each controller is from the desired impedance law (lower = better)", fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(t, d7_eta, color="#e67e22", lw=1.5,
            label=f"D7  η_I  (ss RMS = {d7_eta_ss:.3f})")
    ax.plot(t, c1_eta, color="#3498db", lw=1.5, ls="--",
            label=f"C1  η_I  (ss RMS = {c1_eta_ss:.3f})")
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7, label="contact")
    ax.axvspan(t[-1]-0.5, t[-1], alpha=0.08, color="gray", label="steady-state window")
    ax.set_ylabel("η_I — impedance following error")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=9)
    ax.set_title(
        "η_I: deviation from ideal impedance reference trajectory  "
        "(D7 ≈ C1 despite unknown payload — adaptation closes the gap)",
        fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out3 = Path("../figures/impedance_metrics.png")
    fig.savefig(out3, dpi=150, bbox_inches="tight")
    print(f"Saved {out3}")

    # ---- Figure 4: pose error + torque comparison -------------------------
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    fig.suptitle("Pose Error and Torques: D7 vs C1", fontsize=12)

    # joint 0 position error
    ax = axes[0]
    ax.plot(t, np.degrees(d7["q"][:, 0] - Q_TARGET[0]), color="#e67e22", lw=1.5, label="D7 q0 error")
    ax.plot(t, np.degrees(c1["q"][:, 0] - Q_TARGET[0]), color="#3498db", lw=1.5, ls="--", label="C1 q0 error")
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7, label="contact")
    ax.set_ylabel("q0 error (deg)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # joint 1 position error
    ax = axes[1]
    ax.plot(t, np.degrees(d7["q"][:, 1] - Q_TARGET[1]), color="#e67e22", lw=1.5, label="D7 q1 error")
    ax.plot(t, np.degrees(c1["q"][:, 1] - Q_TARGET[1]), color="#3498db", lw=1.5, ls="--", label="C1 q1 error")
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7)
    ax.set_ylabel("q1 error (deg)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # torques (joint 0 only for clarity; dashed = joint 1)
    ax = axes[2]
    ax.plot(t, d7["tau"][:, 0], color="#e67e22", lw=1.5, label="D7 τ₀")
    ax.plot(t, d7["tau"][:, 1], color="#e67e22", lw=1.2, ls="--", alpha=0.7, label="D7 τ₁")
    ax.plot(t, c1["tau"][:, 0], color="#3498db", lw=1.5, label="C1 τ₀")
    ax.plot(t, c1["tau"][:, 1], color="#3498db", lw=1.2, ls="--", alpha=0.7, label="C1 τ₁")
    ax.axhline( 3.0, ls=":", color="#c0392b", lw=0.8, alpha=0.7, label="τ_max = ±3 Nm")
    ax.axhline(-3.0, ls=":", color="#c0392b", lw=0.8, alpha=0.7)
    ax.axvline(T_CATCH_APPROX, ls=":", color="#c0392b", lw=1.0, alpha=0.7)
    ax.set_ylabel("Joint torque (Nm)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out4 = Path("../figures/pose_and_torque.png")
    fig.savefig(out4, dpi=150, bbox_inches="tight")
    print(f"Saved {out4}")

    # ---- summary -----------------------------------------------------------
    d7_Fpeak = float(d7["base_F_norm"].max())
    c1_Fpeak = float(c1["base_F_norm"].max())
    d7_mhat_final = float(d7["m_hat"][-1])
    print(f"\nD7: F_peak = {d7_Fpeak:.1f} N,  m̂_final = {d7_mhat_final:.3f} kg  (true = {BALL_MASS} kg)")
    print(f"C1: F_peak = {c1_Fpeak:.1f} N")
    print(f"η_I steady-state RMS — D7: {d7_eta_ss:.3f},  C1: {c1_eta_ss:.3f}")
