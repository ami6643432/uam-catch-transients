"""URDF-anchored dynamics for the lab 2R arm via Pinocchio.

Single source of truth: arm_2r.urdf (same file MuJoCo MJCF includes).

Replaces the hand-derived planar-2R formulas that mis-honored the URDF's
joint_1 axis="0 -1 0" convention. Verified to match MuJoCo's mj_fullM and
qfrc_bias to ~1e-7 across the workspace.

Payload model: point mass at the EE tip (24 mm y-offset honored; was ignored
in the old planar formula). The base inertia is restored after each call so
controllers that pass m_payload=0 see the unloaded model.
"""
from __future__ import annotations

import sys

import numpy as np
import pinocchio as pin

from uam_catch.config import PARAMS_DIR, URDF_PATH
_URDF = URDF_PATH
_PARAMS_DIR = PARAMS_DIR

if str(_PARAMS_DIR) not in sys.path:
    sys.path.insert(0, str(_PARAMS_DIR))
from params import (  # noqa: E402  re-exported for backwards compatibility
    L1, L2_APPROX as L2, L1_COM, L2_COM, I1_YY, I2_YY,
    M1, M2, JOINT_DAMPING, JOINT_FRICTION, JOINT_ARMATURE,
)

GRAVITY = 9.81
TAU_MAX = 3.0  # N·m, XM430-W210 stall (continuous τ̄ = 1.5)

R_C1 = float(abs(L1_COM[2]))  # planar projection of link_1 CoM
R_C2 = float(abs(L2_COM[2]))  # planar projection of link_2 CoM

# EE tip in link_2 body frame — from MJCF arm_2r_body.xml:65 (arm2r_ee site).
EE_TIP_IN_LINK2 = np.array([0.0011, 0.0236, -0.2022])

# === Pinocchio model — built once, mutated per-call for payload =============
_model = pin.buildModelFromUrdf(str(_URDF))
_model.armature[:] = JOINT_ARMATURE
_data = _model.createData()

_LINK2_JOINT_ID = _model.getJointId("joint_1")
_LINK2_BASE_INERTIA = _model.inertias[_LINK2_JOINT_ID].copy()
_BASE_INERTIAS = tuple(_model.inertias[i].copy() for i in range(_model.njoints))
_ARM_MASS_SCALE = 1.0


def set_arm_mass_scale(scale: float) -> None:
    """Uniform ± mass/inertia scaling on all arm joints (Monte Carlo plant mismatch)."""
    global _ARM_MASS_SCALE, _LINK2_BASE_INERTIA
    s = float(scale)
    _ARM_MASS_SCALE = s
    for i in range(1, _model.njoints):
        base = _BASE_INERTIAS[i]
        _model.inertias[i] = pin.Inertia(
            base.mass * s,
            base.lever,
            base.inertia * s,
        )
    _LINK2_BASE_INERTIA = _model.inertias[_LINK2_JOINT_ID].copy()


def reset_arm_mass_scale() -> None:
    set_arm_mass_scale(1.0)


def _set_payload(m_payload: float) -> None:
    """Mutate link_2's body inertia to include a point mass at EE tip."""
    if m_payload <= 0.0:
        _model.inertias[_LINK2_JOINT_ID] = _LINK2_BASE_INERTIA.copy()
        return
    # pin.Inertia for a point mass at EE_TIP_IN_LINK2 in link_2's body frame.
    # Point mass has zero body inertia; the parallel-axis term is generated
    # internally when this is added to the base inertia.
    point = pin.Inertia(float(m_payload), EE_TIP_IN_LINK2, np.zeros((3, 3)))
    _model.inertias[_LINK2_JOINT_ID] = _LINK2_BASE_INERTIA + point


def mass_matrix(q, m_payload: float = 0.0) -> np.ndarray:
    """Joint-space inertia M(q) via CRBA. Includes armature on diagonal."""
    _set_payload(m_payload)
    pin.crba(_model, _data, np.asarray(q, dtype=float))
    return _data.M.copy()


def coriolis_christoffel(q, qdot, m_payload: float = 0.0) -> np.ndarray:
    """Coriolis/centrifugal matrix C(q, q̇) such that C·q̇ is the Coriolis vector."""
    _set_payload(m_payload)
    pin.computeCoriolisMatrix(_model, _data,
                              np.asarray(q, dtype=float),
                              np.asarray(qdot, dtype=float))
    return _data.C.copy()


def gravity_vec(q, m_payload: float = 0.0) -> np.ndarray:
    """Generalized gravity torques g(q)."""
    _set_payload(m_payload)
    return pin.computeGeneralizedGravity(_model, _data,
                                         np.asarray(q, dtype=float)).copy()


def joint_friction_torque(qdot) -> np.ndarray:
    """Viscous damping + Coulomb friction at each joint (URDF values)."""
    qdot = np.asarray(qdot, dtype=float)
    return JOINT_DAMPING * qdot + JOINT_FRICTION * np.sign(qdot)


def ee_linear_jacobian(q, m_payload: float = 0.0) -> np.ndarray:
    """Linear Jacobian (3×2) at EE tip in world frame.

    Uses Pinocchio to compute Jacobian at link_2 frame, then translates to EE.
    """
    q = np.asarray(q, dtype=float)
    _set_payload(m_payload)
    pin.forwardKinematics(_model, _data, q)
    pin.computeJointJacobians(_model, _data, q)

    # Get link_2 (joint_1) Jacobian in world-aligned frame
    J6 = pin.getJointJacobian(_model, _data, _LINK2_JOINT_ID, pin.LOCAL_WORLD_ALIGNED)
    J_lin = J6[:3, :]  # (3, nv)
    J_ang = J6[3:, :]  # (3, nv)

    # EE offset from link_2 origin in world frame
    link2_R = _data.oMi[_LINK2_JOINT_ID].rotation
    r_ee_world = link2_R @ EE_TIP_IN_LINK2

    # Jacobian at EE = J_lin + skew(r_ee) @ J_ang
    # For point at r from frame origin: v_point = v_frame + ω × r
    skew_r = np.array([
        [0, -r_ee_world[2], r_ee_world[1]],
        [r_ee_world[2], 0, -r_ee_world[0]],
        [-r_ee_world[1], r_ee_world[0], 0]
    ])
    J_ee = J_lin + skew_r @ J_ang
    return J_ee


def apply_impulse(q, qdot, delta_p, m_payload: float = 0.0) -> np.ndarray:
    """Apply linear impulse at EE and return new joint velocities.

    Computes Δqdot = M^{-1} @ J_ee^T @ delta_p

    Args:
        q: joint positions (2,)
        qdot: joint velocities (2,)
        delta_p: linear impulse at EE in world frame (3,) [N·s]
        m_payload: payload mass (affects M(q))

    Returns:
        new joint velocities after impulse
    """
    q = np.asarray(q, dtype=float)
    qdot = np.asarray(qdot, dtype=float)
    delta_p = np.asarray(delta_p, dtype=float)

    M = mass_matrix(q, m_payload)
    J_ee = ee_linear_jacobian(q, m_payload)

    # Generalized impulse
    tau_imp = J_ee.T @ delta_p  # (2,)

    # Velocity change
    delta_qdot = np.linalg.solve(M, tau_imp)

    return qdot + delta_qdot
