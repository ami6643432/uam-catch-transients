"""Analytical URDF-anchored simulation harness (extracted from D13_base_load_audit)."""
from __future__ import annotations

import numpy as np

from uam_catch.bench.impedance import compute_delta_I_trace, summarize_eta_I
from uam_catch.bench.kinematics import jac_ee
from uam_catch.config import (
    BALL_MASS,
    DT,
    IMPACT_SPEED,
    Q_TARGET,
    T_CATCH,
    T_CONTACT_RAMP,
    T_TOTAL,
    V_IMPACT,
)
from uam_catch.plant.urdf_dynamics import (
    GRAVITY,
    I1_YY,
    I2_YY,
    L1,
    L2,
    M1,
    M2,
    R_C1,
    R_C2,
    coriolis_christoffel,
    gravity_vec,
    joint_friction_torque,
    mass_matrix,
)

MOUNT_WORLD = np.array([0.0, 0.0, 0.85])
G_WORLD = np.array([0.0, 0.0, -GRAVITY])
M_LINK1 = M1
M_LINK2_BASE = M2
I1 = I1_YY
I2_BASE = I2_YY


def _link_kinematics(q, qdot, qddot, m_payload=0.0):
    """Return per-body (pos, vel_lin, acc_lin, omega, alpha, mass, I_world)
    for link_1 and link_2 (lumped with payload at EE).

    The 2R lives in the world x-z plane with joint axes along +y. q1 is
    measured from world +x, q2 from link_1 axis.
    """
    a1, a2 = q
    da1, da2 = qdot
    dda1, dda2 = qddot

    e1 = np.array([np.cos(a1), 0.0, np.sin(a1)])
    de1 = np.array([-np.sin(a1), 0.0, np.cos(a1)]) * da1
    dde1 = (
        np.array([-np.cos(a1), 0.0, -np.sin(a1)]) * da1**2
        + np.array([-np.sin(a1), 0.0, np.cos(a1)]) * dda1
    )

    r_l1 = MOUNT_WORLD + R_C1 * e1
    v_l1 = R_C1 * de1
    a_l1 = R_C1 * dde1
    omega_l1 = np.array([0.0, da1, 0.0])
    alpha_l1 = np.array([0.0, dda1, 0.0])

    r_elbow = MOUNT_WORLD + L1 * e1
    v_elbow = L1 * de1
    a_elbow = L1 * dde1

    a12 = a1 + a2
    da12 = da1 + da2
    dda12 = dda1 + dda2
    e2 = np.array([np.cos(a12), 0.0, np.sin(a12)])
    de2 = np.array([-np.sin(a12), 0.0, np.cos(a12)]) * da12
    dde2 = (
        np.array([-np.cos(a12), 0.0, -np.sin(a12)]) * da12**2
        + np.array([-np.sin(a12), 0.0, np.cos(a12)]) * dda12
    )

    if m_payload > 0:
        m2_eff = M_LINK2_BASE + m_payload
        r_c2_eff = (M_LINK2_BASE * R_C2 + m_payload * L2) / m2_eff
    else:
        m2_eff = M_LINK2_BASE
        r_c2_eff = R_C2

    r_l2 = r_elbow + r_c2_eff * e2
    v_l2 = v_elbow + r_c2_eff * de2
    a_l2 = a_elbow + r_c2_eff * dde2
    omega_l2 = np.array([0.0, da12, 0.0])
    alpha_l2 = np.array([0.0, dda12, 0.0])

    I2_eff = (
        I2_BASE
        + M_LINK2_BASE * (R_C2 - r_c2_eff) ** 2
        + m_payload * (L2 - r_c2_eff) ** 2
    )
    I_world_l1 = np.diag([I1, I1, I1])
    I_world_l2 = np.diag([I2_eff, I2_eff, I2_eff])

    return [
        dict(
            pos=r_l1,
            v_lin=v_l1,
            a_lin=a_l1,
            omega=omega_l1,
            alpha=alpha_l1,
            mass=M_LINK1,
            I_world=I_world_l1,
        ),
        dict(
            pos=r_l2,
            v_lin=v_l2,
            a_lin=a_l2,
            omega=omega_l2,
            alpha=alpha_l2,
            mass=m2_eff,
            I_world=I_world_l2,
        ),
    ]


def base_wrench(q, qdot, qddot, m_payload):
    """Return mount reaction force (3,) and torque (3,) for the current state."""
    F_arm = np.zeros(3)
    M_arm = np.zeros(3)
    bodies = _link_kinematics(q, qdot, qddot, m_payload)
    for b in bodies:
        m = b["mass"]
        Fi = m * (b["a_lin"] - G_WORLD)
        F_arm += Fi
        r_rel = b["pos"] - MOUNT_WORLD
        M_arm += (
            np.cross(r_rel, Fi)
            + b["I_world"] @ b["alpha"]
            + np.cross(b["omega"], b["I_world"] @ b["omega"])
        )
    return -F_arm, -M_arm


def simulate_with_impulse(
    controller_cls,
    m_obj=BALL_MASS,
    v_drop=IMPACT_SPEED,
    t_total=T_TOTAL,
    dt=DT,
    t_catch=T_CATCH,
    t_contact_ramp=T_CONTACT_RAMP,
    q0=None,
    q_target=None,
    stabilize_time=0.0,
    v_impact=None,
):
    """Like D9.simulate(), but also injects an impulsive momentum spike at
    t_catch corresponding to catching a free-falling payload, AND records
    Newton-Euler base wrench every step.

    Impulse model: at t_catch, the payload arrives at the EE with velocity
    v_impact (3D) or (0,0,-v_drop) if not specified. The arm absorbs
    Δp = m_obj·v_impact via Δqvel = M⁻¹·Jᵀ·Δp at the EE.
    """
    if q0 is None:
        q0 = Q_TARGET.copy()
    if q_target is None:
        q_target = q0.copy()
    n_steps = int(t_total / dt)
    t_arr = np.linspace(0, t_total, n_steps)
    q = q0.copy()
    qdot = np.zeros(2)
    qddot_meas = np.zeros(2)
    ctrl = controller_cls(dt)
    catch_idx = int(t_catch / dt)

    q_log = np.zeros((n_steps, 2))
    qdot_log = np.zeros((n_steps, 2))
    qddot_log = np.zeros((n_steps, 2))
    tau_log = np.zeros((n_steps, 2))
    e_tau_log = np.zeros((n_steps, 2))
    base_F_log = np.zeros((n_steps, 3))
    base_M_log = np.zeros((n_steps, 3))
    diverged_step = None
    impulse_done = False
    impulse_lin = None
    impulse_ang = None
    impulse_tau_eq = None
    ramp_steps = max(1, int(np.ceil(t_contact_ramp / dt)))

    for k in range(n_steps):
        if t_arr[k] < t_catch:
            m_payload = 0.0
        elif t_arr[k] < t_catch + t_contact_ramp:
            m_payload = m_obj * (t_arr[k] - t_catch) / t_contact_ramp
        else:
            m_payload = m_obj

        if (not impulse_done) and t_arr[k] >= t_catch:
            if v_impact is not None:
                delta_p = m_obj * np.asarray(v_impact, dtype=float)
            elif V_IMPACT is not None:
                delta_p = m_obj * np.asarray(V_IMPACT, dtype=float)
            else:
                delta_p = m_obj * np.array([0.0, 0.0, -v_drop])
            tau_imp = jac_ee(q).T @ delta_p
            impulse_tau_eq = tau_imp / t_contact_ramp
            M = mass_matrix(q, m_payload=m_obj)
            try:
                dq_jump = np.linalg.solve(M, tau_imp)
            except np.linalg.LinAlgError:
                dq_jump = np.zeros(2)
            qdot = qdot + dq_jump
            impulse_done = True
            a1, a2 = q
            a12 = a1 + a2
            r_ee = (
                MOUNT_WORLD
                + L1 * np.array([np.cos(a1), 0, np.sin(a1)])
                + L2 * np.array([np.cos(a12), 0, np.sin(a12)])
            )
            r_ee_from_mount = r_ee - MOUNT_WORLD
            impulse_lin = -delta_p
            impulse_ang = -np.cross(r_ee_from_mount, delta_p)

        e_tau_metric = np.zeros(2)
        if impulse_tau_eq is not None and catch_idx <= k < catch_idx + ramp_steps:
            e_tau_metric = impulse_tau_eq.copy()
        result = ctrl.control(
            q, qdot, q_target, np.zeros(2), np.zeros(2), qddot_meas, e_tau_metric, dt
        )
        tau = result[0]

        M = mass_matrix(q, m_payload)
        C = coriolis_christoffel(q, qdot, m_payload)
        g_v = gravity_vec(q, m_payload)
        f_f = joint_friction_torque(qdot)
        rhs = tau - C @ qdot - g_v - f_f
        try:
            qddot = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            diverged_step = k
            break

        q_log[k] = q
        qdot_log[k] = qdot
        qddot_log[k] = qddot
        tau_log[k] = tau
        e_tau_log[k] = e_tau_metric

        F_b, M_b = base_wrench(q, qdot, qddot, m_payload)
        base_F_log[k] = F_b
        base_M_log[k] = M_b

        qdot = qdot + qddot * dt
        q = q + qdot * dt
        qddot_meas = qddot.copy()

        if not np.all(np.isfinite(q)) or np.any(np.abs(qdot) > 1e3):
            diverged_step = k
            break

    if diverged_step is not None:
        for arr in [q_log, qdot_log, qddot_log, tau_log, e_tau_log]:
            arr[diverged_step:] = np.nan
        base_F_log[diverged_step:] = np.nan
        base_M_log[diverged_step:] = np.nan

    return dict(
        name=controller_cls.name,
        diverged_step=diverged_step,
        catch_idx=catch_idx,
        t=t_arr,
        q=q_log,
        qdot=qdot_log,
        qddot=qddot_log,
        tau=tau_log,
        e_tau=e_tau_log,
        base_F=base_F_log,
        base_M=base_M_log,
        impulse_lin=impulse_lin,
        impulse_ang=impulse_ang,
        m_obj=m_obj,
        v_drop=v_drop,
    )


def saturation_fraction(res, tau_max: float = 3.0, eps: float = 0.99) -> float:
    """Fraction of post-catch steps with any joint at |τ| ≥ eps·τ_max."""
    catch_idx = res.get("catch_idx")
    if catch_idx is None:
        return 0.0
    tau = res["tau"][catch_idx:]
    if len(tau) == 0:
        return 0.0
    per_step = np.max(np.abs(tau), axis=1)
    return float(np.mean(per_step >= tau_max * eps))


def summarize(res, q_target, impedance_kwargs=None):
    imp_kw = dict(impedance_kwargs or res.get("impedance_kwargs") or {})
    m_d = imp_kw.get("m_d")
    k_d = imp_kw.get("k_d")
    k_p = imp_kw.get("k_p")
    F_norm = np.linalg.norm(res["base_F"], axis=1)
    M_norm = np.linalg.norm(res["base_M"], axis=1)
    catch_idx = res.get("catch_idx")
    n = len(res["t"])
    if catch_idx is None:
        catch_idx = n
    if catch_idx >= n - 1:
        return dict(
            name=res["name"],
            diverged=res.get("diverged_step") is not None,
            missed_catch=True,
            catch_idx=int(catch_idx) if catch_idx is not None else None,
        )
    pre = slice(0, catch_idx)
    post = slice(catch_idx, None)
    e = res["q"] - q_target
    e_norm = np.linalg.norm(e, axis=1)
    qdot_norm = np.linalg.norm(res["qdot"], axis=1)
    delta_I = compute_delta_I_trace(res, q_target, m_d=m_d, k_d=k_d, k_p=k_p)
    delta_I_norm = np.linalg.norm(delta_I, axis=1)

    summary = dict(
        name=res["name"],
        diverged=res["diverged_step"] is not None,
        diverged_at_t=(
            float(res["diverged_step"] * 1e-3)
            if res["diverged_step"] is not None
            else None
        ),
        pre_e_max_deg=float(np.degrees(np.nanmax(e_norm[pre]))) if catch_idx > 0 else 0.0,
        pre_qdot_max=float(np.nanmax(qdot_norm[pre])) if catch_idx > 0 else 0.0,
        post_F_RMS=float(np.sqrt(np.nanmean(F_norm[post] ** 2))),
        post_F_peak=float(np.nanmax(F_norm[post])),
        post_M_RMS=float(np.sqrt(np.nanmean(M_norm[post] ** 2))),
        post_M_peak=float(np.nanmax(M_norm[post])),
        post_e_max_deg=float(np.degrees(np.nanmax(e_norm[post]))),
        post_tau_peak=float(np.nanmax(np.abs(res["tau"][post]))),
        post_tau_peak_max_abs=float(
            np.nanmax(np.max(np.abs(res["tau"][post]), axis=1))
        ),
        delta_I_peak_Nm=float(np.nanmax(delta_I_norm[post])),
        delta_I_RMS_Nm=float(np.sqrt(np.nanmean(delta_I_norm[post] ** 2))),
        steady_F_z=float(np.nanmean(res["base_F"][-100:, 2])),
        steady_F_norm=float(np.nanmean(F_norm[-100:])),
        steady_M_norm=float(np.nanmean(M_norm[-100:])),
        steady_e_deg=float(
            np.degrees(
                np.sqrt(
                    np.nanmean(
                        e_norm[max(catch_idx, n - max(1, int(0.5 / DT))):n] ** 2
                    )
                )
            )
        ),
        delta_I_steady_Nm=float(np.nanmean(delta_I_norm[-100:])),
        impulse_lin_mag=(
            float(np.linalg.norm(res["impulse_lin"]))
            if res["impulse_lin"] is not None
            else None
        ),
        impulse_ang_mag=(
            float(np.linalg.norm(res["impulse_ang"]))
            if res["impulse_ang"] is not None
            else None
        ),
    )
    summary.update(summarize_eta_I(
        res, q_target, post_start_idx=catch_idx, m_d=m_d, k_d=k_d, k_p=k_p))
    sat_frac = saturation_fraction(res)
    summary["saturation_fraction"] = sat_frac
    summary["deployable"] = bool(sat_frac < 0.16)
    return summary
