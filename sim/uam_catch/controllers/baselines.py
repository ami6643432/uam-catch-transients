"""Baseline controller classes (B1–B17) for URDF-anchored lab 2R catching benchmarks."""
from __future__ import annotations

import numpy as np

from uam_catch import config
from uam_catch.plant.urdf_dynamics import (
    GRAVITY,
    L1,
    L2,
    TAU_MAX,
    coriolis_christoffel,
    gravity_vec,
    mass_matrix,
)


class B1_PD_only:
    """Pure PD on tracking error. No model, no adaptation."""
    name = "B1_PD_only"
    PAPER_NAME = "PD"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.Kp = 200.0 * np.eye(2)
        self.Kd = 25.0 * np.eye(2)

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        e = q - q_d
        e_dot = qdot - qdot_d
        tau = -self.Kp @ e - self.Kd @ e_dot
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B2_CT_nominal:
    """Computed-torque on nominal model. Knows arm, NOT payload."""
    name = "B2_CT_nominal"
    PAPER_NAME = "CT nominal"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.Kp = 50.0 * np.eye(2)
        self.Kd = 8.0 * np.eye(2)

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        M_nom = mass_matrix(q, m_payload=0.0)
        C_nom = coriolis_christoffel(q, qdot, m_payload=0.0)
        g_nom = gravity_vec(q, m_payload=0.0)
        e = q - q_d
        e_dot = qdot - qdot_d
        v = qddot_d - self.Kp @ e - self.Kd @ e_dot
        tau = M_nom @ v + C_nom @ qdot + g_nom
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B3_SlotineLi:
    """Slotine-Li passivity-based adaptive (1987). Full parameter regressor."""
    name = "B3_SlotineLi"
    PAPER_NAME = "Slotine-Li"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.Lambda = 4.0 * np.eye(2)
        self.K = 8.0 * np.eye(2)
        self.Gamma = np.diag([1.0, 1.0, 1.0, 5.0])
        self.nu = 0.5
        self.theta_hat = np.array([0.001, 0.001, 0.0, 0.5])

    def regressor(self, q, qdot, qdot_r, qddot_r):
        a1, a2 = q
        da1, da2 = qdot
        c2 = np.cos(a2)
        s2 = np.sin(a2)
        Y = np.zeros((2, 4))
        Y[0, 0] = qddot_r[0]
        Y[0, 1] = qddot_r[0] + qddot_r[1]
        Y[0, 2] = (2 * qddot_r[0] + qddot_r[1]) * c2 - (da2 * qdot_r[0] + (da1 + da2) * qdot_r[1]) * s2
        Y[0, 3] = np.cos(a1)
        Y[1, 1] = qddot_r[0] + qddot_r[1]
        Y[1, 2] = qddot_r[0] * c2 + da1 * qdot_r[0] * s2
        return Y

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        e = q - q_d
        e_dot = qdot - qdot_d
        qdot_r = qdot_d - self.Lambda @ e
        qddot_r = qddot_d - self.Lambda @ e_dot
        s = e_dot + self.Lambda @ e
        Y = self.regressor(q, qdot, qdot_r, qddot_r)
        tau = Y @ self.theta_hat - self.K @ s
        theta_dot = -self.Gamma @ (Y.T @ s) - self.nu * self.theta_hat
        self.theta_hat += theta_dot * dt
        return np.clip(tau, -TAU_MAX, TAU_MAX), s, None


class B4_OnlineMassEstimator:
    """Online mass estimator + computed-torque (Lee-Kim-Kim 2016 style)."""
    name = "B4_OnlineMassEst"
    PAPER_NAME = "Online mass est."
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.Kp = 50.0 * np.eye(2)
        self.Kd = 8.0 * np.eye(2)
        self.gamma = 50.0
        self.m_hat = 0.0
        self.m_max = 1.0

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        a1, a2 = q
        da1, da2 = qdot
        c2, s2 = np.cos(a2), np.sin(a2)
        dM_dm = np.array([[L1**2 + L2**2 + 2*L1*L2*c2, L2**2 + L1*L2*c2],
                           [L2**2 + L1*L2*c2, L2**2]])
        h_p = -L1 * L2 * s2
        dC_dm = np.array([[h_p * da2, h_p * (da1+da2)], [-h_p * da1, 0.0]])
        dg_dm = np.array([L1*GRAVITY*np.cos(a1) + L2*GRAVITY*np.cos(a1+a2),
                           L2*GRAVITY*np.cos(a1+a2)])
        phi = dM_dm @ qddot_meas + dC_dm @ qdot + dg_dm
        e = q - q_d
        e_dot = qdot - qdot_d
        self.m_hat += self.gamma * float(phi @ e_dot) * dt
        self.m_hat = float(np.clip(self.m_hat, 0.0, self.m_max))
        M_hat = mass_matrix(q, m_payload=self.m_hat)
        C_hat = coriolis_christoffel(q, qdot, m_payload=self.m_hat)
        g_hat = gravity_vec(q, m_payload=self.m_hat)
        v = qddot_d - self.Kp @ e - self.Kd @ e_dot
        tau = M_hat @ v + C_hat @ qdot + g_hat
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B5_DOBC_PD:
    """Disturbance-observer + PD (Khalifa 2019 / Sariyildiz 2019 style)."""
    name = "B5_DOBC_PD"
    PAPER_NAME = "DOBC-PD"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.Kp = 50.0 * np.eye(2)
        self.Kd = 8.0 * np.eye(2)
        self.d_hat = np.zeros(2)
        self.omega_dob = 50.0
        self.alpha_dob = dt * self.omega_dob / (1.0 + dt * self.omega_dob)
        self.tau_prev = np.zeros(2)

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        M_nom = mass_matrix(q, m_payload=0.0)
        C_nom = coriolis_christoffel(q, qdot, m_payload=0.0)
        g_nom = gravity_vec(q, m_payload=0.0)
        d_inst = self.tau_prev - (M_nom @ qddot_meas + C_nom @ qdot + g_nom)
        self.d_hat = (1 - self.alpha_dob) * self.d_hat + self.alpha_dob * d_inst
        e = q - q_d
        e_dot = qdot - qdot_d
        v = qddot_d - self.Kp @ e - self.Kd @ e_dot
        tau = M_nom @ v + C_nom @ qdot + g_nom + self.d_hat
        tau = np.clip(tau, -TAU_MAX, TAU_MAX)
        self.tau_prev = tau.copy()
        return tau, None, None


class B6_Aghili2024:
    """Aghili 2024 inspired — impedance for heavy payloads."""
    name = "B6_Aghili2024"
    PAPER_NAME = "Robust imp. + FF"
    has_impedance_state = False

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, alpha_ff=None, **kwargs):
        self.M_d = np.asarray(m_d, dtype=float) if m_d is not None else 0.005 * np.eye(2)
        self.K_d = np.asarray(k_d, dtype=float) if k_d is not None else 2.0 * np.eye(2)
        self.K_p = np.asarray(k_p, dtype=float) if k_p is not None else 19.5 * np.eye(2)
        self.alpha_ff = alpha_ff if alpha_ff is not None else config.B6_ALPHA_FF
        self.Kp_inner = 80.0 * np.eye(2)
        self.Kd_inner = 12.0 * np.eye(2)

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        e = q - q_d
        e_dot = qdot - qdot_d
        qddot_ref = qddot_d + np.linalg.solve(
            self.M_d, -self.K_d @ e_dot - self.K_p @ e + self.alpha_ff * e_tau)
        M_nom = mass_matrix(q, m_payload=0.0)
        C_nom = coriolis_christoffel(q, qdot, m_payload=0.0)
        g_nom = gravity_vec(q, m_payload=0.0)
        v = qddot_ref - self.Kp_inner @ e - self.Kd_inner @ e_dot
        tau = M_nom @ v + C_nom @ qdot + g_nom
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B7_VariableImpRBF:
    """Li et al. 2024 inspired — variable-impedance with online gain adaptation."""
    name = "B7_VariableImpRBF"
    PAPER_NAME = "Variable impedance"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.Kp_imp = 50.0 * np.eye(2)
        self.Kd_imp = 8.0 * np.eye(2)
        self.eta_p = 100.0
        self.eta_d = 30.0
        self.Kp_max = 300.0
        self.Kd_max = 50.0
        self._kp_floor = np.diag(self.Kp_imp).copy()
        self._kd_floor = np.diag(self.Kd_imp).copy()

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        M_nom = mass_matrix(q, m_payload=0.0)
        C_nom = coriolis_christoffel(q, qdot, m_payload=0.0)
        g_nom = gravity_vec(q, m_payload=0.0)
        e = q - q_d
        e_dot = qdot - qdot_d
        v = qddot_d - self.Kp_imp @ e - self.Kd_imp @ e_dot
        tau = M_nom @ v + C_nom @ qdot + g_nom
        tau = np.clip(tau, -TAU_MAX, TAU_MAX)
        if self.eta_p == 0.0 and self.eta_d == 0.0:
            return tau, None, None
        e_norm = np.linalg.norm(e)
        ed_norm = np.linalg.norm(e_dot)
        Kp_diag = np.diag(self.Kp_imp)
        Kd_diag = np.diag(self.Kd_imp)
        Kp_diag = np.clip(
            Kp_diag + self.eta_p * e_norm * dt, self._kp_floor, self.Kp_max
        )
        Kd_diag = np.clip(
            Kd_diag + self.eta_d * ed_norm * dt, self._kd_floor, self.Kd_max
        )
        self.Kp_imp = np.diag(Kp_diag)
        self.Kd_imp = np.diag(Kd_diag)
        return tau, None, None


class B10_MassAdaptiveAdmittance:
    """Gholampour 2025 inspired — mass-adaptive admittance."""
    name = "B10_MassAdaptAdm"
    PAPER_NAME = "Mass-adapt. admittance"
    has_impedance_state = False

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, alpha_ff=None, **kwargs):
        self.M_a = np.asarray(m_d, dtype=float) if m_d is not None else 0.005 * np.eye(2)
        self.D_a = np.asarray(k_d, dtype=float) if k_d is not None else 1.5 * np.eye(2)
        self.Kp = np.asarray(k_p, dtype=float) if k_p is not None else 60.0 * np.eye(2)
        self.Kd = 10.0 * np.eye(2)
        self.qdot_ref = np.zeros(2)
        self.m_hat = 0.0
        self.gamma_m = 30.0
        self.m_max = 1.0
        self.alpha_ff = float(alpha_ff) if alpha_ff is not None else 1.0

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        e = q - q_d
        force_eff = -self.Kp @ e + self.alpha_ff * e_tau
        qddot_ref_adm = np.linalg.solve(
            self.M_a, force_eff - self.D_a @ (self.qdot_ref - qdot_d))
        self.qdot_ref += qddot_ref_adm * dt
        g_diff = (gravity_vec(q, m_payload=self.m_hat)
                  - gravity_vec(q, m_payload=0.0))
        e_dot = qdot - qdot_d
        self.m_hat += self.gamma_m * float(e @ g_diff) * dt - 0.5 * self.m_hat * dt
        self.m_hat = float(np.clip(self.m_hat, 0.0, self.m_max))
        M_hat = mass_matrix(q, m_payload=self.m_hat)
        C_hat = coriolis_christoffel(q, qdot, m_payload=self.m_hat)
        g_hat = gravity_vec(q, m_payload=self.m_hat)
        v = qddot_d - self.Kp @ e - self.Kd @ (qdot - self.qdot_ref)
        tau = M_hat @ v + C_hat @ qdot + g_hat
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B12_PSC_Cataldi2016:
    """Partitioned System Compliance (Cataldi et al. IROS 2016)."""
    name = "B12_PSC_Cataldi2016"
    PAPER_NAME = "Passive-switched"
    has_impedance_state = False

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, **kwargs):
        self.M_d = np.asarray(m_d, dtype=float) if m_d is not None else 0.005 * np.eye(2)
        self.K_d = np.asarray(k_d, dtype=float) if k_d is not None else 1.5 * np.eye(2)
        self.K_p = np.asarray(k_p, dtype=float) if k_p is not None else 15.0 * np.eye(2)

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        M_diag = np.diag(np.diag(mass_matrix(q, m_payload=0.0)))
        g_nom = gravity_vec(q, m_payload=0.0)
        e = q - q_d
        e_dot = qdot - qdot_d
        v = qddot_d + np.linalg.solve(self.M_d, -self.K_d @ e_dot - self.K_p @ e)
        tau = M_diag @ v + g_nom
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B13_Wang2024Catching:
    """Wang et al. 2024 RA-L inspired — impact absorbing catching."""
    name = "B13_Wang2024Catching"
    PAPER_NAME = "Impact-aware (Wang)"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.Kp_stiff = 200.0 * np.eye(2)
        self.Kd_stiff = 25.0 * np.eye(2)
        self.Kp_soft = 50.0 * np.eye(2)
        self.Kd_soft = 15.0 * np.eye(2)
        self.qddot_threshold = 50.0
        self.in_post_impact = False
        self.impact_counter = 0
        self.impact_hold_steps = 200

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        if np.linalg.norm(qddot_meas) > self.qddot_threshold:
            self.in_post_impact = True
            self.impact_counter = self.impact_hold_steps
        elif self.impact_counter > 0:
            self.impact_counter -= 1
        else:
            self.in_post_impact = False
        M_nom = mass_matrix(q, m_payload=0.0)
        C_nom = coriolis_christoffel(q, qdot, m_payload=0.0)
        g_nom = gravity_vec(q, m_payload=0.0)
        Kp = self.Kp_soft if self.in_post_impact else self.Kp_stiff
        Kd = self.Kd_soft if self.in_post_impact else self.Kd_stiff
        e = q - q_d
        e_dot = qdot - qdot_d
        v = qddot_d - Kp @ e - Kd @ e_dot
        tau = M_nom @ v + C_nom @ qdot + g_nom
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B14_ADRC:
    """Active Disturbance Rejection Control (Han 2009)."""
    name = "B14_ADRC"
    PAPER_NAME = "ADRC"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        omega_o = 80.0
        self.b0 = 1.0 / 0.005
        self.l1 = 3 * omega_o
        self.l2 = 3 * omega_o**2
        self.l3 = omega_o**3
        omega_c = 10.0
        self.Kp = omega_c**2
        self.Kd = 2 * omega_c
        self.z = np.zeros((2, 3))

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        for j in range(2):
            err_obs = q[j] - self.z[j, 0]
            self.z[j, 0] += dt * (self.z[j, 1] + self.l1 * err_obs)
            self.z[j, 1] += dt * (self.z[j, 2] + self.b0 * 0.0 + self.l2 * err_obs)
            self.z[j, 2] += dt * (self.l3 * err_obs)
        u0 = self.Kp * (q_d - q) + self.Kd * (qdot_d - qdot) + qddot_d
        tau_per_joint = (u0 - self.z[:, 2]) / self.b0
        return np.clip(tau_per_joint, -TAU_MAX, TAU_MAX), None, None


class B15_Rashad2022_PortHamiltonian:
    """Rashad et al. 2022 IEEE T-RO — energy-aware port-Hamiltonian impedance."""
    name = "B15_Rashad2022_PH"
    PAPER_NAME = "Port-Hamiltonian"
    has_impedance_state = False

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, **kwargs):
        self.M_d = np.asarray(m_d, dtype=float) if m_d is not None else 0.005 * np.eye(2)
        self.K_d_base = np.asarray(k_d, dtype=float) if k_d is not None else 1.5 * np.eye(2)
        self.K_p = np.asarray(k_p, dtype=float) if k_p is not None else 15.0 * np.eye(2)
        self.E_tank = 0.5
        self.E_tank_max = 1.0
        self.E_tank_min = 0.05
        self.damping_boost_factor = 4.0

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        e = q - q_d
        e_dot = qdot - qdot_d
        diss_power = float(qdot @ (self.K_d_base @ qdot))
        self.E_tank += diss_power * dt
        self.E_tank = float(np.clip(self.E_tank, 0.0, self.E_tank_max))
        if self.E_tank < self.E_tank_min:
            K_d_eff = self.damping_boost_factor * self.K_d_base
        else:
            K_d_eff = self.K_d_base
        v = qddot_d + np.linalg.solve(self.M_d, -K_d_eff @ e_dot - self.K_p @ e)
        M_nom = mass_matrix(q, m_payload=0.0)
        C_nom = coriolis_christoffel(q, qdot, m_payload=0.0)
        g_nom = gravity_vec(q, m_payload=0.0)
        tau = M_nom @ v + C_nom @ qdot + g_nom
        inj_power = float(qdot @ tau)
        self.E_tank -= max(inj_power, 0.0) * dt
        self.E_tank = max(self.E_tank, 0.0)
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B16_Cartesian_Lippiello2012:
    """Lippiello-Ruggiero 2012 IROS — Cartesian impedance for aerial manipulators."""
    name = "B16_CartesianImp"
    PAPER_NAME = "Cartesian impedance"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.M_x = 0.5 * np.eye(2)
        self.K_x_d = 8.0 * np.eye(2)
        self.K_x_p = 60.0 * np.eye(2)
        self.Kp_jnt = 50.0 * np.eye(2)
        self.Kd_jnt = 8.0 * np.eye(2)

    def jacobian_planar_2R(self, q):
        a1, a2 = q
        c1, s1 = np.cos(a1), np.sin(a1)
        c12, s12 = np.cos(a1+a2), np.sin(a1+a2)
        return np.array([[-L1*s1 - L2*s12, -L2*s12],
                          [ L1*c1 + L2*c12,  L2*c12]])

    def fk_planar_2R(self, q):
        a1, a2 = q
        x = L1*np.cos(a1) + L2*np.cos(a1+a2)
        z = L1*np.sin(a1) + L2*np.sin(a1+a2)
        return np.array([x, z])

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        x = self.fk_planar_2R(q)
        x_d = self.fk_planar_2R(q_d)
        J = self.jacobian_planar_2R(q)
        x_dot = J @ qdot
        e_x = x - x_d
        e_x_dot = x_dot
        a_x_cmd = np.linalg.solve(self.M_x, -self.K_x_p @ e_x - self.K_x_d @ e_x_dot)
        try:
            J_inv = np.linalg.inv(J)
            qddot_ref = J_inv @ a_x_cmd
        except np.linalg.LinAlgError:
            qddot_ref = np.zeros(2)
        M_nom = mass_matrix(q, m_payload=0.0)
        C_nom = coriolis_christoffel(q, qdot, m_payload=0.0)
        g_nom = gravity_vec(q, m_payload=0.0)
        e = q - q_d
        e_dot = qdot - qdot_d
        v = qddot_ref - self.Kp_jnt @ e - self.Kd_jnt @ e_dot
        tau = M_nom @ v + C_nom @ qdot + g_nom
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


class B17_HybridForcePos_Zhang2024:
    """Zhang et al. 2024 IEEE TASE — switchable hybrid force/position control."""
    name = "B17_HybridFP_Zhang2024"
    PAPER_NAME = "Hybrid force-position"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        self.Kp_pos = 100.0 * np.eye(2)
        self.Kd_pos = 18.0 * np.eye(2)
        self.Kp_force = 30.0 * np.eye(2)
        self.Kd_force = 12.0 * np.eye(2)
        self.qddot_threshold = 30.0
        self.in_contact = False
        self.contact_counter = 0
        self.contact_hold = 300

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        if np.linalg.norm(qddot_meas) > self.qddot_threshold:
            self.in_contact = True
            self.contact_counter = self.contact_hold
        elif self.contact_counter > 0:
            self.contact_counter -= 1
        else:
            self.in_contact = False
        Kp = self.Kp_force if self.in_contact else self.Kp_pos
        Kd = self.Kd_force if self.in_contact else self.Kd_pos
        M_nom = mass_matrix(q, m_payload=0.0)
        C_nom = coriolis_christoffel(q, qdot, m_payload=0.0)
        g_nom = gravity_vec(q, m_payload=0.0)
        e = q - q_d
        e_dot = qdot - qdot_d
        v = qddot_d - Kp @ e - Kd @ e_dot
        tau = M_nom @ v + C_nom @ qdot + g_nom
        return np.clip(tau, -TAU_MAX, TAU_MAX), None, None


BASELINES_ALL = [
    B1_PD_only,
    B2_CT_nominal,
    B3_SlotineLi,
    B4_OnlineMassEstimator,
    B5_DOBC_PD,
    B6_Aghili2024,
    B7_VariableImpRBF,
    B10_MassAdaptiveAdmittance,
    B12_PSC_Cataldi2016,
    B13_Wang2024Catching,
    B14_ADRC,
    B15_Rashad2022_PortHamiltonian,
    B16_Cartesian_Lippiello2012,
    B17_HybridForcePos_Zhang2024,
]

BASELINES_IMPEDANCE = [
    B6_Aghili2024,
    B7_VariableImpRBF,
    B10_MassAdaptiveAdmittance,
    B12_PSC_Cataldi2016,
    B13_Wang2024Catching,
    B15_Rashad2022_PortHamiltonian,
    B16_Cartesian_Lippiello2012,
    B17_HybridForcePos_Zhang2024,
]
