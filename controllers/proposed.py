"""Proposed controller: corrected TIE adaptive impedance (D7 / Ours)."""
from __future__ import annotations

import numpy as np

from uam_catch import config
from uam_catch.dynamics import _compute_phi_ks
from uam_catch.plant import urdf_dynamics as _plant


class CorrectedTIEController:
    """Corrected TIE adaptive impedance with scalar payload-mass adaptation."""
    PAPER_NAME = "Proposed AIC-PA"

    def __init__(self, dt: float, m_d=None, k_d=None, k_p=None, kp_pd=None, kd_pd=None,
                 gamma_adapt=None, nu_adapt=None, **kwargs):
        self.M_d = np.asarray(m_d, dtype=float) if m_d is not None else np.asarray(config.M_D, dtype=float)
        self.K_d = np.asarray(k_d, dtype=float) if k_d is not None else np.asarray(config.K_D, dtype=float)
        self.K_p = np.asarray(k_p, dtype=float) if k_p is not None else np.asarray(config.K_P, dtype=float)
        self.Phi, self.K_s = _compute_phi_ks(self.M_d, self.K_d, self.K_p)
        self.Kp_pd = (kp_pd if kp_pd is not None else config.KP_PD) * np.eye(2)
        self.Kd_pd = (kd_pd if kd_pd is not None else config.KD_PD) * np.eye(2)
        self.m_hat = 0.0
        self.gamma_adapt = gamma_adapt if gamma_adapt is not None else config.GAMMA_ADAPT
        self.nu_adapt = nu_adapt if nu_adapt is not None else config.NU_ADAPT
        self.s_deadzone = config.S_DEADZONE
        self.gamma_aux = np.zeros(2)
        self.s_prev = np.zeros(2)
        self.s_dot = np.zeros(2)

    def _regressor(self, q, qdot, qddot_d):
        eps = 1e-6
        M0 = _plant.mass_matrix(q, 0.0)
        C0 = _plant.coriolis_christoffel(q, qdot, 0.0)
        g0 = _plant.gravity_vec(q, 0.0)
        Me = _plant.mass_matrix(q, eps)
        Ce = _plant.coriolis_christoffel(q, qdot, eps)
        ge = _plant.gravity_vec(q, eps)
        return ((Me - M0) @ qddot_d + (Ce - C0) @ qdot + (ge - g0)) / eps

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        e = q - q_d
        e_dot = qdot - qdot_d
        s = e_dot + self.Phi @ e - self.gamma_aux
        self.s_dot = (s - self.s_prev) / dt
        self.s_prev = s.copy()
        M_hat = _plant.mass_matrix(q, m_payload=self.m_hat)
        C_hat = _plant.coriolis_christoffel(q, qdot, m_payload=self.m_hat)
        g_hat = _plant.gravity_vec(q, m_payload=self.m_hat)
        v = qddot_d + self.Kd_pd @ (qdot_d - qdot) + self.Kp_pd @ (q_d - q)
        tau = M_hat @ v + C_hat @ qdot + g_hat
        tau = np.clip(tau, -config.TAU_MAX, config.TAU_MAX)
        Y = self._regressor(q, qdot, qddot_d)
        s_norm = float(np.linalg.norm(s))
        if s_norm > self.s_deadzone:
            m_dot = -self.gamma_adapt * float(s @ Y) - self.nu_adapt * self.m_hat
        else:
            m_dot = -self.nu_adapt * self.m_hat
        self.m_hat += m_dot * dt
        M_HAT_MAX = 1.0
        self.m_hat = float(np.clip(self.m_hat, 0.0, M_HAT_MAX))
        gamma_aux_dot = np.linalg.solve(
            self.M_d, e_tau - (self.K_d - self.M_d @ self.Phi) @ self.gamma_aux)
        self.gamma_aux += gamma_aux_dot * dt
        delta_I = self.M_d @ self.s_dot + (self.K_d - self.M_d @ self.Phi) @ s
        return tau, s, delta_I
