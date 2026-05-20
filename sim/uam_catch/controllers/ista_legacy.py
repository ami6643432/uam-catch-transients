"""C5 — ISTA-style adaptive impedance (Sharma et al. / IROS–TIE predecessor).

Arm-only port of the lumped-bound robust layer (H0–H2 + zeta; H3 ||q̈|| off). NOT the corrected
D7 scalar-mass controller. γ̇ uses TIE eq. (gain_imp_new), not IROS (adaptive_1).
Paper Table tab:control_parameters is 8-DOF — values here are fair-bench tunables only.
"""
from __future__ import annotations

import numpy as np

from uam_catch import config
from uam_catch.dynamics import _compute_phi_ks
from uam_catch.plant.urdf_dynamics import (
    coriolis_christoffel,
    gravity_vec,
    mass_matrix,
)


class C5_ISTA_Arm:
    """ISTA arm law: impedance manifold + lumped H0–H3 robust term + zeta."""

    name = "C5_ISTA_Arm"
    PAPER_NAME = "ISTA (lumped bound)"
    has_impedance_state = True

    def __init__(self, dt: float, m_d=None, k_d=None, k_p=None, **kwargs):
        self.M_d = np.asarray(m_d, dtype=float) if m_d is not None else np.asarray(config.M_D, dtype=float)
        self.K_d = np.asarray(k_d, dtype=float) if k_d is not None else np.asarray(config.K_D, dtype=float)
        self.K_p = np.asarray(k_p, dtype=float) if k_p is not None else np.asarray(config.K_P, dtype=float)
        self.Phi, _ = _compute_phi_ks(self.M_d, self.K_d, self.K_p)
        self.beta = self.K_d - self.M_d @ self.Phi
        self.eta = self.beta @ self.Phi - self.K_p

        # Tunable inner loops (fair D67) — NOT copied from IROS Table I 8-DOF block.
        # D81 noH3 best η (2026-05-20): Λ=[6,3] scale 1.15; pre still passes @ 1.25 default scale.
        self.Lambda_diag = np.array([6.0, 3.0])
        self.varpi = 0.10
        self.H_init = 0.0
        self.zeta_init = 0.0
        self.nu_adapt = 0.5
        self.zeta_epsilon = 1e-4
        # Impact transient: uncapped Ĥ_i diverges in arm-only port (D68 → 100% sat).
        self.H_hat_max = 2.0
        self.rho_max = 25.0

        # H0–H2 only; H3 (||q̈||) disabled — arm-only port spikes q̈ at impact (D68 sat).
        self.H_hat = np.full(3, self.H_init)
        self.zeta = float(self.zeta_init)
        self.gamma = np.zeros(2)
        self.s_prev = np.zeros(2)

    @property
    def Lambda(self) -> np.ndarray:
        return np.diag(self.Lambda_diag)

    def _xi_norm_powers(self, e: np.ndarray, ed: np.ndarray) -> tuple[float, float, float]:
        xi_norm = float(np.linalg.norm(np.concatenate([e, ed])))
        return 1.0, xi_norm, xi_norm * xi_norm

    def _robust_rho(self, e: np.ndarray, ed: np.ndarray, qddot_meas: np.ndarray) -> float:
        del qddot_meas  # H3 term (Ĥ3||q̈||) omitted in this port
        _, x1, x2 = self._xi_norm_powers(e, ed)
        rho = self.H_hat[0] + self.H_hat[1] * x1 + self.H_hat[2] * x2 + self.zeta
        return float(min(rho, self.rho_max))

    def _delta_tau(self, s: np.ndarray, rho: float) -> np.ndarray:
        sn = float(np.linalg.norm(s))
        if sn < 1e-12:
            return np.zeros(2)
        if sn >= self.varpi:
            return rho * s / sn
        return rho * s / self.varpi

    def _adapt_laws(self, s: np.ndarray, e: np.ndarray, ed: np.ndarray, qddot_meas: np.ndarray, dt: float) -> None:
        del qddot_meas
        sn = float(np.linalg.norm(s))
        _, x1, x2 = self._xi_norm_powers(e, ed)
        for i, xi_p in enumerate((1.0, x1, x2)):
            self.H_hat[i] += dt * (sn * xi_p - self.nu_adapt * self.H_hat[i])
            self.H_hat[i] = max(self.H_hat[i], 1e-6)
        self.H_hat = np.minimum(self.H_hat, self.H_hat_max)
        if sn < self.varpi:
            bracket = 1.0 + (self.H_hat[0] + self.H_hat[1] * x1 + self.H_hat[2] * x2) * sn
            self.zeta += dt * (-bracket * self.zeta + self.zeta_epsilon)
            self.zeta = max(self.zeta, 1e-6)

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        e = q - q_d
        ed = qdot - qdot_d
        s = ed + self.Phi @ e - self.gamma
        s_dot = (s - self.s_prev) / max(dt, 1e-9)
        self.s_prev = s.copy()

        # TIE eq. (gain_imp_new): γ̇ = M_d⁻¹(e_τ − βγ + ηe). IROS (adaptive_1) used “+βγ”
        # without ηe — arm-only port diverges post-catch (~310°) with that form.
        gamma_dot = np.linalg.solve(
            self.M_d,
            e_tau - self.beta @ self.gamma + self.eta @ e,
        )
        self.gamma += gamma_dot * dt

        rho = self._robust_rho(e, ed, qddot_meas)
        dtau = self._delta_tau(s, rho)
        # Nominal gravity FBL (D82): arm port has no M,C,g in τ unlike D7; reduces
        # sustained Δg bias post-catch without full computed-torque stack.
        g_hat = gravity_vec(q, m_payload=0.0)
        tau = (
            -self.Lambda @ s
            - self.beta @ self.gamma
            + self.eta @ e
            - dtau
            + self.M_d @ (qddot_d - self.Phi @ ed)
            - e_tau
            + g_hat
        )
        self._adapt_laws(s, e, ed, qddot_meas, dt)

        delta_I = self.M_d @ s_dot + self.beta @ s
        return np.clip(tau, -config.TAU_MAX, config.TAU_MAX), s, delta_I
