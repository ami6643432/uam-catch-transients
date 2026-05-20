#!/usr/bin/env python3
"""Benchmark controllers from literature review — implementable from equations alone.

Controller registry (B# → paper reference):

  B1  = PD-only                    Hogan 1985, Spong 2008
  B2  = CT-nominal (computed torque)  Spong 2008
  B3  = Slotine-Li adaptive        Slotine & Li 1987 (IJRRC)
  B4  = Online mass estimator      Lee et al. 2016 (ICRA)
  B5  = DOBC + PD                  Khalifa & Ozbay 2019 (arXiv)
  B6  = Robust impedance + FF      Aghili 2024 (ASME JDSMC)
  B7  = Variable impedance RBF     Li et al. 2024 (IEEE TII)
  B10 = Mass-adaptive admittance   Gholampour et al. 2025 (arXiv)
  B12 = Passive-switched (PSC)     Cataldi et al. 2016 (IROS)
  B13 = Impact-aware (Wang)        Wang et al. 2024 (IEEE RA-L)
  B14 = ADRC                       Han 2009
  B15 = Port-Hamiltonian           Rashad et al. 2022 (IEEE T-RO)
  B16 = Cartesian impedance        Lippiello et al. 2012 (IROS)
  B17 = Hybrid force/position      Zhang et al. 2024 (IEEE TASE)
  D7  = Proposed AIC-PA            This work (corrected TIE controller)

  C-series controllers:
  C1  = STA-NTSM                   Wang et al. 2022 (IEEE TMECH)
  C2  = TDE + STA                  Banerjee et al. 2022
  C3  = CLIC (composite learning)  Sun et al. 2020
  C5  = ISTA (lumped H+zeta)       Sharma et al. 2024 — ista_legacy.py (manual tune)
  C10 = BLF Bounded                Barrier Lyapunov function
  C14 = FAT Sensorless             Huang et al. 2024 (IJCAS)
  C19 = Seraji-Colbaugh            Seraji & Colbaugh (archived, no MJB1)

Each controller follows the standard interface:
  control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt)
    -> (tau_clipped, s_optional, delta_I_optional)

All use the harmonized impedance gains from catch_config.py so the
comparison isolates the control architecture, not the gain choice.

IMPORTANT naming: In MJB1 output, D7_Matched appears as "P" (Proposed AIC-PA).
In audit docs and tables, B7/B10/B16 matched variants have caveats because
harmonized gains don't match their native design.

Controller registry (survey C0-C38 vs B# vs MJB1 vs paper tables):
  current_threads/uam_catching_transient/audits/CONTROLLER_REGISTRY.md
"""
from __future__ import annotations

import numpy as np

from uam_catch import config
from uam_catch.controllers.ista_legacy import C5_ISTA_Arm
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

# ============================ Shared impedance gains ==========================
PHI_DIAG = np.diag(config.PHI)


def _impedance_gains(m_d=None, k_d=None, k_p=None):
    """Resolve (M_d, K_d, K_p) from kwargs or config defaults."""
    M_d = np.asarray(m_d, dtype=float) if m_d is not None else np.asarray(config.M_D, dtype=float)
    K_d = np.asarray(k_d, dtype=float) if k_d is not None else np.asarray(config.K_D, dtype=float)
    K_p = np.asarray(k_p, dtype=float) if k_p is not None else np.asarray(config.K_P, dtype=float)
    return M_d, K_d, K_p


def _init_reference_state(ctrl, q, qdot):
    """Start internal reference states at the current pose, not zero."""
    if getattr(ctrl, "q_r_init", False):
        return
    ctrl.q_r = np.asarray(q, dtype=float).copy()
    ctrl.qd_r = np.asarray(qdot, dtype=float).copy()
    ctrl.q_r_init = True

# ==============================================================================
# C1 — STA-NTSM: Super-twisting NTSM finite-time impedance (P01 Wang 2022)
# Equations: (4)-(13) from BENCHMARK_CONTROLLERS.md
# ==============================================================================
class C1_STA_NTSM:
    """Super-twisting nonsingular terminal sliding mode impedance control.

    Reference trajectory from desired impedance ODE, then STA-NTSM drives
    impedance error to zero in finite time without chattering.
    """
    name = "C1_STA_NTSM"
    PAPER_NAME = "STA-NTSM"
    has_impedance_state = True

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, k1=None, k2=None, **kwargs):
        self.M_d, self.K_d, self.K_p = _impedance_gains(m_d, k_d, k_p)

        # STA gains (Eq 8) — tuned for impulsive catch disturbances
        # Condition: k1² > 4·k2. Higher k1 = faster transient rejection.
        self.k1 = k1 if k1 is not None else config.C1_K1
        self.k2 = k2 if k2 is not None else config.C1_K2
        if self.k1**2 <= 4 * self.k2:
            raise ValueError(
                f"STA stability condition k1² > 4·k2 violated: {self.k1**2} <= {4*self.k2}"
            )

        # NTSM parameters
        self.beta = 8.0 * np.ones(2)       # faster sliding surface convergence
        self.gamma = 5.0 / 3.0             # α1/α2 = 5/3

        # Reference trajectory state (Eq 4): x_r, xd_r
        self.q_r = np.zeros(2)
        self.qd_r = np.zeros(2)
        self.q_r_init = False
        self.int_sign_s = np.zeros(2)       # integral of sign(s)

    def _impedance_ref_ode(self, q_r, qd_r, q_d, dt, F_ext=None):
        """Integrate M_d·q̈_r + K_d·q̇_r + K_p·(q_r - q_d) = F_ext  (Eq 4)."""
        if F_ext is None:
            F_ext = np.zeros(2)
        qdd_r = np.linalg.solve(self.M_d,
                                F_ext - self.K_d @ qd_r - self.K_p @ (q_r - q_d))
        qd_r = qd_r + qdd_r * dt
        q_r = q_r + qd_r * dt
        return q_r, qd_r

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        _init_reference_state(self, q, qdot)
        # Reference trajectory (Eq 4) — anchored to q_d
        self.q_r, self.qd_r = self._impedance_ref_ode(
            self.q_r, self.qd_r, q_d, dt)

        # Reference acceleration from impedance ODE
        qdd_r = np.linalg.solve(self.M_d,
                                -self.K_d @ self.qd_r - self.K_p @ (self.q_r - q_d))

        # Sliding errors: e_r = q_r - q,  ed_r = q̇_r - q̇  (paper Eq 5)
        e1 = self.q_r - q
        e2 = self.qd_r - qdot

        # Nonsingular terminal sliding surface: s = c·e1^γ + e2  (Eq 6)
        s = e2 + self.beta * (np.abs(e1) ** self.gamma) * np.sign(e1)

        # Control from Eq 8: u = c·γ·|e1|^(γ-1)·e2 + k1·|s|^½·sign + k2·∫sign·dt
        self.int_sign_s += np.sign(s) * dt
        u = (self.beta * self.gamma * (np.abs(e1) ** (self.gamma - 1.0)) * e2
             + self.k1 * (np.abs(s) ** 0.5) * np.sign(s)
             + self.k2 * self.int_sign_s)

        # Torque: τ = M·(q̈_r + u) + C·q̇ + G  (Eq 8)
        M = mass_matrix(q)
        C = coriolis_christoffel(q, qdot)
        g = gravity_vec(q)
        tau = M @ (qdd_r + u) + C @ qdot + g

        return np.clip(tau, -config.TAU_MAX, config.TAU_MAX), s, None


# ==============================================================================
# C2 — TDE + STA: Model-free time-delay estimation + super-twisting (P08)
# Equations: (14)-(21) from BENCHMARK_CONTROLLERS.md
# ==============================================================================
class C2_TDE_STA:
    """Time-delay estimation + super-twisting impedance.

    Model-free: TDE approximates N = Cqdot+G from one-step-delayed data.
    STA outer loop rejects TDE error. No model knowledge needed.
    """
    name = "C2_TDE_STA"
    PAPER_NAME = "TDE-STA"
    has_impedance_state = False

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, **kwargs):
        self.M_d, self.K_d, self.K_p = _impedance_gains(m_d, k_d, k_p)

        # TDE constant diagonal matrix M_bar (Eq 15-16) — tuned for stability
        # Condition: ‖M(q) M_bar^{-1} - I‖ < 1 for all q in workspace
        self.M_bar = np.diag([0.5, 0.3])

        # STA gains (Eq 19) — higher for better disturbance rejection
        self.k1 = 15.0
        self.k2 = 50.0

        # GFTE (Eq 18)
        self.Lambda = 15.0 * np.eye(2)

        # One-step-delay buffers for TDE (Eq 16)
        self.tau_prev = np.zeros(2)
        self.qdd_prev = np.zeros(2)

        # Reference trajectory state (Eq 4 in joint space)
        self.q_r = np.zeros(2)
        self.qd_r = np.zeros(2)
        self.q_r_init = False

        # STA integral term
        self.int_sign_s = np.zeros(2)

        self._initialized = False

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        # Reference trajectory ODE anchored to q_d
        if not self.q_r_init:
            self.q_r = q.copy()
            self.qd_r = qdot.copy()
            self.q_r_init = True

        qdd_r = np.linalg.solve(self.M_d,
                                -self.K_d @ self.qd_r - self.K_p @ (self.q_r - q_d))
        self.qd_r = self.qd_r + qdd_r * dt
        self.q_r = self.q_r + self.qd_r * dt

        # Generalized filtered tracking error (Eq 17-18)
        e = q - self.q_r
        ed = qdot - self.qd_r
        s = ed + self.Lambda @ e

        # Time-delayed estimation (Eq 16): N̂ = τ_{t-L} - M̄·q̈_{t-L}
        if not self._initialized:
            N_hat = np.zeros(2)
            self._initialized = True
        else:
            N_hat = self.tau_prev - self.M_bar @ self.qdd_prev

        # Super-twisting outer loop (Eq 19)
        self.int_sign_s += np.sign(s) * dt
        u_sta = -self.k1 * (np.abs(s) ** 0.5) * np.sign(s) - self.k2 * self.int_sign_s

        # Final control (Eq 20): τ = N̂ + M̄ (q̈_r - Λ ė + u_STA)
        ed_ref = qdot - self.qd_r  # ė_r
        qdd_cmd = qdd_r - self.Lambda @ ed_ref + u_sta
        tau = N_hat + self.M_bar @ qdd_cmd

        # Store unclipped torque + acceleration for next-step TDE
        self.tau_prev = tau.copy()
        self.qdd_prev = qddot_meas.copy()

        return np.clip(tau, -config.TAU_MAX, config.TAU_MAX), s, None

    def reset(self):
        self._initialized = False
        self.q_r_init = False
        self.tau_prev = np.zeros(2)
        self.qdd_prev = np.zeros(2)
        self.int_sign_s = np.zeros(2)
        self.q_r = np.zeros(2)
        self.qd_r = np.zeros(2)


# ==============================================================================
# C3 — CLIC: Composite-Learning Impedance Controller (P05/P06 Sun 2020)
# Equations: (22)-(26) from BENCHMARK_CONTROLLERS.md
# ==============================================================================
class C3_CLIC:
    """Composite-learning impedance control.

    Slotine-Li tracking + prediction-error feedback. Exponential convergence
    of impedance error under interval excitation (catch transient provides this).
    """
    name = "C3_CLIC"
    PAPER_NAME = "CLIC"
    has_impedance_state = True

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, **kwargs):
        self.M_d, self.K_d, self.K_p = _impedance_gains(m_d, k_d, k_p)

        # Slotine-Li sliding surface (Eq 23)
        self.Lambda = 15.0 * np.eye(2)
        self.K_s = 50.0 * np.eye(2)            # sliding gain (Eq 26)

        # Composite learning gains (Eq 24)
        self.Gamma = 0.1 * np.eye(4)            # adaptation rate for 4 params
        self.lambda_f = 0.05                     # filter time constant (Eq 25)

        # Parameters: [theta1, theta2, theta3, theta4] (same as B3_SlotineLi)
        self.theta_hat = np.array([0.001, 0.001, 0.0, 0.5])

        # Filtered regressor and torque for prediction error (Eq 25)
        self.Y_f = np.zeros((2, 4))
        self.y_f = np.zeros(2)

        # Reference trajectory
        self.q_r = np.zeros(2)
        self.qd_r = np.zeros(2)
        self.q_r_init = False

        self.dt = dt
        self._alpha = dt / (self.lambda_f + dt)  # LP filter coefficient

    def _regressor(self, q, qdot, qdot_r, qddot_r):
        """Linear-in-parameters regressor Y (same as B3_SlotineLi)."""
        a1, a2 = q
        da1, da2 = qdot
        c1, c2 = np.cos(a1), np.cos(a2)
        s2 = np.sin(a2)
        Y = np.zeros((2, 4))
        Y[0, 0] = qddot_r[0]
        Y[0, 1] = qddot_r[0] + qddot_r[1]
        Y[0, 2] = (2 * qddot_r[0] + qddot_r[1]) * c2 - (da2 * qdot_r[0] + (da1 + da2) * qdot_r[1]) * s2
        Y[0, 3] = c1
        Y[1, 0] = 0.0
        Y[1, 1] = qddot_r[0] + qddot_r[1]
        Y[1, 2] = qddot_r[0] * c2 + da1 * qdot_r[0] * s2
        Y[1, 3] = 0.0
        return Y

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        _init_reference_state(self, q, qdot)
        # Reference trajectory from impedance ODE (Eq 4 joint-space) — anchored to q_d
        self.q_r, self.qd_r = self._impedance_ref(self.q_r, self.qd_r, q_d, dt)

        # Slotine-Li sliding variable (Eq 23)
        e = q - self.q_r
        ed = qdot - self.qd_r
        s = ed + self.Lambda @ e
        ed_ref = -self.Lambda @ e  # ė_r = qdot_d - Λ·e — simplified for regulation
        qdot_r = self.qd_r  # already from ref ODE
        qddot_r = np.linalg.solve(self.M_d,
                                  -self.K_d @ self.qd_r - self.K_p @ (self.q_r - q_d))

        # Regressor
        Y = self._regressor(q, qdot, qdot_r, qddot_r)

        # Filtered regressor and torque (Eq 25): H_f(s) = 1/(λ_f s + 1)
        # y_f = y_f + alpha * (τ - y_f)
        tau_raw = Y @ self.theta_hat
        self.Y_f = self.Y_f + self._alpha * (Y - self.Y_f)
        self.y_f = self.y_f + self._alpha * (tau_raw - self.y_f)

        # Prediction error feedback (second term in Eq 24)
        pred_err = self.y_f - self.Y_f @ self.theta_hat

        # Composite update law (Eq 24): θ̂̇ = Γ Y^T s + Γ Y_f^T pred_err
        theta_dot = self.Gamma @ (Y.T @ s + self.Y_f.T @ pred_err)
        self.theta_hat += theta_dot * dt

        # Control law (Eq 26): τ = Y θ̂ - K_s s - J^T F_ext
        tau = Y @ self.theta_hat - self.K_s @ s

        return np.clip(tau, -config.TAU_MAX, config.TAU_MAX), s, None

    def _impedance_ref(self, q_r, qd_r, q_d, dt):
        """Integrate target impedance ODE anchored to q_d."""
        qdd_r = np.linalg.solve(self.M_d,
                                -self.K_d @ qd_r - self.K_p @ (q_r - q_d))
        qd_r = qd_r + qdd_r * dt
        q_r = q_r + qd_r * dt
        return q_r, qd_r


# ==============================================================================
# C10 — BLF-Bounded Impedance (B05/B08)
# Equations: (62)-(65) from BENCHMARK_CONTROLLERS.md
# ==============================================================================
class C10_BLF_Bounded:
    """Barrier-Lyapunov function gives hard upper bound on impedance error.

    Uses a BLF on the sliding variable s: V_B = 0.5 Σ ln(κ_i²/(κ_i² - s_i²)).
    Control law forces |s_i(t)| < κ_i ∀ t.
    """
    name = "C10_BLF_Bounded"
    PAPER_NAME = "BLF-bounded"
    has_impedance_state = True

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, **kwargs):
        self.M_d, self.K_d, self.K_p = _impedance_gains(m_d, k_d, k_p)

        # Slotine-Li backbone
        self.Lambda = 15.0 * np.eye(2)

        # BLF parameters (Eq 62-64)
        self.kappa_0 = np.array([5.0, 5.0])     # initial bound (wide)
        self.kappa_inf = np.array([0.8, 0.8])    # steady bound (tight)
        self.kappa_rate = 3.0                    # tightening rate
        self.K_b = 40.0 * np.eye(2)              # barrier gain
        self.alpha_blf = 2.0                     # decay rate

        # Reference trajectory
        self.q_r = np.zeros(2)
        self.qd_r = np.zeros(2)
        self.q_r_init = False
        self.t = 0.0
        self.dt = dt

    def _impedance_ref(self, q_r, qd_r, q_d, dt):
        qdd_r = np.linalg.solve(self.M_d,
                                -self.K_d @ qd_r - self.K_p @ (q_r - q_d))
        qd_r = qd_r + qdd_r * dt
        q_r = q_r + qd_r * dt
        return q_r, qd_r

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        _init_reference_state(self, q, qdot)
        self.t += dt

        # Reference trajectory
        self.q_r, self.qd_r = self._impedance_ref(self.q_r, self.qd_r, q_d, dt)

        # Sliding variable
        e = q - self.q_r
        ed = qdot - self.qd_r
        s = ed + self.Lambda @ e

        # Time-varying barrier (Eq 32 style): κ_i(t) = κ_∞ + (κ_0 - κ_∞) e^{-l t}
        kappa = self.kappa_inf + (self.kappa_0 - self.kappa_inf) * np.exp(-self.kappa_rate * self.t)

        # Clamp s to be strictly inside barrier (safety)
        s_safe = np.clip(s, -0.99 * kappa, 0.99 * kappa)

        # BLF control (Eq 64): u_BLF = -(κ² - s²) ⊙ K_b s
        kappa_sq = kappa ** 2
        s_sq = s_safe ** 2
        barrier_weight = np.maximum(kappa_sq - s_sq, 1e-6)
        u_blf = -(barrier_weight) * (self.K_b @ s_safe)

        # Robust term: TDE-style (simplified)
        M = mass_matrix(q)
        C = coriolis_christoffel(q, qdot)
        g = gravity_vec(q)

        qdd_r = np.linalg.solve(self.M_d,
                                -self.K_d @ self.qd_r - self.K_p @ (self.q_r - q_d))

        # Final torque (Eq 65): τ = M̂(q̈_r + u_BLF) + N̂
        tau = M @ (qdd_r + u_blf) + C @ qdot + g

        return np.clip(tau, -config.TAU_MAX, config.TAU_MAX), s, None


# ==============================================================================
# C14 — FAT Sensorless Impedance (B36, Huang 2024)
# Equations: (75)-(77) from BENCHMARK_CONTROLLERS.md
# ==============================================================================
class C14_FAT_Sensorless:
    """Function Approximation Technique — Fourier basis adaptive impedance.

    No regressor needed; each joint uses Fourier basis functions to approximate
    the unknown dynamics. Scales linearly with joint count, not parameter count.
    """
    name = "C14_FAT_Sensorless"
    PAPER_NAME = "FAT sensorless"
    has_impedance_state = False

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, **kwargs):
        self.M_d, self.K_d, self.K_p = _impedance_gains(m_d, k_d, k_p)

        # Slotine-Li backbone
        self.Lambda = 15.0 * np.eye(2)

        # FAT parameters
        self.K_basis = 20         # Fourier basis per joint (Eq 75)
        self.gamma_alpha = 0.05   # adaptation rate (Eq 76)
        self.K_s = 50.0 * np.eye(2)  # sliding gain (Eq 77)

        # Basis weights: alpha[i, k] for joint i, basis k
        self.alpha = np.zeros((2, self.K_basis))

        # Reference trajectory
        self.q_r = np.zeros(2)
        self.qd_r = np.zeros(2)
        self.q_r_init = False

    def _basis(self, q, qdot, joint_idx):
        """Fourier basis functions for a single joint (Eq 75)."""
        qi = q[joint_idx]
        qdi = qdot[joint_idx]
        # Use position + velocity as inputs to Fourier expansion
        # phi_k = [1, sin(k·q), cos(k·q), sin(k·qd), cos(k·qd)]
        basis = np.zeros(self.K_basis)
        basis[0] = 1.0
        for k in range(1, self.K_basis):
            basis[k] = np.sin(k * qi) + np.cos(k * qdi)  # simplified compound basis
        return basis

    def _impedance_ref(self, q_r, qd_r, q_d, dt):
        qdd_r = np.linalg.solve(self.M_d,
                                -self.K_d @ qd_r - self.K_p @ (q_r - q_d))
        qd_r = qd_r + qdd_r * dt
        q_r = q_r + qd_r * dt
        return q_r, qd_r

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        _init_reference_state(self, q, qdot)
        self.q_r, self.qd_r = self._impedance_ref(self.q_r, self.qd_r, q_d, dt)

        # Sliding variable
        e = q - self.q_r
        ed = qdot - self.qd_r
        s = ed + self.Lambda @ e

        # Basis expansions for each joint
        tau_hat = np.zeros(2)
        for i in range(2):
            phi = self._basis(q, qdot, i)
            tau_hat[i] = self.alpha[i] @ phi

        # Control law (Eq 77): τ_i = Σ α̂ φ - K_s s_i
        tau = tau_hat - self.K_s @ s

        # Adaptive law (Eq 76): α̂̇ = γ_α φ s_i
        for i in range(2):
            phi = self._basis(q, qdot, i)
            self.alpha[i] += self.gamma_alpha * phi * s[i] * dt

        return np.clip(tau, -config.TAU_MAX, config.TAU_MAX), s, None


# ==============================================================================
# C19 — Seraji-Colbaugh Force-Tracking Adaptive Impedance (B07, 1997)
# Equations: (92)-(95) from BENCHMARK_CONTROLLERS.md
# DROPPED FROM BENCHMARK: semantic mismatch. C19 expects F_ext (measured contact
# force) but benchmark interface provides e_tau (payload disturbance torque).
# Force-tracking reference generation (Eq 93) has no meaning without a force
# sensor at the end-effector. Would need interface extension to include F_ext.
# ==============================================================================
class C19_SerajiColbaugh:
    """Seraji & Colbaugh 1997 — direct-adaptive force-tracking impedance.

    Generates reference position online from force-tracking error so steady-state
    contact force matches desired value without knowing environment stiffness.
    """
    name = "C19_SerajiColbaugh"
    PAPER_NAME = "Seraji-Colbaugh"
    has_impedance_state = False

    def __init__(self, dt, m_d=None, k_d=None, k_p=None, **kwargs):
        self.M_d, self.K_d, self.K_p = _impedance_gains(m_d, k_d, k_p)

        # Force-tracking gains (Eq 93)
        self.kappa_1 = 0.5 * np.ones(2)
        self.kappa_2 = 5.0 * np.ones(2)

        # Desired contact force (scalar per joint, zero for free-space)
        self.F_d = np.zeros(2)

        # PD tracking inner loop
        self.Kp = 100.0 * np.eye(2)
        self.Kd = 14.0 * np.eye(2)

        # Reference trajectory (augmented by force error)
        self.q_r = np.zeros(2)
        self.qd_r = np.zeros(2)
        self.q_r_init = False
        self.F_ext_prev = np.zeros(2)

    def control(self, q, qdot, q_d, qdot_d, qddot_d, qddot_meas, e_tau, dt):
        _init_reference_state(self, q, qdot)
        # F_ext from e_tau (external torque proxy)
        F_ext = e_tau.copy()

        # Force-tracking error (Eq 92)
        e_f = self.F_d - F_ext

        # Reference-position update (Eq 93): ẍ_r = ẍ_d + κ_1 ė_f + κ_2 e_f
        # For regulation: x_d = const, ẋ_d = 0, ẍ_d = 0
        e_f_dot = (e_f - ((self.F_d - self.F_ext_prev))) / max(dt, 1e-6)
        # Actually, ė_f = -F_ext_dot (since F_d=const)
        # Simpler: use backward difference on F_ext
        if np.all(self.F_ext_prev == 0):
            e_f_dot = np.zeros(2)
        else:
            e_f_dot = -(F_ext - self.F_ext_prev) / dt

        qdd_r = np.zeros(2) + self.kappa_1 * e_f_dot + self.kappa_2 * e_f
        self.qd_r = self.qd_r + qdd_r * dt
        self.q_r = self.q_r + self.qd_r * dt

        self.F_ext_prev = F_ext.copy()

        # Inner PD loop tracking q_r
        e = q - self.q_r
        ed = qdot - self.qd_r
        M = mass_matrix(q)
        C = coriolis_christoffel(q, qdot)
        g = gravity_vec(q)
        v = qdd_r - self.Kp @ e - self.Kd @ ed
        tau = M @ v + C @ qdot + g

        return np.clip(tau, -config.TAU_MAX, config.TAU_MAX), None, None


# ==============================================================================
# Register all new controllers
# ==============================================================================
BENCHMARK_NEW = [
    C1_STA_NTSM,
    C2_TDE_STA,
    C3_CLIC,
    C5_ISTA_Arm,
    C10_BLF_Bounded,
    C14_FAT_Sensorless,
    # C19_SerajiColbaugh dropped — force-sensor interface mismatch (see class comment)
]
