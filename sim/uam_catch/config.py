"""Centralized configuration for UAM catching benchmark.

All library code should import from ``uam_catch.config`` (or the root shim
``catch_config`` for legacy scripts).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Thread root (parent of the uam_catch package directory)
_THREAD_ROOT = Path(__file__).resolve().parents[1]

# ============== Paths ==============
SIM_DIR = _THREAD_ROOT / "sim"
MJCF_PATH = str(SIM_DIR / "experiments/catch_2r_weld.xml")
URDF_PATH = str(SIM_DIR / "robot/lab_2r/arm_2r.urdf")
PARAMS_DIR = SIM_DIR / "robot/lab_2r"

# ============== Impedance Gains ==============
# Paper condition: K_s = K_d - M_d·Φ > 0, K_p = K_s·Φ
M_D = 0.05 * np.eye(2)
K_D = 1.0 * np.eye(2)
K_P = 2.0 * np.eye(2)

# ============== Arm Configuration ==============
Q_TARGET = np.array([-np.pi / 2, np.pi / 4])  # shoulder -90°, elbow +45°

# ============== Ball Parameters ==============
BALL_MASS = 0.5      # kg
BALL_RADIUS = 0.04   # m

BALL_START = np.array([1.0, 0.0, 0.5])
BALL_VEL = np.array([-2.447, 0.0, 2.129])
T_FLIGHT = 0.35  # seconds

V_IMPACT_X = -2.447
V_IMPACT_Z = -1.304
V_IMPACT = np.array([V_IMPACT_X, 0.0, V_IMPACT_Z])

# ============== Timing ==============
DT = 1e-3
T_CATCH = 2.0
T_TOTAL = 5.0
T_CONTACT_RAMP = 0.010

# ============== Actuator Limits ==============
TAU_MAX = 3.0       # N·m (XM430 peak torque)

# ============== Derived Values ==============
M_OBJ = BALL_MASS
IMPACT_SPEED = float(np.linalg.norm(V_IMPACT))
IMPULSE_MAG = float(BALL_MASS * IMPACT_SPEED)

from uam_catch.dynamics import _compute_phi_ks

PHI, K_S = _compute_phi_ks(M_D, K_D, K_P)

# ============== D7 inner-loop PD + adaptation (MuJoCo-tuned 2026-05-19) ==============
KP_PD = 200.0
KD_PD = 20.0
GAMMA_ADAPT = 20.0
NU_ADAPT = 2.0
S_DEADZONE = 0.05

# ============== C1 STA-NTSM gains (Wang 2022 reference) ==============
C1_K1 = 22.0
C1_K2 = 100.0
# condition k1² > 4·k2 enforced at controller init

# ============== B6 feedforward gain (Aghili 2024 reference) ==============
B6_ALPHA_FF = 1.0
