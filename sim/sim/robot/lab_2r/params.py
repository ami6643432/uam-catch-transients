"""Lab 2R arm physical parameters — extracted from arm_2r.urdf.xacro.

Source: SolidWorks-exported URDF at
  ~/research/current_threads/cbf_impedance_uam/icc_velocity_cbf/
    Dynamixel_Compliant_Arm/robot_bringup/urdf/arm_2r.urdf.xacro
(copied to urdf/ in this folder).

Axes:
  World frame: URDF world link. Arm base mounted via `arm_base_joint`
  with configurable rpy (default pitch = π/2).
  Joint axes: joint_0 about +Y, joint_1 about -Y (SolidWorks convention).
  Arm rotates in the world X-Z plane when BASE_PITCH = π/2.

For planar dynamics (2R in X-Z), only I_yy of each link is relevant.
"""
from __future__ import annotations

import numpy as np

# ─── Link masses (kg) ──────────────────────────────────────────────
# Datasheet-anchored (patched 2026-04-19). Pre-patch values (50.94/32.32/118.21 g)
# were water-density × mesh-volume SolidWorks placeholders. See arm_params.md
# for the breakdown and provenance.
#
# NOTE: M2 / I2 / L2_COM are LUMPED link-2 + RFT60 sensor. The sensor is baked
# into meshes/Link2.STL regardless of whether the sensor is wired (see
# hw.hw_profile.ft_available()). Payload mass m_p means payload *beyond* the
# sensor.
M_BASE = 0.082     # XM430-W210 servo1 housing (ROBOTIS datasheet)
M1     = 0.050     # mech link only (estimate — no datasheet)
M2     = 0.272     # lumped: 82 g servo2 + ~70 g mech + 120 g RFT60

# ─── Link geometry — parent-frame CoM offsets (m) ──────────────────
#   base_link CoM (in base frame)
BASE_COM = np.array([0.0, 0.00025, 0.01158])

#   link_1 CoM (in link_1 frame, which is joint_0 rotated)
L1_COM = np.array([0.001, 0.003, -0.106])

#   link_2 CoM (in link_2 frame, which starts at joint_1)
L2_COM = np.array([0.001, 0.024, -0.105])

# ─── Joint origins (m) ─────────────────────────────────────────────
#   joint_0 at base_link origin: (0,0,0)
#   joint_1 relative to link_1: xyz from URDF
J1_ORIGIN_FROM_J0 = np.array([0.0020118, -0.0234, -0.21199])

# ─── Derived planar link "lengths" (m) ─────────────────────────────
#   L1 = distance from joint_0 to joint_1
L1 = float(np.linalg.norm(J1_ORIGIN_FROM_J0))        # 0.2133 m
#   L2 = 2 × |z_com| of link_2 (approx, assumes CoM near mid-link)
#   NOTE: refine with mesh bbox once MuJoCo loads the STL.
L2_APPROX = float(2 * abs(L2_COM[2]))                 # 0.210 m

# ─── Inertias — full 3×3 tensors (kg·m²) ───────────────────────────
def _inertia(ixx, ixy, ixz, iyy, iyz, izz):
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])


# Inertia tensors: CAD water-density tensor × (m_new / m_old). Preserves radius
# of gyration and CoM; caveat for link_2 — see arm_params.md (sensor at tip vs
# servo at origin, so true I_yy distribution differs from mass-scaled).
I_BASE = _inertia(2.0908e-05, -3.77e-17, -4.60e-14,
                  2.0332e-05,  2.302e-07, 1.4489e-05)
I1 = _inertia(3.4267e-05, -5.52e-21,  1.8589e-07,
              2.2507e-05,  1.51e-20,   1.4681e-05)
I2 = _inertia(7.4432e-05, -3.106e-07, -4.671e-08,
              7.3666e-05,  5.315e-07,  7.6545e-05)

# Planar (rotation about Y axis) inertias
I1_YY = float(I1[1, 1])     # 2.2507e-5
I2_YY = float(I2[1, 1])     # 7.3666e-5

# ─── URDF-declared joint limits ────────────────────────────────────
JOINT_EFFORT_LIMIT_URDF = 3.7   # N·m — stale (W350 stall); OVERRIDE with hw.hw_profile
JOINT_VELOCITY_LIMIT = 5.0      # rad/s
JOINT_POS_LOWER = -2.618        # rad
JOINT_POS_UPPER = +2.618        # rad

# ─── Friction / damping (URDF) ─────────────────────────────────────
# Matches MuJoCo arm_2r_body.xml damping="0.5" armature="0.003"
JOINT_DAMPING = 0.5    # N·m·s/rad
JOINT_FRICTION = 0.02  # N·m
JOINT_ARMATURE = 0.003 # kg·m² (added inertia per joint)

# ─── Comparison with Khalifa (paper-only) ──────────────────────────
KHALIFA = {"M1": 0.055, "M2": 0.112, "L1": 0.070, "L2": 0.085}


def summary():
    print("Lab 2R arm (real CAD, URDF-exported):")
    print(f"  base: m = {M_BASE*1e3:.1f} g")
    print(f"  link_1: m = {M1*1e3:.1f} g, L1 = {L1*1e3:.1f} mm, "
          f"I_yy = {I1_YY:.3e} kg·m²")
    print(f"  link_2: m = {M2*1e3:.1f} g, L2 ≈ {L2_APPROX*1e3:.1f} mm "
          f"(approx), I_yy = {I2_YY:.3e} kg·m²")
    print(f"  joint limits: pos ±{np.degrees(JOINT_POS_UPPER):.1f}°, "
          f"vel {JOINT_VELOCITY_LIMIT} rad/s, "
          f"effort {JOINT_EFFORT_LIMIT_URDF} N·m (URDF — stale)")
    print(f"  damping = {JOINT_DAMPING} N·m·s/rad, "
          f"friction = {JOINT_FRICTION} N·m")
    print()
    print("Khalifa (paper-only, NOT used here):", KHALIFA)


if __name__ == "__main__":
    summary()
