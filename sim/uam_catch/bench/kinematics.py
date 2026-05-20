"""End-effector kinematics for the planar 2R arm (canonical jac_ee from D20)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parent.parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

try:
    from plant.urdf_dynamics import L1, L2  # noqa: E402
except ImportError:
    sys.path.insert(0, str(_PKG.parent.parent / "ideas/uam_sim_stack/robot/lab_2r"))
    from D7_urdf_anchored_sim import L1, L2  # noqa: E402


def jac_ee(q):
    """3×2 Jacobian of EE position w.r.t. joint angles (planar 2R, world x–z)."""
    a1, a2 = q
    a12 = a1 + a2
    J = np.zeros((3, 2))
    J[:, 0] = (
        np.array([-np.sin(a1), 0, np.cos(a1)]) * L1
        + np.array([-np.sin(a12), 0, np.cos(a12)]) * L2
    )
    J[:, 1] = np.array([-np.sin(a12), 0, np.cos(a12)]) * L2
    return J
