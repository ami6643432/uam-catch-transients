"""Impedance gain algebra shared by config and controllers.

Lifts the (Phi, K_s) derivation previously inline in ``config.py`` (lines 56–68)
so per-run kwargs can recompute derived gains at controller init time.
"""
from __future__ import annotations

import numpy as np


def _compute_phi_ks(M_d, K_d, K_p):
    """Compute (Phi, K_s) from impedance gains. Used at controller __init__ time
    so per-run kwargs can be passed in."""
    _Md = float(M_d[0, 0])
    _Kd = float(K_d[0, 0])
    _Kp = float(K_p[0, 0])
    _disc = _Kd**2 - 4 * _Md * _Kp
    if _disc < 0:
        raise ValueError(f"Gains violate K_d² ≥ 4·M_d·K_p: {_Kd**2} < {4*_Md*_Kp}")
    _Phi = (_Kd - np.sqrt(_disc)) / (2 * _Md)
    _Ks = _Kd - _Md * _Phi
    if _Ks <= 0:
        raise ValueError(f"Gains violate K_s > 0: K_s = {_Ks}")
    Phi = _Phi * np.eye(2)
    K_s = _Ks * np.eye(2)
    return Phi, K_s
