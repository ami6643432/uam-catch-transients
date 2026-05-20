"""Shared impedance-model residual and following metrics (η_I, Δ_I)."""
from __future__ import annotations

import numpy as np

from uam_catch import config

DEFAULT_STEADY_WINDOW_S = 0.5


def reference_traces(res: dict, q_target=None):
    """Return q_d, qdot_d, qddot_d traces, defaulting to a fixed target."""
    q_target = config.Q_TARGET if q_target is None else q_target
    q = np.asarray(res["q"], dtype=float)
    n = q.shape[0]
    if "q_d" in res:
        q_d = np.asarray(res["q_d"], dtype=float)
    else:
        q_d = np.repeat(np.asarray(q_target, dtype=float).reshape(1, -1), n, axis=0)
    qdot_d = (np.asarray(res["qdot_d"], dtype=float)
              if "qdot_d" in res else np.zeros_like(q_d))
    qddot_d = (np.asarray(res["qddot_d"], dtype=float)
               if "qddot_d" in res else np.zeros_like(q_d))
    return q_d, qdot_d, qddot_d


def compute_delta_I_trace(res: dict, q_target=None, m_d=None, k_d=None, k_p=None) -> np.ndarray:
    """Direct impedance-model residual for a logged trajectory."""
    q_target = config.Q_TARGET if q_target is None else q_target
    M_d = config.M_D if m_d is None else np.asarray(m_d, dtype=float)
    K_d = config.K_D if k_d is None else np.asarray(k_d, dtype=float)
    K_p = config.K_P if k_p is None else np.asarray(k_p, dtype=float)
    q_d, qdot_d, qddot_d = reference_traces(res, q_target)
    e_tau = res.get("e_tau")
    if e_tau is None:
        e_tau = np.zeros_like(res["q"])
    e_tau = np.asarray(e_tau, dtype=float)
    return ((np.asarray(res["qddot"], dtype=float) - qddot_d) @ M_d.T
            + (np.asarray(res["qdot"], dtype=float) - qdot_d) @ K_d.T
            + (np.asarray(res["q"], dtype=float) - q_d) @ K_p.T
            - e_tau)


def integrate_impedance_reference(res: dict, q_target=None, m_d=None, k_d=None, k_p=None):
    """Integrate the virtual trajectory that exactly follows the desired model."""
    q_target = config.Q_TARGET if q_target is None else q_target
    M_d = config.M_D if m_d is None else np.asarray(m_d, dtype=float)
    K_d = config.K_D if k_d is None else np.asarray(k_d, dtype=float)
    K_p = config.K_P if k_p is None else np.asarray(k_p, dtype=float)
    t = np.asarray(res["t"], dtype=float)
    q_d, qdot_d, qddot_d = reference_traces(res, q_target)
    e_tau = res.get("e_tau")
    if e_tau is None:
        e_tau = np.zeros_like(q_d)
    e_tau = np.asarray(e_tau, dtype=float)

    n, nq = q_d.shape
    q_i = np.zeros((n, nq))
    qdot_i = np.zeros((n, nq))
    qddot_i = np.zeros((n, nq))
    q_i[0] = q_d[0]
    qdot_i[0] = qdot_d[0]

    inv_m = np.linalg.inv(M_d)
    for k in range(n):
        qddot_i[k] = (
            qddot_d[k]
            + inv_m @ (
                e_tau[k]
                - K_d @ (qdot_i[k] - qdot_d[k])
                - K_p @ (q_i[k] - q_d[k])
            )
        )
        if k == n - 1:
            break
        dt = float(t[k + 1] - t[k])
        q_i[k + 1] = q_i[k] + dt * qdot_i[k] + 0.5 * dt * dt * qddot_i[k]
        qdot_i[k + 1] = qdot_i[k] + dt * qddot_i[k]
    return q_i, qdot_i, qddot_i


def compute_eta_I_trace(res: dict, q_target=None, m_d=None, k_d=None, k_p=None):
    """Stacked torque-weighted impedance-following error trace."""
    q_target = config.Q_TARGET if q_target is None else q_target
    M_d = config.M_D if m_d is None else np.asarray(m_d, dtype=float)
    K_d = config.K_D if k_d is None else np.asarray(k_d, dtype=float)
    K_p = config.K_P if k_p is None else np.asarray(k_p, dtype=float)
    q = np.asarray(res["q"], dtype=float)
    qdot = np.asarray(res["qdot"], dtype=float)
    qddot = np.asarray(res["qddot"], dtype=float)
    q_i, qdot_i, qddot_i = integrate_impedance_reference(
        res, q_target, m_d=M_d, k_d=K_d, k_p=K_p)

    block_acc = (qddot_i - qddot) @ M_d.T
    block_vel = (qdot_i - qdot) @ K_d.T
    block_pos = (q_i - q) @ K_p.T
    eta = np.linalg.norm(np.column_stack([block_acc, block_vel, block_pos]), axis=1)
    return eta, dict(q_i=q_i, qdot_i=qdot_i, qddot_i=qddot_i,
                     block_acc=block_acc, block_vel=block_vel, block_pos=block_pos)


def summarize_eta_I(res: dict, q_target=None, post_start_idx=None,
                    steady_window_s: float = DEFAULT_STEADY_WINDOW_S,
                    m_d=None, k_d=None, k_p=None) -> dict:
    """Summarize eta_I with peak, RMS, and final-window steady values."""
    q_target = config.Q_TARGET if q_target is None else q_target
    eta, _ = compute_eta_I_trace(res, q_target, m_d=m_d, k_d=k_d, k_p=k_p)
    t = np.asarray(res["t"], dtype=float)
    if post_start_idx is None:
        post_start_idx = int(res.get("catch_idx", 0) or 0)
    post = slice(post_start_idx, None)
    steady_start_t = float(t[-1] - steady_window_s)
    steady_mask = t >= steady_start_t
    if not steady_mask.any():
        steady_mask = np.ones_like(t, dtype=bool)
    rms = lambda x: float(np.sqrt(np.nanmean(np.asarray(x, dtype=float) ** 2)))
    return {
        "eta_I_peak_Nm": float(np.nanmax(eta[post])),
        "eta_I_RMS_Nm": rms(eta[post]),
        "eta_I_steady_Nm": rms(eta[steady_mask]),
        "eta_I_final_Nm": float(eta[-1]),
        "eta_I_steady_window_s": float(steady_window_s),
    }
