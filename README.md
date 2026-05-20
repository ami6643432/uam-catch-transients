# UAM Catching Demo

> Because I did not have sufficient time remaining to prepare an introduction video, I have prepared this git repo instead as a simple demo of my ideas. I would be glad to elaborate further on any of this.

Demonstration of adaptive impedance control for aerial manipulation catching.

**Problem:** an aerial manipulator must catch a thrown object whose mass is unknown at impact. Standard impedance controllers must over-tune gains for worst-case payload, trading off compliance. This work proposes an online payload-mass adaptation law that closes the gravity-compensation gap in real time, without prior calibration.

**Approach:** a scalar adaptation law estimates payload mass m̂ from joint torque residuals during contact. The impedance controller updates its gravity term using m̂ at each control step. The adaptation is formally verified (Lyapunov analysis + numerical sweeps); see the proposal for the theoretical grounding.

---

## What's here

### Videos (`videos/`)

| File | What to look for |
|------|-----------------|
| `D7_Ours_matched.mp4` | Proposed controller — arm absorbs the ball and returns to pose |
| `C1_STA_NTSM.mp4` | Best baseline (STA-NTSM, no adaptation) — same physical result, different torque profile |

### Figures (`figures/`)

| File | What it shows |
|------|--------------|
| `m_hat_adaptation.png` | **The key result.** m̂(t) evolves from 0 toward the true ball mass (0.5 kg) during/after catching. Pose error and torques in lower panels. |
| `force_comparison.png` | Base reaction force ‖F_base‖(t) — D7 vs C1. Similar peak; D7 recovers differently because its gravity compensation adapts. |
| `impedance_metrics.png` | **Tradeoff visible here.** Δ_I (impedance residual) and η_I (following error) vs time for both controllers. D7 achieves comparable or better impedance fidelity to C1 despite not knowing the payload mass at impact. |
| `pose_and_torque.png` | Joint-space pose error and torques for both controllers overlaid. Shows D7 recovers to the target pose while C1 shows a persistent bias from the unmodelled gravity load. |

### Runnable simulation (`sim/`)

MuJoCo + Pinocchio package. Read `sim/README.md` for install and run instructions.

```bash
cd sim/
export MUJOCO_GL=egl
python3 run_demo.py
# regenerates figures/m_hat_adaptation.png and figures/force_comparison.png
```

### Controller source (`controllers/proposed.py`)

The D7 controller implementation — ~60 lines. The adaptation law is in the `control()` method, lines 41–66: the gradient update `m_dot = -γ · (s·Y) - ν·m̂` where Y is the payload mass regressor and s is the sliding surface.

---

## Context

This is work-in-progress toward a paper (*Adaptive Impedance Control for Aerial Manipulation with Payload-Mass Estimation*). The simulation benchmark covers 16 controllers across 849 parameter configurations. Key findings:

- D7 is the only controller in the benchmark with a working online m̂ adaptation
- D7 is robust to ±100% arm-inertia variation (Spearman rank preserved)
- D7 impedance fidelity is within 4% of the best fixed-gain baseline (C1)

The fellowship proposal extends this adaptive inner loop toward a hybrid learning-augmented architecture where learning proposes impedance parameters and the certified controller maintains stability bounds.
