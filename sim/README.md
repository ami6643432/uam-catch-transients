# Minimal Runnable MuJoCo Demo

Runs two catching trials and saves comparison figures.

## Install

```bash
# Requires Python 3.10+, MuJoCo 3.x, Pinocchio, NumPy, Matplotlib

pip install mujoco numpy matplotlib

# Pinocchio (kinematics/dynamics library):
conda install -c conda-forge pinocchio
# OR (unofficial wheel — may vary by platform):
pip install pin

# Register the uam_catch package in editable mode:
pip install -e .
```

## Run

```bash
cd sim/
export MUJOCO_GL=egl   # headless rendering — omit if you have a display
python3 run_demo.py
```

Produces:
- `../figures/m_hat_adaptation.png` — D7 online payload-mass estimate evolving during catching
- `../figures/force_comparison.png` — base reaction force: D7 vs C1 baseline

Runtime: ~10–20 s on a laptop CPU.

## What it demonstrates

The arm holds a resting pose while a 0.5 kg ball is thrown toward it. At contact (~t=2 s):

- **D7** (our controller) detects the payload via joint torque residuals and begins updating its internal mass estimate m̂. The gravity-compensation term in the impedance law adapts in real time — no prior calibration of ball mass needed.
- **C1** (STA-NTSM, Wang 2022) uses a fixed control law. It recovers compliance after contact but without adapting for the payload, so its impedance tracking remains permanently biased by the unmodelled gravity load.

The figures show m̂(t) converging toward the true ball mass, and the base force comparison between the two controllers.

## Structure

```
sim/
├── run_demo.py          # entry point — read this first
├── pyproject.toml       # package definition
├── uam_catch/           # controller + plant + metrics package
│   ├── config.py        # gains, scenario parameters, asset paths
│   ├── dynamics.py      # impedance gain algebra
│   ├── controllers/
│   │   ├── proposed.py  # D7: CorrectedTIEController (our method)
│   │   └── benchmark.py # C1_STA_NTSM and other baselines
│   ├── plant/
│   │   └── urdf_dynamics.py  # Pinocchio URDF dynamics (M, C, g)
│   └── bench/
│       └── analytical.py     # Newton-Euler base wrench
└── sim/                 # MuJoCo assets (MJCF, URDF, meshes)
    ├── experiments/catch_2r_weld.xml
    └── robot/lab_2r/
        ├── arm_2r.urdf
        └── meshes/
```
