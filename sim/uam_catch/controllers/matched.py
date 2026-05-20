"""Impedance-matched controller variants for apples-to-apples MJB1 comparison."""
from __future__ import annotations

from uam_catch import config

from uam_catch.controllers.baselines import (
    B1_PD_only,
    B2_CT_nominal,
    B3_SlotineLi,
    B4_OnlineMassEstimator,
    B5_DOBC_PD,
    B6_Aghili2024,
    B7_VariableImpRBF,
    B10_MassAdaptiveAdmittance,
    B12_PSC_Cataldi2016,
    B13_Wang2024Catching,
    B14_ADRC,
    B15_Rashad2022_PortHamiltonian,
    B16_Cartesian_Lippiello2012,
    B17_HybridForcePos_Zhang2024,
)
from uam_catch.controllers.proposed import CorrectedTIEController


class B1_Matched(B1_PD_only):
    """PD baseline with matched gains — no impedance model."""
    name = "B1_PD_matched"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.Kp = config.K_P.copy()
        self.Kd = config.K_D.copy()


class B2_Matched(B2_CT_nominal):
    """CT-nominal baseline with matched gains — no impedance model."""
    name = "B2_CT_matched"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.Kp = config.K_P.copy()
        self.Kd = config.K_D.copy()


class B3_Matched(B3_SlotineLi):
    """Slotine-Li baseline with matched gains — no impedance model."""
    name = "B3_SlotineLi_matched"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.K = config.K_D.copy()


class B4_Matched(B4_OnlineMassEstimator):
    """Online mass estimator baseline with matched gains — no impedance model."""
    name = "B4_MassEst_matched"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.Kp = config.K_P.copy()
        self.Kd = config.K_D.copy()


class B5_Matched(B5_DOBC_PD):
    """DOBC-PD baseline with matched gains — no impedance model."""
    name = "B5_DOBC_matched"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.Kp = config.K_P.copy()
        self.Kd = config.K_D.copy()


class B14_Matched(B14_ADRC):
    """ADRC baseline with matched gains — no impedance model.

    B14_ADRC uses scalar Kp/Kd (applied element-wise), so we match
    using the diagonal value from the catch_config matrices.
    """
    name = "B14_ADRC_matched"
    has_impedance_state = False

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.Kp = float(config.K_P[0, 0])
        self.Kd = float(config.K_D[0, 0])


class B6_Matched(B6_Aghili2024):
    name = "B6_Aghili_matched"

    def __init__(self, dt, **kwargs):
        kwargs.setdefault("m_d", config.M_D)
        kwargs.setdefault("k_d", config.K_D)
        kwargs.setdefault("k_p", config.K_P)
        super().__init__(dt, **kwargs)


class B7_Matched(B7_VariableImpRBF):
    name = "B7_VarImp_matched"

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.Kp_imp = config.K_P.copy()
        self.Kd_imp = config.K_D.copy()
        self.eta_p = 0.0
        self.eta_d = 0.0
        self._kp_floor = config.K_P.copy()
        self._kd_floor = config.K_D.copy()


class B10_Matched(B10_MassAdaptiveAdmittance):
    name = "B10_MassAdaptAdm_matched"

    def __init__(self, dt, **kwargs):
        kwargs.setdefault("m_d", config.M_D)
        kwargs.setdefault("k_d", config.K_D)
        kwargs.setdefault("k_p", config.K_P)
        super().__init__(dt, **kwargs)
        self.Kd = config.K_D.copy()


class B12_Matched(B12_PSC_Cataldi2016):
    name = "B12_PSC_matched"

    def __init__(self, dt, **kwargs):
        kwargs.setdefault("m_d", config.M_D)
        kwargs.setdefault("k_d", config.K_D)
        kwargs.setdefault("k_p", config.K_P)
        super().__init__(dt, **kwargs)


class B13_Matched(B13_Wang2024Catching):
    name = "B13_Wang_matched"

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.Kp_stiff = config.K_P.copy()
        self.Kd_stiff = config.K_D.copy()
        self.Kp_soft = config.K_P.copy()
        self.Kd_soft = config.K_D.copy()


class B15_Matched(B15_Rashad2022_PortHamiltonian):
    name = "B15_Rashad_PH_matched"

    def __init__(self, dt, **kwargs):
        kwargs.setdefault("m_d", config.M_D)
        kwargs.setdefault("k_d", config.K_D)
        kwargs.setdefault("k_p", config.K_P)
        super().__init__(dt, **kwargs)


class B16_Matched(B16_Cartesian_Lippiello2012):
    name = "B16_Cartesian_matched"

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.M_x = config.M_D.copy()
        self.K_x_d = config.K_D.copy()
        self.K_x_p = config.K_P.copy()
        self.Kp_jnt = config.K_P.copy()
        self.Kd_jnt = config.K_D.copy()


class B17_Matched(B17_HybridForcePos_Zhang2024):
    name = "B17_HybridFP_matched"

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)
        self.Kp_pos = config.K_P.copy()
        self.Kd_pos = config.K_D.copy()


class D7_Matched(CorrectedTIEController):
    name = "D7_Ours_matched"
    PAPER_NAME = "Proposed AIC-PA"
    has_impedance_state = True

    def __init__(self, dt, **kwargs):
        super().__init__(dt, **kwargs)


MATCHED_ALL = [
    B1_Matched,
    B2_Matched,
    B3_Matched,
    B4_Matched,
    B5_Matched,
    B6_Matched,
    B7_Matched,
    B10_Matched,
    B12_Matched,
    B13_Matched,
    B14_Matched,
    B15_Matched,
    B16_Matched,
    B17_Matched,
    D7_Matched,
]
