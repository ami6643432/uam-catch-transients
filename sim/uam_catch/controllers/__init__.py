"""Controllers package — all benchmark controller classes."""
from uam_catch.controllers.baselines import (  # noqa: F401
    BASELINES_ALL,
    BASELINES_IMPEDANCE,
    B1_PD_only,
    B10_MassAdaptiveAdmittance,
    B12_PSC_Cataldi2016,
    B13_Wang2024Catching,
    B14_ADRC,
    B15_Rashad2022_PortHamiltonian,
    B16_Cartesian_Lippiello2012,
    B17_HybridForcePos_Zhang2024,
    B2_CT_nominal,
    B3_SlotineLi,
    B4_OnlineMassEstimator,
    B5_DOBC_PD,
    B6_Aghili2024,
    B7_VariableImpRBF,
)
from uam_catch.controllers.benchmark import BENCHMARK_NEW  # noqa: F401
from uam_catch.controllers.matched import (  # noqa: F401
    B10_Matched,
    B12_Matched,
    B13_Matched,
    B14_Matched,
    B15_Matched,
    B16_Matched,
    B17_Matched,
    B1_Matched,
    B2_Matched,
    B3_Matched,
    B4_Matched,
    B5_Matched,
    B6_Matched,
    B7_Matched,
    D7_Matched,
    MATCHED_ALL,
)
from uam_catch.controllers.proposed import CorrectedTIEController  # noqa: F401

ALL_CONTROLLERS = BASELINES_ALL + list(BENCHMARK_NEW) + [CorrectedTIEController]
MJB1_CONTROLLERS = MATCHED_ALL + list(BENCHMARK_NEW)
