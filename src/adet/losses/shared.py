import CoolProp as cp
import numpy as np

from adet.equations.base_equation import (
    EquationConfig,
)
from adet.equations.utils import (
    safe_max,
)
from adet.losses.base_loss import LossModel
from adet.variables import NodeVariables, ThermoVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)
thrm = ThermoVariables()


class AbruptExpansion(LossModel):
    """
    Expansion loss due to abrupt enlargement
    Benedict et al.
    Aungier page 81 of 'Turbine Aerodynamics'
    """

    config = EquationConfig(
        input_pair=cp.HmassP_INPUTS,
        out_properties=(thrm.Entropy,),
    )

    def residual(
        self,
        stc_rhomass0,
        kin_W0,
        geo_pitch0,
        geo_metal_angle0,
        geo_bld_thick0,
        rlt_p0,
        rlt_hmass0,
        oth_disp_thick0,
        stc_smass0,
        oth_delta_smass_mixing0,
    ):
        opening = geo_pitch0 * np.cos(geo_metal_angle0)
        delta_pt = (
            0.5
            * stc_rhomass0
            * kin_W0**2
            * (opening / (opening - geo_bld_thick0 - oth_disp_thick0) - 1) ** 2
        )

        smass1 = self.eos(rlt_hmass0, rlt_p0 - delta_pt)

        return oth_delta_smass_mixing0 - (stc_smass0 - smass1)


class DiskFricDailyNece(LossModel):
    """
    Daily and Nece (1960) - Chamber Dimension Effects on Induced Flow and
    Frictional Resistance of Enclosed Rotating Disks, J. Basic Eng. 82(1),
    217-232. Torque coefficient of an enclosed smooth plane disk, defined on
    two faces, M = C_m (1/2) rho omega^2 a^5, with R = omega a^2 / nu and the
    axial gap ratio s / a (a = disk radius). Best empirical equations of the
    four flow regimes (summary table, p. 229):

        I    laminar, merged boundary layers     C_m = 2 pi / ((s/a) R)
        II   laminar, separate boundary layers   C_m = 3.70 (s/a)^(1/10) / R^(1/2)
        III  turbulent, merged boundary layers   C_m = 0.080 / ((s/a)^(1/6) R^(1/4))
        IV   turbulent, separate boundary layers C_m = 0.102 (s/a)^(1/10) / R^(1/5)

    Regime IV: the table prints 0.0102, a misprint; the measured C_m R^(1/5) of
    0.075-0.088 for s/a = 0.025-0.22 (Fig. 5(a)) gives 0.102. The regime limits
    are the intersections of the regime lines (Conclusion 5, Fig. 6): C_m is the
    largest of the four.

    Loss of the impeller back face (one face, half the two-face torque), per
    unit mass flow: dh_df = C_m rho r_2^2 U_2^3 / (4 m_dot).

    Notation, Daily and Nece -> adet: a -> RDistr at the outlet (r_2), s ->
    BackClearance, rho and nu at the impeller outlet (the paper is for a single
    fluid density).
    """

    def residual(
        self,
        rho1: n1.stc.Density.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        rr1: n1.geo.RDistr.Hint,
        visc1: n1.stc.Viscosity.Hint,
        cum_mf0: n0.oth.TotMassFlow.Hint,
        dht_disk1: n1.loss.Dht_disk.Hint,
        back_cl1: n1.geo.BackClearance.Hint,
    ):
        reynolds = (u1 * rr1 * rho1) / visc1  # R = omega a^2 / nu
        gap_ratio = back_cl1 / rr1  # s / a

        cm_1 = 2 * np.pi / (gap_ratio * reynolds)
        cm_2 = 3.70 * gap_ratio**0.1 / reynolds**0.5
        cm_3 = 0.080 / (gap_ratio ** (1 / 6) * reynolds**0.25)
        cm_4 = 0.102 * gap_ratio**0.1 / reynolds**0.2
        torque_coeff = safe_max(safe_max(cm_1, cm_2), safe_max(cm_3, cm_4))

        return dht_disk1 - 0.25 * (torque_coeff * rho1 * rr1**2 * u1**3) / cum_mf0
