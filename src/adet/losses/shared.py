import CoolProp as cp
import numpy as np

from adet.equations.base_equation import (
    EquationConfig,
)
from adet.equations.utils import (
    safe_max,
    safe_mean,
    safe_min,
)
from adet.losses.base_loss import LossModel
from adet.variables import NodeVariables, ThermoVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)
thrm = ThermoVariables()


# *** Wall friction of a pipe, Fanning friction factor cf.
# The smooth and rough wall coefficients are unknowns of the system: each has its
# own residual, and `blended_friction_factor` combines them.


def colebrook_smooth_residual(cf_smooth, Re):
    """Colebrook hydraulically smooth wall, evaluated no lower than Re = 4000"""
    Re_turb = safe_max(Re, 4000.0)
    root = (4 * cf_smooth) ** 0.5

    return 1 / root + 2 * np.log10(2.51 / (Re_turb * root))


def colebrook_rough_residual(cf_rough, rel_rough):
    """Colebrook fully rough wall, rel_rough is roughness / hydraulic diameter"""
    return 1 / (4 * cf_rough) ** 0.5 + 2 * np.log10(rel_rough / 3.71)


def blended_friction_factor(Re, rel_rough, cf_smooth, cf_rough):
    """
    Friction factor from laminar to turbulent flow, as used by Aungier (1995):
    laminar below Re = 2000, linear transition up to Re = 4000, then turbulent,
    with roughness acting above a roughness Reynolds number of 60.
    """
    Re_e = safe_max((Re - 2000) * rel_rough, 60.0)
    cf_turb = cf_smooth + safe_max(0.0, cf_rough - cf_smooth) * (1 - 60 / Re_e)

    blend = safe_max(0.0, safe_min(Re / 2000 - 1, 1.0))

    return (1 - blend) * 16 / safe_min(Re, 2000.0) + blend * cf_turb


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


def _daily_nece_torque_coeff(Re, gap):
    """
    Torque coefficient of a smooth enclosed disk, both faces, from the disk
    Reynolds number and the gap ratio s / a. Of the four flow regimes, the one
    with the largest coefficient applies.
    """
    # Merged boundary layers (I, III) and separate ones (II, IV)
    laminar_merged = 2 * np.pi / (gap * Re)
    laminar_separate = 3.7 * gap**0.1 / Re**0.5
    turbulent_merged = 0.08 / (gap ** (1 / 6) * Re**0.25)
    # Misprinted as 0.0102 in Eq. (47) of the paper
    turbulent_separate = 0.102 * gap**0.1 / Re**0.2

    laminar = safe_max(laminar_merged, laminar_separate)
    turbulent = safe_max(turbulent_merged, turbulent_separate)

    return safe_max(laminar, turbulent)


class DiskFricDailyNece(LossModel):
    """
    Disk friction on the back face of an open impeller, smooth disk and casing.

    Daily and Nece (1960), ASME J. Basic Eng. 82, 217-230, Eqs. (2) and
    (45)-(47). Their torque coefficient refers to both faces of the disk, hence
    one face takes half of it. No seal leakage nor roughness.
    """

    def residual(
        self,
        mf: n0.oth.TotMassFlow.Hint,
        rho: n0.stc.Density.Hint,
        visc: n0.stc.Viscosity.Hint,
        u: n0.kin.BladeSpeed.Hint,
        rr: n0.geo.RDistr.Hint,
        back_cl: n0.geo.BackClearance.Hint,
        dht_disk: n0.loss.Dht_disk.Hint,
    ):
        rho, u, r = safe_mean(rho), safe_mean(u), safe_mean(rr)
        Re = rho * u * r / safe_mean(visc)
        gap = back_cl / r
        cm = _daily_nece_torque_coeff(Re, gap)

        # Half of cm, for the back face only
        power = 0.5 * cm * (0.5 * rho * u**3 * r**2)

        return dht_disk - power / mf
