"""
Compressor loss models for centrifugal impellers.

Covers incidence, blade loading, clearance, recirculation, leakage,
friction and mixing.
"""

import CoolProp as cp
import numpy as np

from adet.equations.base_equation import (
    EquationBase,
    EquationConfig,
)
from adet.equations.utils import (
    safe_abs,
    safe_if_else,
    safe_max,
    safe_mean,
    safe_min,
    safe_sign,
)
from adet.losses.base_loss import LossModel
from adet.losses.shared import (
    blended_friction_factor,
    colebrook_rough_residual,
    colebrook_smooth_residual,
)
from adet.variables import NodeVariables, ThermoVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)
thrm = ThermoVariables()


class CaseyRushInletFunc(EquationBase):
    # TODO: This can be generalized instead of using the
    # ideal gas expressions with gamma(pv)
    def residual(
        self,
        m_tip0: n0.kin.RelMach_tip.Hint,
        beta_tip0: n0.kin.Beta_tip.Hint,
        cp1: n1.stc.Cp.Hint,
        cv1: n1.stc.Cv.Hint,
    ):
        gamma = cp1 / cv1
        first_term = 3 + gamma * m_tip0**2 + 2 * m_tip0
        second_term = 3 + gamma * m_tip0**2 - 2 * m_tip0
        rhs = (first_term**0.5 - second_term**0.5) / (2 * m_tip0)

        return np.cos(beta_tip0) - rhs


class CompressorShapeFactor(EquationBase):
    def residual(
        self,
        rhub0: n0.geo.Rhub.Hint,
        rtip0: n0.geo.Rtip.Hint,
        k_shape0: n0.geo.ShapeCoeff.Hint,
    ):
        return k_shape0 - (1 - (rhub0 / rtip0) ** 2)


def _diffusion_factor_coppage(w1, w_tip0, work, u1, rtip0, rmid1, n_bl_eff1, coeff):
    """Diffusion factor of the Coppage et al. (1956) blade loading loss,
    Eq. (2.33), with `coeff` the DiffusionCoeff (k)"""
    w_ratio = w1 / w_tip0
    r_ratio = rtip0 / rmid1

    return (
        1
        - w_ratio
        + coeff
        * (work / u1**2)
        * (w_tip0 / u1)
        / (n_bl_eff1 / np.pi * (1 - r_ratio) + 2 * r_ratio)
    )


class BladeLoadingCoppage(LossModel):
    def residual(
        self,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        diff_coeff1: n1.oth.DiffusionCoeff.Hint,
        dht_load1: n1.loss.Dht_loading.Hint,
    ):
        diff_fact = _diffusion_factor_coppage(
            w1, w_tip0, ht1 - ht0, u1, rtip0, rmid1, n_bl_eff1, diff_coeff1
        )

        return dht_load1 - 0.05 * (diff_fact * u1) ** 2


class ClearanceJansen(LossModel):
    """
    Jansen (1967) tip clearance loss, as given by Brasz (1988), ASME 88-GT-190,
    Eq. (9). The clearance and the blade height are those of the impeller exit.
    Brasz's half clearance correction of the exit passage area is not part of the
    loss, see `HalfClearanceBlockage`.
    """

    def residual(
        self,
        vm0: n0.kin.V_mer.Hint,
        vt1: n1.kin.V_tan.Hint,
        hgt1: n1.geo.Height.Hint,
        rhub0: n0.geo.Rhub.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rr1: n1.geo.RDistr.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        cl1: n1.geo.TipClearance.Hint,
        rho0: n0.stc.Density.Hint,
        rho1: n1.stc.Density.Hint,
        dht_cl1: n1.loss.Dht_clearance.Hint,
    ):
        K = safe_abs((rtip0**2 - rhub0**2) / ((rr1 - rtip0) * (1 + rho1 / rho0)))
        abs_vt1 = safe_abs(vt1)

        return dht_cl1 - (
            0.6
            * cl1
            / hgt1
            * abs_vt1
            * ((4 * np.pi / (hgt1 * n_bl_eff1)) * K * abs_vt1 * vm0) ** 0.5
        )


class IncidenceVDB(LossModel):
    """Van den Braembussche incidence model"""

    def residual(
        self,
        beta_opt0: n0.kin.BetaOpt.Hint,
        beta0: n0.kin.FlowAngleRel.Hint,
        metal_ang0: n0.geo.MetalAngle.Hint,
        m_rel0: n0.kin.RelMach.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        dht_inc1: n1.loss.Dht_incidence.Hint,
    ):
        incidence = beta0 - metal_ang0
        incidence_opt = beta_opt0 - metal_ang0

        incidence *= safe_sign(metal_ang0)
        incidence_opt *= safe_sign(metal_ang0)

        C_te = safe_if_else(incidence > incidence_opt, 2.5, 2.0)

        delta_i = 2.5 + 0.15 * (12.5 - 0.1 * beta0) * (m_rel0 - 1.2) ** 2 / 2

        incidence_diff = incidence - incidence_opt
        dht = (
            0.833 * (incidence_diff / (C_te * delta_i)) ** 2
            + 0.1667 * incidence_diff / (C_te * delta_i)
        ) * w_tip0**2

        return dht_inc1 - dht


class IncidenceGalvas(LossModel):
    """
    Galvas (1972) - Fortran program for predicting off-design performance of
    centrifugal compressors, NASA TN D-7487, Eqs. (B40)-(B44).

    Evaluated at the rms radius of the inlet, with the spanwise mean flow and the
    metal angle and thickness at that radius (inputs MetalAngleRms and
    BldThickRms). The blades block the
    passage, the meridional velocity rises by
    1 / b1 and the tangential velocity is unchanged, so the flow turns by

        eps = atan((1 - b1) tan(beta) / (1 + b1 tan(beta)^2))

    and enters the blades at beta_opt = beta - eps. The component of the
    relative velocity normal to the blade at that angle is lost:

        W_L = W sin(beta_opt - beta_metal),  dht = k_inc * W_L^2 / 2

    Notation and deviations from the report:
    - Angles from the meridional plane, beta = atan2(Wt, Wm) (negative for
      forward rotation, same as the metal angle).
    - The blockage uses the tangential thickness t / cos(beta_metal), as in
      BladeBlockage, with t the thickness normal to the blade.
    - (B43), also in the Fortran listing, subtracts the inlet flow angle,
      WL = W1MF * SIN(ABS(BOPT - B1MF)), so the loss is W sin(eps) whatever the
      blade angle. Taken as a misprint of the blade angle B1MFB (used two lines
      above for the choking velocity). W is the unblocked inlet velocity, as in
      the listing.
    - The report loss is dht = W_L^2 / 2 (B44); inc_coeff0 is the f_inc
      multiplier (1.0 reproduces the report).
    - beta_opt is local to this model, it does not use the BetaOpt variable of
      OptimalIncidence, which is based on the throat velocity.

    Two-node equation across the impeller, e.g. `IncidenceGalvas(): (0, 1)`.
    """

    def residual(
        self,
        wm0: n0.kin.W_mer.Hint,
        vt0: n0.kin.V_tan.Hint,
        omega: n0.kin.Omega.Hint,
        r_hub0: n0.geo.Rhub.Hint,
        r_tip0: n0.geo.Rtip.Hint,
        metal_ang_rms0: n0.geo.MetalAngleRms.Hint,
        bld_thick_rms0: n0.geo.BldThickRms.Hint,
        n_blades0: n0.geo.NumBlades.Hint,
        inc_coeff0: n0.oth.IncCoeff.Hint,
        dht_inc1: n1.loss.Dht_incidence.Hint,
    ):
        # RMS radius and spanwise mean quantities
        r_rms = ((r_hub0**2 + r_tip0**2) / 2) ** 0.5
        wm_rms = safe_mean(wm0)
        wt_rms = safe_mean(vt0) - omega * r_rms
        w_rms = (wm_rms**2 + wt_rms**2) ** 0.5

        beta_rms = np.atan2(wt_rms, wm_rms)

        # Open fraction of the pitch at the leading edge (B41)
        b1 = 1 - n_blades0 * bld_thick_rms0 / (
            2 * np.pi * r_rms * np.cos(metal_ang_rms0)
        )

        # Flow turning due to blockage (B40) and optimum flow angle (B42)
        tan_b = np.tan(beta_rms)
        eps = np.atan((1 - b1) * tan_b / (1 + b1 * tan_b**2))
        beta_opt = beta_rms - eps

        # Lost velocity component (B43) and enthalpy loss (B44)
        lost_wt = w_rms * np.sin(beta_opt - metal_ang_rms0)

        return dht_inc1 - inc_coeff0 * lost_wt**2 / 2


class MixingJohnstonDean(LossModel):
    """
    Johnston and Dean (1966) - Losses in Vaneless Diffusers of Centrifugal
    Compressors and Pumps: Analysis, Experiment, and Design.

    Sudden-expansion mixing loss of the impeller discharge wakes at the
    diffuser inlet: a square-wave jet-wake profile leaving the blade passages
    mixes out suddenly to a uniform, axisymmetric flow (Sudden Expansion
    Analysis). Only the meridional velocity component is mixed out, the
    tangential component is preserved.

    Notation, Johnston and Dean -> adet:
    - C_i         -> V_mag, impeller outlet (diffuser inlet) velocity
    - lambda_i    -> tan(FlowAngleAbs), swirl parameter C_theta / C_m
    - eps         -> WakeFrac, fraction of the blade-to-blade spacing
                     occupied by the wake
    - B = b_i/b_t -> MixDepthRatio, diffuser inlet depth / impeller tip depth

    Assumptions of the paper: no relative flow in the wake (W_w = 0), constant
    static pressure around the impeller rim, Z >= 10 blades, incompressible
    flow, B >= 1 (footnote 12). The loss is applied as an enthalpy loss.

    NB: Wake fraction computation is NOT from Johnston and Dean. The paper
    takes eps as an input and states that its prediction is intentionally
    ignored (footnote 23); its only indications relate significant wakes
    (eps > 0.25) to low flow, near surge (p. 58), and mixing losses to a
    swirl parameter above a critical value (pp. 59-60).

    Single-node equation at the impeller outlet, e.g. `MixingJohnstonDean(): 1`
    or `MixingJohnstonDean(ramp='geometric'): 1`.
    """

    def __init__(self, ramp: str = 'linear', **kwargs):
        super().__init__(**kwargs)
        if ramp not in ('linear', 'geometric'):
            raise ValueError(f"ramp must be 'linear' or 'geometric', got {ramp!r}")
        self.ramp = ramp

    def residual(
        self,
        v0: n0.kin.V_mag.Hint,
        alpha0: n0.kin.FlowAngleAbs.Hint,
        cum_mf0: n0.oth.TotMassFlow.Hint,
        mf_choke0: n0.oth.ChokeMassflow.Hint,
        wake_frac0: n0.oth.WakeFrac.Hint,
        min_wake0: n0.oth.MinWakeFrac.Hint,
        max_wake0: n0.oth.MaxWakeFrac.Hint,
        mf_thres0: n0.oth.WakeFracThres.Hint,
        depth_ratio0: n0.oth.MixDepthRatio.Hint,
        dht_mix0: n0.loss.Dht_mixing.Hint,
    ):
        # Wake fraction ramp, MinWakeFrac at WakeFracThres ChokeMassflow (ramp
        # position 0) and MaxWakeFrac at ChokeMassflow (ramp position 1)
        ramp_pos = (cum_mf0 - mf_thres0 * mf_choke0) / ((1 - mf_thres0) * mf_choke0)
        if self.ramp == 'geometric':
            # Ramp position limited to [0, 1]: both if_else branches are evaluated,
            # the power would otherwise overflow far from the solution
            ramp_pos_lim = safe_max(0.0, safe_min(ramp_pos, 1.0))
            ramp_wake_frac = min_wake0 * (max_wake0 / min_wake0) ** ramp_pos_lim
        else:
            ramp_wake_frac = min_wake0 + (max_wake0 - min_wake0) * ramp_pos

        wake_frac_lo = min_wake0
        wake_frac_hi = safe_min(ramp_wake_frac, max_wake0)

        r_wake = wake_frac0 - safe_if_else(
            cum_mf0 < mf_thres0 * mf_choke0,
            wake_frac_lo,
            wake_frac_hi,
        )

        k1 = (1 - wake_frac0 - depth_ratio0) / (1 - wake_frac0)
        k2 = 1 + np.tan(alpha0) ** 2
        dht = (1 / k2) * k1**2 * v0**2 / 2

        r_dht = dht_mix0 - dht

        return r_wake, r_dht


class RecirculationGalvas(LossModel):
    """
    Coppage et al. (1956) - Study of Supersonic Radial Compressors for
    Refrigeration and Pressurization Systems, WADC TR 55-257, Eq. (2.36).

            dh_rc = 0.02 sqrt(tan(alpha_2)) D_f U_2^2

    tan(alpha_2): no loss for a radial discharge, infinite loss at zero
    through-flow (Coppage, Section 2.4.5); tentative expression, "can only be
    regarded as hypotheses" (Coppage, Section 2.4).

    D_f: diffusion factor of the blade loading loss, Coppage Eq. (2.33), as in
    Oh et al. (1997) Table 5. Galvas (1972) - Fortran program for predicting
    off-design performance of centrifugal compressors- Eq. (B76)

    Notation as in RecirculationOh:
    - alpha_2    -> FlowAngleAbs at the impeller outlet, from the meridional
                    direction
    - k          -> DiffusionCoeff, 0.75 in the report (0.60 when accounting
                    for splitter blades), shared with BladeLoadingCoppage and
                    RecirculationOh

    Two-node equation across the impeller, e.g. `RecirculationGalvas(): (0, 1)`.
    """

    def residual(
        self,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        alpha: n1.kin.FlowAngleAbs.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        diff_coeff1: n1.oth.DiffusionCoeff.Hint,
    ):
        diff_fact = _diffusion_factor_coppage(
            w1, w_tip0, ht1 - ht0, u1, rtip0, rmid1, n_bl_eff1, diff_coeff1
        )
        dht = 0.02 * np.sqrt(np.tan(alpha)) * diff_fact * u1**2

        return dht_recirc1 - safe_mean(dht)


class RecirculationOh(LossModel):
    """
    Oh, Yoon and Chung (1997) - An Optimum Set of Loss Models for Performance
    Prediction of Centrifugal Compressors, Table 5 (set E-3) and Table 6.

    Diffusion factor of the Coppage et al. (1956) blade loading loss, with a
    hyperbolic function of the exit flow angle instead of Coppage's tan(alpha_2),
    so that the loss lies between those of Coppage and Aungier at low flow (Fig. 6):

        dh_rc = 8e-5 sinh(3.5 alpha_2^3) D_f^2 U_2^2

    Notation, Oh et al. -> adet:
    - alpha_2    -> FlowAngleAbs at the impeller outlet, from the meridional
                    direction
    - W_1t       -> W_tip, inlet relative velocity at the tip
    - W_2, U_2   -> W_mag and BladeSpeed at the impeller outlet
    - dh_Euler   -> ht1 - ht0, the Euler work (no parasitic loss in ht1)
    - D_1t / D_2 -> Rtip at the inlet / Rmid at the outlet
    - Z          -> NumBladesEff
    - k          -> DiffusionCoeff, 0.75 in the paper, shared with
                    BladeLoadingCoppage and RecirculationGalvas

    Two-node equation across the impeller, e.g. `RecirculationOh(): (0, 1)`.
    """

    def residual(
        self,
        w_tip0: n0.kin.W_tip.Hint,
        w1: n1.kin.W_mag.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        alpha1: n1.kin.FlowAngleAbs.Hint,
        diff_coeff1: n1.oth.DiffusionCoeff.Hint,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
    ):
        diff_fact = _diffusion_factor_coppage(
            w1, w_tip0, ht1 - ht0, u1, rtip0, rmid1, n_bl_eff1, diff_coeff1
        )
        dht = 8e-5 * np.sinh(3.5 * alpha1**3) * (diff_fact * u1) ** 2

        return dht_recirc1 - safe_mean(dht)


class LeakageLostWork(LossModel):
    def residual(
        self,
        work_loss_coeff: n1.oth.WorkLossCoeff.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        cl0: n0.geo.TipClearance.Hint,
        cl1: n1.geo.TipClearance.Hint,
        hgt1: n1.geo.Height.Hint,
        dht_lost1: n1.loss.Dht_lost.Hint,
    ):
        work = ht1 - ht0
        clearance = (cl0 + cl1) / 2

        dht_leakage_lost = work_loss_coeff * work * clearance / hgt1

        return dht_lost1 - dht_leakage_lost


def _jansen_mean_velocity(v_tip0, v1, w_tip0, w_hub0, w1):
    """Mean velocity of the Jansen (1967) skin friction loss, as given by
    Oh et al. (1997), Table 6"""
    return (v_tip0 + v1 + w_tip0 + 2 * w_hub0 + 3 * w1) / 8


class SkinFrictionJansen(LossModel):
    """
    Jansen (1967) skin friction loss, with the friction factor of the Aungier
    model. Reynolds number of the mean velocity and hydraulic diameter, with the
    fluid properties of the impeller exit.
    """

    def residual(
        self,
        hyd_len1: n1.geo.HydLen.Hint,
        hyd_diam1: n1.geo.HydDiam.Hint,
        v0: n0.kin.V_mag.Hint,
        v1: n1.kin.V_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        w_hub0: n0.kin.W_hub.Hint,
        rho1: n1.stc.Density.Hint,
        visc1: n1.stc.Viscosity.Hint,
        abs_rough1: n1.geo.AbsRoughness.Hint,
        cf_smooth1: n1.oth.Cf_smooth.Hint,
        cf_rough1: n1.oth.Cf_rough.Hint,
        dht_skin1: n1.loss.Dht_skin.Hint,
    ):
        w_mean = safe_mean(_jansen_mean_velocity(v0[-1], v1, w_tip0, w_hub0, w1))
        Re = safe_mean(rho1) * w_mean * hyd_diam1 / safe_mean(visc1)
        rel_rough = abs_rough1 / hyd_diam1
        cf = blended_friction_factor(Re, rel_rough, cf_smooth1, cf_rough1)

        r1 = colebrook_smooth_residual(cf_smooth1, Re)
        r2 = colebrook_rough_residual(cf_rough1, rel_rough)
        r3 = dht_skin1 - 2 * cf * (hyd_len1 / hyd_diam1) * w_mean**2

        return r1, r2, r3


# - - - - - - - - - - - - - - - - - - - -
# *** Aungier Loss Set
# R. H. Aungier (1995), Mean Streamline Aerodynamic Performance Analysis of
# Centrifugal Compressors, J. Turbomach. 117. Equation numbers refer to it.
# Paper angles are from the tangent, adet angles from the meridional direction
# (backsweep negative): sin(beta_paper) = cos(MetalAngle).


def _aungier_loading(w0, w1, work, u1, rr1, camb_len1, n_bl_eff1):
    """Blade velocity difference, max velocity and D_eq, Eqs. (11)-(12)"""
    dw = 4 * np.pi * rr1 * work / (u1 * n_bl_eff1 * camb_len1)
    w_max = (w0 + w1 + dw) / 2

    return dw, w_max, w_max / w1


class AungierThroat(EquationBase):
    """Isentropic throat relative velocity (no solution past throat choking)"""

    config = EquationConfig(
        input_pair=cp.HmassSmass_INPUTS,
        out_properties=(thrm.Density,),
    )

    def residual(
        self,
        mf0: n0.oth.TotMassFlow.Hint,
        h_rlt0: n0.rlt.Enthalpy.Hint,
        s0: n0.stc.Entropy.Hint,
        area_thr: n0.geo.ThroatArea.Hint,
        w_th0: n0.kin.W_th.Hint,
    ):
        rho_th = safe_mean(self.eos(h_rlt0 - w_th0**2 / 2, s0))

        return mf0 - rho_th * w_th0 * area_thr


class IncidenceAungier(LossModel):
    """Eq. (16), spanwise mean"""

    def residual(
        self,
        w0: n0.kin.W_mag.Hint,
        wm0: n0.kin.W_mer.Hint,
        metal_ang0: n0.geo.MetalAngle.Hint,
        dht_inc1: n1.loss.Dht_incidence.Hint,
    ):
        dht = 0.4 * (w0 - wm0 / np.cos(metal_ang0)) ** 2

        return dht_inc1 - safe_mean(dht)


class EntranceDiffusionAungier(LossModel):
    """Eqs. (17)-(19), including the inducer stall limit"""

    def residual(
        self,
        w0: n0.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        w_th0: n0.kin.W_th.Hint,
        dht_inc1: n1.loss.Dht_incidence.Hint,
        dht_dif1: n1.loss.Dht_diffusion.Hint,
    ):
        dht_inc = safe_mean(dht_inc1)
        dht = 0.4 * (safe_mean(w0) - w_th0) ** 2 - dht_inc
        dht_stall = 0.5 * safe_max(0.0, w_tip0 - 1.75 * w_th0) ** 2 - dht_inc

        return dht_dif1 - safe_max(0.0, safe_max(dht, dht_stall))


class AungierChoking(LossModel):
    """Eqs. (20)-(21), with x = 11 - 10 C_r A_th / A* (misprinted in the paper).
    The inlet area uses the metal angle at the rms radius (MetalAngleRms)."""

    def residual(
        self,
        area_chk: n0.geo.ChokeArea.Hint,
        area_thr: n0.geo.ThroatArea.Hint,
        rhub0: n0.geo.Rhub.Hint,
        rtip0: n0.geo.Rtip.Hint,
        metal_ang_rms0: n0.geo.MetalAngleRms.Hint,
        w0: n0.kin.W_mag.Hint,
        Dht_chk: n1.loss.Dht_choking.Hint,
    ):
        area_in = np.pi * (rtip0**2 - rhub0**2) * np.cos(metal_ang_rms0)
        ratio = area_in / area_thr
        contraction = safe_min(ratio**0.5, 1 - (ratio - 1) ** 2)

        X = 11 - 10 * contraction * area_thr / area_chk
        loss = safe_max(0.0, 0.5 * (0.05 * X + X**7))

        return Dht_chk - safe_mean(w0) ** 2 * loss


class SkinFrictionAungier(LossModel):
    """
    Eq. (22), pipe friction factor (Fanning) with transition and roughness.
    The flow length is the hydraulic length of Jansen (`HydraulicQuantities`),
    in place of the mean camberline length of the paper.
    """

    def residual(
        self,
        w0: n0.kin.W_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        w_th0: n0.kin.W_th.Hint,
        rho1: n1.stc.Density.Hint,
        visc1: n1.stc.Viscosity.Hint,
        area_thr: n0.geo.ThroatArea.Hint,
        hgt0: n0.geo.Height.Hint,
        hgt1: n1.geo.Height.Hint,
        rr1: n1.geo.RDistr.Hint,
        metal_ang1: n1.geo.MetalAngle.Hint,
        n_bl1: n1.geo.NumBlades.Hint,
        n_split1: n1.geo.NumSplitters.Hint,
        hyd_len1: n1.geo.HydLen.Hint,
        abs_rough1: n1.geo.AbsRoughness.Hint,
        cf_smooth1: n1.oth.Cf_smooth.Hint,
        cf_rough1: n1.oth.Cf_rough.Hint,
        dht_skin1: n1.loss.Dht_skin.Hint,
    ):
        w_out = safe_mean(w1)
        w_sq = safe_max(
            (safe_mean(w0) ** 2 + w_out**2) / 2,
            (w_th0**2 + w_out**2) / 2,
        )

        # Hydraulic diameter, mean of throat and discharge
        open_th = area_thr / (n_bl1 * hgt0)
        open_out = (
            2
            * np.pi
            * safe_mean(rr1)
            * np.cos(safe_mean(metal_ang1))
            / (n_bl1 + n_split1)
        )
        diam_th = 2 * open_th * hgt0 / (open_th + hgt0)
        diam_out = 2 * open_out * hgt1 / (open_out + hgt1)
        hyd_diam = (diam_th + diam_out) / 2

        Re = safe_mean(rho1) * w_sq**0.5 * hyd_diam / safe_mean(visc1)
        rel_rough = abs_rough1 / hyd_diam
        cf = blended_friction_factor(Re, rel_rough, cf_smooth1, cf_rough1)

        r1 = colebrook_smooth_residual(cf_smooth1, Re)
        r2 = colebrook_rough_residual(cf_rough1, rel_rough)
        r3 = dht_skin1 - 2 * cf * w_sq * hyd_len1 / hyd_diam

        return r1, r2, r3


class BladeLoadingAungier(LossModel):
    """Eq. (23), blade-to-blade loading"""

    def residual(
        self,
        w0: n0.kin.W_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        rr1: n1.geo.RDistr.Hint,
        camb_len1: n1.geo.CamberLength.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        dht_load1: n1.loss.Dht_loading.Hint,
    ):
        dw, _, _ = _aungier_loading(
            safe_mean(w0),
            safe_mean(w1),
            safe_mean(ht1 - ht0),
            safe_mean(u1),
            safe_mean(rr1),
            camb_len1,
            n_bl_eff1,
        )

        return dht_load1 - dw**2 / 48


class HubShroudLoadingAungier(LossModel):
    """Eq. (23), hub-to-shroud loading"""

    def residual(
        self,
        w0: n0.kin.W_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        mer_angle0: n0.geo.MeridionalAngle.Hint,
        mer_angle1: n1.geo.MeridionalAngle.Hint,
        mer_len1: n1.geo.MerLength.Hint,
        hgt0: n0.geo.Height.Hint,
        hgt1: n1.geo.Height.Hint,
        dht_hs1: n1.loss.Dht_hubshroud.Hint,
    ):
        curvature = (mer_angle1 - mer_angle0) / safe_mean(mer_len1)
        height = (hgt0 + hgt1) / 2
        w_mean = (safe_mean(w0) + safe_mean(w1)) / 2

        return dht_hs1 - (curvature * height * w_mean) ** 2 / 12


class DistortionAungier(LossModel):
    """
    Discharge profile distortion, Eqs. (6)-(8) and (24).
    The throat suction surface angle of Eq. (8) is taken as the inlet metal angle.
    """

    def residual(
        self,
        w1: n1.kin.W_mag.Hint,
        wm1: n1.kin.W_mer.Hint,
        rho0: n0.stc.Density.Hint,
        rho1: n1.stc.Density.Hint,
        rhub0: n0.geo.Rhub.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rr1: n1.geo.RDistr.Hint,
        hgt1: n1.geo.Height.Hint,
        metal_ang0: n0.geo.MetalAngle.Hint,
        metal_ang1: n1.geo.MetalAngle.Hint,
        camb_len1: n1.geo.CamberLength.Hint,
        cl0: n0.geo.TipClearance.Hint,
        cl1: n1.geo.TipClearance.Hint,
        dht_skin1: n1.loss.Dht_skin.Hint,
        dht_hs1: n1.loss.Dht_hubshroud.Hint,
        dht_dist1: n1.loss.Dht_distortion.Hint,
    ):
        area_in = np.pi * (rtip0**2 - rhub0**2) * np.cos(safe_mean(metal_ang0))
        area_out = 2 * np.pi * safe_mean(rr1) * hgt1 * np.cos(safe_mean(metal_ang1))
        camb_len = safe_mean(camb_len1)

        blockage = (
            safe_mean(dht_skin1 + dht_hs1) / safe_mean(w1) ** 2
            + (0.3 + (hgt1 / camb_len) ** 2)
            * (area_out / area_in) ** 2
            * (safe_mean(rho1) / safe_mean(rho0))
            * hgt1
            / camb_len
            + (cl0 + cl1) / 2 / (2 * hgt1)
        )
        distortion = 1 / (1 - safe_min(blockage, 0.9))

        return dht_dist1 - 0.5 * ((distortion - 1) * safe_mean(wm1)) ** 2


class WakeMixingAungier(LossModel):
    """Eq. (26)"""

    def residual(
        self,
        w0: n0.kin.W_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        wm1: n1.kin.W_mer.Hint,
        wt1: n1.kin.W_tan.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        rr1: n1.geo.RDistr.Hint,
        metal_ang1: n1.geo.MetalAngle.Hint,
        bld_thick1: n1.geo.BldThick.Hint,
        n_bl1: n1.geo.NumBlades.Hint,
        n_split1: n1.geo.NumSplitters.Hint,
        camb_len1: n1.geo.CamberLength.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        dht_mix1: n1.loss.Dht_mixing.Hint,
    ):
        w_out = safe_mean(w1)
        r_out = safe_mean(rr1)
        _, _, d_eq = _aungier_loading(
            safe_mean(w0),
            w_out,
            safe_mean(ht1 - ht0),
            safe_mean(u1),
            r_out,
            camb_len1,
            n_bl_eff1,
        )
        w_sep = w_out * safe_max(1.0, d_eq / 2)

        # Discharge area inside the blades over the annulus area
        open_ratio = 1 - (n_bl1 + n_split1) * safe_mean(bld_thick1) / (
            2 * np.pi * r_out * np.cos(safe_mean(metal_ang1))
        )
        w_mixed = ((safe_mean(wm1) * open_ratio) ** 2 + safe_mean(wt1) ** 2) ** 0.5

        return dht_mix1 - 0.5 * (w_sep - w_mixed) ** 2


class SupercriticalAungier(LossModel):
    """
    Eqs. (27)-(28). W* is the sonic velocity of the inlet choking state
    (requires `ChokingArea`).
    """

    config = EquationConfig(
        input_pair=cp.PT_INPUTS,
        out_properties=(thrm.SpeedSound,),
    )

    def residual(
        self,
        p_chk: n0.oth.ChkPressure.Hint,
        T_chk: n0.oth.ChkTemperature.Hint,
        mach0: n0.kin.RelMach.Hint,
        w0: n0.kin.W_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        rr1: n1.geo.RDistr.Hint,
        camb_len1: n1.geo.CamberLength.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        dht_cr1: n1.loss.Dht_supercrit.Hint,
    ):
        _, w_max, _ = _aungier_loading(
            safe_mean(w0),
            safe_mean(w1),
            safe_mean(ht1 - ht0),
            safe_mean(u1),
            safe_mean(rr1),
            camb_len1,
            n_bl_eff1,
        )
        mach_in = safe_mean(mach0)
        mach_crit = mach_in * self.eos(p_chk, T_chk) / w_max

        return dht_cr1 - 0.2 * (safe_max(0.0, mach_in - mach_crit) * w_max) ** 2


class _ClearanceGapAungier(LossModel):
    @staticmethod
    def _gap_flow(mf, vt0, vt1, rmid0, rmid1, hgt0, hgt1, n_bl, length, s, rho):
        """Pressure difference, velocity and massflow of the gap, Eqs. (39)-(41)"""
        dp = safe_abs(mf * (rmid1 * vt1 - rmid0 * vt0)) / (
            n_bl * (rmid0 + rmid1) / 2 * (hgt0 + hgt1) / 2 * length
        )
        u_cl = 0.816 * (2 * dp / rho) ** 0.5

        return dp, u_cl, rho * n_bl * s * length * u_cl


class ClearanceAungier(_ClearanceGapAungier):
    """Open impeller clearance gap loss, Eq. (25)"""

    def residual(
        self,
        mf0: n0.oth.TotMassFlow.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        rmid0: n0.geo.Rmid.Hint,
        rmid1: n1.geo.Rmid.Hint,
        hgt0: n0.geo.Height.Hint,
        hgt1: n1.geo.Height.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        mer_len1: n1.geo.MerLength.Hint,
        cl0: n0.geo.TipClearance.Hint,
        cl1: n1.geo.TipClearance.Hint,
        rho1: n1.stc.Density.Hint,
        dht_cl1: n1.loss.Dht_clearance.Hint,
    ):
        rho = safe_mean(rho1)
        dp, _, mf_cl = self._gap_flow(
            mf0,
            safe_mean(vt0),
            safe_mean(vt1),
            rmid0,
            rmid1,
            hgt0,
            hgt1,
            n_bl_eff1,
            safe_mean(mer_len1),
            (cl0 + cl1) / 2,
            rho,
        )

        return dht_cl1 - mf_cl * dp / (mf0 * rho)


class LeakageAungier(_ClearanceGapAungier):
    """Open impeller leakage work, second term of Eq. (10)"""

    def residual(
        self,
        mf0: n0.oth.TotMassFlow.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        rmid0: n0.geo.Rmid.Hint,
        rmid1: n1.geo.Rmid.Hint,
        hgt0: n0.geo.Height.Hint,
        hgt1: n1.geo.Height.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        mer_len1: n1.geo.MerLength.Hint,
        cl0: n0.geo.TipClearance.Hint,
        cl1: n1.geo.TipClearance.Hint,
        rho1: n1.stc.Density.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        dht_leak1: n1.loss.Dht_leakage.Hint,
    ):
        _, u_cl, mf_cl = self._gap_flow(
            mf0,
            safe_mean(vt0),
            safe_mean(vt1),
            rmid0,
            rmid1,
            hgt0,
            hgt1,
            n_bl_eff1,
            safe_mean(mer_len1),
            (cl0 + cl1) / 2,
            safe_mean(rho1),
        )

        return dht_leak1 - mf_cl * u_cl * safe_mean(u1) / (2 * mf0)


class RecirculationAungier(LossModel):
    """Recirculation work, Eqs. (11)-(13), active for D_eq > 2"""

    def residual(
        self,
        w0: n0.kin.W_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        wm1: n1.kin.W_mer.Hint,
        wt1: n1.kin.W_tan.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        rr1: n1.geo.RDistr.Hint,
        metal_ang1: n1.geo.MetalAngle.Hint,
        camb_len1: n1.geo.CamberLength.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
    ):
        u = safe_mean(u1)
        _, _, d_eq = _aungier_loading(
            safe_mean(w0),
            safe_mean(w1),
            safe_mean(ht1 - ht0),
            u,
            safe_mean(rr1),
            camb_len1,
            n_bl_eff1,
        )
        swirl = -safe_mean(wt1) / safe_mean(wm1) + 2 * np.tan(safe_mean(metal_ang1))
        work_coeff = safe_max(0.0, d_eq / 2 - 1) * safe_max(0.0, swirl)

        return dht_recirc1 - work_coeff * u**2


# - - - - - - - - - - - - - - - - - - - -
