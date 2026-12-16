"""
Compressor loss models for centrifugal impellers.

Covers incidence, blade loading, clearance, recirculation, leakage,
friction and mixing.
"""

import numpy as np

from adet.equations.base_equation import (
    EquationBase,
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
from adet.variables import NodeVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)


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


# ==================================================================
# Blade loading: diffusion factor formulations
# ==================================================================
# All forms share the structure of Coppage et al. (1956),
#
#     D = 1 - w_2 / w_1t + k q / (N [Z / pi (1 - r_1t / r_2) + 2 r_1t / r_2]),
#     dh_bl = 0.05 D^2 u_2^2,
#
# and differ in the velocity ratio N that normalises the loading term and in
# the head q:
#
#     class                       N            q                     source
#     BladeLoadingCoppage         w_1t / u_2   Euler head            Coppage 1956
#     BladeLoadingJansen          w_1t / w_2   Euler head            Jansen 1967
#     BladeLoadingGalvasTMX2594   w_2 / w_1t   aerodynamic head      Galvas 1972a
#     BladeLoadingGalvasTND6729   w_1t / u_2   Euler head            Galvas 1972b
#                                 (w_2 / w_1t = 0.7 in the first term)
#     BladeLoadingGalvasTND7487   w_1t / u_2   aerodynamic head      Galvas 1973
#
# Galvas 1972a: NASA TM X-2594; 1972b: NASA TN D-6729; 1973: NASA TN D-7487
#
# For a backswept impeller w_2 < u_2, so the loading term of Jansen is the
# smallest and that of Galvas (TM X-2594) the largest. k: BlLoadingCoeff (0.75
# in all sources; 0.6 with splitters in Galvas, TN D-7487).
#
# Common notation, sources -> adet:
# - w_1t (w_i, W_s1, W_1T) -> W_tip at the inlet, relative velocity at the tip
# - w_2 (W_2)              -> W_mag at the outlet
# - u_2 (U_2)              -> BladeSpeed at the outlet
# - r_1t / r_2 (d_i / D)   -> Rtip at the inlet / Rmid at the outlet
# - Z                      -> NumBladesEff
# - Euler head             -> (U_2 V_t2 - U_1 V_t1) / U_2^2, from the velocity
#                             triangles


def _loading_geometry(n_bl_eff1, rtip0, rmid1):
    """Z / pi (1 - r_1t / r_2) + 2 r_1t / r_2"""
    r_ratio = rtip0 / rmid1
    return n_bl_eff1 / np.pi * (1 - r_ratio) + 2 * r_ratio


def coppage_diffusion_factor(w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, coeff):
    """
    Coppage et al. (1956), WADC TR 55-257, p. 15: diffusion factor of a
    centrifugal impeller with uniformly loaded blades,

        D = 1 - w_2 / w_i + 0.75 q_TH / ((w_i / u_2) [Z / pi (1 - d_i / D) + 2 d_i / D])

    q_TH = H_TH / (u_2^2 / g), the Euler head (Eq. (2.15a)); loading term
    normalised by w_i / u_2. `work`: the specific work of q (q = work / u_2^2),
    `coeff`: the 0.75 of the derivation
    """
    return (
        1
        - w1 / w_tip0
        + coeff
        * (work / u1**2)
        / ((w_tip0 / u1) * _loading_geometry(n_bl_eff1, rtip0, rmid1))
    )


def jansen_diffusion_factor(w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, coeff):
    """
    Jansen (1967), Proc. IMechE Internal Aerodynamics, p. 140, Eq. (12.27):

        D = 1.0 - W_2 / W_s1
            + 0.75 Dq_th W_2 / ([Z / pi (1 - r_s1 / r_2) + 2 r_s1 / r_2] W_s1)

    Dq_th = Dh_th / u_2^2, the theoretical (Euler) head; loading term normalised
    by W_s1 / W_2
    """
    return (
        1
        - w1 / w_tip0
        + coeff
        * (work / u1**2)
        / ((w_tip0 / w1) * _loading_geometry(n_bl_eff1, rtip0, rmid1))
    )


def galvas_diffusion_factor(w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, coeff):
    """
    Galvas (1972), NASA TM X-2594, Eq. (B76):

        D_f = 1 - W_2 / W_1T
              + 0.75 q_th / ((W_2 / W_1T) [Z / pi (1 - D_1T / D_2) + 2 D_1T / D_2])

    q_th = Dh_aero / u_2^2, Eq. (B75); loading term normalised by W_2 / W_1T
    """
    return (
        1
        - w1 / w_tip0
        + coeff
        * (work / u1**2)
        / ((w1 / w_tip0) * _loading_geometry(n_bl_eff1, rtip0, rmid1))
    )


def galvas_tnd6729_diffusion_factor(w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, coeff):
    """
    Galvas (1972), NASA TN D-6729, Eq. (B28): diffusion factor of Coppage et
    al. (1956) "for W_2 / W_1T = 0.7",

        D_f = 0.3 + 0.75 q_th / ((W_1T / u_2) [Z / pi (1 - D_1T / D_2) + 2 D_1T / D_2])

    q_th the Euler head, Eq. (B29)
    """
    return (
        1
        - 0.7
        + coeff
        * (work / u1**2)
        / ((w_tip0 / u1) * _loading_geometry(n_bl_eff1, rtip0, rmid1))
    )


class BladeLoadingCoppage(LossModel):
    """
    Coppage et al. (1956) - Study of Supersonic Radial Compressors for
    Refrigeration and Pressurization Systems, WADC TR 55-257, Eq. (2.34):

        dh_DBL = 0.050 D^2 u_2^2

    D: diffusion factor of p. 15 (coppage_diffusion_factor), loading term
    normalised by w_i / u_2, q_TH the Euler head. The 0.050 is "based on
    AiResearch experience"; the loss expressions "can only be regarded as
    hypotheses" (Section 2.4). Notation: see the blade loading section above;
    0.75 -> BlLoadingCoeff.

    Two-node equation across the impeller, e.g. `BladeLoadingCoppage(): (0, 1)`.
    """

    def residual(
        self,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        bl_coeff1: n1.oth.BlLoadingCoeff.Hint,
        dht_load1: n1.loss.Dht_loading.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler work
        diff_fact = coppage_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, bl_coeff1
        )

        return dht_load1 - 0.05 * (diff_fact * u1) ** 2


class BladeLoadingJansen(LossModel):
    """
    Jansen (1967) - A method for calculating the flow in a centrifugal impeller
    when entropy gradients are present, Proc. IMechE Internal Aerodynamics,
    p. 140, Eqs. (12.27) and (12.28):

        Dq_bl = 0.05 D^2, i.e. dh_bl = 0.05 D^2 u_2^2

    D: jansen_diffusion_factor, loading term normalised by W_s1 / W_2, Dq_th the
    theoretical (Euler) head. Jansen attributes the extension of Lieblein's
    diffusion factor to centrifugal impellers to Dallenbach (his ref. 7,
    Dallenbach et al., WADC TR 55-257, 1956), the report of Coppage et al.
    (1956), whose diffusion factor (p. 15) normalises the loading term by the
    tip speed instead, w_i / u_2 (BladeLoadingCoppage). Notation: see the blade
    loading section above; 0.75 -> BlLoadingCoeff.

    Two-node equation across the impeller, e.g. `BladeLoadingJansen(): (0, 1)`.
    """

    def residual(
        self,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        bl_coeff1: n1.oth.BlLoadingCoeff.Hint,
        dht_load1: n1.loss.Dht_loading.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler work
        diff_fact = jansen_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, bl_coeff1
        )

        return dht_load1 - 0.05 * (diff_fact * u1) ** 2


class BladeLoadingGalvasTMX2594(LossModel):
    """
    Galvas (1972) - Fortran program for calculating total-efficiency -
    specific-speed characteristics of centrifugal compressors, NASA TM X-2594,
    Eqs. (B74) to (B77):

        dh_BL = 0.05 D_f^2 u_2^2

    D_f: galvas_diffusion_factor, loading term normalised by W_2 / W_1T (the
    reciprocal of Jansen (1967)), q_th = Dh_aero / u_2^2 with Dh_aero the
    aerodynamic work, Eq. (B74), i.e. the Euler work (Dh_act = Dh_aero + Dh_DF
    + Dh_RC, Eq. (B85)). Notation: see the blade loading section above; 0.75 ->
    BlLoadingCoeff.

    Two-node equation across the impeller, e.g. `BladeLoadingGalvasTMX2594(): (0, 1)`.
    """

    def residual(
        self,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        bl_coeff1: n1.oth.BlLoadingCoeff.Hint,
        dht_load1: n1.loss.Dht_loading.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler (aerodynamic) work
        diff_fact = galvas_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, bl_coeff1
        )

        return dht_load1 - 0.05 * (diff_fact * u1) ** 2


class BladeLoadingGalvasTND6729(LossModel):
    """
    Galvas (1972) - Analytical correlation of centrifugal compressor design
    geometry for maximum efficiency with specific speed, NASA TN D-6729,
    Eqs. (B27) and (B28):

        dh_BL = 0.05 D_f^2 u_2^2,
        D_f = 1 - 0.7 + K q / ((W_1t / u_2) [Z / pi (1 - D_1t / D_2) + 2 D_1t / D_2])

    p. 27, "as suggested by" Coppage et al. (1956) (ref. 6): diffusion factor of
    Coppage (loading term normalised by W_1T / u_2) "for W_2 / W_1T = 0.7",
    i.e. D_f = 0.3 + ... (galvas_tnd6729_diffusion_factor); q_th = (u_2 V_u2 -
    u_1MF V_u1MF) / u_2^2, Eq. (B29), the Euler head with the rms inlet wheel
    speed (called "dimensionless actual head" in the text); 0.75 ->
    BlLoadingCoeff. Notation: see the blade loading section above.

    Two-node equation across the impeller, e.g. `BladeLoadingGalvasTND6729(): (0, 1)`.
    """

    def residual(
        self,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        bl_coeff1: n1.oth.BlLoadingCoeff.Hint,
        dht_load1: n1.loss.Dht_loading.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler work
        diff_fact = galvas_tnd6729_diffusion_factor(
            w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, bl_coeff1
        )

        return dht_load1 - 0.05 * (diff_fact * u1) ** 2


class BladeLoadingGalvasTND7487(LossModel):
    """
    Galvas (1973) - Fortran program for predicting off-design performance of
    centrifugal compressors, NASA TN D-7487, Eqs. (B58) and (B59):

        dh_BL = 0.05 D_f^2 u_2^2,
        D_f = 1 - W_2 / W_1t
              + K q / ((W_1t / u_2) [Z / pi (1 - D_1t / D_2) + 2 D_1t / D_2])

    pp. 48-49, loss "given by" Coppage et al. (1956) (ref. 5): diffusion factor
    of Coppage (loading term normalised by W_1T / u_3) with q_aero = Dh_aero /
    u_3^2, Eqs. (B60) and (B61), "dimensionless actual head", where Dh_aero =
    C_p T'_0 (T'_3 / T'_0 - 1) is the aerodynamic work from the exit velocity
    triangle and the rothalpy (Eqs. (B52) to (B57)), i.e. the Euler work
    (Dh_id = Dh_aero - Dh_IGV - Dh_INC - Dh_SF - Dh_BL, Eq. (B68)). The loss is
    then the same as BladeLoadingCoppage; K_BL = 0.75 for conventional
    impellers, 0.6 for impellers with splitters (to compensate for the changing
    solidity near the exit) -> BlLoadingCoeff. Station 3 of the report is the
    impeller exit. Notation: see the blade loading section above.

    Two-node equation across the impeller, e.g. `BladeLoadingGalvasTND7487(): (0, 1)`.
    """

    def residual(
        self,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        bl_coeff1: n1.oth.BlLoadingCoeff.Hint,
        dht_load1: n1.loss.Dht_loading.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # aerodynamic (Euler) work, Dh_aero
        diff_fact = coppage_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, bl_coeff1
        )

        return dht_load1 - 0.05 * (diff_fact * u1) ** 2


class ClearanceJansen(LossModel):
    def residual(
        self,
        vm0: n0.kin.V_mer.Hint,
        vt1: n1.kin.V_tan.Hint,
        hgt1: n1.geo.Height.Hint,
        rhub0: n0.geo.Rhub.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rr1: n1.geo.RDistr.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        cl0: n0.geo.TipClearance.Hint,
        cl1: n1.geo.TipClearance.Hint,
        rho0: n0.stc.Density.Hint,
        rho1: n1.stc.Density.Hint,
        dht_cl1: n1.loss.Dht_clearance.Hint,
    ):
        clearance = (cl0 + cl1) / 2
        K = safe_abs((rtip0**2 - rhub0**2) / ((rr1 - rtip0) * (1 + rho1 / rho0)))
        abs_vt1 = safe_abs(vt1)

        return dht_cl1 - (
            0.6
            * clearance
            / hgt1
            * abs_vt1
            * ((4 * np.pi / (hgt1 * n_bl_eff1)) * K * abs_vt1 * vm0) ** 0.5
        )


class ClearanceBrasz(LossModel):
    def residual(
        self,
        rr1: n1.geo.RDistr.Hint,
        rhub0: n0.geo.Rhub.Hint,
        rtip0: n0.geo.Rtip.Hint,
        hgt1: n1.geo.Height.Hint,
        cl0: n0.geo.TipClearance.Hint,
        cl1: n1.geo.TipClearance.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        vt1: n1.kin.V_tan.Hint,
        vm0: n0.kin.V_mer.Hint,
        rho0: n0.stc.Density.Hint,
        rho1: n1.stc.Density.Hint,
        dht_cl1: n1.loss.Dht_clearance.Hint,
    ):
        clearance = (cl0 + cl1) / 2

        K = (rtip0**2 - rhub0**2) / ((rr1 - rtip0) * (1 + rho1 / rho0))
        abs_vt1 = safe_abs(vt1)

        return dht_cl1 - (
            0.6
            * clearance
            * abs_vt1
            / (hgt1 + clearance / 2)
            * np.sqrt(
                4 * np.pi * abs_vt1 * vm0 * K / ((hgt1 + clearance / 2) * n_bl_eff1)
            )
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
    def residual(
        self,
        w0: n0.kin.W_mag.Hint,
        beta0: n0.kin.FlowAngleRel.Hint,
        beta_opt0: n0.kin.BetaOpt.Hint,
        inc_coeff0: n0.oth.IncCoeff.Hint,
        dht_inc1: n1.loss.Dht_incidence.Hint,
    ):
        lost_angle = safe_abs(beta_opt0 - beta0)
        lost_wt = w0 * np.sin(lost_angle)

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


# ==================================================================
# Recirculation: formulations
# ==================================================================
# Parasitic loss of the fluid pushed back from the diffuser into the impeller
# and re-energised. All forms except Rodgers' combine the diffusion factor D of
# the blade loading loss (section above, same velocity ratio N and head q of
# the corresponding blade loading class) with a function of the exit flow angle
# alpha_2 (from the meridional direction):
#
#     Recirculation...  dh_rc / u_2^2                 N of D       source
#     Coppage           0.020 tan(alpha_2) D          w_1t / u_2   Coppage 1956
#     Jansen            0.02 sqrt(tan(alpha_2)) D^2   w_1t / w_2   Jansen 1967
#     Rodgers           0.0032 (u_2 / C_m1)^2         -            Rodgers 1961
#     GalvasTMX2594     0.02 sqrt(tan(alpha_2)) D^2   w_2 / w_1t   Galvas 1972a
#     GalvasTND6729     0.02 sqrt(tan(alpha_2)) D^2   w_1t / u_2   Galvas 1972b
#                       (w_2 / w_1t = 0.7 in the first term of D)
#     GalvasTND7487     0.02 sqrt(tan(alpha_2)) D^2   w_1t / u_2   Galvas 1973
#                       (D as in Coppage, Galvas 1973 Eq. (B59))
#     Oh                8e-5 sinh(3.5 alpha_2^3) D^2  w_1t / w_2   Oh et al. 1997
#
# Galvas 1972a: NASA TM X-2594; 1972b: NASA TN D-6729; 1973: NASA TN D-7487.
# Common notation: see the blade loading section; alpha_2 -> FlowAngleAbs at
# the impeller outlet; the 0.75 of D -> RecircDiffCoeff, separate from the
# BlLoadingCoeff of the blade loading classes so that each loss can be
# calibrated on its own.


class RecirculationCoppage(LossModel):
    """
    Coppage et al. (1956) - Study of Supersonic Radial Compressors for
    Refrigeration and Pressurization Systems, WADC TR 55-257, Eq. (2.36):

            Dq_RC = 0.020 tan(alpha_2) D, i.e. dh_rc = 0.020 tan(alpha_2) D u_2^2

    tan(alpha_2): no loss for a radial discharge, infinite loss at zero
    through-flow (Section 2.4.5); "tentative expression" (p. 16), the loss
    expressions "can only be regarded as hypotheses" (Section 2.4).

    D: the diffusion factor of the blade loading loss, p. 15
    (coppage_diffusion_factor), to the first power. Notation: see the
    recirculation section above.

    Two-node equation across the impeller, e.g. `RecirculationCoppage(): (0, 1)`.
    """

    def residual(
        self,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        alpha: n1.kin.FlowAngleAbs.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        rc_coeff1: n1.oth.RecircDiffCoeff.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler work
        diff_fact = coppage_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, rc_coeff1
        )
        dht = 0.020 * np.tan(alpha) * diff_fact * u1**2

        return dht_recirc1 - safe_mean(dht)


class RecirculationJansen(LossModel):
    """
    Jansen (1967) - A method for calculating the flow in a centrifugal impeller
    when entropy gradients are present, Proc. IMechE Internal Aerodynamics,
    p. 134 (relation attributed to Dallenbach):

        Dq = 0.02 [1.0 - W_2 / W_s1
                   + 0.75 Dq_th W_2 / ((Z / pi (1 - r_s1 / r_2) + 2 r_s1 / r_2) W_s1)]^2
             sqrt(tan(alpha_2)),
        i.e. dh_rc = 0.02 sqrt(tan(alpha_2)) D^2 u_2^2

    D: jansen_diffusion_factor (Eq. (12.27)). Jansen's source, his ref. 7
    (Dallenbach et al., WADC TR 55-257, 1956), is the report of Coppage et al.
    (1956), whose Eq. (2.36) reads 0.020 tan(alpha_2) D with D normalised by
    w_i / u_2 (RecirculationCoppage). Notation: see the recirculation section
    above.

    Two-node equation across the impeller, e.g. `RecirculationJansen(): (0, 1)`.
    """

    def residual(
        self,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        alpha: n1.kin.FlowAngleAbs.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        rc_coeff1: n1.oth.RecircDiffCoeff.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler work
        diff_fact = jansen_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, rc_coeff1
        )
        dht = 0.02 * np.sqrt(np.tan(alpha)) * (diff_fact * u1) ** 2

        return dht_recirc1 - safe_mean(dht)


class RecirculationRodgers(LossModel):
    """
    Rodgers (1961) - Influence of impeller and diffuser characteristics and
    matching on radial compressor performance, SAE Technical Progress Series 3,
    as quoted by Jansen (1967), p. 134 (shrubbing or recirculation loss):

        Dq = dh / u_2^2 = 0.0032 (u_2 / C_m1)^2

    C_m1: meridional velocity at the impeller inlet. Rodgers' paper is not in
    the papers folder. Notation: u_2 -> BladeSpeed at the outlet, C_m1 -> V_mer
    at the inlet.

    Two-node equation across the impeller, e.g. `RecirculationRodgers(): (0, 1)`.
    """

    def residual(
        self,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        vm0: n0.kin.V_mer.Hint,
    ):
        dht = 0.0032 * (u1 / vm0) ** 2 * u1**2

        return dht_recirc1 - safe_mean(dht)


class RecirculationGalvasTMX2594(LossModel):
    """
    Galvas (1972) - Fortran program for calculating total-efficiency -
    specific-speed characteristics of centrifugal compressors, NASA TM X-2594,
    Eq. (B78):

        dh_RC = 0.02 D_f^2 u_2^2 sqrt(tan(alpha_2))

    D_f: galvas_diffusion_factor, Eq. (B76), loading term normalised by
    W_2 / W_1T, q_th = Dh_aero / u_2^2 the Euler work. Notation: see the
    recirculation section above.

    Two-node equation across the impeller, e.g. `RecirculationGalvasTMX2594(): (0, 1)`.
    """

    def residual(
        self,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        alpha: n1.kin.FlowAngleAbs.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        rc_coeff1: n1.oth.RecircDiffCoeff.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler (aerodynamic) work
        diff_fact = galvas_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, rc_coeff1
        )
        dht = 0.02 * (diff_fact * u1) ** 2 * np.sqrt(np.tan(alpha))

        return dht_recirc1 - safe_mean(dht)


class RecirculationGalvasTND6729(LossModel):
    """
    Galvas (1972) - Analytical correlation of centrifugal compressor design
    geometry for maximum efficiency with specific speed, NASA TN D-6729,
    Eq. (B34):

        dh_RC = 0.02 sqrt(tan(alpha_2)) D_f^2 u_2^2

    p. 28, loss "a function of the exit absolute gas angle and impeller
    diffusion factor (ref. 6)", ref. 6 = Coppage et al. (1956). D_f: the
    diffusion factor of the blade loading loss, Eq. (B28)
    (galvas_tnd6729_diffusion_factor, W_2 / W_1T = 0.7, q_th the Euler head);
    0.75 -> RecircDiffCoeff. Notation: see the recirculation section above.

    Two-node equation across the impeller, e.g. `RecirculationGalvasTND6729(): (0, 1)`.
    """

    def residual(
        self,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        alpha: n1.kin.FlowAngleAbs.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        rc_coeff1: n1.oth.RecircDiffCoeff.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler work
        diff_fact = galvas_tnd6729_diffusion_factor(
            w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, rc_coeff1
        )
        dht = 0.02 * np.sqrt(np.tan(alpha)) * (diff_fact * u1) ** 2

        return dht_recirc1 - safe_mean(dht)


class RecirculationGalvasTND7487(LossModel):
    """
    Galvas (1973) - Fortran program for predicting off-design performance of
    centrifugal compressors, NASA TN D-7487, p. 51, Eq. (B73), "the following
    modified form of the equation of reference 5" (Coppage et al. (1956)):

        dh_RC = 0.02 sqrt(tan(alpha_3)) D_f^2 u_3^2

    D_f: the diffusion factor of the blade loading loss, Eq. (B59)
    (coppage_diffusion_factor, loading term normalised by W_1T / u_3, q_aero the
    aerodynamic (Euler) head, see BladeLoadingGalvasTND7487); 0.75 ->
    RecircDiffCoeff. Station 3 of the report is the impeller exit. Notation:
    see the recirculation section above.

    Two-node equation across the impeller, e.g. `RecirculationGalvasTND7487(): (0, 1)`.
    """

    def residual(
        self,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        alpha: n1.kin.FlowAngleAbs.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        rc_coeff1: n1.oth.RecircDiffCoeff.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # aerodynamic (Euler) work, Dh_aero
        diff_fact = coppage_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, rc_coeff1
        )
        dht = 0.02 * np.sqrt(np.tan(alpha)) * (diff_fact * u1) ** 2

        return dht_recirc1 - safe_mean(dht)


class RecirculationOh(LossModel):
    """
    Oh, Yoon and Chung (1997) - An Optimum Set of Loss Models for Performance
    Prediction of Centrifugal Compressors, Table 5 (set E-3) and Table 6.

    A hyperbolic function of the exit flow angle, so that the loss lies between
    those of Coppage et al. (1956) and Aungier at low flow (Fig. 6):

        dh_rc = 8e-5 sinh(3.5 alpha_2^3) D_f^2 U_2^2

        D_f = 1 - W_2 / W_1t + 0.75 (dh_Euler / U_2^2)
              / ((W_1t / W_2) [(Z / pi)(1 - D_1t / D_2) + 2 D_1t / D_2])

    D_f as printed in Table 5: loading term normalised by W_1t / W_2, the
    diffusion factor of Jansen (1967), Eq. (12.27) (jansen_diffusion_factor);
    alpha_2 in rad, dh_Euler the Euler work. Notation: see the recirculation
    section above.

    Two-node equation across the impeller, e.g. `RecirculationOh(): (0, 1)`.
    """

    def residual(
        self,
        w_tip0: n0.kin.W_tip.Hint,
        w1: n1.kin.W_mag.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rmid1: n1.geo.Rmid.Hint,
        alpha1: n1.kin.FlowAngleAbs.Hint,
        rc_coeff1: n1.oth.RecircDiffCoeff.Hint,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler work
        diff_fact = jansen_diffusion_factor(
            w1, w_tip0, work, u1, n_bl_eff1, rtip0, rmid1, rc_coeff1
        )
        dht = 8e-5 * np.sinh(3.5 * alpha1**3) * (diff_fact * u1) ** 2

        return dht_recirc1 - safe_mean(dht)


class LeakageAungier(LossModel):
    """
    Aungier (2000) - Centrifugal Compressors: A Strategy for Aerodynamic Design
    and Analysis, Chapter 4, Eqs. (4-17) to (4-19) and (4-40): tip leakage work
    of open impellers, a parasitic (external) loss. The flow through the blade
    tip clearance gap is driven by the pressure difference across the blades;
    half of it is re-entrained into the blade passage and re-energised by the
    impeller (an empirical assumption of Aungier, 1993, 1995). Not a seal
    leakage: the eye-seal leakage of covered impellers, Eqs. (4-33) to (4-39),
    is a different model. The total-pressure loss of the same clearance flow is
    the (internal) clearance loss, e.g. ClearanceJansen or ClearanceBrasz.

        dp_CL = m (r_2 C_u2 - r_1 C_u1) / (z r b L),  r = (r_1 + r_2) / 2,
                                                       b = (b_1 + b_2) / 2
        U_CL  = 0.816 sqrt(2 dp_CL / rho_2)
        m_CL  = rho_2 z s L U_CL
        dh_L  = I_L U_2^2 = m_CL U_CL U_2 / (2 m)

    0.816 = 1 / sqrt(1.5): abrupt contraction into the gap and abrupt expansion
    out of it. Notation, Aungier -> adet:
    - z          -> NumBladesEff, the effective number of blades (Aungier,
                    Eq. (4-11): Z_FB + Z_SB L_SB / L_FB; adet: Nbl + 0.75 Nspl,
                    i.e. L_SB / L_FB = 0.75)
    - L          -> blade mean streamline meridional length, estimated as the
                    meridional part of the flow length of Jansen (1967),
                    pi / 8 [2 r_2 - (r_1t + r_1h) - b_2 + 2 L_z] (L_z = MerChord)
    - r_1, C_u1  -> RDistr and V_tan at the inlet (mean stream surface)
    - r_2, C_u2  -> RDistr and V_tan at the outlet
    - b_1, b_2   -> Height at the inlet and outlet
    - s          -> TipClearance, mean of inlet and outlet
    - rho_2, U_2 -> Density and BladeSpeed at the outlet
    - m          -> StreamMassFlow (dh_L does not depend on the mass flow used,
                    as long as the same one enters dp_CL and dh_L)

    Two-node equation across the impeller, e.g. `LeakageAungier(): (0, 1)`.
    """

    def residual(
        self,
        rr0: n0.geo.RDistr.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rhub0: n0.geo.Rhub.Hint,
        rr1: n1.geo.RDistr.Hint,
        hgt0: n0.geo.Height.Hint,
        hgt1: n1.geo.Height.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        vt1: n1.kin.V_tan.Hint,
        vt0: n0.kin.V_tan.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        mf0: n0.oth.StreamMassFlow.Hint,
        rho1: n1.stc.Density.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        cl0: n0.geo.TipClearance.Hint,
        cl1: n1.geo.TipClearance.Hint,
        dht_leak1: n1.loss.Dht_leakage.Hint,
    ):
        clearance = (cl0 + cl1) / 2
        # Blade mean streamline meridional length (meridional part of Jansen's L_B)
        mer_len = np.pi / 8 * (2 * rr1 - (rtip0 + rhub0) - hgt1 + 2 * mer_chord1)

        r_mean = (rr0 + rr1) / 2
        b_mean = (hgt0 + hgt1) / 2
        dp_cl = (mf0 * (rr1 * vt1 - rr0 * vt0)) / (
            n_bl_eff1 * r_mean * b_mean * mer_len
        )
        u_cl = 0.816 * (2 * dp_cl / rho1) ** 0.5
        m_cl = rho1 * n_bl_eff1 * clearance * mer_len * u_cl
        return dht_leak1 - m_cl * u_cl * u1 / (2 * mf0)


class LeakageLostWork(LossModel):
    def residual(
        self,
        work_loss_coeff: n1.oth.WorkLossCoeff.Hint,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        cl0: n0.geo.TipClearance.Hint,
        cl1: n1.geo.TipClearance.Hint,
        hgt1: n1.geo.Height.Hint,
        dht_lost1: n1.loss.Dht_lost.Hint,
    ):
        work = u1 * vt1 - u0 * vt0  # Euler work
        clearance = (cl0 + cl1) / 2

        dht_leakage_lost = work_loss_coeff * work * clearance / hgt1

        return dht_lost1 - dht_leakage_lost


class SkinFrictionJansen(LossModel):
    """
    Jansen (1967) - A method for calculating the flow in a centrifugal impeller
    when entropy gradients are present, Proc. IMechE Internal Aerodynamics,
    p. 140, Eq. (12.25), mass-averaged impeller skin-friction loss:

        dh_sf = 2 c_f (L_B / d_HB) W^2,    W = (2 W_2 + W_s1 - W_h1) / 4

    - W: mean relative velocity, as printed (minus sign on W_h1)
    - L_B, d_HB: flow length and average hydraulic diameter of a blade passage,
        HydLen and HydDiam (HydraulicQuantities)
    - c_f = 0.006 (CF): "for most cases an average value for c_f of 0.006 will
        result in a good correlation with experimental data" (the passage is
        curved; Eq. (12.26), the smooth-pipe value, is lower)

    Notation, Jansen -> adet: W_2 -> W_mag at the outlet, W_s1 / W_h1 -> W_tip /
    W_hub at the inlet.

    Two-node equation across the impeller, e.g. `SkinFrictionJansen(): (0, 1)`.
    """

    CF = 0.006  # Jansen (1967), p. 140

    def residual(
        self,
        hyd_len1: n1.geo.HydLen.Hint,
        hyd_diam1: n1.geo.HydDiam.Hint,
        w1: n1.kin.W_mag.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        w_hub0: n0.kin.W_hub.Hint,
        dht_skin1: n1.loss.Dht_skin.Hint,
    ):
        w_mean = (2 * w1 + w_tip0 - w_hub0) / 4

        return dht_skin1 - 2 * self.CF * (hyd_len1 / hyd_diam1) * w_mean**2


class AungierChoking(LossModel):
    def residual(
        self,
        area_chk: n0.geo.ChokeArea.Hint,
        area_thr: n0.geo.ThroatArea.Hint,
        Dht_chk: n1.loss.Dht_choking.Hint,
        w0: n0.kin.W_mag.Hint,
    ):
        X = 11 - 10 * area_thr / area_chk
        loss = safe_max(
            0.0,
            0.5 * (0.05 * X + X**7),
        )

        return Dht_chk - w0**2 * loss
