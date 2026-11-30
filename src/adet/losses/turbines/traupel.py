"""
Traupel loss model for axial turbine blade rows.

The model follows the lecture slides 85-92 (TU Delft AE4206, Lecture 5, based on
W. Traupel, *Thermische Turbomaschinen*). All loss coefficients are defined
with respect to the *ideal kinetic energy* of the row,

.. math::

    \\zeta_S = \\frac{v_{1,is}^2 - v_1^2}{v_{1,is}^2}, \\qquad
    \\zeta_R = \\frac{w_{2,is}^2 - w_2^2}{w_{2,is}^2}

and are built from the following contributions

.. math::

    \\zeta_{2D} &= \\zeta_{p0}\\,\\chi_{Re}\\,\\chi_{M} + \\zeta_{TE} + \\zeta_{SW} \\\\
    \\zeta_{3D} &= \\frac{\\zeta_{2D}}{\\zeta_{2D,0}}\\,F\\,\\frac{s}{h} + \\zeta_{ANS} \\\\
    \\zeta_{\\epsilon} &= \\frac{\\Delta h}{h}(\\zeta_{2D} + \\zeta_{3D})\\,F_z \\\\
    \\zeta_{net} &= \\zeta_{2D} + \\zeta_{3D} + \\zeta_{\\epsilon}

The charts (:math:`\\zeta_{p0}`, :math:`\\epsilon`, :math:`\\chi_{Re}`, :math:`\\chi_M`,
:math:`F`, :math:`F_z` and :math:`(c/t)_{opt}`) come from
:mod:`adet.losses.turbines.traupel_charts`.

Frames and angles
-----------------
Every class is written in the *relative* frame of the row, which is the absolute
frame for a stator (``W = V`` when ``U = 0``). Hence the same classes serve
stators and rotors. The charts use Traupel's angles, measured from the
circumferential direction: with the signed flow angles :math:`\\beta` of the
network (measured from the meridional direction) and the turning direction
:math:`\\sigma = \\mathrm{sign}(\\beta_1 - \\beta_0)`,

.. math::

    \\alpha_0 = 90^\\circ + \\sigma \\beta_0, \\qquad
    \\alpha_1 = 90^\\circ - \\sigma \\beta_1, \\qquad
    \\Delta\\alpha = 180^\\circ - \\alpha_0 - \\alpha_1 = |\\beta_1 - \\beta_0|

Conversion to entropy
---------------------
:class:`TraupelEntropyLoss` turns :math:`\\zeta_{net}` into the static entropy
rise of the row, the loss variable the network is closed with: the exit enthalpy
at the exit static pressure is :math:`h_1 = h_{1,is} + \\zeta_{net}\\,w_{is}^2/2`
and :math:`s_1 = s(h_1, p_1)`. The entropy rise is split among the ``Ds_*`` loss
variables proportionally to the individual coefficients.

Interpretation of the lecture's formulas
----------------------------------------
Terms for which the lecture gives no formula or chart are taken from the book
(W. Traupel, *Thermische Turbomaschinen*, Vol. 1, section 8.4,
``pdfs/Traupel_ThermischeTurbomaschinen.pdf``, pp. 404-417):

- :math:`\\zeta_{TE} = \\zeta_h + \\zeta_C`, eqs. 8.4(7)-(9). With
  :math:`\\Delta_a = d_{te}/(t\\sin\\alpha_1)`, the base-pressure loss is read from
  the nomogram of Abb. 8.4.5, :math:`\\zeta_h = 0.28\\,\\Delta_a\\,
  Y(\\Delta_a/(\\chi_M\\chi_R\\zeta_{p0}))` (chart ``zeta_h``), blended out
  elliptically between :math:`Re = 1.5\\cdot10^5` and :math:`8\\cdot10^4`, and the
  Carnot (sudden expansion) loss is
  :math:`\\zeta_C = (\\Delta_a\\sin\\alpha_1/(1-\\Delta_a))^2`. Note: the
  :math:`\\epsilon` chart of the lecture (``eps_te``) is Traupel's mean *glide
  ratio* (Gleitzahl), not a trailing-edge loss; it is no longer used.
- :math:`\\zeta_{2D,0} = \\zeta_{p0}` and :math:`F\\,s/h` = :math:`F\\,t/l`:
  confirmed by the book's eq. 8.4(11),
  :math:`\\zeta_{rest} = (\\zeta_p/\\zeta_{p0})\\,F\\,t/l + \\zeta_a`.
- :math:`\\zeta_{ANS}`: the book's :math:`\\zeta_a` is the axial-gap
  correction, eq. 8.4(13), :math:`\\zeta_a = 0.04\\,\\delta_a/(l\\sin\\alpha_1)`
  (:class:`TraupelThreeDLossAxialGap`, gap ``n1.geo.AxialGap``); the endwall
  friction is already part of :math:`F\\,t/l`. The default
  (:class:`TraupelThreeDLoss`) keeps the endwall boundary-layer dissipation with
  ``n1.oth.CdProfile`` (an assumption).
- :math:`\\zeta_{SW}`: the book recommends :math:`\\chi_M = 1` up to exit Mach 1
  for flared annuli, plus a jet-deflection loss above (section 6.13, not
  modelled). The weak normal-shock estimate
  :math:`M_n = 1 + k_{sh}(M_1 - 1)` is kept (an assumption).
- Tip clearance (unshrouded blades), eqs. 8.4(19)-(20), Abb. 8.4.16:
  :class:`TraupelTipClearanceLoss`.
"""

from typing import Literal

import casadi as cs
import CoolProp as cp
import numpy as np

from adet.equations.base_equation import EquationBase, EquationConfig, LossApplier
from adet.equations.definitions import IsentropicProperties
from adet.equations.geometrical import OptNumBlades
from adet.equations.nondimensional import GammaPV
from adet.equations.utils import get_midspan_idx, safe_max
from adet.losses.base_loss import LossModel
from adet.variables import NodeVariables, ThermoVariables
from adet.varspec import VarSpec

n0 = NodeVariables(0)
n1 = NodeVariables(1)
thrm = ThermoVariables()

DEG = 180.0 / np.pi
"""Radian to degree factor (``np.degrees`` is not CasADi aware)."""

TE_BASE_PRESSURE_FACTOR = 0.28
"""zeta_h = factor * Delta_a * Y, slope of the Delta_a rays of the book nomogram
(Abb. 8.4.5)"""

RE_TE_FULL = 1.5e5
RE_TE_ZERO = 8e4
"""Reynolds range of the elliptic onset of the base-pressure loss (book p. 409)"""

AXIAL_GAP_COEFF = 0.04
"""Coefficient of the axial-gap loss, book eq. 8.4(13) (Roeder)"""

SHOCK_NORMAL_FRACTION = 0.5
"""Fraction of the exit Mach excess (M1 - 1) seen as a normal shock"""

_DIMLESS = 'dimensionless'
_ENTROPY_UNIT = 'J / kg / K'

_charts: dict[str, cs.Function] = {}


def _get_chart(name: str) -> cs.Function:
    """CasADi function of a Traupel chart, cached"""
    if name not in _charts:
        from adet.losses.turbines import traupel_charts

        _charts[name] = traupel_charts.chart(name)
    return _charts[name]


def _as_cs(x):
    return x if isinstance(x, (cs.MX, cs.DM, cs.SX)) else cs.DM(x)


def chart_eval(name: str, *args):
    """
    Differentiable, span-wise evaluation of a Traupel chart.

    The arguments can be scalars or column vectors of the same length (the
    scalars are broadcast), and the result is a column vector.
    """
    fn = _get_chart(name)
    args = [_as_cs(a) for a in args]
    num = max(a.numel() for a in args)
    cols = [cs.repmat(a, num, 1) if a.numel() == 1 and num > 1 else a for a in args]

    if fn.n_in() == 1:
        # A single input vector [x1; x2; ...]
        out = fn.map(num)(cs.horzcat(*cols).T)
    else:
        out = fn.map(num)(*[c.T for c in cols])
    return out.T


def traupel_angles(beta0, beta1):
    """
    Traupel's inlet and outlet angles [deg] (from the circumferential
    direction) of a row with signed relative flow angles ``beta`` [rad]
    (from the meridional direction).

    Returns
    -------
    tuple
        ``(alpha_in, alpha_out, delta)`` in degrees, with ``delta`` the flow
        turning :math:`180 - \\alpha_{in} - \\alpha_{out}`
    """
    beta0, beta1 = _as_cs(beta0), _as_cs(beta1)
    sigma = cs.if_else(beta1 - beta0 >= 0, 1.0, -1.0)
    alpha_in = 90.0 + sigma * beta0 * DEG
    alpha_out = 90.0 - sigma * beta1 * DEG
    return alpha_in, alpha_out, 180.0 - alpha_in - alpha_out


class TraupelProfileLoss(LossModel):
    """
    Two-dimensional Traupel losses (slides 87-89)

    .. math::

        \\zeta_{2D} = \\zeta_{p0}\\,\\chi_{Re}\\,\\chi_{M} + \\zeta_{TE} + \\zeta_{SW}

    Equations (explicit definitions of the variables ``ZetaP0``, ``ChiRe``,
    ``ChiMach``, ``ZetaProfile``, ``ZetaTE``, ``ZetaShock`` and ``Zeta2D``):

    - :math:`\\zeta_{p0}(\\alpha_0, \\alpha_1)`: basic profile loss chart
    - :math:`\\chi_{Re}(Re, \\epsilon/l)` with :math:`Re = \\rho_1 w_1 c/\\mu_1` and the
      absolute roughness ``n1.geo.AbsRoughness``
    - :math:`\\chi_{M}(M_1)` with the exit Mach :math:`M_1 = w_1/a_1` and the curve
      variant ``mach_variant`` of the chart (0 = "a", 1 = "b")
    - :math:`\\zeta_{TE}` and :math:`\\zeta_{SW}` as described in the module docs

    Parameters
    ----------
    mach_variant : int
        Curve of the Mach correction chart, 0 for "a" and 1 for "b"
    shock_fraction : float
        Fraction of the exit Mach excess seen as a normal shock
    include_shock : bool
        Include the trailing-edge shock term :math:`\\zeta_{SW}`

    Notes
    -----
    Required boundary conditions of the row: ``n1.geo.AbsRoughness``,
    ``n1.geo.BldThick`` (trailing-edge thickness, zero by default in
    :class:`~adet.components.blade_row.BladeRow`). The shock term needs the
    ``GammaPV`` equation at node 1.
    """

    config = EquationConfig(manual_units=(_DIMLESS,) * 7)

    def __init__(
        self,
        mach_variant: int = 0,
        shock_fraction: float = SHOCK_NORMAL_FRACTION,
        include_shock: bool = True,
        custom_scaling_factor: list[float] | None = None,
    ):
        super().__init__(custom_scaling_factor)
        self.mach_variant = mach_variant
        self.shock_fraction = shock_fraction
        self.include_shock = include_shock

    @staticmethod
    def trailing_edge_zeta(
        te_thick, pitch, alpha_out, zeta_p0, chi_re, chi_mach, reynolds
    ):
        """Base-pressure plus Carnot trailing-edge loss, book eqs. 8.4(7)-(9)"""
        sin_out = cs.sin(alpha_out / DEG)
        delta_a = cs.fmin(te_thick / (pitch * sin_out), 0.5)
        x_nomo = delta_a / cs.fmax(chi_re * chi_mach * zeta_p0, 1e-4)
        zeta_h = TE_BASE_PRESSURE_FACTOR * delta_a * chart_eval('zeta_h', x_nomo)
        blend = (RE_TE_FULL - cs.fmin(reynolds, RE_TE_FULL)) / (RE_TE_FULL - RE_TE_ZERO)
        f_re = cs.sqrt(cs.fmax(1.0 - blend**2, 1e-12))
        zeta_c = (delta_a * sin_out / (1.0 - delta_a)) ** 2
        return zeta_h * f_re + zeta_c

    def shock_zeta(self, mach1, gamma1):
        """Weak-shock entropy rise expressed as a kinetic energy loss"""
        mach_normal = 1.0 + self.shock_fraction * (mach1 - 1.0)
        excess = cs.fmax(mach_normal**2 - 1.0, 0.0)
        return 4.0 / (3.0 * (gamma1 + 1.0) ** 2) * excess**3 / mach1**2

    def residual(
        self,
        beta0: n0.kin.FlowAngleRel.Hint,
        beta1: n1.kin.FlowAngleRel.Hint,
        w1: n1.kin.W_mag.Hint,
        a1: n1.stc.SpeedSound.Hint,
        rho1: n1.stc.Density.Hint,
        mu1: n1.stc.Viscosity.Hint,
        gamma1: n1.oth.GammaPV.Hint,
        chord1: n1.geo.Chord.Hint,
        pitch1: n1.geo.Pitch.Hint,
        te_thick1: n1.geo.BldThick.Hint,
        rough1: n1.geo.AbsRoughness.Hint,
        zeta_p0: n1.oth.ZetaP0.Hint,
        chi_re: n1.oth.ChiRe.Hint,
        chi_mach: n1.oth.ChiMach.Hint,
        zeta_prof: n1.oth.ZetaProfile.Hint,
        zeta_te: n1.oth.ZetaTE.Hint,
        zeta_sw: n1.oth.ZetaShock.Hint,
        zeta_2d: n1.oth.Zeta2D.Hint,
    ):
        alpha_in, alpha_out, _ = traupel_angles(beta0, beta1)

        mach1 = w1 / a1
        # Floored: the chart takes log10(Re), which is not defined at Re <= 0
        reynolds = cs.fmax(rho1 * w1 * chord1 / mu1, 1e3)
        rough_by_chord = 1e3 * rough1 / chord1

        r1 = zeta_p0 - chart_eval('zeta_p0', alpha_in, alpha_out)
        r2 = chi_re - chart_eval('chi_re', reynolds, rough_by_chord)
        r3 = chi_mach - chart_eval('chi_m', mach1, self.mach_variant * (mach1**0))
        r4 = zeta_prof - zeta_p0 * chi_re * chi_mach

        r5 = zeta_te - self.trailing_edge_zeta(
            te_thick1, pitch1, alpha_out, zeta_p0, chi_re, chi_mach, reynolds
        )

        if self.include_shock:
            r6 = zeta_sw - self.shock_zeta(mach1, gamma1)
        else:
            r6 = zeta_sw

        r7 = zeta_2d - (zeta_prof + zeta_te + zeta_sw)

        return r1, r2, r3, r4, r5, r6, r7


class TraupelThreeDLoss(LossModel):
    """
    Three-dimensional Traupel losses: secondary, annulus and end-wall flare
    (slides 90-91)

    .. math::

        \\zeta_{sec} &= \\frac{\\zeta_{2D}}{\\zeta_{p0}}\\,F\\!\\left(\\Delta\\alpha,
        \\frac{w_0}{w_1}\\right)\\frac{s}{\\bar h} \\\\
        \\zeta_{ANS} &= 4\\,C_d\\left(\\frac{W_0 + W_1}{2 W_1}\\right)^3
        \\frac{b_{ax}}{\\bar h\\cos\\beta_1} \\\\
        \\zeta_{3D} &= \\zeta_{sec} + \\zeta_{ANS} \\\\
        \\zeta_{\\epsilon} &= \\frac{|\\Delta h|}{\\bar h}(\\zeta_{2D} + \\zeta_{3D})\\,
        F_z(|\\epsilon|)

    :math:`F` is the flow-turning chart of the lecture (curves of :math:`c_0/c_1`
    for a stator and :math:`w_1/w_2` for a rotor, i.e. :math:`W_0/W_1` for both
    in the relative frame). The annulus loss is the endwall dissipation of two
    walls of area :math:`s\\,b_{ax}` per passage with the dissipation
    coefficient :math:`C_d` (``n1.oth.CdProfile``). The flare angle
    :math:`\\epsilon` is ``n1.geo.FlareAngle`` (magnitude is used, so
    converging and diverging annuli are penalised alike).

    Notes
    -----
    Requires the variables of :class:`TraupelProfileLoss` (it must be applied
    to the same row).
    """

    config = EquationConfig(manual_units=(_DIMLESS,) * 4)

    def residual(
        self,
        beta0: n0.kin.FlowAngleRel.Hint,
        beta1: n1.kin.FlowAngleRel.Hint,
        w0: n0.kin.W_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        pitch1: n1.geo.Pitch.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        h0: n0.geo.Height.Hint,
        h1: n1.geo.Height.Hint,
        flare1: n1.geo.FlareAngle.Hint,
        cd1: n1.oth.CdProfile.Hint,
        zeta_p0: n1.oth.ZetaP0.Hint,
        zeta_2d: n1.oth.Zeta2D.Hint,
        zeta_sec: n1.oth.ZetaSecondary.Hint,
        zeta_ans: n1.oth.ZetaAnnulus.Hint,
        zeta_3d: n1.oth.Zeta3D.Hint,
        zeta_eps: n1.oth.ZetaFlare.Hint,
    ):
        return self._residuals(
            beta0,
            beta1,
            w0,
            w1,
            pitch1,
            h0,
            h1,
            flare1,
            zeta_p0,
            zeta_2d,
            zeta_sec,
            zeta_ans,
            zeta_3d,
            zeta_eps,
            lambda h_mean: self.annulus_zeta(w0, w1, beta1, mer_chord1, h_mean, cd1),
        )

    @staticmethod
    def annulus_zeta(w0, w1, beta1, mer_chord1, h_mean, cd1):
        """Endwall boundary-layer dissipation"""
        w_ratio = (w0 + w1) / (2 * w1)
        return 4 * cd1 * w_ratio**3 * mer_chord1 / (h_mean * cs.cos(beta1))

    @staticmethod
    def _residuals(
        beta0,
        beta1,
        w0,
        w1,
        pitch1,
        h0,
        h1,
        flare1,
        zeta_p0,
        zeta_2d,
        zeta_sec,
        zeta_ans,
        zeta_3d,
        zeta_eps,
        annulus,
    ):
        _, _, delta_alpha = traupel_angles(beta0, beta1)
        h_mean = (h0 + h1) / 2

        # Secondary losses
        flow_turning_f = chart_eval('f_sec', delta_alpha, w0 / w1)
        zeta_sec_model = (zeta_2d / zeta_p0) * flow_turning_f * pitch1 / h_mean
        r1 = zeta_sec - zeta_sec_model

        # Annulus (endwall boundary layer) losses
        zeta_ans_model = annulus(h_mean)
        r2 = zeta_ans - zeta_ans_model

        r3 = zeta_3d - (zeta_sec + zeta_ans)

        # Flare of the end walls
        flare_deg = cs.fabs(flare1) * DEG
        f_z = chart_eval('f_z', flare_deg)
        zeta_eps_model = cs.fabs(h1 - h0) / h_mean * (zeta_2d + zeta_3d) * f_z
        r4 = zeta_eps - zeta_eps_model

        return r1, r2, r3, r4


class TraupelThreeDLossAxialGap(TraupelThreeDLoss):
    """
    :class:`TraupelThreeDLoss` with the book's axial-gap correction in place
    of the endwall dissipation (Traupel, eq. 8.4(13), measurements of Roeder)

    .. math::

        \\zeta_a = \\frac{0.04\\,\\delta_a}{\\bar h\\,\\sin\\alpha_1}

    with :math:`\\delta_a` the axial gap to bridge downstream of the row
    (``n1.geo.AxialGap``) and :math:`\\sin\\alpha_1 = \\cos\\beta_1`. The
    endwall friction is already included in :math:`F\\,s/h` in the book.
    """

    def residual(
        self,
        beta0: n0.kin.FlowAngleRel.Hint,
        beta1: n1.kin.FlowAngleRel.Hint,
        w0: n0.kin.W_mag.Hint,
        w1: n1.kin.W_mag.Hint,
        pitch1: n1.geo.Pitch.Hint,
        h0: n0.geo.Height.Hint,
        h1: n1.geo.Height.Hint,
        flare1: n1.geo.FlareAngle.Hint,
        gap1: n1.geo.AxialGap.Hint,
        zeta_p0: n1.oth.ZetaP0.Hint,
        zeta_2d: n1.oth.Zeta2D.Hint,
        zeta_sec: n1.oth.ZetaSecondary.Hint,
        zeta_ans: n1.oth.ZetaAnnulus.Hint,
        zeta_3d: n1.oth.Zeta3D.Hint,
        zeta_eps: n1.oth.ZetaFlare.Hint,
    ):
        return self._residuals(
            beta0,
            beta1,
            w0,
            w1,
            pitch1,
            h0,
            h1,
            flare1,
            zeta_p0,
            zeta_2d,
            zeta_sec,
            zeta_ans,
            zeta_3d,
            zeta_eps,
            lambda h_mean: AXIAL_GAP_COEFF * gap1 / (h_mean * cs.cos(beta1)),
        )


class TraupelTipClearanceLoss(LossModel):
    """
    Tip-clearance loss of unshrouded (free-ending) blades, Traupel's book,
    eqs. 8.4(19)-(20) and Abb. 8.4.16

    .. math::

        \\zeta_{tip} = K_\\delta\\left(\\sin\\alpha_1, x,
        \\frac{|\\Delta W_u|}{W_m}\\right)
        \\frac{\\max(\\delta - 0.002\\,c,\\ 0)}{\\bar h}\\,\\frac{D_{gap}}{D_m},
        \\qquad x = \\frac{\\delta}{c} - 0.002

    :math:`\\delta` is ``n1.geo.TipClearance``, :math:`c` the chord,
    :math:`D_{gap}` the tip diameter for a rotor and the hub diameter for a
    stator (hub clearance), :math:`W_m` the mean meridional velocity. The chart
    is based on ETH multistage measurements with the stage velocity ratio
    within 0.7-1.3 times the optimum. Shrouded rows with labyrinths (eqs.
    8.4(24)-(27)) are not modelled. The coefficient is added to
    :math:`\\zeta_{net}` and its entropy share goes to ``Ds_leakage``.

    Parameters
    ----------
    gap_at : {'tip', 'hub'}
        Location of the clearance
    """

    config = EquationConfig(manual_units=(_DIMLESS,))

    def __init__(
        self,
        gap_at: Literal['tip', 'hub'] = 'tip',
        custom_scaling_factor: list[float] | None = None,
    ):
        super().__init__(custom_scaling_factor)
        if gap_at not in ('tip', 'hub'):
            raise ValueError(f"gap_at must be 'tip' or 'hub', got {gap_at!r}")
        self.gap_at = gap_at

    def residual(
        self,
        beta1: n1.kin.FlowAngleRel.Hint,
        wt0: n0.kin.W_tan.Hint,
        wt1: n1.kin.W_tan.Hint,
        wm0: n0.kin.W_mer.Hint,
        wm1: n1.kin.W_mer.Hint,
        chord1: n1.geo.Chord.Hint,
        h0: n0.geo.Height.Hint,
        h1: n1.geo.Height.Hint,
        r_hub1: n1.geo.Rhub.Hint,
        r_mid1: n1.geo.Rmid.Hint,
        r_tip1: n1.geo.Rtip.Hint,
        clear1: n1.geo.TipClearance.Hint,
        zeta_tip: n1.oth.ZetaTip.Hint,
    ):
        h_mean = (h0 + h1) / 2
        sin_out = cs.cos(beta1)
        load = cs.fabs(wt1 - wt0) / safe_max((wm0 + wm1) / 2, 1.0)
        excess = cs.fmax(clear1 - 0.002 * chord1, 0.0)
        k_delta = chart_eval('k_delta', sin_out, excess / chord1, load)
        r_gap = r_tip1 if self.gap_at == 'tip' else r_hub1
        return zeta_tip - k_delta * excess / h_mean * r_gap / r_mid1


class TraupelEntropyLoss(LossApplier):
    """
    Entropy rise of a row from the Traupel loss coefficient w.r.t. the ideal
    kinetic energy.

    .. math::

        \\zeta_{net} &= \\zeta_{2D} + \\zeta_{3D} + \\zeta_{\\epsilon} \\\\
        h_1 &= h_{1,is} + \\zeta_{net}\\,\\frac{w_{is}^2}{2}, \\qquad
        w_{is}^2 = 2\\left(h^{rel}_{t0} + \\tfrac{U_1^2 - U_0^2}{2} - h_{1,is}\\right) \\\\
        s_1 &= s(h_1, p_1)

    where :math:`h_{1,is} = h(p_1, s_0)` is taken from
    :class:`~adet.equations.definitions.IsentropicProperties`. For a stator
    :math:`w_{is} = v_{1,is}`, for a rotor :math:`w_{is} = w_{2,is}`. The
    entropy rise :math:`s_1 - s_0` is distributed on the loss variables
    ``Ds_profile``, ``Ds_mixing`` (trailing edge), ``Ds_shock``,
    ``Ds_secondary``, ``Ds_endwall`` (annulus), ``Ds_flare`` proportionally to
    the corresponding coefficients, and ``Ds_total`` is their sum.
    """

    config = EquationConfig(
        input_pair=cp.HmassP_INPUTS,
        out_properties=(thrm.Entropy,),
        manual_units=(_DIMLESS,) + (_ENTROPY_UNIT,) * 8,
    )

    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        s1: n1.stc.Entropy.Hint,
        p1: n1.stc.Pressure.Hint,
        h_rlt0: n0.rlt.Enthalpy.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        h1_is: n1.oth.Enthalpy_Is.Hint,
        zeta_prof: n1.oth.ZetaProfile.Hint,
        zeta_te: n1.oth.ZetaTE.Hint,
        zeta_sw: n1.oth.ZetaShock.Hint,
        zeta_2d: n1.oth.Zeta2D.Hint,
        zeta_sec: n1.oth.ZetaSecondary.Hint,
        zeta_ans: n1.oth.ZetaAnnulus.Hint,
        zeta_3d: n1.oth.Zeta3D.Hint,
        zeta_eps: n1.oth.ZetaFlare.Hint,
        zeta_net: n1.oth.ZetaTraupel.Hint,
        ds_prof1: n1.loss.Ds_profile.Hint,
        ds_mix1: n1.loss.Ds_mixing.Hint,
        ds_shock1: n1.loss.Ds_shock.Hint,
        ds_sec1: n1.loss.Ds_secondary.Hint,
        ds_endw1: n1.loss.Ds_endwall.Hint,
        ds_flare1: n1.loss.Ds_flare.Hint,
        ds_total1: n1.loss.Ds_total.Hint,
    ):
        r1 = zeta_net - (zeta_2d + zeta_3d + zeta_eps)

        w_is2 = safe_max(2 * (h_rlt0 + (u1**2 - u0**2) / 2 - h1_is), 1.0)
        s1_loss = self.eos(h1_is + zeta_net * w_is2 / 2, p1)
        r2 = s1 - s1_loss

        # Distribute the entropy rise
        ds = s1_loss - s0
        zeta_safe = safe_max(zeta_net, 1e-6)
        r3 = ds_prof1 - ds * zeta_prof / zeta_safe
        r4 = ds_mix1 - ds * zeta_te / zeta_safe
        r5 = ds_shock1 - ds * zeta_sw / zeta_safe
        r6 = ds_sec1 - ds * zeta_sec / zeta_safe
        r7 = ds_endw1 - ds * zeta_ans / zeta_safe
        r8 = ds_flare1 - ds * zeta_eps / zeta_safe
        r9 = ds_total1 - (
            ds_prof1 + ds_mix1 + ds_shock1 + ds_sec1 + ds_endw1 + ds_flare1
        )

        return r1, r2, r3, r4, r5, r6, r7, r8, r9


class TraupelEntropyLossTip(TraupelEntropyLoss):
    """
    :class:`TraupelEntropyLoss` including the tip-clearance coefficient of
    :class:`TraupelTipClearanceLoss`: :math:`\\zeta_{net} = \\zeta_{2D} +
    \\zeta_{3D} + \\zeta_{\\epsilon} + \\zeta_{tip}`, with the tip share of the
    entropy rise stored in ``Ds_leakage``.
    """

    config = EquationConfig(
        input_pair=cp.HmassP_INPUTS,
        out_properties=(thrm.Entropy,),
        manual_units=(_DIMLESS,) + (_ENTROPY_UNIT,) * 9,
    )

    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        s1: n1.stc.Entropy.Hint,
        p1: n1.stc.Pressure.Hint,
        h_rlt0: n0.rlt.Enthalpy.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        h1_is: n1.oth.Enthalpy_Is.Hint,
        zeta_prof: n1.oth.ZetaProfile.Hint,
        zeta_te: n1.oth.ZetaTE.Hint,
        zeta_sw: n1.oth.ZetaShock.Hint,
        zeta_2d: n1.oth.Zeta2D.Hint,
        zeta_sec: n1.oth.ZetaSecondary.Hint,
        zeta_ans: n1.oth.ZetaAnnulus.Hint,
        zeta_3d: n1.oth.Zeta3D.Hint,
        zeta_eps: n1.oth.ZetaFlare.Hint,
        zeta_tip: n1.oth.ZetaTip.Hint,
        zeta_net: n1.oth.ZetaTraupel.Hint,
        ds_prof1: n1.loss.Ds_profile.Hint,
        ds_mix1: n1.loss.Ds_mixing.Hint,
        ds_shock1: n1.loss.Ds_shock.Hint,
        ds_sec1: n1.loss.Ds_secondary.Hint,
        ds_endw1: n1.loss.Ds_endwall.Hint,
        ds_flare1: n1.loss.Ds_flare.Hint,
        ds_leak1: n1.loss.Ds_leakage.Hint,
        ds_total1: n1.loss.Ds_total.Hint,
    ):
        r1 = zeta_net - (zeta_2d + zeta_3d + zeta_eps + zeta_tip)

        w_is2 = safe_max(2 * (h_rlt0 + (u1**2 - u0**2) / 2 - h1_is), 1.0)
        s1_loss = self.eos(h1_is + zeta_net * w_is2 / 2, p1)
        r2 = s1 - s1_loss

        ds = s1_loss - s0
        zeta_safe = safe_max(zeta_net, 1e-6)
        r3 = ds_prof1 - ds * zeta_prof / zeta_safe
        r4 = ds_mix1 - ds * zeta_te / zeta_safe
        r5 = ds_shock1 - ds * zeta_sw / zeta_safe
        r6 = ds_sec1 - ds * zeta_sec / zeta_safe
        r7 = ds_endw1 - ds * zeta_ans / zeta_safe
        r8 = ds_flare1 - ds * zeta_eps / zeta_safe
        r9 = ds_leak1 - ds * zeta_tip / zeta_safe
        r10 = ds_total1 - (
            ds_prof1 + ds_mix1 + ds_shock1 + ds_sec1 + ds_endw1 + ds_flare1 + ds_leak1
        )

        return r1, r2, r3, r4, r5, r6, r7, r8, r9, r10


class TraupelOptimalSolidity(EquationBase):
    """
    Traupel's loading criterion (slide 92): the optimal solidity
    :math:`(c/t)_{opt}(\\alpha_0, \\alpha_1)` fixes the optimal pitch and
    number of blades of the row from the chord :math:`c`,

    .. math::

        t_{opt} = \\frac{c}{(c/t)_{opt}}, \\qquad
        N_{opt} = \\frac{2\\pi r_{m}}{t_{opt}}

    The result is stored in ``n1.geo.NumBladesOpt``, an alternative to
    :class:`~adet.equations.geometrical.ModifiedZweifel` (use
    :class:`~adet.equations.geometrical.OptNumBlades` to impose it as the
    actual number of blades).
    """

    config = EquationConfig(manual_units=(_DIMLESS,))

    def residual(
        self,
        beta0: n0.kin.FlowAngleRel.Hint,
        beta1: n1.kin.FlowAngleRel.Hint,
        chord1: n1.geo.Chord.Hint,
        rr_mid1: n1.geo.Rmid.Hint,
        n_bl_opt: n1.geo.NumBladesOpt.Hint,
    ):
        midspan = get_midspan_idx(chord1)
        alpha_in, alpha_out, _ = traupel_angles(beta0[midspan], beta1[midspan])

        solidity_opt = chart_eval('c_by_t_opt', alpha_in, alpha_out)
        num_blades_opt = 2 * np.pi * rr_mid1 * solidity_opt / chord1[midspan]
        return n_bl_opt - num_blades_opt


def traupel_bound_cond(
    abs_roughness: float = 1e-5,
    te_thickness: float | None = None,
    cd_profile: float | None = None,
    tip_clearance: float | None = None,
    axial_gap: float | None = None,
) -> dict[VarSpec, float]:
    """
    Boundary conditions that the Traupel model needs on the outlet node of a
    row, to be merged in the ``bound_cond`` of the :class:`BladeRow`.

    Parameters
    ----------
    abs_roughness : float
        Absolute blade roughness [m]
    te_thickness : float | None
        Trailing-edge thickness [m], zero thickness when omitted
    cd_profile : float | None
        Dissipation coefficient of the annulus loss, the row default when omitted
    tip_clearance : float | None
        Radial clearance [m], needed with ``traupel_equations(tip_clearance=True)``
    axial_gap : float | None
        Axial gap downstream of the row [m], needed with
        ``traupel_equations(annulus_model='axial_gap')``
    """
    bound_cond: dict[VarSpec, float] = {n1.geo.AbsRoughness: abs_roughness}
    if te_thickness is not None:
        bound_cond[n1.geo.BldThick] = te_thickness
    if cd_profile is not None:
        bound_cond[n1.oth.CdProfile] = cd_profile
    if tip_clearance is not None:
        bound_cond[n1.geo.TipClearance] = tip_clearance
    if axial_gap is not None:
        bound_cond[n1.geo.AxialGap] = axial_gap
    return bound_cond


def traupel_equations(
    row_kind: Literal['stator', 'rotor'] = 'stator',
    *,
    mach_variant: int = 0,
    include_shock: bool = True,
    optimal_solidity: bool = False,
    impose_blade_count: bool = False,
    shock_fraction: float = SHOCK_NORMAL_FRACTION,
    annulus_model: Literal['dissipation', 'axial_gap'] = 'dissipation',
    tip_clearance: bool = False,
) -> dict[EquationBase, int | tuple[int, ...]]:
    """
    Complete set of equations that attaches the Traupel loss model to a
    :class:`~adet.components.blade_row.BladeRow`: ``BladeRow(...,
    extra_equations={**traupel_equations('stator'), ...})``.

    The set contains the 2D and 3D coefficients, the isentropic reference
    properties, ``GammaPV`` at the outlet (shock term only) and the entropy
    closure :class:`TraupelEntropyLoss`, that is, it replaces any other loss
    applier (e.g. ``TotalPressureLoss``) of the row. The incidence/deviation
    models (e.g. ``ZeroDeviation``) are not included.

    Parameters
    ----------
    row_kind : {'stator', 'rotor'}
        Both rows use the same relative-frame formulation, the argument
        documents (and checks) the intended use
    mach_variant : int
        Curve of the Mach correction chart, 0 for "a" and 1 for "b"
    include_shock : bool
        Include the trailing-edge shock loss
    optimal_solidity : bool
        Add :class:`TraupelOptimalSolidity` (writes ``n1.geo.NumBladesOpt``)
    impose_blade_count : bool
        Also impose ``NumBlades = NumBladesOpt`` (:class:`OptNumBlades`), the
        number of blades must then not be given as a boundary condition
    shock_fraction : float
        See :class:`TraupelProfileLoss`
    annulus_model : {'dissipation', 'axial_gap'}
        Endwall dissipation (:class:`TraupelThreeDLoss`) or the book's
        axial-gap loss (:class:`TraupelThreeDLossAxialGap`, needs
        ``n1.geo.AxialGap``)
    tip_clearance : bool
        Add :class:`TraupelTipClearanceLoss` (tip gap for a rotor, hub gap for
        a stator; needs ``n1.geo.TipClearance``)

    Returns
    -------
    dict
        ``{equation: nodes}`` for ``extra_equations``. Required boundary
        conditions on node 1 of the row: see :func:`traupel_bound_cond`, and the
        aspect ratio ``n1.geo.AspectRatio``.
    """
    if row_kind not in ('stator', 'rotor'):
        raise ValueError(f"row_kind must be 'stator' or 'rotor', got {row_kind!r}")

    equations: dict[EquationBase, int | tuple[int, ...]] = {
        TraupelProfileLoss(
            mach_variant=mach_variant,
            shock_fraction=shock_fraction,
            include_shock=include_shock,
        ): (0, 1),
        IsentropicProperties(): (0, 1),
        GammaPV(): 1,
    }
    if annulus_model == 'axial_gap':
        equations[TraupelThreeDLossAxialGap()] = (0, 1)
    elif annulus_model == 'dissipation':
        equations[TraupelThreeDLoss()] = (0, 1)
    else:
        raise ValueError(f'Unknown annulus_model {annulus_model!r}')
    if tip_clearance:
        gap_at = 'tip' if row_kind == 'rotor' else 'hub'
        equations[TraupelTipClearanceLoss(gap_at=gap_at)] = (0, 1)
        equations[TraupelEntropyLossTip()] = (0, 1)
    else:
        equations[TraupelEntropyLoss()] = (0, 1)

    if optimal_solidity or impose_blade_count:
        equations[TraupelOptimalSolidity()] = (0, 1)
    if impose_blade_count:
        equations[OptNumBlades()] = 1

    return equations
