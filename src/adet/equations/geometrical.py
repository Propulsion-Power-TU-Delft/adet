import math

import matplotlib.pyplot as plt
import numpy as np

from adet.equations.base_equation import (
    CamberLineGeom,
    EquationBase,
    EquationConfig,
    MeridionalGeom,
)
from adet.equations.utils import (
    get_midspan_idx,
    safe_abs,
    safe_max,
    safe_min_clip,
    safe_sum,
)
from adet.variables import NodeVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)

# NOTE:
# Meridional Geometry
#
#          ==    rr[n] + hh[n] / 2
#           \
#  |\        +  <- rr[n]
#  |_\        \
#  |  \       ==  rr[n] - hh[n] / 2
#   mer_angle


class MeridionalGeometry(MeridionalGeom):
    # N + 1 equations
    # NOTE: = 2N when N == 1
    def residual(
        self,
        rr0: n0.geo.RDistr.Hint,
        hh0: n0.geo.HDistr.Hint,
        h0: n0.geo.Height.Hint,
        rr_mid0: n0.geo.Rmid.Hint,
        mer_angle0: n0.geo.MeridionalAngle.Hint,
    ):
        residuals = []

        _min_radius = rr_mid0 - (h0 - hh0[0]) / 2 * np.cos(mer_angle0)

        if max(rr0.shape) > 1:
            r1 = rr0[:-1] + (hh0[:-1] + hh0[1:]) / 2 * np.cos(mer_angle0) - rr0[1:]
            residuals.append(r1)
            r2 = rr0[0] - _min_radius
        else:
            r2 = rr0[0] - rr_mid0

        r3 = safe_sum(hh0) - h0

        residuals.extend([r2, r3])

        return residuals


class AnnulusAreas(EquationBase):
    def residual(
        self,
        area: n0.geo.Area.Hint,
        rr: n0.geo.RDistr.Hint,
        hh: n0.geo.HDistr.Hint,
    ):
        return area - 2 * np.pi * rr * hh


class MeridionalRatios(EquationBase):
    def residual(
        self,
        hgt0: n0.geo.Height.Hint,
        hgt1: n1.geo.Height.Hint,
        h_ratio1: n1.geo.HeightRatio.Hint,
        fl_angle1: n1.geo.FlareAngle.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        rr_mid0: n0.geo.Rmid.Hint,
        rr_mid1: n1.geo.Rmid.Hint,
        rad_ratio1: n1.geo.RadiusRatio.Hint,
        asp_ratio1: n1.geo.AspectRatio.Hint,
    ):
        midspan = get_midspan_idx(mer_chord1)

        r1 = h_ratio1 - hgt1 / hgt0
        r2 = np.tan(fl_angle1) * 2 * mer_chord1[midspan] - (hgt1 - hgt0)
        r3 = rad_ratio1 * rr_mid0 - rr_mid1
        r4 = asp_ratio1 * mer_chord1[midspan] - (hgt0 + hgt1) / 2

        return r1, r2, r3, r4


# WARN: This is a hacky way of achieving what I am trying to do
# it can be done but leads to defining within the equations the
# constant values for the dynamic constraints you want to define


class FlareAngleLimitedAR(EquationBase):
    def __init__(
        self,
        aspect_ratio_targ: float,
        max_flare: float,
        **kwargs,
    ):
        """
        Parameters
        ----------
        aspect_ratio_targ: float
            The target aspect ratio you want to achieve
        max_flare: float,
            The maximum flare angle above which the b.c. switches to it
        """
        super().__init__(**kwargs)
        self._aspect_ratio = aspect_ratio_targ
        self._max_flare = max_flare

    def residual(
        self,
        h0: n0.geo.Height.Hint,
        h1: n1.geo.Height.Hint,
        h_ratio1: n1.geo.HeightRatio.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        rr_mid0: n0.geo.Rmid.Hint,
        rr_mid1: n1.geo.Rmid.Hint,
        rad_ratio1: n1.geo.RadiusRatio.Hint,
        fl_angle1: n1.geo.FlareAngle.Hint,
    ):
        midspan = get_midspan_idx(mer_chord1)

        r1 = h_ratio1 - h1 / h0
        r2 = rad_ratio1 * rr_mid0 - rr_mid1

        # This is a hacky way of imposing dynamic constraints
        ar_tgt = self._aspect_ratio
        flr_max = self._max_flare

        mid_mer_chord = mer_chord1[midspan]
        tan_flare_max = np.tan(flr_max)

        half_delta_height = (h1 - h0) / 2
        ave_height = (h0 + h1) / 2

        chord_AR = ave_height / ar_tgt
        chord_FL_MAX = half_delta_height / tan_flare_max

        # Define the flare angle
        r3 = fl_angle1 - np.arctan(half_delta_height / mid_mer_chord)
        # Set the axial chord
        r4 = mid_mer_chord - safe_max(chord_AR, chord_FL_MAX)

        return r1, r2, r3, r4


class RadialGeometry(EquationBase):
    def residual(
        self,
        chord1: n1.geo.Chord.Hint,
        rr_mid0: n0.geo.Rmid.Hint,
        rr_mid1: n1.geo.Rmid.Hint,
        h0: n0.geo.Height.Hint,
        h1: n1.geo.Height.Hint,
        h_ratio1: n1.geo.HeightRatio.Hint,
        r_ratio1: n1.geo.RadiusRatio.Hint,
        mer_ang0: n0.geo.MeridionalAngle.Hint,
        mer_ang1: n1.geo.MeridionalAngle.Hint,
    ):
        r1 = chord1 - (rr_mid1 - rr_mid0)
        r2 = h0 * h_ratio1 - h1
        r3 = rr_mid0 * r_ratio1 - rr_mid1
        r4 = mer_ang0 - mer_ang1

        return r1, r2, r3, r4


class BladePitch(EquationBase):
    """
    Define pitch as circumference / num_blades and the massflow per blade channel

    Note:
    -----
    I deliberately did not include a mechanism for imposing an integer
    number of blades. It should be done by the loading criteria
    e.g. If the user imposes no loading criteria and just specifies radius and
    pitch, the num of blades might be forced by input not to be an integer.
    Therefore, we choose not to violate the user's constraints for a single
    root problem because it is not compatible with the current architecture.
    """

    def residual(
        self,
        rr0: n0.geo.RDistr.Hint,
        pitch0: n0.geo.Pitch.Hint,
        n_blades0: n0.geo.NumBlades.Hint,
        mf0: n0.oth.StreamMassFlow.Hint,
        ch_mf0: n0.oth.ChanMassflow.Hint,
    ):
        r1 = pitch0 * n_blades0 - 2 * np.pi * rr0
        r2 = n_blades0 * ch_mf0 - mf0
        return r1, r2


class BladeRatios(EquationBase):
    def residual(
        self,
        pitch0: n0.geo.Pitch.Hint,
        solid0: n0.geo.Solidity.Hint,
        solid_mid0: n0.geo.SolidityMidspan.Hint,
        chord0: n0.geo.Chord.Hint,
        bld_thick0: n0.geo.BldThick.Hint,
        thick_by_pitch0: n0.geo.ThickByPitch.Hint,
    ):
        midspan = get_midspan_idx(chord0)
        # Ratios
        r1 = pitch0 * solid0 - chord0
        r3 = solid_mid0 * pitch0[midspan] - chord0[midspan]
        r2 = thick_by_pitch0 * pitch0 - bld_thick0
        return r1, r2, r3


class EndwallProperties(EquationBase):
    def residual(
        self,
        h0: n0.geo.Height.Hint,
        rr_mid0: n0.geo.Rmid.Hint,
        mer_angle0: n0.geo.MeridionalAngle.Hint,
        ht_ratio0: n0.geo.HubTipRatio.Hint,
        vt0: n0.kin.V_tan.Hint,
        wm0: n0.kin.W_mer.Hint,
        omega0: n0.kin.Omega.Hint,
        a_sound0: n0.stc.SpeedSound.Hint,
        rr_hub0: n0.geo.Rhub.Hint,
        rr_tip0: n0.geo.Rtip.Hint,
        w_hub0: n0.kin.W_hub.Hint,
        w_tip0: n0.kin.W_tip.Hint,
        rel_mach_hub0: n0.kin.RelMach_hub.Hint,
        rel_mach_tip0: n0.kin.RelMach_tip.Hint,
        beta0: n0.kin.FlowAngleRel.Hint,
        beta_mid0: n0.kin.Beta_mid.Hint,
        beta_hub0: n0.kin.Beta_hub.Hint,
        beta_tip0: n0.kin.Beta_tip.Hint,
    ):
        midspan = get_midspan_idx(vt0)

        # Auxiliary variables
        delta_radius = h0 / 2 * np.cos(mer_angle0)
        r_hub = rr_mid0 - delta_radius
        r_tip = rr_mid0 + delta_radius

        U_hub = omega0 * r_hub
        U_tip = omega0 * r_tip

        Wt_hub = vt0[midspan] - U_hub
        Wt_tip = vt0[midspan] - U_tip

        # Residual Equations
        r1 = rr_hub0 - r_hub
        r2 = rr_tip0 - r_tip
        r3 = ht_ratio0 - rr_hub0 / rr_tip0

        r4 = w_hub0 - (wm0[midspan] ** 2 + Wt_hub**2) ** 0.5
        r5 = w_tip0 - (wm0[midspan] ** 2 + Wt_tip**2) ** 0.5

        r6 = beta_hub0 - np.atan2(Wt_hub, wm0[midspan])
        r7 = beta_tip0 - np.atan2(Wt_tip, wm0[midspan])
        r8 = beta_mid0 - beta0[midspan]

        # Use closest streamline for speed out sound
        r9 = a_sound0[0] * rel_mach_hub0 - w_hub0
        r10 = a_sound0[-1] * rel_mach_tip0 - w_tip0

        return r1, r2, r3, r4, r5, r6, r7, r8, r9, r10


class LaxByOutRadius(EquationBase):
    # TODO: Harmonize the axial length of centrifugal
    # compressor and their definition in the meridional
    # and bl-to-bl plane
    def residual(
        self,
        rr_mid0: n0.geo.Rmid.Hint,
        ax_len0: n0.geo.AxialLength.Hint,
        lax_by_outrad0: n0.ndim.LaxByOutRadius.Hint,
        mer_chord0: n0.geo.MerChord.Hint,
    ):
        r1 = rr_mid0 * lax_by_outrad0 - ax_len0
        r2 = ax_len0 - mer_chord0

        return r1, r2


class CamberFunction(EquationBase):
    def residual(
        self,
        metal_angle0: n0.geo.MetalAngle.Hint,
        metal_angle1: n1.geo.MetalAngle.Hint,
        camber_coeff1: n1.ndim.CamberCoeff.Hint,
    ):
        delta_angle = metal_angle1 - metal_angle0
        return camber_coeff1 + np.tanh(8 * delta_angle)


class ModifiedZweifel(EquationBase):
    def residual(
        self,
        wt0: n0.kin.W_tan.Hint,
        wt1: n1.kin.W_tan.Hint,
        rho0: n0.stc.Density.Hint,
        rho1: n1.stc.Density.Hint,
        wm0: n0.kin.W_mer.Hint,
        wm1: n1.kin.W_mer.Hint,
        p_rlt0: n0.rlt.Pressure.Hint,
        p1: n1.stc.Pressure.Hint,
        Zw: n1.geo.ZweifelCoeff.Hint,
        n_bl_opt: n1.geo.NumBladesOpt.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        rr_mid1: n1.geo.Rmid.Hint,
    ):
        midspan = get_midspan_idx(wm0)
        delta_Vt = safe_max(
            safe_abs(wt1 - wt0),
            0.01 * wt0,
        )
        solidity_ax = (rho0 * wm0 + rho1 * wm1) * delta_Vt / (2 * Zw * (p_rlt0 - p1))

        optimal_pitch = mer_chord1[midspan] / solidity_ax[midspan]
        num_blades_opt = (2 * np.pi * rr_mid1) / optimal_pitch
        return n_bl_opt - num_blades_opt


class OptNumBlades(EquationBase):
    def residual(
        self,
        n_bl: n0.geo.NumBlades.Hint,
        n_bl_opt: n0.geo.NumBladesOpt.Hint,
    ):
        return n_bl - n_bl_opt


class GlassmanNumBlades(EquationBase):
    """Symbolic form of :func:`glassman_num_blades`, imposed directly on the
    rotor's actual blade count."""

    def residual(
        self,
        alpha0: n0.kin.FlowAngleAbs.Hint,
        n_bl: n0.geo.NumBlades.Hint,
    ):
        # np.degrees/np.radians aren't CasADi-overloaded (unlike np.tan),
        # so the deg<->rad conversion is done with plain arithmetic here.
        alpha_deg = safe_abs(alpha0) * 180 / np.pi
        return n_bl - ((np.pi / 30) * (110 - alpha_deg) * np.tan(safe_abs(alpha0)))


class MinimalCamberLine(CamberLineGeom):
    """
    Minimal camberline. Consider stagger as average
    angle between inlet and outlet and the camberline
    is just equal to the chord.
    This is the most numerically stable geometry, and can
    be used for initiating stiffer solutions
    """

    def residual(
        self,
        chord1: n1.geo.Chord.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        stagger1: n1.geo.Stagger.Hint,
        camb_len1: n1.geo.CamberLength.Hint,
        metal_angle0: n0.geo.MetalAngle.Hint,
        metal_angle1: n1.geo.MetalAngle.Hint,
    ):
        stagger_computed = (metal_angle1 + metal_angle0) / 2

        r1 = camb_len1 - chord1
        r2 = stagger1 - stagger_computed
        r3 = chord1 * np.cos(stagger1) - mer_chord1
        return r1, r2, r3


class TwoSegmentCamberline(CamberLineGeom):
    """
    Camberline made up of two segments aligned with the metal angle that
    meet at half of the axial chord
    """

    def _compute_lines(self, inlet_angle, outlet_angle, mer_chord):
        tan0 = np.tan(inlet_angle)
        tan1 = np.tan(outlet_angle)

        y_end = mer_chord / 2 * (tan0 + tan1)

        len0 = (mer_chord**2 / 4 * (1 + tan0**2)) ** 0.5
        len1 = (mer_chord**2 / 4 * (1 + tan1**2)) ** 0.5

        stagger = np.arctan(y_end / mer_chord)
        camber_len = len0 + len1

        return stagger, camber_len

    def residual(
        self,
        metal_angle0: n0.geo.MetalAngle.Hint,
        metal_angle1: n1.geo.MetalAngle.Hint,
        chord1: n1.geo.Chord.Hint,
        stagger1: n1.geo.Stagger.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        camb_len1: n1.geo.CamberLength.Hint,
    ):
        stagger_computed, camber_len_computed = self._compute_lines(
            metal_angle0, metal_angle1, mer_chord1
        )
        r1 = camb_len1 - camber_len_computed
        r2 = stagger1 - stagger_computed
        r3 = chord1 * np.cos(stagger1) - mer_chord1
        return r1, r2, r3


if __name__ == '__main__':
    inlet_angle = 1.0
    outlet_angle = -1.5
    mer_chord = 0.5

    tan0 = np.tan(inlet_angle)
    tan1 = np.tan(outlet_angle)

    half_chord = mer_chord / 2
    y_end = half_chord * (tan0 + tan1)

    len0 = (half_chord**2 * (1 + tan0**2)) ** 0.5
    len1 = (half_chord**2 * (1 + tan1**2)) ** 0.5

    stagger = np.arctan(y_end / mer_chord)
    camber_len = len0 + len1

    plt.plot([0, mer_chord / 2], [0, mer_chord / 2 * tan0])
    plt.plot([mer_chord / 2, mer_chord], [mer_chord / 2 * tan0, y_end])
    plt.plot(mer_chord, y_end)
    plt.show()


class ParabolicCamberline(CamberLineGeom):
    config = EquationConfig(manual_units=('m', 'm', 'rad'))

    @staticmethod
    def _compute_parabola(inlet_angle, outlet_angle, mer_chord):
        tan0 = np.tan(inlet_angle)
        tan1 = np.tan(outlet_angle)

        a = (tan1 - tan0) / (2 * mer_chord)
        b = tan0

        a = safe_min_clip(a, 1e-3)

        y_out = a * mer_chord**2 + b * mer_chord
        stagger = np.arctan(y_out / mer_chord)

        return a, b, stagger

    @staticmethod
    def _parabolic_arc_len(a, b, mer_chord):
        """Exact arc length of y = ax² + bx from x = 0 to x = mer_chord"""
        term1 = 2 * a * mer_chord + b
        term0 = b

        sqrt1 = np.sqrt(1 + term1**2)
        sqrt0 = np.sqrt(1 + term0**2)

        asinh1 = np.arcsinh(term1)
        asinh0 = np.arcsinh(term0)

        length = (1 / (4 * a)) * (term1 * sqrt1 + asinh1 - term0 * sqrt0 - asinh0)

        return length

    def residual(
        self,
        metal_angle0: n0.geo.MetalAngle.Hint,
        metal_angle1: n1.geo.MetalAngle.Hint,
        chord1: n1.geo.Chord.Hint,
        stagger1: n1.geo.Stagger.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        camb_len1: n1.geo.CamberLength.Hint,
    ):
        a, b, stagger_computed = self._compute_parabola(
            metal_angle0, metal_angle1, mer_chord1
        )
        arc_len_computed = self._parabolic_arc_len(a, b, mer_chord1)

        r1 = camb_len1 - arc_len_computed
        r2 = chord1 * np.cos(stagger1) - mer_chord1
        r3 = stagger1 - stagger_computed
        return r1, r2, r3


class HydraulicQuantities(EquationBase):
    """
    W. Jansen, A method for calculating the flow in a centrifugal
    impeller when entropy gradients are present, in: Royal Society
    conference on internal aerodynamics (turbomachinery), 19-21
    July, Cambridge, UK, 1967, pp. 133-146
    """

    def residual(
        self,
        rr1: n1.geo.RDistr.Hint,
        rtip0: n0.geo.Rtip.Hint,
        rhub0: n0.geo.Rhub.Hint,
        hgt1: n1.geo.Height.Hint,
        mer_chord1: n1.geo.MerChord.Hint,
        metal_hub0: n0.geo.MetalAngleHub.Hint,
        metal_tip0: n0.geo.MetalAngleTip.Hint,
        metal_ang1: n1.geo.MetalAngle.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        hyd_diam1: n1.geo.HydDiam.Hint,
        hyd_len1: n1.geo.HydLen.Hint,
    ):
        hyd_L = (
            np.pi
            / 8
            * (2 * rr1 - (rtip0 + rhub0) - hgt1 + 2 * mer_chord1)
            * (4 / ((np.cos(metal_tip0) + np.cos(metal_hub0)) + 2 * np.cos(metal_ang1)))
        )

        metal_cos_sum = np.cos(metal_tip0) + np.cos(metal_hub0)
        hyd_D = (
            2
            * rr1
            * (
                (
                    np.cos(metal_ang1)
                    / (n_bl_eff1 / np.pi + 2 * rr1 * np.cos(metal_ang1) / hgt1)
                )
                + (0.5 * (rtip0 / rr1 + rhub0 / rr1) * (metal_cos_sum / 2))
                / (
                    n_bl_eff1 / np.pi
                    + ((2 * (rtip0 + rhub0)) / (2 * (rtip0 - rhub0)))
                    * (metal_cos_sum / 2)
                )
            )
        )

        r1 = hyd_len1 - hyd_L
        r2 = hyd_diam1 - hyd_D

        return r1, r2


# NOTE:
# Pivoting (variable-geometry) vanes, view along the machine axis
#
#            LE (phi = 0)                 vane: rigid straight chord LE -> TE,
#             \                           rotated by the vane setting dgamma
#              o  <- pivot                about the pivot, positive closing
#               \                         (metal angles towards tangential)
#                TE (phi = wrap)
#
# Polar angle phi positive along positive tangential velocity; metal angles
# from the meridional direction (radially inward in a radial nozzle),
# positive towards +phi.


class PivotingVane:
    """
    Rigid vane pivoting about a point of its chord, e.g. a variable-geometry
    radial nozzle vane, in the plane normal to the machine axis.

    The chord is the straight line from the leading edge (radius ``r_le``,
    polar angle 0) to the trailing edge (radius ``r_te``, at the wrap angle
    that makes their distance ``chord``); the pivot sits on it at
    ``pivot_fraction`` of the chord from the leading edge. ``alpha_le`` and
    ``alpha_te`` are the edges' metal angles at the design setting.

    Rotating the vane by ``dgamma`` (positive closing) is a clockwise
    rotation of the vane about the pivot: an edge moves from polar angle
    ``phi0`` to ``phi`` and its metal angle becomes

        alpha = alpha0 + dgamma + (phi - phi0),

    as the edge's tangent turns by ``dgamma`` relative to the fixed frame
    and the local meridional direction turns with the edge's polar angle.
    The methods use ``np.*`` functions, so they also take CasADi symbols.
    """

    def __init__(
        self,
        r_le: float,
        r_te: float,
        chord: float,
        alpha_le: float,
        alpha_te: float,
        pivot_fraction: float = 0.5,
    ):
        cos_wrap = (r_le**2 + r_te**2 - chord**2) / (2 * r_le * r_te)
        if not -1.0 <= cos_wrap <= 1.0:
            raise ValueError(
                f'No vane of chord {chord} between radii {r_le} and {r_te}'
            )
        self.wrap = math.acos(cos_wrap)
        self.le0 = (r_le, 0.0)  # (x, y), x along the leading edge's radius
        self.te0 = (r_te * math.cos(self.wrap), r_te * math.sin(self.wrap))
        self.pivot = (
            self.le0[0] + pivot_fraction * (self.te0[0] - self.le0[0]),
            self.le0[1] + pivot_fraction * (self.te0[1] - self.le0[1]),
        )
        self.alpha0 = {'le': alpha_le, 'te': alpha_te}
        self.phi0 = {'le': 0.0, 'te': self.wrap}

    def _rotate(self, point, dgamma):
        """``point`` rotated clockwise by ``dgamma`` about the pivot."""
        px, py = self.pivot
        dx, dy = point[0] - px, point[1] - py
        c, s = np.cos(dgamma), np.sin(dgamma)
        return px + dx * c + dy * s, py - dx * s + dy * c

    def edge(self, which: str, dgamma):
        """Radius and metal angle of edge ``which`` ('le' or 'te') at the
        vane setting ``dgamma`` [rad]."""
        x, y = self._rotate(self.le0 if which == 'le' else self.te0, dgamma)
        radius = np.sqrt(x**2 + y**2)
        phi = np.arctan2(y, x)
        alpha = self.alpha0[which] + dgamma + (phi - self.phi0[which])
        return radius, alpha


class PivotingVaneGeometry(EquationBase):
    """
    Mean radius and metal angle of the leading (node 0) and trailing
    (node 1) edges of a ``PivotingVane`` at the vane setting
    ``VaneSetting`` (node 0, positive closing). Replaces the boundary
    conditions on those four variables.
    """

    config = EquationConfig(manual_units=('m', 'rad', 'm', 'rad'))

    def __init__(self, vane: PivotingVane, scaling_factor=None):
        self.vane = vane
        super().__init__(scaling_factor)

    def residual(
        self,
        dgamma: n0.geo.VaneSetting.Hint,
        r0: n0.geo.Rmid.Hint,
        alpha0: n0.geo.MetalAngle.Hint,
        r1: n1.geo.Rmid.Hint,
        alpha1: n1.geo.MetalAngle.Hint,
    ):
        r_le, alpha_le = self.vane.edge('le', dgamma)
        r_te, alpha_te = self.vane.edge('te', dgamma)
        return r0 - r_le, alpha0 - alpha_le, r1 - r_te, alpha1 - alpha_te


class GaugedThroatArea(EquationBase):
    """
    Throat area of a blade row (node 0) from its exit area and metal angle
    (node 1), blade thickness neglected: A_th = A_1 cos(beta_1).
    """

    def residual(
        self,
        A_th: n0.geo.ThroatArea.Hint,
        area1: n1.geo.Area.Hint,
        met_angle1: n1.geo.MetalAngle.Hint,
    ):
        return A_th - area1 * np.cos(met_angle1)
