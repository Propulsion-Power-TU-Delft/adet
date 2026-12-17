"""
Equations for humid-air flows with equilibrium condensation, to be used with a
compositional fluid (:class:`adet.fluid.humid_mixture.HumidAirMixture`) in any
``CasadiSystem`` or component network.

Node composition: ``n.mix.HumidityRatio`` (omega = m_v / m_a) and
``n.mix.Wetness`` (beta = m_l / (m_l + m_v)), shared by all node states.

Typical use
-----------
- No phase change between two nodes (dry or frozen flow):
  :class:`FrozenComposition` (2 residuals).
- Equilibrium condensation between two nodes:
  :class:`EquilibriumComposition` (water conservation plus saturation at
  the downstream node, 2 residuals), or equivalently its building blocks
  :class:`WaterConservation` and :class:`PhaseEquilibrium`.
- Condensation onset delayed by homogeneous nucleation (Kantrowitz, 1951):
  :class:`KantrowitzComposition`, frozen until the time since saturation
  reaches the nucleation transit time at the local supercooling, then
  equilibrium; the equations a component needs are returned by
  :func:`kantrowitz_equations`.
- Thermal choking on the equilibrium speed of sound (Young, 1995):
  :class:`EquilibriumMachNumber` and a boundary condition on
  ``n.mix.EqMach``.

``FrozenComposition`` and ``EquilibriumComposition`` belong to the
``CompositionModel`` family of unique equations: in a ``ComponentNetwork``
with a compositional fluid every component gets ``FrozenComposition`` by
default, overridden by passing e.g.
``extra_equations={EquilibriumComposition(): (0, 1)}`` to the component.

The mass, momentum and energy balances across a condensation front are the
usual ones (e.g. ``MassConservation``, :class:`ConstantAreaMomentum` or
:class:`QuasiOneDMomentum`, ``EulerEquation``): mixture density and enthalpy
already include the liquid.
"""

import math

import CoolProp as cp

from adet.equations import EquationBase
from adet.equations.base_equation import CompositionModel, EquationConfig
from adet.equations.utils import minmax_bound, safe_abs, safe_if_else, safe_max
from adet.variables import NodeVariables, ThermoVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)
thrm = ThermoVariables()


class FrozenComposition(CompositionModel):
    """No phase change between two nodes: composition is transported unchanged."""

    def residual(
        self,
        om0: n0.mix.HumidityRatio.Hint,
        om1: n1.mix.HumidityRatio.Hint,
        beta0: n0.mix.Wetness.Hint,
        beta1: n1.mix.Wetness.Hint,
    ):
        return om1 - om0, beta1 - beta0


class EquilibriumComposition(CompositionModel):
    """
    Equilibrium condensation/evaporation between two nodes: total water per
    kg of dry air is conserved and the downstream node is saturated
    (``phi1 = 1``, vapour in equilibrium with its liquid).
    """

    def residual(
        self,
        om0: n0.mix.HumidityRatio.Hint,
        om1: n1.mix.HumidityRatio.Hint,
        beta0: n0.mix.Wetness.Hint,
        beta1: n1.mix.Wetness.Hint,
        phi1: n1.stc.RelHumidity.Hint,
    ):
        return om0 * (1 - beta1) - om1 * (1 - beta0), phi1 - 1


class WaterConservation(EquationBase):
    """
    Total water per kg of dry air is conserved between two nodes:
    ``omega0 / (1 - beta0) = omega1 / (1 - beta1)``.
    """

    def residual(
        self,
        om0: n0.mix.HumidityRatio.Hint,
        om1: n1.mix.HumidityRatio.Hint,
        beta0: n0.mix.Wetness.Hint,
        beta1: n1.mix.Wetness.Hint,
    ):
        return om0 * (1 - beta1) - om1 * (1 - beta0)


class PhaseEquilibrium(EquationBase):
    """
    Thermodynamic equilibrium between vapour and liquid at the static state
    of a node: the vapour is saturated, ``phi = p_v / p_sat(T) = 1``.
    """

    def residual(self, phi0: n0.stc.RelHumidity.Hint):
        return phi0 - 1


class Supercooling(EquationBase):
    """
    Supercooling at node 1 of its frozen (metastable) state: node 1's actual
    pressure and enthalpy with node 0's composition, i.e. the state node 1
    would be in had no water changed phase between the two nodes (Kantrowitz
    1951 definition of the supercooling):

    .. math::
        h(p_1, T_{frz}; \\omega_0, \\beta_0) = h_1
        \\qquad
        \\varphi(p_1, T_{dew}; \\omega_0, \\beta_0) = 1
        \\qquad
        \\Delta T_{sc} = T_{dew} - T_{frz}

    :math:`T_{dew}` is the dew point of the frozen vapour at node 1's
    pressure (saturation over liquid water, also below the triple point).
    :math:`\\Delta T_{sc} > 0` means supersaturated, :math:`< 0`
    subsaturated. With an equilibrium composition model on the same nodes the
    actual node 1 is saturated (zero supercooling) while the frozen state
    keeps the supercooling the expansion generated; with a frozen
    composition model the frozen state *is* node 1.

    Placed on ``(0, 1)`` with the upstream node first, since node 0's
    composition enters through the equation-level EoS. On a node without an
    upstream node (e.g. the machine inlet) place it on that node alone,
    ``(0,)``: the frozen state is then the node itself, ``T_frz = T``.
    """

    config = EquationConfig(
        input_pair=cp.PT_INPUTS,
        out_properties=(thrm.Enthalpy, thrm.RelHumidity),
    )
    single_node = True

    def residual(
        self,
        om0: n0.mix.HumidityRatio.Hint,
        p1: n1.stc.Pressure.Hint,
        h1: n1.stc.Enthalpy.Hint,
        T_frz1: n1.mix.FrozenTemperature.Hint,
        T_dew1: n1.mix.FrozenDewPoint.Hint,
        dT_sc1: n1.mix.FrozenSupercooling.Hint,
    ):
        # om0 only ties the equation to node 0 (whose composition the
        # equation-level EoS is bound to); it does not enter the residuals
        del om0
        h_frz, _ = self.eos(p1, T_frz1)
        _, phi_dew = self.eos(p1, T_dew1)
        return h_frz - h1, phi_dew - 1, dT_sc1 - (T_dew1 - T_frz1)


def _saturation_clock(t0, dT0, dT1, dt):
    """
    Time elapsed since saturation at the outlet of a component, given the residence
    time ``dt`` of a flow particle to move through the component, the inlet time
    ``t0`` and the supercooling at inlet and outlet (``dT0`` and ``dT1``, taken
    positive when the flow is supersaturated):

    - outlet subsaturated (``dT1 <= 0``): reset to ``0``;
    - both supersaturated: ``t0 + dt``;
    - saturation crossed inside (``dT0 <= 0 < dT1``): ``dt * dT1 / (dT1 - dT0)``,
      assuming supercooling degree increases linearly in time within the component.

    All three cases are a single expression (it relies on ``t0 = 0`` whenever
    ``dT0 <= 0``), undefined only when ``dT1 = 0`` and ``dT0 >= 0``.
    """
    zero = 0 * dT1
    frac = safe_max(dT1, zero) / (safe_abs(dT1) + safe_max(-dT0, zero))
    return safe_if_else(dT1 > 0, t0, 0 * t0) + dt * frac


class SaturationTime(EquationBase):
    """
    Time since the flow crossed saturation, carried from node 0 to node 1 of a
    component (Kantrowitz 1951: transit time from the saturation point, the
    clock of the condensation-onset criterion). The residence time in the
    component is its meridional path length over the mean meridional
    velocity:

    .. math::
        \\Delta t = \\frac{L_m}{(V_{m,0} + V_{m,1}) / 2}

    with :math:`t_{sat,1}` from ``_saturation_clock``.

    :math:`L_m` (``n1.geo.MerPathLength``) is set by the user on every
    component: the length of the path the fluid particles follow through the
    component, projected on the meridional plane (the velocity is the
    meridional one, so tangential and blade-relative motion are already
    accounted for):

    - blade row: the meridional chord, ``MerChord``;
    - vaneless radial gap (e.g. the ``Interspace``): the radius change
      :math:`|r_0 - r_1|`;
    - straight or conical duct: its length along the mean streamline.

    Uses the frozen supercooling at both nodes, which other equations must
    define: at node 1, :class:`Supercooling` on the same component; at node 0,
    the upstream component's values (``copy_from_previous`` of
    ``FrozenSupercooling`` and ``SaturationTime``) or, at the machine inlet,
    :class:`Supercooling` on ``(0,)`` plus a boundary condition on
    ``SaturationTime`` (zero for a subsaturated inlet).
    :func:`kantrowitz_equations` sets this up.
    """

    def residual(
        self,
        t_sat0: n0.mix.SaturationTime.Hint,
        dT_sc0: n0.mix.FrozenSupercooling.Hint,
        vm0: n0.kin.V_mer.Hint,
        vm1: n1.kin.V_mer.Hint,
        path_len1: n1.geo.MerPathLength.Hint,
        dT_sc1: n1.mix.FrozenSupercooling.Hint,
        t_sat1: n1.mix.SaturationTime.Hint,
    ):
        dt = path_len1 / (0.5 * (vm0 + vm1))
        return t_sat1 - _saturation_clock(t_sat0, dT_sc0, dT_sc1, dt)


KANTROWITZ_C = 600.0
"""Kantrowitz onset constant [s K^4] for humid air, fitted on the measured
wall pressures of the W1 nozzle of Wisniewski (2022) (RH 25-51.5 %): onset
taken where the measured pressure departs from the frozen 1D isentropic
expansion, and C = t_sat dT^4 evaluated along that expansion at the onset
(onset at 214-235 K, fits 540-670 s K^4). Kantrowitz's own fit to the
Wegener & Smelt data is 936 s K^4."""


class KantrowitzComposition(CompositionModel):
    """
    Composition with a condensation-onset delay after Kantrowitz (1951): the
    composition stays frozen across the component until homogeneous
    nucleation has had time to occur, after which the downstream node is in
    phase equilibrium. Onset when the time elapsed since the flow crossed
    saturation reaches the nucleation transit time,

    .. math::
        R = \\frac{t_{sat,1} \\, (\\Delta T^+_{sc,1})^4}{C} \\geq 1

    with :math:`\\Delta T_{sc,1}` the supercooling of the frozen state at node
    1 (:class:`Supercooling`) and :math:`t_{sat,1}` the time since
    saturation (:class:`SaturationTime`).
    Equivalently, onset once the supercooling exceeds
    :math:`\\Delta T^* = (C / t_{sat})^{1/4}`. Once liquid is present
    upstream (:math:`\\beta_0 > 0`) droplet growth, not nucleation, governs
    the condensation, and equilibrium is kept (latch).

    Residuals: total water conservation and

    .. math::
        (1 - w)(\\omega_1 - \\omega_0) + w \\, \\omega_0 (\\varphi_1 - 1) = 0

    i.e. ``FrozenComposition`` at ``w = 0`` and ``EquilibriumComposition`` at
    ``w = 1``, with the switch smoothed for the solver:

    .. math::
        w = 1 - (1 - w_{on})(1 - w_{liq}),
        \\quad
        w_{on} = \\frac{R^k}{1 + R^k},
        \\quad
        w_{liq} = \\frac{(\\beta_0 / \\beta_{ref})^2}{1 + (\\beta_0 / \\beta_{ref})^2}

    :math:`w_{on}` is a logistic in :math:`\\ln R`, going from 5 % to 95 %
    below / above ``band`` (relative) around :math:`\\Delta T^*` (a bit
    below 5 % at ``-band``, since :math:`R \\propto \\Delta T^4`):
    :math:`k = \\ln 19 / (4 \\ln(1 + \\mathrm{band}))`.

    The model is made of two sharp switches, both physical:

    - onset, :math:`R \\geq 1`: Kantrowitz's (1951) criterion;
    - the latch, :math:`\\beta_0 > 0`: once liquid is present, droplet growth
      keeps the flow at equilibrium. Kantrowitz's picture (onset, then a
      condensation shock to equilibrium) implies it, but it is our modelling
      assumption, not a correlation from the literature. It is what makes the
      condensation shock: without it, the onset criterion alone throttles the
      condensation (once a node condenses, the frozen supercooling of the
      next component, taken at the now wetter upstream composition, drops
      below the threshold, :math:`R < 1`), the flow stays at the onset
      threshold and condenses gradually, without a shock and without
      reaching equilibrium.

    Their smooth forms are a numerical regularization, not taken from the
    literature (a step is not differentiable and stalls the Newton/IPOPT
    solvers):

    - :math:`w_{on}` is a logistic in :math:`\\ln R`; :math:`k` only sets
      its width, :math:`\\ln 19 = \\ln(0.95 / 0.05)` giving the 5 %-95 %
      limits and the 4 coming from :math:`R \\propto \\Delta T^4`;
    - :math:`w_{liq}` is the same kind of smooth step in :math:`\\beta_0`;
    - the linear blend of the frozen and equilibrium residuals is a
      modelling choice.

    ``band`` and ``beta_ref`` are therefore numerical parameters: the sharp
    switches are recovered as ``band`` -> 0 and ``beta_ref`` -> 0. They
    still affect the results slightly: the logistic tail of :math:`w_{on}`
    lets a small amount of condensate form before onset. A large
    ``beta_ref`` is no longer a regularization: the latch then engages only
    after a sizeable part of the water has condensed, which changes the
    physics (towards the gradual condensation without latch above).
    :data:`KANTROWITZ_C` itself was fitted on the sharp onset criterion (no
    switch), so it does not depend on them.

    Parameters
    ----------
    onset_constant: float
        Kantrowitz constant C [s K^4] (default :data:`KANTROWITZ_C`)
    band: float
        Relative width in supercooling of the onset switch (default 0.1:
        5 % to 95 % within +-10 % of the onset supercooling)
    beta_ref: float
        Upstream wetness at which the latch is half engaged (default 1e-6)

    Needs on the same component: :class:`Supercooling` and
    :class:`SaturationTime`; see :func:`kantrowitz_equations`.
    """

    config = EquationConfig(manual_units=('', ''))

    R_MAX = 1e3  # cap on R before the power (w_on = 1 to machine precision)

    def __init__(
        self,
        onset_constant: float = KANTROWITZ_C,
        band: float = 0.1,
        beta_ref: float = 1e-6,
        scaling_factor=None,
    ):
        super().__init__(scaling_factor)
        self.onset_constant = onset_constant
        self.band = band
        self.beta_ref = beta_ref
        self.k = math.log(19) / (4 * math.log(1 + band))

    def onset_weight(self, t_sat1, dT_sc1):
        """
        Onset part of the switch weight, w_on, and the Kantrowitz ratio R.
        """
        dT_pos = safe_max(dT_sc1, 0 * dT_sc1)
        ratio = t_sat1 * dT_pos**4 / self.onset_constant
        ratio = minmax_bound(ratio, 0.0, self.R_MAX)
        r_k = ratio**self.k
        return r_k / (1 + r_k), ratio

    def weight(self, beta0, t_sat1, dT_sc1):
        w_on, _ = self.onset_weight(t_sat1, dT_sc1)
        b2 = (beta0 / self.beta_ref) ** 2
        w_liq = b2 / (1 + b2)
        return 1 - (1 - w_on) * (1 - w_liq)

    def residual(
        self,
        om0: n0.mix.HumidityRatio.Hint,
        beta0: n0.mix.Wetness.Hint,
        om1: n1.mix.HumidityRatio.Hint,
        beta1: n1.mix.Wetness.Hint,
        phi1: n1.stc.RelHumidity.Hint,
        dT_sc1: n1.mix.FrozenSupercooling.Hint,
        t_sat1: n1.mix.SaturationTime.Hint,
    ):
        w = self.weight(beta0, t_sat1, dT_sc1)
        r_water = om0 * (1 - beta1) - om1 * (1 - beta0)
        r_switch = (1 - w) * (om1 - om0) + w * om0 * (phi1 - 1)
        return r_water, r_switch


KANTROWITZ_LINKED = (n0.mix.FrozenSupercooling, n0.mix.SaturationTime)
"""Variables a downstream component takes from its upstream neighbour with
``copy_from_previous`` when using :class:`KantrowitzComposition`."""


def kantrowitz_equations(
    first: bool = False,
    onset: bool = True,
    **kantrowitz_kwargs,
) -> dict[EquationBase, int | tuple[int, ...]]:
    """
    Equations of a component (local nodes 0, 1) for Kantrowitz condensation
    onset, for its ``extra_equations``: :class:`KantrowitzComposition`,
    :class:`Supercooling` and :class:`SaturationTime`. The component needs a
    boundary condition on its meridional path length, ``n1.geo.MerPathLength``
    (see :class:`SaturationTime`).

    ``onset=False`` leaves out :class:`KantrowitzComposition` and keeps only the
    supercooling and the clock, as diagnostics on a frozen composition
    (``ComponentNetwork`` then adds ``FrozenComposition``): e.g. to initialize
    the system without the onset switch, which is robust and gives the
    supercooling and clock guesses for the full model.

    ``first``: the component is the first of the machine, so node 0 gets its
    supercooling from :class:`Supercooling` on ``(0,)`` and needs a boundary
    condition on ``SaturationTime`` (zero for a subsaturated inlet).
    Otherwise node 0 takes :data:`KANTROWITZ_LINKED` from the upstream
    component (``component.copy_from_previous(*KANTROWITZ_LINKED)``).
    """
    equations: dict[EquationBase, int | tuple[int, ...]] = {
        Supercooling(): (0, 1),
        SaturationTime(): (0, 1),
    }
    if onset:
        equations[KantrowitzComposition(**kantrowitz_kwargs)] = (0, 1)
    if first:
        equations[Supercooling()] = (0,)
    return equations


class ConstantAreaMomentum(EquationBase):
    """
    Streamwise momentum balance between two stations of a frictionless duct
    of constant area: ``p0 + rho0 Vm0^2 = p1 + rho1 Vm1^2``.
    """

    def residual(
        self,
        p0: n0.stc.Pressure.Hint,
        rho0: n0.stc.Density.Hint,
        vm0: n0.kin.V_mer.Hint,
        p1: n1.stc.Pressure.Hint,
        rho1: n1.stc.Density.Hint,
        vm1: n1.kin.V_mer.Hint,
    ):
        return (p0 + rho0 * vm0**2) - (p1 + rho1 * vm1**2)


class QuasiOneDMomentum(EquationBase):
    """
    Integral streamwise momentum balance of an inviscid, adiabatic quasi-1D
    stream tube between two stations, with the wall pressure force from the
    trapezoidal rule:

    .. math::
        (p_0 + \\rho_0 V_0^2) A_0 + \\frac{p_0 + p_1}{2} (A_1 - A_0)
        = (p_1 + \\rho_1 V_1^2) A_1

    Reduces to :class:`ConstantAreaMomentum` for ``A0 = A1``. Unlike
    ``IsentropicLink`` it holds across non-equilibrium (entropy-generating)
    phase change, e.g. the relaxation of a supersaturated vapour at
    condensation onset.
    """

    def residual(
        self,
        p0: n0.stc.Pressure.Hint,
        rho0: n0.stc.Density.Hint,
        vm0: n0.kin.V_mer.Hint,
        a0: n0.geo.EffArea.Hint,
        p1: n1.stc.Pressure.Hint,
        rho1: n1.stc.Density.Hint,
        vm1: n1.kin.V_mer.Hint,
        a1: n1.geo.EffArea.Hint,
    ):
        return (
            (p0 + rho0 * vm0**2) * a0
            + 0.5 * (p0 + p1) * (a1 - a0)
            - (p1 + rho1 * vm1**2) * a1
        )


class EquilibriumMachNumber(EquationBase):
    """
    Mach number based on the equilibrium (two-phase) speed of sound,
    ``M_e = V / a_e``. Only meaningful at saturated nodes.
    """

    def residual(
        self,
        mach_eq0: n0.mix.EqMach.Hint,
        v0: n0.kin.V_mag.Hint,
        a_eq0: n0.stc.EqSpeedSound.Hint,
    ):
        return mach_eq0 * a_eq0 - v0
