"""
Throat models for choking mass-flow studies: a kinetic-energy loss at the
throat, the boundary-layer blockage of a rectangular throat, and Anderson's
maximum-mass-flow critical state.

Both complete ``adet.equations.control_volumes.SimpleThroat``, which expands
the node's relative-total state to the throat Mach number at the node's
static entropy:

- ``IsentropicThroatEnthalpy`` + ``KineticEnergyLossEntropy`` make that
  entropy follow from a kinetic-energy loss coefficient at the throat
  static pressure, so the entropy rise grows with the throat velocity;
- ``ThroatBoundaryLayerBlockage`` keeps the throat flow isentropic and
  reduces the throat area by the displacement thickness of a boundary layer
  grown from the inlet to the throat (Aungier, Turbine Aerodynamics, 2006,
  Sec. 9.2).

The boundary layer has a 1/7-power-law profile, whose thickness ratios
follow from the shape factor ``SHAPE_FACTOR`` = delta* / theta = 9/7
(``total_by_momentum``, ``energy_by_momentum``).

``ThroatProbe`` + ``ProbeExitVelocity`` + ``CriticalStateFromProbes``
give the critical state of a row after Anderson et al. (2025, J. Turbomach.
147(4) 041002, Sec. 3.7): the throat state of maximum mass flow, with the
row's own loss models evaluated at the throat state, so that the critical
Mach number falls below 1 and depends on the row inlet only.
"""

import CoolProp as cp
import numpy as np

from adet.components.blade_row import BladeRow
from adet.equations.base_equation import EquationBase, EquationConfig
from adet.equations.fundamental import MassConservation
from adet.equations.geometrical import MeridionalGeometry
from adet.equations.utils import safe_max
from adet.variables import (
    GeometricVariables,
    KinematicVariables,
    NodeVariables,
    ThermoVariables,
)
from adet.varspec import DEF_NODE, NodeStates, VarSpec

n0 = NodeVariables(0)
n1 = NodeVariables(1)
n2 = NodeVariables(2)
_thrm = ThermoVariables()
_thrm_stc = ThermoVariables(node=DEF_NODE, state=NodeStates.STATIC)
_thrm_tot = ThermoVariables(node=DEF_NODE, state=NodeStates.TOTAL)
_kin = KinematicVariables(node=DEF_NODE)
_geo = GeometricVariables(node=DEF_NODE)

SHAPE_FACTOR = 9 / 7
"""Shape factor delta* / theta of the 1/7-power-law profile"""

ThroatLossCoeff = VarSpec('e_throat', '', 0.0, node=0)
"""Kinetic-energy loss coefficient at the throat, V^2 = (1 - e) V_is^2"""

ThroatFrictionCoeff = VarSpec('cf_throat', '', 0.002, node=0)
"""Skin-friction coefficient of the inlet -> throat boundary layer"""

ThroatPathLength = VarSpec('l_throat', 'm', 0.01, node=0)
"""Length of the inlet -> throat path along which the boundary layer grows"""

CriticalVelocity = VarSpec('w_crit', 'm / s', 300.0, node=0)
"""Throat (relative) velocity of the critical (maximum mass flow) state"""

CriticalHomotopy = VarSpec('lambda_crit', '', 1.0, node=0)
"""Homotopy weight of ``CriticalStateFromProbes``: 1 for the critical state
(maximum mass flow), 0 for w_crit = ``CriticalVelocitySeed``"""

CriticalVelocitySeed = VarSpec('w_crit_seed', 'm / s', 300.0, node=0)
"""Critical velocity imposed by ``CriticalStateFromProbes`` at
``CriticalHomotopy`` = 0, to seed the critical state"""

PROBE_OFFSET = 1e-3
"""Relative velocity offset of the two throat probes of a row, w_crit (1 -+
PROBE_OFFSET), between which the mass flow is stationary at its maximum"""


def total_by_momentum(shape: float = SHAPE_FACTOR) -> float:
    """delta / theta of a power-law profile with shape factor ``shape``."""
    return shape * (shape + 1) / (shape - 1)


def energy_by_momentum(shape: float = SHAPE_FACTOR) -> float:
    """delta_E / theta of a power-law profile with shape factor ``shape``."""
    return 4 * shape / (3 * shape - 1)


def blocked_area(width, height, n_blades, thickness):
    """Throat area within ``thickness`` of the blade surfaces and endwalls of
    ``n_blades`` rectangular passages (opposite layers merge once
    ``thickness`` reaches the half-width)."""
    open_width = safe_max(width - 2 * thickness, 0 * width)
    open_height = safe_max(height - 2 * thickness, 0 * height)
    return n_blades * (width * height - open_width * open_height)


def aungier_momentum_thickness(
    friction_coeff, rho_in, rho_th, vel_in, vel_th, path_length
):
    """Momentum thickness at the throat of a boundary layer starting at the
    inlet (zero thickness there), integrated with Aungier's (Sec. 9.2)
    trapezoidal-like closure on the inlet, mean and throat velocities:

        theta = Cf rho_avg / rho_th ((V_in/V_th)^5 + (V_mid/V_th)^5 + 1) L / 8
    """
    vel_mid = (vel_in + vel_th) / 2
    rho_avg = (rho_in + rho_th) / 2
    velocity_term = (vel_in / vel_th) ** 5 + (vel_mid / vel_th) ** 5 + 1
    return friction_coeff * rho_avg / rho_th * velocity_term * path_length / 8


class IsentropicThroatEnthalpy(EquationBase):
    """Static enthalpy at the throat pressure along the inlet (total)
    isentrope."""

    config = EquationConfig(
        input_pair=cp.PSmass_INPUTS,
        out_properties=(_thrm.Enthalpy,),
    )

    def residual(
        self,
        p_th: n0.oth.ThrPressure.Hint,
        s_in: n0.tot.Entropy.Hint,
        h_is: n0.oth.Enthalpy_Is.Hint,
    ):
        return h_is - self.eos(p_th, s_in)


class KineticEnergyLossEntropy(EquationBase):
    """
    Throat entropy from a kinetic-energy loss coefficient ``e`` at the
    throat static pressure,

        V^2 = (1 - e) V_is^2,   h_th = h0 - (1 - e) (h0 - h_is),
        s_th = s(h_th, p_th),

    imposed on the node's static entropy (the entropy ``SimpleThroat``
    expands to). Needs ``IsentropicThroatEnthalpy`` for ``h_is``.
    """

    config = EquationConfig(
        input_pair=cp.HmassP_INPUTS,
        out_properties=(_thrm.Entropy,),
    )

    def residual(
        self,
        p_th: n0.oth.ThrPressure.Hint,
        h0: n0.tot.Enthalpy.Hint,
        h_is: n0.oth.Enthalpy_Is.Hint,
        e_th: ThroatLossCoeff.Hint,
        s_th: n0.stc.Entropy.Hint,
    ):
        h_th = h0 - (1 - e_th) * (h0 - h_is)
        return s_th - self.eos(h_th, p_th)


class ThroatBoundaryLayerBlockage(EquationBase):
    """
    Effective area of a throat made of ``NumBlades`` rectangular passages of
    width ``ThroatWidth`` and height ``Height``, blocked by the displacement
    thickness on both blade surfaces and both endwalls:

        A_th = Z (w - 2 delta*) (b - 2 delta*),   delta* = H theta,

    with the momentum thickness ``theta`` grown from the inlet (node total
    state, velocity ``V_mag``) to the throat along ``ThroatPathLength``
    (see ``aungier_momentum_thickness``).
    """

    config = EquationConfig(
        input_pair=cp.PT_INPUTS,
        out_properties=(_thrm.Density, _thrm.SpeedSound),
    )

    def residual(
        self,
        p_th: n0.oth.ThrPressure.Hint,
        T_th: n0.oth.ThrTemperature.Hint,
        mach_th: n0.kin.MachThroat.Hint,
        rho_in: n0.tot.Density.Hint,
        vel_in: n0.kin.V_mag.Hint,
        cf: ThroatFrictionCoeff.Hint,
        path_len: ThroatPathLength.Hint,
        width: n0.geo.ThroatWidth.Hint,
        height: n0.geo.Height.Hint,
        n_blades: n0.geo.NumBlades.Hint,
        delta_star: n0.oth.DispThick.Hint,
        A_th: n0.geo.ThroatArea.Hint,
    ):
        rho_th, a_th = self.eos(p_th, T_th)
        theta = aungier_momentum_thickness(
            cf, rho_in, rho_th, vel_in, mach_th * a_th, path_len
        )

        r1 = delta_star - SHAPE_FACTOR * theta
        r2 = A_th - n_blades * (width - 2 * delta_star) * (height - 2 * delta_star)
        return r1, r2


def boundary_layer_entropy(rho, vel, temp, width, height, n_blades, theta):
    """
    Entropy rise [J/kg/K] at a rectangular throat whose boundary layer of
    momentum thickness ``theta`` carries all the entropy generated by
    dissipation, the bulk flow being isentropic (Denton): the boundary layer
    of total thickness ``delta`` takes T Sdot = 1/2 rho V^3 A_E, with A_E
    the area blocked by the energy thickness ``delta_E``, over its mass flow
    rho V (A_delta - A_delta*). Returns the boundary-layer, area-averaged
    and mass-averaged (mixed-out) entropy rises; NaN once the blade boundary
    layers merge across the throat (no isentropic core left). Plain floats.
    """
    delta = total_by_momentum() * theta
    if delta >= width / 2:
        return np.nan, np.nan, np.nan

    geom_area = n_blades * width * height
    area_delta = blocked_area(width, height, n_blades, delta)
    area_disp = blocked_area(width, height, n_blades, SHAPE_FACTOR * theta)
    area_energy = blocked_area(width, height, n_blades, energy_by_momentum() * theta)

    entropy_flow = 0.5 * rho * vel**3 * area_energy / temp
    bl_mass_flow = rho * vel * (area_delta - area_disp)
    if bl_mass_flow == 0:
        return 0.0, 0.0, 0.0

    ds_bl = entropy_flow / bl_mass_flow
    ds_area_avg = area_delta / geom_area * ds_bl
    ds_mass_avg = entropy_flow / (rho * vel * (geom_area - area_disp))
    return ds_bl, ds_area_avg, ds_mass_avg


class ThroatProbe(BladeRow):
    """Copy of a blade row whose exit is a throat state of the row, used to
    evaluate the row's loss models at the critical state (Anderson et al.
    2025, J. Turbomach. 147(4) 041002, Sec. 3.7).

    Give it the geometry, shaft and loss equations of the row it probes
    (new instances), without the outlet boundary conditions. Its exit leaves
    at the gauging (metal) angle (the default ``ZeroDeviation``), so its mass
    flow rho w A_exit cos(beta_g) is the throat mass flow rho w A_th, at a
    velocity imposed by ``ProbeExitVelocity``. Its inlet is not linked to the
    previous component of the network: ``link_throat_probe`` ties it to the
    probed row's inlet by ``PROBE_INLET_LINK`` (static and total state, flow
    velocity and angle, geometry), and it has no mass conservation: its exit
    mass flow is the throat one, its inlet the row's actual inlet.

    Unlike Anderson's critical inlet velocity (the inlet velocity carrying
    the critical mass flow), the inlet is the actual one: at a rotor inlet
    near absolute M = 1 the critical inlet velocity is ill-defined (rho V
    flat in V) and would move the rothalpy, -U dV_t, with the probe's exit
    velocity. The two agree at the onset of choking.
    """

    from_previous_node = []
    base_equations = [
        (eq, pos)
        for eq, pos in BladeRow.base_equations
        if (eq, pos) not in ((MeridionalGeometry, 0), (MassConservation, (0, 1)))
    ]


PROBE_INLET_LINK = [
    _thrm_stc.Entropy,
    _thrm_tot.Enthalpy,
    _kin.FlowAngleAbs,
    _kin.V_mag,
    _geo.Rmid,
    _geo.Height,
    _geo.MeridionalAngle,
    _geo.RDistr,
    _geo.HDistr,
]
"""Variables of a ``ThroatProbe`` inlet equated to the probed row's inlet"""


def link_throat_probe(system, row_inlet: int, probe_inlet: int) -> None:
    """Tie the inlet node of a ``ThroatProbe`` to the inlet node of the row
    it probes (absolute node indices of ``system``)."""
    for spec in PROBE_INLET_LINK:
        system.add_equalities((spec.at_node(row_inlet), spec.at_node(probe_inlet)))


class ProbeExitVelocity(EquationBase):
    """Exit (relative) velocity of a ``ThroatProbe`` (node 1) at a relative
    ``offset`` from the critical velocity of the probed row (node 0, its
    inlet): W_1 = w_crit (1 + offset)."""

    def __init__(self, offset: float, scaling_factor=None):
        self.offset = offset
        super().__init__(scaling_factor)

    def residual(
        self,
        w_crit: CriticalVelocity.Hint,
        w1: n1.kin.W_mag.Hint,
    ):
        return w1 - w_crit * (1 + self.offset)


class CriticalStateFromProbes(EquationBase):
    """Critical state of a row (node 0, its inlet) from its two throat
    probes, at w_crit (1 - PROBE_OFFSET) (node 1, exit of the first) and
    w_crit (1 + PROBE_OFFSET) (node 2, exit of the second): the mass flow is
    at its maximum between them,

        (m_2 - m_1) / (m_1 + m_2) / PROBE_OFFSET = 0,

    with the row's losses evaluated by its loss models at the probes'
    throat states, i.e. at the critical state. The critical mass flow
    (``ThrMassFlow``) and Mach number (``MachThroat``) are the probes'
    means, used by ``adet.deviation.AndersonSupersonicDeviation``.

    For seeding, the stationarity is blended with w_crit = w_seed by the
    homotopy weight lambda (``CriticalHomotopy``, 1 for the critical state;
    ``CriticalVelocitySeed``): at lambda = 0 the probes are evaluated at a
    given velocity, which can be marched up to the mass-flow maximum.
    """

    def residual(
        self,
        mf_th: n0.oth.ThrMassFlow.Hint,
        mach_th: n0.kin.MachThroat.Hint,
        mf1: n1.oth.TotMassFlow.Hint,
        mach1: n1.kin.RelMach.Hint,
        mf2: n2.oth.TotMassFlow.Hint,
        mach2: n2.kin.RelMach.Hint,
        w_crit: CriticalVelocity.Hint,
        lam: CriticalHomotopy.Hint,
        w_seed: CriticalVelocitySeed.Hint,
    ):
        stationary = (mf2 - mf1) / (mf1 + mf2) / PROBE_OFFSET
        r0 = lam * stationary + (1 - lam) * (w_crit / w_seed - 1)
        r1 = mf_th - (mf1 + mf2) / 2
        r2 = mach_th - (mach1 + mach2) / 2
        return r0, r1, r2
