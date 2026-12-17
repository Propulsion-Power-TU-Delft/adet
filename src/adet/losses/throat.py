"""
Throat models for choking mass-flow studies: a kinetic-energy loss at the
throat, and the boundary-layer blockage of a rectangular throat.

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
"""

import CoolProp as cp
import numpy as np

from adet.equations.base_equation import EquationBase, EquationConfig
from adet.equations.utils import safe_max
from adet.variables import NodeVariables, ThermoVariables
from adet.varspec import VarSpec

n0 = NodeVariables(0)
_thrm = ThermoVariables()

SHAPE_FACTOR = 9 / 7
"""Shape factor delta* / theta of the 1/7-power-law profile"""

ThroatLossCoeff = VarSpec('e_throat', '', 0.0, node=0)
"""Kinetic-energy loss coefficient at the throat, V^2 = (1 - e) V_is^2"""

ThroatFrictionCoeff = VarSpec('cf_throat', '', 0.002, node=0)
"""Skin-friction coefficient of the inlet -> throat boundary layer"""

ThroatPathLength = VarSpec('l_throat', 'm', 0.01, node=0)
"""Length of the inlet -> throat path along which the boundary layer grows"""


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
