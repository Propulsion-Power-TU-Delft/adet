"""
Performance of the Eckardt rotor O centrifugal compressor (air, 20 radial-ending
blades, vaneless diffuser), validated against the measured speedlines.

Steps (each solution is the initial guess of the next):
1. Impeller alone, isentropic, at the starting point (RPM_START, M_START)
2. Impeller alone with slip and losses, same point
3. Stage (impeller + vaneless diffuser) with losses, same point: starting point,
   wake-fraction ramp anchored at the isentropic choke estimate (provisional)
4. Choke mass flow at the starting speed: maximum mass flow of the model
   4a continuation to the base point (below the wake-fraction ramp)
   4b anchor of the ramp moved below the base flow (wake fraction at its cap)
   4c mass flow raised until no converged physical solution (choke)
   4d limiting element from the Jacobian
   4e starting point re-solved with the ramp anchored at the choke
5. Speedlines
   5a base point, choke and limiting element of every other speed (as 4a-4d)
   5b points from the choke mass flow down to the surge estimate (zero slope of
      the total-to-static pressure ratio)
6. Post-processing: comparison with the measurements, loss breakdowns
7. Output: printed tables and plots

Choke: relative Mach number of one at the inducer throat, or meridional Mach
number approaching one at a station of the impeller or diffuser.
The choking loss (AungierChoking) is an internal loss, active when the throat
area is below 1.1 times the critical area.

Measured data: data/opencases/eckardt_O, both from the DFVLR map in Japikse 1987,
Fig. 3: pressure ratio at the measured points, efficiency eta_s,04 read from the
iso-efficiency lines of the map (used in the comparison tables); the map extends
beyond the throttle-ring curve. Plotted as well: the stage with the throttle ring
at the diffuser outlet (Eckardt 1977, Fig. 4.9), from Meroni 2018, Fig. 4.7
(10000 to 16000 rpm, *_throttle_ring.csv; README there).
"""

import csv
import logging
from copy import deepcopy
from pathlib import Path

import casadi as cs
import CoolProp as cp
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from pint import Quantity
from tabulate import tabulate

from adet.assemblers import CasadiSystem
from adet.components import BladeRow
from adet.components.blade_row import StanitzVanelessDiffuser
from adet.components.connections import Inlet, Shaft
from adet.components.network import ComponentNetwork
from adet.deviation import QiuSlip, ZeroDeviation
from adet.equations.base_equation import EquationBase, EquationConfig, LossApplier
from adet.equations.control_volumes import (
    ChokingArea,
    LeadingEdgeThroat,
    OptimalIncidence,
    ThroatVelocity,
)
from adet.equations.definitions import (
    EffectiveBladeNumber,
    IsentropicProperties,
)
from adet.equations.fundamental import EulerEquation
from adet.equations.geometrical import HydraulicQuantities, MinimalCamberLine
from adet.equations.nondimensional import TotalTotalPressureRatio
from adet.fluid.settings import FluidSettings
from adet.losses.basic import IsentropicLink
from adet.losses.compressors.centrifugal import (
    AungierChoking,
    BladeLoadingCoppage,
    ClearanceBrasz,
    IncidenceGalvas,
    LeakageAungier,
    MixingJohnstonDean,
    RecirculationCoppage,
    SkinFrictionJansen,
)
from adet.losses.shared import DiskFricDailyNece
from adet.losses.stationary.diffuser import DiffuserFrictionCoefficient
from adet.solution import solve_root_problem
from adet.tools.coolprop_utils import DebugAbstractState
from adet.tools.loggers import setup_logger
from adet.variables import NodeVariables, ThermoVariables

logger = logging.getLogger(__name__)
setup_logger(logger)

n0 = NodeVariables(0)
n1 = NodeVariables(1)

# ==================================================================
# Case: fluid, inlet state, measured speedlines
# ==================================================================

FLUID_REFPROP = 'AIR'  # Fluid, REFPROP equation of state
PT_IN = 101325.0  # Inlet total pressure [Pa]
TT_IN = 288.15  # Inlet total temperature [K]
SPEEDS = [10000, 12000, 14000, 16000, 18000]  # Speedlines [rpm]
# Measured speedlines, sources in the README of the folder
DATA_DIR = Path(__file__).resolve().parents[3] / 'data' / 'opencases' / 'eckardt_O'

# ==================================================================
# Geometry
# ==================================================================

R1_HUB = 0.045  # Inlet hub radius [m]
R1_SHROUD = 0.14  # Inlet shroud radius [m]
R2 = 0.2  # Impeller outlet radius [m]
H2 = 0.026  # Impeller outlet blade height [m]
LAX = 0.13  # Impeller axial length [m]
NUM_BLADES = 20  # Main blades
NUM_SPLITTERS = 0  # Splitter blades
BETA1_BLADE = np.radians([-32.0, -50.0, -63.0])  # Inlet blade angle, hub/mid/shroud
BETA2_BLADE = np.radians(0.0)  # Outlet blade angle, radial ending blades
H_PINCH = 0.01362  # Diffuser height after the pinch [m]
R_PINCH = 0.338  # Pinch end radius [m], = R3: the pinch spans the whole diffuser
R3_R2 = 1.69  # Diffuser outlet / inlet radius
TIP_CLEARANCE_IN = 0.000372  # Tip clearance at the inlet [m]
TIP_CLEARANCE_OUT = 0.000372  # Tip clearance at the outlet [m]
BF_CLEARANCE = 0.000372  # Back face clearance [m]
ROUGHNESS = 2e-6  # Absolute wall roughness [m]
T_LE_MIN, T_LE_MAX = 0.00211, 0.00211  # Leading edge thickness, tip / hub [m]
T_TE_MIN, T_TE_MAX = 0.00108, 0.00108  # Trailing edge thickness, tip / hub [m]

# ==================================================================
# Model options and loss coefficients
# ==================================================================

NUM_SPAN = 1
INCLUDE_DIFFUSER = True  # Vaneless diffuser with pinch (R2 -> R_pinch -> R3)
N_DIFF_STEPS = 20  # Vaneless diffuser marching steps

INC_COEFF = 0.5  # Galvas incidence coefficient, 0.5 to 0.7 (Oh et al. 1997)
K_DIFF = 0.01  # Diffuser friction constant, Dubitsky and Japikse (2008) Eq. (6)
BL_LOADING_COEFF = 0.75  # Coppage diffusion factor constant, blade loading loss
# Diffusion factor constant of the recirculation loss, separate from the blade
# loading one: 0.75, Coppage et al. (1956) and Oh et al. (1997) Table 5
RECIRC_DIFF_COEFF = 0.75

MIN_WAKE_FRAC = 0.2  # Johnston-Dean wake fraction limits
MAX_WAKE_FRAC = 0.45
MIX_DEPTH_RATIO = 1.0  # Johnston-Dean B, diffuser inlet depth / impeller tip depth
WAKE_FRAC_THRES = 0.55  # Start of the wake fraction ramp (scaled with choke mass flow)
WAKE_RAMP = 'linear'  # Wake fraction ramp: 'linear' or 'geometric'

# ==================================================================
# Numerics: solver, initial guesses, starting point, speedline resolution
# ==================================================================

RES_TOL = 1e-6  # Max scaled residual of an accepted solution
# IPOPT options of the starting solves and of the last resort of the continuation.
# Iteration limit, not wall time: results independent of the machine load.
# Measured (steps 1-3, 15 starting points): converged 24-104 iterations, failed
# solves end themselves (infeasibility detected) after 34-243; the wall time is
# only a safety net (no measured solve above 25 s)
IPOPT_OPTS = {
    'error_on_fail': False,
    'ipopt.max_iter': 500,
    'ipopt.max_wall_time': 600,
}

BOUNDS = {
    n0.stc.Pressure.Glob: (1e3, 1e6),
    n0.stc.Temperature.Glob: (200.0, 600.0),
    n0.oth.ThrPressure.Glob: (1e3, 1e6),
    n0.oth.ThrTemperature.Glob: (200.0, 600.0),
    n0.oth.ChkPressure.Glob: (1e3, 1e6),
    n0.oth.ChkTemperature.Glob: (200.0, 600.0),
}

# Impeller + diffuser: keep the solver on the subsonic branch of the diffuser
# (continuity: rho V_m has its maximum at V_m = a, meridional Mach number 1; the
# absolute Mach number can exceed 1 at large flow angles)
BOUNDS_DIFFUSER = {**BOUNDS, n0.kin.MerMach.Glob: (0.0, 0.95)}

GUESSES = {
    n0.stc.Pressure.Glob: 1.2 * PT_IN,
    n0.stc.Temperature.Glob: TT_IN + 10.0,
}
WAKE_FRAC_GUESS = 0.5  # Fixed wake fraction in step 1 (isentropic impeller)

# Starting point of the continuation (first solution with losses, speed of the
# first choke search); not the design point. Design point of the stage (Eckardt
# 1977, Table 4.1, standard inlet state): 18000 rpm, 7.16 kg/s, pi_t,02 = 3.014,
# pi_t,05 = 2.683, eta_i,02 = 0.91, eta_i,05 = 0.80
RPM_START = 14000  # Speed of the starting point [rpm]
# Mass flow of the starting point / choke mass flow estimate at RPM_START
# (choke_massflow_estimate)
START_FRAC = 0.9

# Speedlines: SPDL_PTS points evenly spaced from the choke mass flow down to
# SPDL_MIN_FRAC x choke, kept down to the surge estimate (zero slope of PR_ts)
SPDL_PTS = 100  # Number of speedline points
SPDL_MIN_FRAC = 0.1

# ==================================================================
# Run and output
# ==================================================================

RUN_SPEEDLINES = True
SHOW_PLOTS = True

thrm = ThermoVariables()

real_state = DebugAbstractState('REFPROP', FLUID_REFPROP)

fluid_settings = FluidSettings(
    fluid_state=real_state,
    update_variables=(
        thrm.Pressure,
        thrm.Temperature,
    ),  # Thermodynamic iteration variables
    update_length=2,  # Single phase => Two update vars
)

# ==================================================================
# Loss split and equation sets
# ==================================================================


# Loss formulation of Oh, Yoon and Chung (1997), Eqs. (1) and (2) and text:
# - internal losses: h(p_t1, s0) - h_t0 = w - Dh_int, w the Euler work (Eq. 1,
#   real-gas form): they reduce the isentropic enthalpy rise one-for-one
# - parasitic losses: "an increase in impeller discharge stagnation enthalpy
#   without any corresponding increase in pressure": h_t1 - h_t0 = w + Dh_ext
#   (all of them into the through-flow at the impeller outlet, adiabatic casing)
# - efficiency eta_tt = dh_is / (h_t1 - h_t0), Eq. (2), the actual input enthalpy
#   change including the parasitic work


class EulerWithParasitic(EquationBase):
    """
    Impeller energy balance with the parasitic losses as heat of the
    through-flow: h_t1 - h_t0 = U1 Vt1 - U0 Vt0 + Dh_disk + Dh_recirculation
    + Dh_leakage (replaces EulerEquation of the impeller in switch_to_losses)
    """

    def residual(
        self,
        vt0: n0.kin.V_tan.Hint,
        vt1: n1.kin.V_tan.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        u0: n0.kin.BladeSpeed.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        dht_disk1: n1.loss.Dht_disk.Hint,
        dht_leakage1: n1.loss.Dht_leakage.Hint,
    ):
        dht_ext = dht_disk1 + dht_recirc1 + dht_leakage1
        return (ht1 - ht0) - (u1 * vt1 - u0 * vt0) - dht_ext


class LossPicker(LossApplier):
    """
    Loss split of Oh et al. (1997): internal losses reduce the isentropic
    enthalpy rise, parasitic (external) losses heat the through-flow
    (EulerWithParasitic):
    - r1: h(p_t1, s0) - h_t0 = w - Dh_int, Eq. (1), with w = h_t1 - h_t0 - Dh_ext
      the Euler work
    - r2: eta_tt (h_t1 - h_t0) = h(p_t1, s0) - h_t0, Eq. (2)
    The outlet entropy follows from (p_t1, h_t1): it contains the entropy of the
    internal losses and of the parasitic heat
    """

    config = EquationConfig(
        input_pair=cp.PSmass_INPUTS,
        out_properties=(thrm.Enthalpy,),
    )

    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        dht_skin1: n1.loss.Dht_skin.Hint,
        dht_loading1: n1.loss.Dht_loading.Hint,
        dht_clearance1: n1.loss.Dht_clearance.Hint,
        dht_mixing1: n1.loss.Dht_mixing.Hint,
        dht_incidence1: n1.loss.Dht_incidence.Hint,
        dht_leakage1: n1.loss.Dht_leakage.Hint,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        dht_disk1: n1.loss.Dht_disk.Hint,
        dht_choking1: n1.loss.Dht_choking.Hint,
        eta_tt1: n1.ndim.EtaTT.Hint,
        pt1: n1.tot.Pressure.Hint,
    ):
        # Channel losses
        dht_int = (
            0.0
            + dht_skin1
            + dht_incidence1
            + dht_mixing1
            + dht_loading1
            + dht_clearance1
            + dht_choking1
        )
        # Parasitic losses
        dht_ext = 0.0 + dht_disk1 + dht_recirc1 + dht_leakage1

        tot_hmass_is1 = self.eos(pt1, s0)

        work_in = ht1 - ht0  # Euler work + parasitic losses
        euler = work_in - dht_ext

        # Residuals: Oh et al. (1997) Eqs. (1) and (2)
        r1 = (tot_hmass_is1 - ht0) - (euler - dht_int)
        r2 = work_in * eta_tt1 - (tot_hmass_is1 - ht0)

        return r1, r2


EQS_ISENTROPIC = {
    ZeroDeviation(): 1,  # No slip
    IsentropicLink(): (0, 1),
}

EQS_WITH_LOSSES = {
    # *** SLIP
    QiuSlip(): 1,
    HydraulicQuantities(): (0, 1),
    # *** Auxiliary
    OptimalIncidence(): 0,
    # *** LOSS MODELS
    IncidenceGalvas(): (0, 1),
    BladeLoadingCoppage(): (0, 1),
    SkinFrictionJansen(): (0, 1),
    MixingJohnstonDean(ramp=WAKE_RAMP): 1,
    ClearanceBrasz(): (0, 1),
    DiskFricDailyNece(): (0, 1),
    RecirculationCoppage(): (0, 1),
    LeakageAungier(): (0, 1),
    AungierChoking(): (0, 1),
}

LOSS_SPECS = {
    # Internal
    'Skin friction': n1.loss.Dht_skin,
    'Incidence': n1.loss.Dht_incidence,
    'Clearance': n1.loss.Dht_clearance,
    'Mixing': n1.loss.Dht_mixing,
    'Blade loading': n1.loss.Dht_loading,
    'Choking': n1.loss.Dht_choking,
    # Parasitic
    'Disk friction': n1.loss.Dht_disk,
    'Recirculation': n1.loss.Dht_recirculation,
    'Leakage': n1.loss.Dht_leakage,
}

# ==================================================================
# Derived geometry and choke mass flow estimates
# ==================================================================


# *** Inlet blade metal angle and thickness distributions
def convert_to_cell_centers(distr: NDArray):
    return np.array([(distr[i] + distr[i + 1]) / 2 for i, _ in enumerate(distr[:-1])])


rad_edges = np.linspace(R1_HUB, R1_SHROUD, NUM_SPAN + 1)
rad_distr = convert_to_cell_centers(rad_edges)
R1_MID = (R1_HUB + R1_SHROUD) / 2  # Assumption: `mid` is the arithmetic mean
angle_distr = np.interp(rad_distr, [R1_HUB, R1_MID, R1_SHROUD], BETA1_BLADE)
thick_distr = np.interp(rad_distr, [R1_HUB, R1_SHROUD], [T_LE_MAX, T_LE_MIN])

if NUM_SPAN == 1:
    angle_distr = np.array([BETA1_BLADE[1]])
    thick_distr = np.array([(T_LE_MIN + T_LE_MAX) / 2])


def compute_throat_area(num_points: int = 201) -> float:
    """
    Inlet throat area of the main blades, integrated along the span
    A_th = int_hub^tip (2 pi r cos(beta_bl) - Nbl t_le) dr
    """
    rr = np.linspace(R1_HUB, R1_SHROUD, num_points)
    beta = np.interp(rr, [R1_HUB, R1_MID, R1_SHROUD], BETA1_BLADE)
    thick = np.interp(rr, [R1_HUB, R1_SHROUD], [T_LE_MAX, T_LE_MIN])
    width = 2 * np.pi * rr * np.cos(beta) - NUM_BLADES * thick
    return float(np.sum((width[1:] + width[:-1]) / 2 * np.diff(rr)))


throat_area = compute_throat_area()
annulus_area = np.pi * (R1_SHROUD**2 - R1_HUB**2)
print(f'Throat area: {throat_area:.4e} m2 (annulus {annulus_area:.4e} m2)')


def sonic_relative_state(rpm: float) -> tuple[float, float]:
    """
    Density [kg/m3] and speed of sound [m/s] of the sonic relative state at the
    inducer: isentropic from the inlet total state, relative total enthalpy from
    the rothalpy at the rms inlet radius (axial inlet: h_rt = h_t0 + U^2/2)
    """
    real_state.update(cp.PT_INPUTS, PT_IN, TT_IN)
    h_t0, s_0 = real_state.hmass(), real_state.smass()
    r_rms = np.sqrt((R1_HUB**2 + R1_SHROUD**2) / 2)
    h_rt = h_t0 + (rpm * np.pi / 30 * r_rms) ** 2 / 2
    # Sonic state h + a^2 / 2 = h_rt at s_0, by bisection on h
    h_lo, h_hi = 0.5 * h_rt, h_rt
    for _ in range(60):
        h = (h_lo + h_hi) / 2
        real_state.update(cp.HmassSmass_INPUTS, h, s_0)
        if h + real_state.speed_sound() ** 2 / 2 > h_rt:
            h_hi = h
        else:
            h_lo = h
    return float(real_state.rhomass()), float(real_state.speed_sound())


def choke_massflow_estimate(rpm: float) -> float:
    """
    Choke mass flow estimate [kg/s]: sonic relative flow through the inducer
    throat area (sonic_relative_state). Upper bound of the maximum mass flow of
    the model when the impeller chokes; it sets the scale of the starting point,
    of the base points and of the first steps of the choke search
    (choke_mass_flow), not its result
    """
    rho_sonic, a_sonic = sonic_relative_state(rpm)
    return rho_sonic * a_sonic * throat_area


MASS_CHOKES = [choke_massflow_estimate(rpm) for rpm in SPEEDS]

# Throat velocity of OptimalIncidence (continuity inlet -> throat with an
# isentropic throat density): two roots, subsonic and supersonic. The IPOPT
# solves are bounded by the largest sonic relative velocity of the speeds (the
# supersonic root lies above it away from choke); physical_checks rejects any
# solution with a supersonic throat (throat_mach)
W_THROAT_MAX = max(sonic_relative_state(rpm)[1] for rpm in SPEEDS)
BOUNDS_LOSSES = {**BOUNDS_DIFFUSER, ThroatVelocity.Glob: (0.0, W_THROAT_MAX)}
M_START = START_FRAC * MASS_CHOKES[SPEEDS.index(RPM_START)]
print(
    'Choke mass flow estimates (inducer throat): '
    + ', '.join(f'{rpm} rpm {m:.3f} kg/s' for rpm, m in zip(SPEEDS, MASS_CHOKES))
)


def diffuser_stations(num_steps: int) -> tuple[NDArray, NDArray]:
    """
    Radii and wall spacing of the vaneless diffuser marching stations: linear
    pinch from (R2, H2) to (R_pinch, H_pinch), then parallel walls up to R3.
    The steps are uniform within each section and split by section length.
    If R_pinch >= R3 the pinch spans the whole diffuser (no parallel section).
    """
    r3 = R3_R2 * R2
    if R_PINCH >= r3:
        radii = np.linspace(R2, r3, num_steps + 1)
        heights = np.interp(radii, [R2, r3], [H2, H_PINCH])
        return radii, heights
    pinch_steps = round(num_steps * (R_PINCH - R2) / (r3 - R2))
    pinch_steps = min(max(pinch_steps, 1), num_steps - 1)
    radii = np.concatenate(
        [
            np.linspace(R2, R_PINCH, pinch_steps + 1),
            np.linspace(R_PINCH, r3, num_steps - pinch_steps + 1)[1:],
        ]
    )
    heights = np.interp(radii, [R2, R_PINCH, r3], [H2, H_PINCH, H_PINCH])
    return radii, heights


def diffuser_hydraulic_diameter() -> float:
    """
    Hydraulic diameter of the impeller exit passage used in the diffuser friction
    coefficient: D_hyd = 4 A / P with A = (2 pi R2 / (Nbl + Nsplit) - t_te) H2
    """
    width = 2 * np.pi * R2 / (NUM_BLADES + NUM_SPLITTERS) - (T_TE_MIN + T_TE_MAX) / 2
    return float(4 * width * H2 / (2 * (width + H2)))


diff_radii, diff_heights = diffuser_stations(N_DIFF_STEPS)
diff_hyd_diam = diffuser_hydraulic_diameter()
print(f'Diffuser: {N_DIFF_STEPS} steps, D_hyd = {diff_hyd_diam * 1e3:.4f} mm')

# ==================================================================
# Network: inlet, shaft and components
# ==================================================================

# +++ Inlet
inlet = Inlet(
    boundary_conditions={
        n0.tot.Pressure: PT_IN,
        n0.tot.Temperature: TT_IN,
        n0.kin.FlowAngleAbs: Quantity(0.0, 'rad'),  # No IGV
        n0.oth.TotMassFlow: M_START,
    }
)
# +++ Shafts
shaft = Shaft(
    omega=Quantity(RPM_START, 'rpm'),
    is_constrained=True,
)


def fresh_equations(equations: dict) -> dict:
    """New instances of the equations, one set per network (options kept)"""
    return {deepcopy(eq): pos for eq, pos in equations.items()}


# +++ Flow Components
def make_impeller() -> BladeRow:
    return BladeRow(
        name='impeller',
        shaft=shaft,
        bound_cond={
            # *** Node 0 ***
            # > Geometry
            # - Meridional
            n0.geo.Rhub: R1_HUB,
            n0.geo.Rtip: R1_SHROUD,
            n0.geo.MeridionalAngle: Quantity(0, 'deg'),
            n0.geo.ThroatArea: throat_area,
            # - Blade
            n0.geo.MetalAngle: angle_distr,
            n0.geo.MetalAngleHub: BETA1_BLADE[0],
            n0.geo.MetalAngleTip: BETA1_BLADE[-1],
            n0.geo.BldThick: thick_distr,
            # *** Node 1 ***
            # > Geometry
            n1.geo.MeridionalAngle: Quantity(90, 'deg'),
            n1.geo.Rmid: R2,
            n1.geo.Height: H2,
            n1.geo.MetalAngle: BETA2_BLADE,
            n1.geo.BldThick: (T_TE_MIN + T_TE_MAX) / 2,
            n1.geo.MerChord: LAX,
            n1.geo.NumBlades: NUM_BLADES,
            n1.geo.NumSplitters: NUM_SPLITTERS,
            # > Loss coefficients contributors
            n0.oth.IncCoeff: INC_COEFF,
            n1.geo.BackClearance: BF_CLEARANCE,
            n0.geo.TipClearance: TIP_CLEARANCE_IN,
            n1.geo.TipClearance: TIP_CLEARANCE_OUT,
            n1.geo.AbsRoughness: ROUGHNESS,
            n1.oth.BlLoadingCoeff: BL_LOADING_COEFF,
            n1.oth.RecircDiffCoeff: RECIRC_DIFF_COEFF,
            n1.oth.MinWakeFrac: MIN_WAKE_FRAC,
            n1.oth.MaxWakeFrac: MAX_WAKE_FRAC,
            n1.oth.WakeFracThres: WAKE_FRAC_THRES,
            n1.oth.MixDepthRatio: MIX_DEPTH_RATIO,
            n1.oth.WakeFrac: WAKE_FRAC_GUESS,
            n1.oth.ChokeMassflow: MASS_CHOKES[SPEEDS.index(RPM_START)],
        },
        extra_equations={
            MinimalCamberLine(): (0, 1),
            EffectiveBladeNumber(): 1,
            # *** Enthalpy based Losses
            IsentropicProperties(): (0, 1),
            # *** Inlet throat
            LeadingEdgeThroat(): 0,
            ChokingArea(): 0,
            **fresh_equations(EQS_ISENTROPIC),
        },
    )


# +++ Vaneless diffuser, Stanitz model (Dubitsky and Japikse 2008), one
# component per marching step, friction coefficient from Eq. (6)
def make_diffuser_steps() -> list[StanitzVanelessDiffuser]:
    return [
        StanitzVanelessDiffuser(
            f'diffuser_{k}',
            bound_cond={
                n0.oth.DiffFricConst: K_DIFF,
                n0.geo.HydDiam: diff_hyd_diam,
                n1.geo.Rmid: r_out,
                n1.geo.Height: h_out,
            },
            extra_equations={DiffuserFrictionCoefficient(): 0},
        )
        for k, (r_out, h_out) in enumerate(zip(diff_radii[1:], diff_heights[1:]))
    ]


def build_network(with_diffuser: bool) -> tuple[ComponentNetwork, BladeRow]:
    """Impeller, optionally followed by the vaneless diffuser steps"""
    impeller = make_impeller()
    diffuser_steps = make_diffuser_steps() if with_diffuser else []
    components = [impeller, *diffuser_steps]

    ntw = ComponentNetwork(
        fluid_settings=fluid_settings,
        inlet=inlet,
        backend=CasadiSystem(num_span=NUM_SPAN),
        components=components,
    )

    # Impeller and stage pressure ratios
    ntw.system.add_equation(TotalTotalPressureRatio(), (0, 1))
    if diffuser_steps:
        ntw.system.add_equation(TotalTotalPressureRatio(), (0, 2 * len(components) - 1))
    ntw.system.add_spanwise_constants(n0.kin.V_mer, n0.geo.HDistr)
    impeller.set_spanwise_constant(n1.stc.Pressure)
    for step in diffuser_steps:
        step.set_spanwise_constant(n1.stc.Pressure)

    return ntw, impeller


def switch_to_losses(ntw: ComponentNetwork, impeller: BladeRow):
    """Replace the isentropic impeller model with slip and loss models"""
    for eq, pos in EQS_ISENTROPIC.items():
        impeller.remove_equation(eq.__class__, pos)
    for eq, pos in fresh_equations(EQS_WITH_LOSSES).items():
        impeller.add_equation(eq, pos)
    # Parasitic losses into the through-flow enthalpy (EulerWithParasitic)
    impeller.remove_equation(EulerEquation, (0, 1))
    impeller.add_equation(EulerWithParasitic(), (0, 1))

    # Remove fixed wake fraction -> Dynamic
    ntw.system.data.boun_cond.pop(n1.oth.WakeFrac)
    ntw.system.add_equation(LossPicker(), (0, 1))
    ntw.build()


# Stage outlet: diffuser outlet (impeller outlet without diffuser)
last_node = 2 * (1 + N_DIFF_STEPS * INCLUDE_DIFFUSER) - 1
nN = NodeVariables(last_node)


def stationary_parts() -> list[tuple[str, NodeVariables, NodeVariables]]:
    """Name, inlet and outlet node of the stationary parts after the impeller"""
    return [('diffuser', n1, nN)] if INCLUDE_DIFFUSER else []


# ==================================================================
# Solver helpers: residuals, choke diagnostics, solves, initial guesses
# ==================================================================

_residual_functions: dict[int, tuple] = {}  # id(system) -> (expressions, function)


def max_residual(system: CasadiSystem, sol: NDArray, kn: list[NDArray]) -> float:
    """
    Infinity norm of the scaled residual vector. The residual function is built
    once per build of the system (rebuilding it costs more than a KINSOL solve)
    """
    cached = _residual_functions.get(id(system))
    if cached is None or cached[0] is not system.residual_expr:
        cached = (system.residual_expr, system.make_residual_function())
        _residual_functions[id(system)] = cached
    residuals = np.array(cached[1](sol, np.concatenate(kn)))
    return float(np.max(np.abs(residuals)))


_jacobian_functions: dict[int, tuple] = {}  # id(system) -> (expressions, function)


def element_of(node: int) -> str:
    """Element of a station (outlet node of the element)"""
    return 'impeller' if node <= 1 else 'diffuser'


def choke_flag(
    system: CasadiSystem, sol: NDArray, kn: list[NDArray]
) -> tuple[str, int, float, float]:
    """
    Element limiting the mass flow, at a maximum mass flow point. There the
    Jacobian of the residuals (mass flow fixed) is singular: its null vector is
    zero upstream of the limiting station and largest on it. The inlet node of an
    element is the same station as the outlet node of the previous one.
    Returns the element, the station (node), its Mach number (throat Mach at the
    impeller inlet, meridional Mach elsewhere) and sigma_min / sigma_2 of the
    Jacobian (small at a maximum mass flow)
    """
    cached = _jacobian_functions.get(id(system))
    if cached is None or cached[0] is not system.residual_expr:
        x_sym = cs.vertcat(*system.free_args_sym.values())
        p_sym = cs.vertcat(*system.const_sym.values())
        res_expr = system.make_residual_function()(x_sym, p_sym)
        jac_func = cs.Function(
            'state_jacobian', [x_sym, p_sym], [cs.jacobian(res_expr, x_sym)]
        )
        cached = (system.residual_expr, jac_func)
        _jacobian_functions[id(system)] = cached
    jac = np.array(cached[1](sol, np.concatenate(kn)))
    _, sig, vt = np.linalg.svd(jac)

    weights: dict[int, float] = {}
    pos = 0
    for spec in system.data.free_args:
        length = 1 if spec.scalar else system.num_span
        node = spec.node
        station = node - 1 if node >= 2 and node % 2 == 0 else node
        weights[station] = weights.get(station, 0.0) + float(
            np.sum(vt[-1, pos : pos + length] ** 2)
        )
        pos += length
    station = max(weights, key=weights.get)

    sol_dict = system.sol_to_dict(sol)
    mach_spec = (
        n0.kin.MachThroat if station == 0 else NodeVariables(station).kin.MerMach
    )
    mach = float(np.max(sol_dict[mach_spec]))
    return element_of(station), station, mach, float(sig[-1] / sig[-2])


def solve_point(
    system: CasadiSystem,
    ipopt_opts: dict,
    x0: list[NDArray],
    kn: list[NDArray],
    bounds,
) -> tuple[NDArray, float]:
    """
    IPOPT followed by a KINSOL polish, the KINSOL result is kept only if it
    lowers the residual
    """
    rootfinder = system.make_rootfinder('ipopt', opts=ipopt_opts)
    sol = solve_root_problem(rootfinder, x0, kn, bounds, suppress_output=True)
    res = max_residual(system, sol, kn)

    kinsol = system.make_rootfinder('kinsol', {'error_on_fail': False})
    sol_kin = solve_root_problem(kinsol, sol, kn, suppress_output=True)
    res_kin = max_residual(system, sol_kin, kn)

    print(f'  max scaled residual: ipopt {res:.3e}, kinsol {res_kin:.3e}')
    if np.isfinite(res_kin) and res_kin < res:
        return sol_kin, res_kin
    return sol, res


def loss_guesses(sol_is: dict) -> dict:
    """
    Initial guesses sized for this (small) impeller, the registry defaults
    (e.g. 0.9 m hydraulic length) are far from the solution
    """
    return {
        n1.geo.HydLen: 2 * LAX,
        n1.geo.HydDiam: 2 * H2,
        n1.oth.Cf_smooth: 0.005,
        n1.oth.Cf_rough: 0.005,
        n0.kin.BetaOpt: sol_is[n0.kin.FlowAngleRel],
        ThroatVelocity: sol_is[n0.kin.W_mag],
        **dict.fromkeys(LOSS_SPECS.values(), 1e3),
        # Zero away from choke (throat area above 1.1 x critical area)
        n1.loss.Dht_choking: 1.0,
    }


def diffuser_guess(sol: dict) -> dict:
    """
    Initial guess of the diffuser stations from the impeller outlet state of
    `sol`, frictionless: r V_t constant, continuity rho V_m r b constant and
    isentropic static state with the total state of the impeller outlet
    """
    if not INCLUDE_DIFFUSER:
        return {}

    def avg(spec):
        return float(np.mean(sol[spec]))

    vt2, vm2 = avg(n1.kin.V_tan), avg(n1.kin.V_mer)
    pt2, tt2 = avg(n1.tot.Pressure), avg(n1.tot.Temperature)
    ht2, s2 = avg(n1.tot.Enthalpy), avg(n1.stc.Entropy)
    mass_flow = avg(n1.oth.TotMassFlow)
    rho_vm_rb = avg(n1.stc.Density) * vm2 * R2 * H2

    guess = {nN.ndim.PRatioTT: pt2 / avg(n0.tot.Pressure)}
    for i, (rr, hh) in enumerate(zip(diff_radii, diff_heights)):
        vt, vm = vt2 * R2 / rr, vm2
        for _ in range(50):
            real_state.update(cp.HmassSmass_INPUTS, ht2 - (vm**2 + vt**2) / 2, s2)
            vm = rho_vm_rb / (real_state.rhomass() * rr * hh)
        vv, alpha = np.hypot(vm, vt), np.arctan2(vt, vm)

        # Station i: outlet of step i - 1 (node 2 i + 1), inlet of step i (2 i + 2)
        nodes = [2 * i + 1, 2 * i + 2] if i > 0 else [2]
        if i == N_DIFF_STEPS:
            nodes = [2 * i + 1]
        for node in nodes:
            nv = NodeVariables(node)
            guess.update(
                {
                    nv.kin.V_tan: vt,
                    nv.kin.W_tan: vt,
                    nv.kin.V_mer: vm,
                    nv.kin.W_mer: vm,
                    nv.kin.V_mag: vv,
                    nv.kin.W_mag: vv,
                    nv.kin.FlowAngleAbs: alpha,
                    nv.kin.FlowAngleRel: alpha,
                    nv.kin.Mach: vv / real_state.speed_sound(),
                    nv.kin.RelMach: vv / real_state.speed_sound(),  # Stator: W = V
                    nv.kin.MerMach: vm / real_state.speed_sound(),
                    nv.stc.Pressure: real_state.p(),
                    nv.stc.Temperature: real_state.T(),
                    nv.tot.Pressure: pt2,
                    nv.tot.Temperature: tt2,
                    nv.rlt.Pressure: pt2,
                    nv.rlt.Temperature: tt2,
                    nv.geo.Rmid: rr,
                    nv.geo.RDistr: rr,
                    nv.geo.Height: hh,
                    nv.geo.HDistr: hh / NUM_SPAN,
                    nv.geo.Area: 2 * np.pi * rr * hh / NUM_SPAN,
                    nv.geo.EffArea: 2 * np.pi * rr * hh / NUM_SPAN,
                    nv.geo.CumArea: 2 * np.pi * rr * hh,
                    nv.oth.TotMassFlow: mass_flow,
                    nv.oth.StreamMassFlow: mass_flow / NUM_SPAN,
                }
            )
    return guess


# ==================================================================
# Post-processing: performance and loss breakdown (computation only)
# ==================================================================

PARASITIC_LOSSES = (n1.loss.Dht_disk, n1.loss.Dht_recirculation, n1.loss.Dht_leakage)


def efficiency_tt(sol: dict, node: NodeVariables) -> float:
    """
    Total-to-total efficiency from the impeller inlet to `node`, computed
    directly with the EoS. Total work input = h_t1 - h_t0 (Euler work plus the
    parasitic losses, which heat the through-flow)
    """
    work_in = np.mean(sol[n1.tot.Enthalpy]) - np.mean(sol[n0.tot.Enthalpy])
    real_state.update(
        cp.PSmass_INPUTS,
        float(np.mean(sol[node.tot.Pressure])),
        float(np.mean(sol[n0.stc.Entropy])),
    )
    dh_is = real_state.hmass() - np.mean(sol[n0.tot.Enthalpy])
    return float(dh_is / work_in)


def mean_of(sol: dict, spec) -> float:
    """Span-averaged value of `spec` in the solution dictionary `sol`"""
    return float(np.mean(sol[spec]))


def rpm_to_omega(rpm: float) -> float:
    return rpm * 2 * np.pi / 60


def pressure_ratio_ts(sol: dict) -> float:
    """Stage total-to-static pressure ratio, outlet static / inlet total"""
    return mean_of(sol, nN.stc.Pressure) / mean_of(sol, n0.tot.Pressure)


def stage_performance(sol: dict) -> tuple[float, float, float]:
    """Stage PR_tt, PR_ts and eta_tt at a converged point"""
    return (
        mean_of(sol, nN.ndim.PRatioTT),
        pressure_ratio_ts(sol),
        efficiency_tt(sol, nN),
    )


def stationary_loss(sol: dict, n_in: NodeVariables, n_out: NodeVariables) -> float:
    """Enthalpy loss of a stationary part: h_t,out - h(p_t,out, s_in) [J/kg]"""
    real_state.update(
        cp.PSmass_INPUTS,
        mean_of(sol, n_out.tot.Pressure),
        mean_of(sol, n_in.stc.Entropy),
    )
    return mean_of(sol, n_out.tot.Enthalpy) - real_state.hmass()


def loss_breakdown(sol: dict) -> dict[str, float]:
    """
    Efficiency deficit of every loss, span averaged, with a common denominator:
    Delta eta_i = Delta h_i / (h_t1 - h_t0), the total work input (Euler work
    plus the parasitic losses, which heat the through-flow), for the impeller
    losses (LOSS_SPECS) and the stationary parts (stationary_loss).
    'Remainder' closes the sum to 1 - eta_tt of the stage (the impeller
    internal losses reduce the isentropic rise to the impeller outlet pressure
    one-for-one; the remainder comes from the diverging isobars between the
    impeller and the stage outlet pressure)
    """
    shaft = mean_of(sol, n1.tot.Enthalpy) - mean_of(sol, n0.tot.Enthalpy)
    deficits = {name: mean_of(sol, spec) / shaft for name, spec in LOSS_SPECS.items()}
    for name, n_in, n_out in stationary_parts():
        deficits[name.capitalize()] = stationary_loss(sol, n_in, n_out) / shaft
    deficits['Remainder'] = 1 - efficiency_tt(sol, nN) - sum(deficits.values())
    return deficits


# ==================================================================
# Measured data
# ==================================================================


def measured_speedlines(file_name: str, column: str) -> dict[int, tuple]:
    """
    Measured speedlines in DATA_DIR / `file_name`: speed [rpm] -> (mass flows
    [kg/s], values of `column`), in the order of the file
    """
    data: dict[int, tuple[list, list]] = {}
    with open(DATA_DIR / file_name, newline='') as file:
        for row in csv.DictReader(file):
            massflows, values = data.setdefault(int(row['speed_rpm']), ([], []))
            massflows.append(float(row['mass_flow_kg_s']))
            values.append(float(row[column]))
    return {rpm: (np.array(m), np.array(v)) for rpm, (m, v) in data.items()}


# ==================================================================
# Acceptance checks of a converged point
# ==================================================================


def throat_mach(sol: dict) -> float:
    """
    Mach number of the throat velocity of OptimalIncidence: isentropic throat
    state from the inlet relative total enthalpy and entropy (as in the equation)
    """
    w_th = float(np.mean(sol[ThroatVelocity]))
    h_th = float(np.mean(sol[n0.rlt.Enthalpy])) - w_th**2 / 2
    real_state.update(cp.HmassSmass_INPUTS, h_th, float(np.mean(sol[n0.stc.Entropy])))
    return w_th / real_state.speed_sound()


def physical_checks(sol: dict) -> list[str]:
    """Physical consistency of a converged point, returns the violated checks"""
    failed = []
    # Subsonic root of the throat continuity of OptimalIncidence
    m_th = throat_mach(sol)
    if not m_th < 1.0:  # Also rejects NaN
        failed.append(f'optimal-incidence throat Mach = {m_th:.3f}')
    eta = efficiency_tt(sol, nN)
    if not 0.0 < eta < 1.0:
        failed.append(f'eta_tt = {eta:.4f}')
    # Subsonic branch of continuity: meridional Mach number below 1
    nodes = range(last_node + 1)
    mer_mach = max(float(np.max(sol[NodeVariables(k).kin.MerMach])) for k in nodes)
    if not mer_mach < 1.0:  # Also rejects NaN
        failed.append(f'max meridional Mach = {mer_mach:.3f}')
    # Adiabatic stationary parts: no total pressure rise, no entropy decrease
    for name, n_in, n_out in stationary_parts():
        dpt = float(np.mean(sol[n_out.tot.Pressure]) - np.mean(sol[n_in.tot.Pressure]))
        if not dpt <= 0.0:  # Also rejects NaN
            failed.append(f'{name} p_t rise = {dpt:.1f} Pa')
        ds = float(np.mean(sol[n_out.stc.Entropy]) - np.mean(sol[n_in.stc.Entropy]))
        if not ds >= 0.0:  # Also rejects NaN
            failed.append(f'{name} entropy change = {ds:.3e} J/kg/K')
    return failed


# ==================================================================
# Output: printed reports and plots (no computation of results)
# ==================================================================


def report(
    sol: dict, title: str, with_losses: bool, with_diffuser: bool = INCLUDE_DIFFUSER
):
    """Print the main results and some consistency checks"""

    def avg(spec):
        return float(np.mean(sol[spec]))

    work = avg(n1.tot.Enthalpy) - avg(n0.tot.Enthalpy)
    euler_out = avg(n1.kin.BladeSpeed) * avg(n1.kin.V_tan)
    euler_in = avg(n0.kin.BladeSpeed) * avg(n0.kin.V_tan)
    euler = euler_out - euler_in
    incidence = np.degrees(sol[n0.kin.FlowAngleRel] - sol[n0.geo.MetalAngle])

    rows = [
        ['PR_tt impeller [-]', avg(n1.ndim.PRatioTT)],
        ['Dh_t (h_t1 - h_t0) [J/kg]', work],
        ['Euler U2 Vt2 - U1 Vt1 [J/kg]', euler],
        ['Dh_t - Euler (parasitic heat) [J/kg]', work - euler],
        ['U2 [m/s]', avg(n1.kin.BladeSpeed)],
        ['alpha2 [deg]', np.degrees(avg(n1.kin.FlowAngleAbs))],
        ['M2 abs [-]', avg(n1.kin.Mach)],
        ['M2 meridional [-]', avg(n1.kin.MerMach)],
        ['M1 rel tip [-]', avg(n0.kin.RelMach_tip)],
        ['M throat [-]', avg(n0.kin.MachThroat)],
        ['Incidence (cell avg) [deg]', float(np.mean(incidence))],
        ['T_t1 [K]', avg(n1.tot.Temperature)],
        ['p_t1 [Pa]', avg(n1.tot.Pressure)],
    ]

    if with_losses:
        rows.append(['Slip factor [-]', avg(n1.oth.SlipFactor)])
        rows.append(['M throat, optimal incidence [-]', throat_mach(sol)])
        rows.append(['eta_tt impeller [-]', avg(n1.ndim.EtaTT)])
        for name, spec in LOSS_SPECS.items():
            rows.append([f'  {name} [J/kg]', avg(spec)])
        # Independent check on the efficiency definition
        rows.append(['eta_tt impeller (EoS check) [-]', efficiency_tt(sol, n1)])

    if with_diffuser:
        rows.append(['PR_tt stage [-]', avg(nN.ndim.PRatioTT)])
        rows.append(['p_t out [Pa]', avg(nN.tot.Pressure)])
        dht_diff = avg(nN.tot.Enthalpy) - avg(n1.tot.Enthalpy)
        rows.append(['h_t out - h_t1 [J/kg]', dht_diff])
        rows.append(['M out [-]', avg(nN.kin.Mach)])
        rows.append(['alpha out [deg]', np.degrees(avg(nN.kin.FlowAngleAbs))])
        # Performance of the stationary parts: loss, recovery, entropy rise
        for name, n_in, n_out in stationary_parts():
            real_state.update(
                cp.PSmass_INPUTS, avg(n_out.tot.Pressure), avg(n_in.stc.Entropy)
            )
            rows.append(
                [f'Dh {name} loss [J/kg]', avg(n_out.tot.Enthalpy) - real_state.hmass()]
            )
            cp_part = (avg(n_out.stc.Pressure) - avg(n_in.stc.Pressure)) / (
                avg(n_in.tot.Pressure) - avg(n_in.stc.Pressure)
            )
            rows.append([f'Cp {name} [-]', cp_part])
            rows.append(
                [
                    f's {name} out - in [J/kg/K]',
                    avg(n_out.stc.Entropy) - avg(n_in.stc.Entropy),
                ]
            )
            rows.append([f'M {name} out [-]', avg(n_out.kin.Mach)])
        if with_losses:
            rows.append(['eta_tt stage [-]', efficiency_tt(sol, nN)])

    print(f'\n*** {title} ***')
    print(tabulate(rows, headers=['Quantity', 'Value'], floatfmt='.5g'))


def plot_along_machine(sol: dict, title: str):
    """
    Total and static pressure and temperature, and entropy rise from the inlet,
    at the inlet and outlet of each element (each marching step in the diffuser)
    """
    # Station nodes and elements as (name, first station, last station)
    nodes = [0, 1]
    elements = [('impeller', 0, 1)]
    if INCLUDE_DIFFUSER:
        nodes += [2 * i + 1 for i in range(1, N_DIFF_STEPS + 1)]
        elements.append(('diffuser', 1, len(nodes) - 1))

    def along(get_spec, scale=1.0):
        return np.array(
            [float(np.mean(sol[get_spec(NodeVariables(k))])) * scale for k in nodes]
        )

    stations = np.arange(len(nodes))
    color_tot, color_stc = '#2a78d6', '#eb6834'  # Categorical slots 1, 2
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(9, 9))

    panels = [
        (
            axs[0],
            'Pressure [kPa]',
            lambda nv: nv.tot.Pressure,
            lambda nv: nv.stc.Pressure,
            1e-3,
        ),
        (
            axs[1],
            'Temperature [K]',
            lambda nv: nv.tot.Temperature,
            lambda nv: nv.stc.Temperature,
            1.0,
        ),
    ]
    for ax, ylabel, get_tot, get_stc, scale in panels:
        ax.plot(
            stations,
            along(get_tot, scale),
            color=color_tot,
            lw=2,
            marker='o',
            ms=5,
            label='total',
        )
        ax.plot(
            stations,
            along(get_stc, scale),
            color=color_stc,
            lw=2,
            ls='--',
            marker='s',
            ms=5,
            label='static',
        )
        ax.set_ylabel(ylabel)
        ax.legend(loc='lower right', frameon=False)

    entropy = along(lambda nv: nv.stc.Entropy)
    axs[2].plot(stations, entropy - entropy[0], color=color_tot, lw=2, marker='o', ms=5)
    axs[2].set_ylabel(r'$s - s_{in}$ [J/kg/K]')

    # Element boundaries, labelled on the x axis
    for ax in axs:
        ax.grid(True, alpha=0.3)
        for _, _, last in elements[:-1]:
            ax.axvline(last, color='#c3c2b7', lw=1.0)
    boundaries = [0] + [last for _, _, last in elements]
    labels = ['inlet'] + [f'{name} out' for name, _, _ in elements]
    axs[2].set_xticks(boundaries, labels, rotation=35, ha='right')
    axs[2].set_xticks(stations, minor=True)
    axs[2].set_xlabel('Station (diffuser: one per marching step)')
    fig.suptitle(title)
    fig.tight_layout()


# ==================================================================
# Starting point (steps 1 to 3): mass flow START_FRAC x choke estimate at RPM_START
# ==================================================================


class StartFailed(RuntimeError):
    """The starting point (steps 1 to 3) did not converge to a physical solution"""


inlet.boundary_conditions[n0.oth.TotMassFlow] = M_START
print(
    f'*** STARTING POINT: {RPM_START} rpm, {M_START:.4f} kg/s'
    f' ({START_FRAC} x choke estimate) ***'
)
try:
    # ==================================================================
    # 1. Impeller alone, isentropic
    # ==================================================================
    print('*** STEP 1: IMPELLER ALONE, ISENTROPIC ***')
    ntw_imp, impeller_imp = build_network(with_diffuser=False)
    ntw_imp.build()
    sol_imp, res_imp = solve_point(
        ntw_imp.system,
        IPOPT_OPTS,
        ntw_imp.system.get_guess(GUESSES, fallback=0.5),
        ntw_imp.system.get_boundary_conds(),
        ntw_imp.system.get_bounds(custom_bounds=BOUNDS, ignore_defaults=False),
    )
    sol_imp_is_dict = ntw_imp.system.sol_to_dict(sol_imp)

    # ==================================================================
    # 2. Impeller alone with slip and losses
    # ==================================================================
    print('*** STEP 2: IMPELLER ALONE, WITH LOSSES ***')
    switch_to_losses(ntw_imp, impeller_imp)
    sol_imp, res_imp = solve_point(
        ntw_imp.system,
        IPOPT_OPTS,
        ntw_imp.system.get_guess(
            {**sol_imp_is_dict, **loss_guesses(sol_imp_is_dict)}, fallback=0.9
        ),
        ntw_imp.system.get_boundary_conds(),
        # Subsonic branches of continuity at the impeller outlet (meridional
        # Mach below 1) and at the throat of OptimalIncidence, as in the stage
        # solve: without them IPOPT can converge to the supersonic roots
        ntw_imp.system.get_bounds(custom_bounds=BOUNDS_LOSSES),
    )
    if not res_imp <= RES_TOL:  # Also rejects NaN
        raise StartFailed(
            f'Impeller alone with losses not converged (max scaled residual'
            f' {res_imp:.2e} > {RES_TOL:.0e}): no starting point for the stage'
        )
    sol_imp_loss_dict = ntw_imp.system.sol_to_dict(sol_imp)
    m_th_imp = throat_mach(sol_imp_loss_dict)
    if not m_th_imp < 1.0:  # Also rejects NaN
        raise StartFailed(
            f'Impeller alone with losses on the supersonic throat root'
            f' (optimal-incidence throat Mach {m_th_imp:.3f})'
        )

    # ==================================================================
    # 3. Stage (impeller + vaneless diffuser) with losses: starting point
    # ==================================================================
    print('*** STEP 3: STAGE WITH LOSSES (starting point) ***')
    ntw, impeller = build_network(with_diffuser=INCLUDE_DIFFUSER)
    ntw.print_structure()
    ntw.build()

    # Initial guess of the stage, not solved: impeller from step 1, diffuser
    # stations from its outlet state (frictionless). It only supplies the
    # variables that steps 1 and 2 do not (an isentropic stage solve, hitting
    # the IPOPT limit unconverged, gave a worse guess: Stage A3 diagnostics)
    x0 = ntw.system.get_guess(
        {**GUESSES, **sol_imp_is_dict, **diffuser_guess(sol_imp_is_dict)},
        fallback=0.5,
    )
    stage_guess = ntw.system.sol_to_dict(np.concatenate([np.ravel(v) for v in x0]))
    switch_to_losses(ntw, impeller)

    rootfinder_loss = ntw.system.make_rootfinder('ipopt', opts=IPOPT_OPTS)
    rtfn_kin = ntw.system.make_rootfinder('kinsol', {'error_on_fail': False})

    # Impeller with losses from step 2, diffuser stations from its outlet state
    x0_loss = ntw.system.get_guess(
        {
            **GUESSES,
            **stage_guess,
            **loss_guesses(stage_guess),
            **sol_imp_loss_dict,
            **diffuser_guess(sol_imp_loss_dict),
        },
        fallback=0.9,
    )
    kn_loss = ntw.system.get_boundary_conds()
    bnd_loss = ntw.system.get_bounds(custom_bounds=BOUNDS_LOSSES)
    solution_loss, res_loss = solve_point(
        ntw.system, IPOPT_OPTS, x0_loss, kn_loss, bnd_loss
    )
    if not res_loss <= RES_TOL:  # Also rejects NaN
        raise StartFailed(
            f'Starting point not converged (max scaled residual {res_loss:.2e} >'
            f' {RES_TOL:.0e}): results not reported'
        )
    failed_checks = physical_checks(ntw.system.sol_to_dict(solution_loss))
    if failed_checks:
        raise StartFailed(
            'Starting point converged to a non-physical solution: '
            + ', '.join(failed_checks)
        )
except StartFailed as e:
    raise SystemExit(f'Starting point at {M_START:.4f} kg/s failed: {e}') from e

# ==================================================================
# 4. Choke mass flow at the starting speed
# ==================================================================
# The wake fraction of the Johnston-Dean mixing loss ramps up towards the choke
# mass flow (ChokeMassflow). The choke mass flow is the maximum mass flow of the
# model with the ramp anchored at that same mass flow, found in one search with
# the wake fraction at MAX_WAKE_FRAC (choke_mass_flow); MASS_CHOKES (estimates,
# choke_massflow_estimate) only set
# the base point and the initial step. Operating point: (omega, m_choke, mf)
bc_keys = list(ntw.system.data.boun_cond.keys())
omega_idx = bc_keys.index(n1.kin.Omega)
omega_scl = ntw.system.constraints_scaling[omega_idx]
mf_idx = bc_keys.index(n0.oth.TotMassFlow)
mf_scl = ntw.system.constraints_scaling[mf_idx]
choke_idx = bc_keys.index(n1.oth.ChokeMassflow)
choke_scl = ntw.system.constraints_scaling[choke_idx]
kn = ntw.system.get_boundary_conds()


def set_operating_point(omega: float, m_choke: float, mf: float):
    kn[omega_idx] = np.array([omega / omega_scl])
    kn[choke_idx] = np.array([m_choke / choke_scl])
    kn[mf_idx] = np.array([mf / mf_scl])


def kinsol_solve(sol_start, target: tuple) -> tuple[NDArray, float]:
    """KINSOL solve at the operating point `target`: solution, max scaled residual"""
    set_operating_point(*target)
    sol = solve_root_problem(rtfn_kin, sol_start, kn, suppress_output=True)
    return sol, max_residual(ntw.system, sol, kn)


def continuation(sol_start, start: tuple, target: tuple) -> tuple[NDArray, dict]:
    """
    Move the operating point (omega, m_choke, mf) from `start`, where
    `sol_start` is converged, to `target` with KINSOL, in 1, 4 or 16 equal
    steps; IPOPT from `sol_start` as last resort. Returns the converged and
    physical solution, raises RuntimeError otherwise.
    """
    last_error = ''
    for n_steps in (1, 4, 16):
        sol_try = sol_start
        for frac in np.linspace(0.0, 1.0, n_steps + 1)[1:]:
            step = [a + frac * (b - a) for a, b in zip(start, target)]
            sol_try, res = kinsol_solve(sol_try, step)
            if not np.isfinite(res) or res > RES_TOL:
                last_error = f'residual {res:.2e} ({n_steps} steps)'
                break
        else:
            sol_dict = ntw.system.sol_to_dict(sol_try)
            failed_checks = physical_checks(sol_dict)
            if not failed_checks:
                return sol_try, sol_dict
            last_error = 'non-physical: ' + ', '.join(failed_checks)

    set_operating_point(*target)
    sol_try = solve_root_problem(
        rootfinder_loss, sol_start, kn, bnd_loss, suppress_output=True
    )
    res = max_residual(ntw.system, sol_try, kn)
    if np.isfinite(res) and res <= RES_TOL:
        sol_dict = ntw.system.sol_to_dict(sol_try)
        if not physical_checks(sol_dict):
            return sol_try, sol_dict
    raise RuntimeError(f'{last_error}, ipopt residual {res:.2e}')


def kinsol_step(sol_start, target: tuple) -> NDArray | None:
    """Single KINSOL solve at `target`: the converged physical solution or None"""
    sol_try, res = kinsol_solve(sol_start, target)
    if not np.isfinite(res) or res > RES_TOL:
        return None
    if physical_checks(ntw.system.sol_to_dict(sol_try)):
        return None
    return sol_try


def base_point(omega: float, m_estimate: float, frac: float = 0.1) -> tuple:
    """
    Base operating point (omega, m_choke, mf) of a speed: mass flow `frac` times
    the choke mass flow estimate, below the wake-fraction ramp (where moving its
    anchor has no effect on the solution); m_choke = the estimate until the
    choke search
    """
    assert frac < WAKE_FRAC_THRES, 'the base point must lie below the ramp'
    return omega, m_estimate, frac * m_estimate


def max_massflow(
    sol_start, start: tuple, step: float, tol: float = 1e-4
) -> tuple[float, NDArray]:
    """
    Maximum mass flow of the model at the speed and choke mass flow of
    `start` = (omega, m_choke, mf), where `sol_start` is converged: the mass
    flow is increased with KINSOL from the initial `step`, the step is halved
    after each failure, down to `tol` times the mass flow. Returns the mass flow
    and the solution of the last converged point.
    """
    omega, m_choke, mf = start
    sol = sol_start
    while step > tol * mf:
        sol_try = kinsol_step(sol, (omega, m_choke, mf + step))
        if sol_try is None:
            step /= 2
        else:
            sol, mf = sol_try, mf + step
    return mf, sol


def choke_mass_flow(
    sol_base, base: tuple, step_frac: float = 0.05
) -> tuple[float, NDArray, float]:
    """
    Choke mass flow at the speed of `base` = (omega, choke estimate, mf_base),
    where `sol_base` is converged with mf_base below the wake-fraction ramp:
    maximum mass flow with the ramp anchored at half the base flow, i.e. with
    the wake fraction at MAX_WAKE_FRAC. This is the maximum mass flow of the
    model with the ramp anchored at it: there the wake fraction is MAX_WAKE_FRAC,
    and above the anchor the ramp is capped at MAX_WAKE_FRAC, so both models
    coincide near the maximum mass flow. First step of the search: `step_frac`
    times the estimate.
    Returns the choke mass flow, the solution there and the anchor of the search.
    """
    omega, estimate, mf_base = base
    anchor = 0.5 * mf_base
    sol, _ = continuation(sol_base, base, (omega, anchor, mf_base))
    m_choke, sol_max = max_massflow(sol, (omega, anchor, mf_base), step_frac * estimate)
    return m_choke, sol_max, anchor


def flag_at_max_flow(omega: float, choke: tuple) -> tuple[str, int, float, float]:
    """choke_flag at the maximum mass flow point of choke_mass_flow output"""
    m_choke, sol_max, anchor = choke
    set_operating_point(omega, anchor, m_choke)
    return choke_flag(ntw.system, sol_max, kn)


# Starting speed: below the ramp, choke mass flow, then to the starting point from
# the base point (a regular point, not the maximum mass flow point, where the
# Jacobian is nearly singular)
print('*** STEP 4: CHOKE MASS FLOW AT THE STARTING SPEED ***')
omega_start = rpm_to_omega(RPM_START)
i_start = SPEEDS.index(RPM_START)
base_start = base_point(omega_start, MASS_CHOKES[i_start])
try:
    # 4a. Continuation to the base point
    sol_base_start, _ = continuation(
        solution_loss, (omega_start, MASS_CHOKES[i_start], M_START), base_start
    )
    # 4b, 4c. Anchor below the base flow, mass flow raised up to the choke
    choke_start = choke_mass_flow(sol_base_start, base_start)
    m_choke_start = choke_start[0]
    # 4d. Limiting element
    flag_start = flag_at_max_flow(omega_start, choke_start)
    # 4e. Starting point with the ramp anchored at the choke mass flow
    solution_loss, sol_loss_dict = continuation(
        sol_base_start, base_start, (omega_start, m_choke_start, M_START)
    )
except RuntimeError as e:
    raise SystemExit(f'Starting point with the choke mass flow: {e}') from e
start_breakdown = loss_breakdown(sol_loss_dict)

# ==================================================================
# 5. Speedlines
# ==================================================================
if RUN_SPEEDLINES:
    print('*** STEP 5: SPEEDLINES ***')

    # 5a: base point (below the wake-fraction ramp), choke mass flow and
    # choking element of every speed, outwards from the starting speed, each base
    # point from the base point of the nearest speed computed
    base_points = {RPM_START: (sol_base_start, base_start)}
    chokes = {RPM_START: choke_start}  # rpm -> choke_mass_flow output
    flags = {RPM_START: flag_start}  # rpm -> choke_flag output
    for i in sorted(range(len(SPEEDS)), key=lambda k: abs(SPEEDS[k] - RPM_START)):
        rpm = SPEEDS[i]
        if rpm in chokes:
            continue
        omega = rpm_to_omega(rpm)
        nearest = min(base_points, key=lambda r: abs(r - rpm))
        base = base_point(omega, MASS_CHOKES[i])
        try:
            sol_base, _ = continuation(*base_points[nearest], base)
            base_points[rpm] = (sol_base, base)
            chokes[rpm] = choke_mass_flow(sol_base, base)
            flags[rpm] = flag_at_max_flow(omega, chokes[rpm])
        except RuntimeError as e:
            logger.warning(f'No choke mass flow at {rpm} RPM: {e}')

    # Speedline points with the ramp anchored at the choke mass flow, from the
    # base point (a regular point) upwards and downwards, so that no continuation
    # starts at the maximum mass flow point
    def point_at(rpm: int, sol, point: tuple, mf: float):
        """Continuation to `mf`: solution and (PR_tt, PR_ts, eta_tt), None if failed"""
        target = (rpm_to_omega(rpm), chokes[rpm][0], mf)
        try:
            sol_new, sol_dict = continuation(sol, point, target)
            return sol_new, stage_performance(sol_dict)
        except Exception as e:
            logger.warning(f'Failed at mf={mf:.4f} kg/s, {rpm} RPM: {e}')
            return None

    def march(rpm: int, massflows: NDArray) -> tuple[list, list]:
        """
        Points of `massflows` (decreasing) at the speed `rpm` from the base point:
        upwards (increasing mass flow), then downwards, each from the previous
        converged point. Returns the (PR_tt, PR_ts, eta_tt) and solutions of the
        points (None where failed)
        """
        perf, sols = [None] * len(massflows), [None] * len(massflows)
        sol_base, base = base_points[rpm]
        start = (base[0], chokes[rpm][0], base[2])
        try:
            sol_start, _ = continuation(sol_base, base, start)
        except RuntimeError as e:
            logger.warning(f'No speedline start at {rpm} RPM: {e}')
            return perf, sols
        upwards = [k for k, mf in enumerate(massflows) if mf > start[2]][::-1]
        downwards = [k for k, mf in enumerate(massflows) if mf <= start[2]]
        for branch in (upwards, downwards):
            sol, point = sol_start, start
            for k in branch:
                result = point_at(rpm, sol, point, massflows[k])
                if result is None:
                    continue
                sol, perf[k] = result
                point, sols[k] = (*start[:2], massflows[k]), sol.copy()
        return perf, sols

    # Surge estimate: zero slope of the total-to-static PR characteristic at the
    # diffuser outlet (the outlet dynamic head is lost in the downstream plenum):
    # vertex of the parabola through the highest PR_ts point of the speedline and
    # up to two converged neighbours on each side
    def parabola_peak(mf: NDArray, pr: NDArray) -> tuple[float, float]:
        """Vertex of the least-squares parabola PR(mf), NaN if no maximum in range"""
        coeffs = np.polyfit(mf, pr, 2)
        mf_peak = -coeffs[1] / (2 * coeffs[0])
        if coeffs[0] >= 0 or not mf.min() <= mf_peak <= mf.max():
            return np.nan, np.nan
        return float(mf_peak), float(np.polyval(coeffs, mf_peak))

    def surge_estimate(
        massflows: NDArray, perf: list
    ) -> tuple[float, float, float, str]:
        """(peak mass flow, peak PR_ts, PR_tt there, status) of a speedline"""
        conv = [k for k, p in enumerate(perf) if p is not None]
        if not conv:
            return np.nan, np.nan, np.nan, 'no point computed'
        mid = max(conv, key=lambda k: perf[k][1])
        near = [k for k in conv if abs(k - mid) <= 2]
        if min(near) == mid or max(near) == mid:
            return np.nan, np.nan, np.nan, 'peak not bracketed by converged points'
        mf_pts = massflows[near]
        pr_pts = np.array([perf[k][1] for k in near])
        pr_tt_pts = np.array([perf[k][0] for k in near])
        mf_peak, pr_peak = parabola_peak(mf_pts, pr_pts)
        if not np.isfinite(mf_peak):
            return np.nan, np.nan, np.nan, 'no parabola maximum'
        order = np.argsort(mf_pts)
        pr_tt_peak = float(np.interp(mf_peak, mf_pts[order], pr_tt_pts[order]))
        return mf_peak, pr_peak, pr_tt_peak, 'ok'

    # 5b: SPDL_PTS points evenly spaced from the choke mass flow (solution of
    # the choke search) down to SPDL_MIN_FRAC x choke, in one march from the base
    # point; surge estimate from these points, speedline kept down to it (all
    # points if no surge estimate)
    speedlines = {}  # rpm -> (massflows, PR_tt, eta_tt)
    pratios_ts = {}  # rpm -> stage total-to-static pressure ratio of each point
    solutions = {}  # rpm -> solution of each point (None if failed)
    surge = {}  # rpm -> surge_estimate output
    for i, rpm in enumerate(SPEEDS):
        if rpm not in chokes:
            estimate = MASS_CHOKES[i]
            massflows = np.linspace(estimate, SPDL_MIN_FRAC * estimate, SPDL_PTS)
            perf, sols = [None] * SPDL_PTS, [None] * SPDL_PTS
            surge[rpm] = (np.nan, np.nan, np.nan, 'no choke mass flow')
        else:
            m_choke, sol_choke, _ = chokes[rpm]
            massflows = np.linspace(m_choke, SPDL_MIN_FRAC * m_choke, SPDL_PTS)
            perf, sols = march(rpm, massflows[1:])
            perf = [stage_performance(ntw.system.sol_to_dict(sol_choke)), *perf]
            sols = [sol_choke, *sols]
            surge[rpm] = surge_estimate(massflows, perf)
            if np.isfinite(surge[rpm][0]):
                keep = massflows >= surge[rpm][0]
                massflows = massflows[keep]
                perf = [p for p, k in zip(perf, keep) if k]
                sols = [s for s, k in zip(sols, keep) if k]
        values = [p if p is not None else (np.nan,) * 3 for p in perf]
        pr_tt, pr_ts, etas = (list(v) for v in zip(*values))
        speedlines[rpm] = (massflows, pr_tt, etas)
        pratios_ts[rpm], solutions[rpm] = pr_ts, sols

    # ==================================================================
    # 6. Post-processing: comparison with the measurements, loss breakdowns
    # ==================================================================
    # Measured speedlines: mass flow [kg/s], PR_tt [-]; efficiency eta_s,04 [-]
    # (value from the iso-efficiency lines)
    meas_beta = measured_speedlines('pressure_ratio_tt.csv', 'pr_tt')
    meas_eta = measured_speedlines('efficiency_tt.csv', 'eta_s04')
    # Second data set, plotted only: with the throttle ring (Eckardt 1977, Fig. 4.9),
    # from Meroni (2018) Fig. 4.7, 10000 to 16000 rpm, PR_tt and eta_tt at the same
    # mass flows (sources in the README)
    ring_beta = measured_speedlines('pressure_ratio_tt_throttle_ring.csv', 'pr_tt')
    ring_eta = measured_speedlines('efficiency_tt_throttle_ring.csv', 'eta_tt')
    no_data = (np.array([]), np.array([]))

    def deviation(massflows, values, mf_meas, val_meas):
        """
        Model minus measurement at the measured mass flows inside the range of
        the converged model points (no extrapolation)
        """
        ok = np.isfinite(values)
        if np.sum(ok) < 2:
            return np.array([])
        mf_ok, val_ok = massflows[ok], np.asarray(values)[ok]
        order = np.argsort(mf_ok)
        inside = (mf_meas >= mf_ok.min()) & (mf_meas <= mf_ok.max())
        model = np.interp(mf_meas[inside], mf_ok[order], val_ok[order])
        return model - val_meas[inside]

    deviations = []  # Rows of the model - measurement table
    for rpm in SPEEDS:
        massflows, pratios, etas = speedlines[rpm]
        mf_beta, beta = meas_beta.get(rpm, no_data)
        mf_eta, eta = meas_eta.get(rpm, no_data)
        d_pr = deviation(massflows, pratios, mf_beta, beta)
        d_eta = deviation(massflows, etas, mf_eta, eta)
        deviations.append(
            [
                rpm,
                f'{d_pr.size}/{beta.size}',
                np.mean(d_pr) if d_pr.size else np.nan,
                np.max(np.abs(d_pr)) if d_pr.size else np.nan,
                f'{d_eta.size}/{eta.size}',
                np.mean(d_eta) if d_eta.size else np.nan,
                np.max(np.abs(d_eta)) if d_eta.size else np.nan,
            ]
        )

    # Efficiency at the surge estimate, interpolated along each speedline
    with_surge = [rpm for rpm in SPEEDS if np.isfinite(surge[rpm][0])]
    surge_eta = {
        rpm: np.interp(surge[rpm][0], *zip(*sorted(zip(*speedlines[rpm][::2]))))
        for rpm in with_surge
    }
    # Choke line: maximum mass flow of the model, first point of each speedline
    with_choke = [rpm for rpm in SPEEDS if rpm in chokes]

    # Loss breakdown along every speedline (loss_breakdown)
    breakdowns = {
        rpm: [
            (mf, loss_breakdown(ntw.system.sol_to_dict(sol)))
            for mf, sol in zip(speedlines[rpm][0], solutions[rpm])
            if sol is not None
        ]
        for rpm in SPEEDS
    }

# ==================================================================
# 7. Output: printed tables and plots (no computation of results)
# ==================================================================
report(
    sol_imp_is_dict,
    'STEP 1: ISENTROPIC - IMPELLER ALONE',
    with_losses=False,
    with_diffuser=False,
)
print(
    f'Choke mass flow at {RPM_START} rpm: {m_choke_start:.4f} kg/s'
    f' (estimate {MASS_CHOKES[i_start]:.3f} kg/s), limited by'
    f' the {flag_start[0]} (node {flag_start[1]}, Mach {flag_start[2]:.3f},'
    f' sigma_min / sigma_2 {flag_start[3]:.1e})'
)
report(sol_loss_dict, 'WITH LOSSES - STARTING POINT', with_losses=True)
print('\n*** LOSS BREAKDOWN - STARTING POINT (efficiency deficit) ***')
print(
    tabulate(
        list(start_breakdown.items()),
        headers=['Loss', 'Delta eta [-]'],
        floatfmt='.5f',
    )
)
plot_along_machine(sol_loss_dict, f'Starting point, {RPM_START} rpm, {M_START} kg/s')

if RUN_SPEEDLINES:
    print('\n*** CHOKE MASS FLOW ***')
    print(
        tabulate(
            [
                [
                    rpm,
                    MASS_CHOKES[i],
                    chokes[rpm][0] if rpm in chokes else np.nan,
                    *(flags[rpm] if rpm in flags else ('-', '-', np.nan, np.nan)),
                ]
                for i, rpm in enumerate(SPEEDS)
            ],
            headers=[
                'rpm',
                'estimate [kg/s]',
                'choke [kg/s]',
                'limited by',
                'node',
                'Mach',
                'sigma_min/sigma_2',
            ],
            floatfmt=('.0f', '.4f', '.4f', '', '', '.3f', '.1e'),
        )
    )

    # Speedlines with the measured points
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    for rpm in SPEEDS:
        massflows, pratios, etas = speedlines[rpm]
        converged = int(np.sum(np.isfinite(pratios)))
        print(f'Speed {rpm} RPM: {converged}/{len(massflows)} points converged')
        print(
            tabulate(
                list(zip(massflows, pratios, pratios_ts[rpm], etas)),
                headers=['mf [kg/s]', 'PR_tt', 'PR_ts', 'eta_tt'],
                floatfmt='.4f',
            )
        )
        (line_pr,) = axs[0].plot(massflows, pratios, marker='', label=f'{rpm} rpm')
        (line_eta,) = axs[1].plot(massflows, etas, marker='', label=f'{rpm} rpm')

        # Measured points: DFVLR map and the stage with the throttle ring
        data_sets = [
            (
                meas_beta,
                meas_eta,
                {'marker': 'o'},
                'measured, DFVLR map (Japikse 1987)',
            ),
            (
                ring_beta,
                ring_eta,
                {'marker': 's', 'mfc': 'none', 'ms': 7},
                'measured, with throttle ring (Meroni 2018)',
            ),
        ]
        for beta_data, eta_data, style, name in data_sets:
            label = name if rpm == min(beta_data) else None
            mf_beta, beta = beta_data.get(rpm, no_data)
            mf_eta, eta = eta_data.get(rpm, no_data)
            axs[0].plot(
                mf_beta,
                beta,
                ls='none',
                color=line_pr.get_color(),
                label=label,
                **style,
            )
            axs[1].plot(
                mf_eta, eta, ls='none', color=line_eta.get_color(), label=label, **style
            )

    print('\n*** MODEL - MEASUREMENT (at the measured mass flows) ***')
    print(
        tabulate(
            deviations,
            headers=[
                'rpm',
                'points',
                'mean dPR',
                'max |dPR|',
                'eta points',
                'mean d_eta',
                'max |d_eta|',
            ],
            floatfmt='.4f',
        )
    )

    print('\n*** SURGE ESTIMATE (zero slope of the PR_ts characteristic) ***')
    print(
        tabulate(
            [
                [
                    rpm,
                    *surge[rpm][:3],
                    min(meas_beta[rpm][0]),
                    surge[rpm][0] / min(meas_beta[rpm][0]),
                    surge[rpm][3],
                ]
                for rpm in SPEEDS
            ],
            headers=[
                'rpm',
                'mf surge [kg/s]',
                'PR_ts peak',
                'PR_tt there',
                'mf meas. min',
                'surge / meas. min',
                'status',
            ],
            floatfmt='.4f',
        )
    )

    def plot_map_line(mfs: list, prs: list, etas: list, style: dict, label: str):
        """Line across the speedlines on both panels (PR_tt and eta_tt)"""
        axs[0].plot(mfs, prs, **style, label=label)
        axs[1].plot(mfs, etas, **style, label=label)

    plot_map_line(
        [surge[rpm][0] for rpm in with_surge],
        [surge[rpm][2] for rpm in with_surge],
        [surge_eta[rpm] for rpm in with_surge],
        {'color': 'k', 'ls': '--', 'marker': 'D'},
        'zero slope of PR_ts (surge estimate)',
    )
    plot_map_line(
        *([speedlines[rpm][j][0] for rpm in with_choke] for j in range(3)),
        {'color': '0.45', 'ls': ':', 'marker': 'v'},
        'maximum mass flow (model choke)',
    )

    # Loss breakdown along every speedline, stacked; the remainder is stacked
    # where positive, 1 - eta_tt drawn as a line
    loss_names = next(iter(b for points in breakdowns.values() for _, b in points))
    # Colours by loss family, shades within each: impeller internal (blue),
    # parasitic (orange), stationary parts (green), remainder (grey)
    families = {
        'internal': ['#b7d3f6', '#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281'],
        'parasitic': ['#f6b49a', '#eb6834', '#b4461c'],
        'stationary': ['#a6e3c9', '#1baf7a', '#0f6e4c'],
    }
    parasitic_names = [
        name for name, spec in LOSS_SPECS.items() if spec in PARASITIC_LOSSES
    ]
    stationary_names = [name.capitalize() for name, _, _ in stationary_parts()]
    counters = dict.fromkeys(families, 0)
    colors = []
    for name in loss_names:
        if name == 'Remainder':
            colors.append('#c3c2b7')
            continue
        if name in parasitic_names:
            family = 'parasitic'
        elif name in stationary_names:
            family = 'stationary'
        else:
            family = 'internal'
        colors.append(families[family][counters[family]])
        counters[family] += 1
    deficit_max = max(
        sum(b.values()) for points in breakdowns.values() for _, b in points
    )
    n_cols = int(np.ceil((len(SPEEDS) + 1) / 2))
    fig_loss, axs_loss = plt.subplots(2, n_cols, figsize=(4.5 * n_cols, 8.5))
    for ax, rpm in zip(axs_loss.flat, SPEEDS):
        points = sorted(breakdowns[rpm], key=lambda p: p[0])
        if not points:
            continue
        mfs = [mf for mf, _ in points]
        layers = [
            [max(b[name], 0.0) if name == 'Remainder' else b[name] for _, b in points]
            for name in loss_names
        ]
        ax.stackplot(mfs, *layers, colors=colors, edgecolor='white', linewidth=0.5)
        ax.plot(mfs, [sum(b.values()) for _, b in points], color='k', lw=1.5)
        ax.set_title(f'{rpm} rpm')
        ax.set_xlabel(r'$\dot{m}$ [kg/s]')
        ax.set_ylabel(r'$\Delta\eta$ [-]')
        ax.set_xlim(min(mfs), max(mfs))
        ax.set_ylim(0, 1.05 * deficit_max)
        ax.grid(True, alpha=0.3)
    legend_ax = axs_loss.flat[len(SPEEDS)]
    legend_ax.axis('off')
    for ax in axs_loss.flat[len(SPEEDS) + 1 :]:
        ax.axis('off')
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec='white', lw=0.5) for c in colors]
    handles.append(plt.Line2D([], [], color='k', lw=1.5))
    legend_ax.legend(
        handles,
        [*loss_names, r'$1 - \eta_{tt}$ stage'],
        loc='center',
        frameon=False,
    )
    fig_loss.suptitle(
        r'Loss breakdown: $\Delta\eta_i = \Delta h_i\,/\,(w + \Sigma\Delta h_{par})$'
    )
    fig_loss.tight_layout()

    # Impeller outlet, or diffuser outlet if included
    out_label = 'stage' if INCLUDE_DIFFUSER else 'impeller'
    axs[0].set_xlabel(r'$\dot{m}$ [kg/s]')
    axs[0].set_ylabel(rf'$\beta_{{tt}}$ {out_label} [-]')
    axs[1].set_xlabel(r'$\dot{m}$ [kg/s]')
    axs[1].set_ylabel(rf'$\eta_{{tt}}$ {out_label} [-]')
    for ax in axs:
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
    fig.tight_layout()

if SHOW_PLOTS:
    plt.show()
else:
    plt.close('all')
