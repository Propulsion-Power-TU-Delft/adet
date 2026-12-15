"""Performance validation of NASA's High Efficiency centrifugal compressor
impeller, baseline plastic inlet test (TD00, 12 mil exit clearance).

Models and settings from the TurboSim validation case (TU Delft,
`config_NASA_HECC_vaneless_BaselineMetalInlet`), except for the mixing, the
parasitic losses and the leakage work loss (0.2 * W * cl / b2), dropped as it
duplicates the tip clearance loss:
- Slip: Backstrom (2006) as published, F0 = 5 (TurboSim: 3.2, with its solidity)
- Losses: Galvas incidence (f_inc = 0.5) around a fixed optimal incidence,
  Coppage blade loading (0.75), Jansen skin friction, Brasz tip clearance
- Mixing: Johnston-Dean with a constant wake fraction, instead of TurboSim's
  ramp of the wake fraction towards an imposed choke mass flow. The drop of
  the speedlines comes from the Aungier choking loss instead
- Throat area, constant over the map: geometric estimate, opening between
  blades minus their thickness summed over spanwise strips (see THROAT_AREA)
- Parasitic losses, off in TurboSim: Daily-Nece disk friction, Coppage
  recirculation, Aungier leakage. No shock loss (subsonic inducer)
- Losses taken off the total enthalpy at the inlet entropy, which fixes the
  impeller outlet total pressure (TurboSim `compute_real_impeller_flow_quantities`)
- Vaneless diffuser, only from the impeller exit (R 8.5 in, 0.600 in) to the
  impeller exit rating station (30, R 9.108 in, 0.481 in), linear pinch: Stanitz
  momentum equations, Cf = 0.015 (1.8e5 / Re)^0.2

Compared with the total pressure and temperature ratios of the test at
station 30, and with the CFD of Robles Vega et al. (2024) at the same station
(impeller exit, 90, 95 and 100% speeds).
"""

import logging

import CoolProp as cp
import matplotlib.pyplot as plt
import numpy as np
from pint import Quantity

from adet.assemblers import CasadiSystem
from adet.components import BladeRow
from adet.components.blade_row import StanitzVanelessDiffuser
from adet.components.connections import Inlet, Shaft
from adet.components.network import ComponentNetwork
from adet.deviation import BackstromSlip, ZeroDeviation
from adet.equations.base_equation import EquationConfig, LossApplier
from adet.equations.control_volumes import ChokingArea, OptimalIncidence
from adet.equations.definitions import (
    EffectiveBladeNumber,
    IsentropicProperties,
)
from adet.equations.geometrical import (
    HydraulicQuantities,
    MinimalCamberLine,
)
from adet.equations.nondimensional import (
    TotalTotalPressureRatio,
)
from adet.fluid.algebraic_eos import IdealGasState
from adet.fluid.settings import FluidSettings
from adet.losses.basic import IsentropicLink
from adet.losses.compressors.centrifugal import (
    AungierChoking,
    BladeLoadingCoppage,
    ClearanceBrasz,
    IncidenceGalvas,
    LeakageAungier,
    MixingJohnstonDean,
    RecirculationGalvas,
    SkinFrictionJansen,
)
from adet.losses.shared import DiskFricDailyNece
from adet.losses.stationary.diffuser import DiffuserFrictionCoefficient
from adet.solution import solve_root_problem
from adet.tools.coolprop_utils import DebugAbstractState
from adet.tools.data import (
    HECC_CFD_SPEEDS,
    HECC_DESIGN_RPM,
    hecc_cfd_data,
    hecc_speedline_data,
)
from adet.tools.interpolation import resample_linear
from adet.tools.loggers import setup_logger
from adet.tools.performance_map import (
    OperatingPoint,
    PerformanceMap,
    compute_speedlines,
    plot_loss_breakdown,
    plot_speedlines,
)
from adet.tools.plotting import setup_mpl
from adet.variables import NodeVariables, ThermoVariables

logger = logging.Logger(__name__)
setup_logger(logger)

n0 = NodeVariables(0)
n1 = NodeVariables(1)


setup_mpl(
    {
        'font.family': 'serif',
        'font.size': 13,
    }
)

ENABLE_LOSSES = True
RUN_SPEEDLINES = True
SPDL_PTS = 20  # Number of speedline points
SHOW_PLOTS = True  # non-interactive testing

# +++ Fluid settings
thrm = ThermoVariables()

# Experimental speedlines, baseline plastic inlet
PERC_SPEEDS = [0.75, 0.85, 0.9, 0.95, 1.0]

# Gamma of the gas of each speedline: measured at the inlet (00) and at station
# 30 (03), averaged over the experimental points of the speedline
R_GAS = 287
GAMMA_BY_RPM = {}
for _perc in PERC_SPEEDS:
    _data = hecc_speedline_data(_perc)
    GAMMA_BY_RPM[_perc * HECC_DESIGN_RPM] = float(
        (0.5 * (_data['GAMMA00'] + _data['GAMMA03'])).mean()
    )


def gamma_at(rpm: float) -> float:
    return GAMMA_BY_RPM[min(GAMMA_BY_RPM, key=lambda r: abs(r - rpm))]


def cp_at(rpm: float) -> float:
    """J / kg / K, of the ideal gas of the speedline"""
    return gamma_at(rpm) * R_GAS / (gamma_at(rpm) - 1)


# The network is built with the gas of the 85% speed (START_RPM below); the gas
# is changed, and the network rebuilt, at each speedline
ideal_state = IdealGasState(gamma_at(PERC_SPEEDS[1] * HECC_DESIGN_RPM), R_GAS, 2e-5)


def set_gas(rpm: float):
    """Switch the ideal gas to the gamma of the speedline (rebuild the network)"""
    ideal_state.cvmass = R_GAS / (gamma_at(rpm) - 1)
    ideal_state.cpmass = ideal_state.cvmass * gamma_at(rpm)


abs_state = DebugAbstractState('HEOS', 'Air')

fluid_settings = FluidSettings(
    fluid_state=ideal_state,
    update_variables=(
        thrm.Pressure,
        thrm.Temperature,
    ),  # Thermodynamic iteration variables
    update_length=2,  # Single phase => Two update vars
)


class LossPicker(LossApplier):
    """TurboSim: the internal losses come off the total
    enthalpy at the inlet entropy, which fixes the outlet total pressure. The
    parasitic work adds to the work input, not to the entropy rise"""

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
        dht_choking1: n1.loss.Dht_choking.Hint,
        dht_disk1: n1.loss.Dht_disk.Hint,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        dht_leakage1: n1.loss.Dht_leakage.Hint,
        eta_tt1: n1.ndim.EtaTT.Hint,
        pt1: n1.tot.Pressure.Hint,
    ):
        dht_int = (
            dht_skin1
            + dht_incidence1
            + dht_mixing1
            + dht_loading1
            + dht_clearance1
            + dht_choking1
        )

        dht_ext = dht_disk1 + dht_recirc1 + dht_leakage1

        tot_hmass_is1 = self.eos(pt1, s0)
        work = ht1 - ht0

        r1 = tot_hmass_is1 - (ht1 - dht_int)
        r2 = (work + dht_ext) * eta_tt1 - (tot_hmass_is1 - ht0)

        return r1, r2


EQS_ISENTROPIC = {
    ZeroDeviation(): 1,  # No slip
    IsentropicLink(): (0, 1),
}

EQS_WITH_LOSSES = {
    # *** Slip
    BackstromSlip(): (0, 1),  # DONE: Spl len, tuned to 3.2
    HydraulicQuantities(): (0, 1),  # TODO: Source + Check
    # *** Internal losses
    IncidenceGalvas(): (0, 1),  # TODO:
    BladeLoadingCoppage(): (0, 1),  # DONE: Diffusion factor
    SkinFrictionJansen(): (0, 1),  # TODO: Rugosity
    MixingJohnstonDean(): 1,  # TODO: Mixing volume
    ClearanceBrasz(): (0, 1),  # TODO: Source
    AungierChoking(): (0, 1),  # TODO: New terms
    OptimalIncidence(): 0,  # TODO:
    # *** External losses
    DiskFricDailyNece(): (0, 1),  # TODO:
    RecirculationGalvas(): (0, 1),  # DONE: Diffusion factor
    LeakageAungier(): (0, 1),  # TODO:
}

# *** Geometry
R_HUB = 0.04064
R_TIP = 0.1076833
R_OUT = 0.2159
H_OUT = 0.01524
NUM_BLADES = 15
METAL_ANGLE = np.radians([-33, -44, -56])  # Hub, mid, tip
METAL_ANGLE_OUT = np.radians(-30)
T_TE = (0.000889 + 0.003175) / 2  # Mean trailing edge thickness
BLD_THICK_IN = np.array([0.003048, 0.000762])  # Inlet thickness, hub and tip
WAKE_FRAC = 0.3  # TurboSim's wake fraction away from choke

# Outlet blockage of TurboSim: all the blades, (2 pi R2 - 30 t_te) b2, without
# the 1 / cos(metal angle) of adet's BladeBlockage (main blades only)
BLD_THICK_OUT = 2 * T_TE * np.cos(METAL_ANGLE_OUT)

# Backstrom slip, as in the paper: F0 = 5, inlet radius ratio floored at 0.5,
# splitters weighted by their length relative to the main blades (TurboSim: 0.75)
SLIP_COEFF = 3.2
SPLITTER_LEN_FRAC = 0.75


# *** Vaneless diffuser up to station 30: linear pinch from the impeller exit
R_30 = Quantity(9.108, 'inch').to('m').magnitude
H_30 = Quantity(0.481, 'inch').to('m').magnitude
NUM_DIFF_STEPS = 4  # Radial steps of the Stanitz model
DIFF_R = np.linspace(R_OUT, R_30, NUM_DIFF_STEPS + 1)
DIFF_H = np.linspace(H_OUT, H_30, NUM_DIFF_STEPS + 1)
DIFF_FRIC_CONST = 0.015  # k_diff
# Hydraulic diameter of the impeller exit passage
_pass_width = 2 * np.pi * R_OUT / (2 * NUM_BLADES) - T_TE
DIFF_HYD_DIAM = 4 * _pass_width * H_OUT / (2 * (_pass_width + H_OUT))

# *** Experimental speedlines, baseline plastic inlet, all in corrected values
MASS_OFFSET = 0.05  # Lower mass flow margin below the experimental and CFD minimum
# Upper mass flows past the experiment and the CFD, to reach the model's choke:
# each speedline is stopped where its pressure ratio has dropped by more than
# MAX_PR_DROP below its peak (see stop_at_choke)
CHOKE_SEARCH = 0.1
MAX_PR_DROP = 1.5


EXP_DATA = {}
for perc in PERC_SPEEDS:
    data = hecc_speedline_data(perc).sort_values('MDOTC')
    EXP_DATA[perc * HECC_DESIGN_RPM] = {
        'massflows': Quantity(data['MDOTC'].to_numpy(), 'lb/s').to('kg/s').magnitude,
        # Total pressure ratio and total temperature rise ratio (Tt - Tt0) / Tt0
        # at the impeller exit rating station (30)
        'TPR': data['TPR30'].to_numpy(),
        'TTR': data['TTR30'].to_numpy(),
    }

# *** CFD speedlines (Robles Vega et al., 2024), impeller exit = station 30
CFD_DATA = {}
for perc in HECC_CFD_SPEEDS:
    data = hecc_cfd_data(perc)
    CFD_DATA[perc * HECC_DESIGN_RPM] = {
        'massflows': data['MDOT'].to_numpy(),
        'TPR': data['PR_IMP'].to_numpy(),
        'TTR': data['TR_IMP'].to_numpy() - 1,  # As (Tt - Tt0) / Tt0
    }

# Throat area: opening between adjacent main blades, (2 pi r / Nbl) cos(beta) - t,
# summed over THROAT_STRIPS spanwise strips of the inlet height. Radius, metal
# angle (hub, mid, tip) and thickness (hub, tip) linear along the span, taken at
# the strip centres
THROAT_STRIPS = 10


def _strip_centres(distr: np.ndarray) -> np.ndarray:
    edges = resample_linear(distr, THROAT_STRIPS + 1)
    return (edges[:-1] + edges[1:]) / 2


THROAT_AREA = (
    (R_TIP - R_HUB)
    * NUM_BLADES
    / THROAT_STRIPS
    * np.sum(
        2
        * np.pi
        * _strip_centres(np.array([R_HUB, R_TIP]))
        / NUM_BLADES
        * np.cos(_strip_centres(METAL_ANGLE))
        - _strip_centres(BLD_THICK_IN)
    )
)
# WARN: Hardcode to match design spdl choking
THROAT_AREA = 0.02056

PT_IN = Quantity(14.696, 'psi').to('Pa').magnitude
TT_IN = Quantity(518.67, 'degR').to('K').magnitude

SPEEDS = list(EXP_DATA)
SPEED_LINES = {
    rpm: (
        (1 - MASS_OFFSET)
        * min(exp['massflows'].min(), CFD_DATA.get(rpm, exp)['massflows'].min()),
        (1 + CHOKE_SEARCH)
        * max(exp['massflows'].max(), CFD_DATA.get(rpm, exp)['massflows'].max()),
    )
    for rpm, exp in EXP_DATA.items()
}

# First solution: lowest mass flow of the 85% speed, where the throat is far
# from choking and the solver settles on its subsonic root. At 75% speed the
# initial (isentropic, no slip) solution with the diffuser does not converge
START_RPM = SPEEDS[1]
START_MASSFLOW = SPEED_LINES[START_RPM][0]


# +++ Inlet
inlet = Inlet(
    boundary_conditions={
        n0.tot.Pressure: PT_IN,
        n0.tot.Temperature: TT_IN,
        n0.kin.FlowAngleAbs: Quantity(0.0, 'rad'),
        n0.oth.TotMassFlow: START_MASSFLOW,
    }
)
# +++ Shafts
shaft = Shaft(
    omega=Quantity(START_RPM, 'rpm'),
    is_constrained=True,
)

# +++ Flow Components
impeller = BladeRow(
    name='rotor',
    shaft=shaft,
    bound_cond={
        # *** Node 0 ***
        n0.geo.Rhub: R_HUB,
        n0.geo.Rtip: R_TIP,
        n0.geo.MeridionalAngle: Quantity(0, 'deg'),
        n0.geo.MetalAngle: METAL_ANGLE[1],
        n0.geo.MetalAngleHub: METAL_ANGLE[0],
        n0.geo.MetalAngleTip: METAL_ANGLE[-1],
        n0.geo.ThroatArea: THROAT_AREA,
        # *** Node 1 ***
        n1.geo.MeridionalAngle: Quantity(90, 'deg'),
        n1.geo.Rmid: R_OUT,
        n1.geo.Height: H_OUT,
        n1.geo.MetalAngle: METAL_ANGLE_OUT,
        n1.geo.BldThick: BLD_THICK_OUT,
        n1.geo.MerChord: Quantity(0.133879895, 'm'),
        n1.geo.NumBlades: NUM_BLADES,
        n1.geo.NumSplitters: NUM_BLADES,
        n1.geo.SplitterLengthFrac: SPLITTER_LEN_FRAC,
        # > Loss coefficients contributors
        n0.oth.IncCoeff: 1.0,  # Galvas, f_inc = 0.5 of W_lost^2
        n0.geo.TipClearance: Quantity(0.235585, 'mm'),
        n1.geo.TipClearance: Quantity(0.3048, 'mm'),
        n1.geo.AbsRoughness: Quantity(1.524 / 0.3535, 'micron'),
        n1.oth.SlipFactCoeff: SLIP_COEFF,
        # Parasitic losses
        n1.geo.BackClearance: 0.001,
        n1.geo.MerLength: Quantity(8.234, 'inch'),  # Leakage gap length
        n1.oth.DiffusionCoeff: 0.7,
        # Constant wake fraction: equal ends of the ramp, whose position
        # (ChokeMassflow, WakeFracThres) is then irrelevant
        n1.oth.MinWakeFrac: WAKE_FRAC,
        n1.oth.MaxWakeFrac: WAKE_FRAC,
        n1.oth.WakeFracThres: 0.8,  # Unused, the wake fraction is constant
        n1.oth.ChokeMassflow: 1.0,
        n1.oth.MixDepthRatio: 1.0,  # Diffuser inlet height / impeller exit height
        n1.oth.WakeFrac: WAKE_FRAC,
    },
    extra_equations={
        MinimalCamberLine(): (0, 1),
        EffectiveBladeNumber(): 1,
        IsentropicProperties(): (0, 1),
        # Choking area, against the throat area for the choking loss
        ChokingArea(): 0,
        **EQS_ISENTROPIC,
    },
)

diffuser_steps = [
    StanitzVanelessDiffuser(
        f'diffuser_{i}',
        bound_cond={
            n1.geo.Rmid: DIFF_R[i + 1],
            n1.geo.HeightRatio: DIFF_H[i + 1] / DIFF_H[i],
            n0.oth.DiffFricConst: DIFF_FRIC_CONST,
            n0.geo.HydDiam: DIFF_HYD_DIAM,
        },
        extra_equations={DiffuserFrictionCoefficient(): 0},
    )
    for i in range(NUM_DIFF_STEPS)
]

ntw = ComponentNetwork(
    fluid_settings=fluid_settings,
    inlet=inlet,
    backend=CasadiSystem(num_span=1),
    components=[impeller, *diffuser_steps],
)

# Station 30: outlet of the last diffuser step
n30 = NodeVariables(2 * NUM_DIFF_STEPS + 1)

ntw.system.add_equation(TotalTotalPressureRatio(), (0, 1))
ntw.system.add_spanwise_constants(n0.kin.V_mer, n0.geo.HDistr)
impeller.set_spanwise_constant(n1.stc.Pressure)
for step in diffuser_steps:
    step.set_spanwise_constant(n1.stc.Pressure)
ntw.build()


def pressure_ratio(pt: OperatingPoint):
    """Total-to-total, inlet to station 30"""
    return pt[n30.tot.Pressure] / pt[n0.tot.Pressure]


def temperature_rise_ratio(pt: OperatingPoint):
    """(Tt30 - Tt0) / Tt0. The node temperature only holds the Euler work: the
    rakes also see the parasitic work, converted with the mean measured gamma
    of the speedline"""
    dht_ext = (
        pt[n1.loss.Dht_disk] + pt[n1.loss.Dht_recirculation] + pt[n1.loss.Dht_leakage]
    )
    tt0 = pt[n0.tot.Temperature]
    tt_out = pt[n30.tot.Temperature] + dht_ext / cp_at(pt.rpm)
    return (tt_out - tt0) / tt0


def stop_at_choke(line: list[OperatingPoint], pt: OperatingPoint) -> bool:
    """Past choke: pressure ratio more than MAX_PR_DROP below the speedline peak"""
    if not line:
        return False
    peak = max(float(np.average(pressure_ratio(p))) for p in line)
    return peak - float(np.average(pressure_ratio(pt))) > MAX_PR_DROP


# +++ Plot palette: categorical slots in fixed order (validated adjacent-pair CVD
# separation), assigned to the speeds in ascending order and to the internal
# losses in stack order. The parasitic losses, a 7th-9th series, are a separate
# group in neutral grays instead of extra hues
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17']
PARASITIC_GRAYS = ['#5c5c5c', '#8f8f8f', '#c2c2c2']
SURFACE = '#ffffff'  # Gap between the stacked losses
SPEED_COLORS = dict(zip(SPEEDS, PALETTE))

LOSS_LABELS = {
    n1.loss.Dht_skin: 'Skin friction',
    n1.loss.Dht_incidence: 'Incidence',
    n1.loss.Dht_clearance: 'Tip clearance',
    n1.loss.Dht_mixing: 'Mixing',
    n1.loss.Dht_loading: 'Blade loading',
    n1.loss.Dht_choking: 'Choking',
    n1.loss.Dht_disk: 'Disk friction',
    n1.loss.Dht_recirculation: 'Recirculation',
    n1.loss.Dht_leakage: 'Leakage',
}
LOSS_COLORS = dict(zip(LOSS_LABELS, PALETTE + PARASITIC_GRAYS))


# +++ Isentropic impeller
x0 = ntw.system.get_guess(fallback=0.5)
kn_is = ntw.system.get_boundary_conds()
bnd_is = ntw.system.get_bounds(
    custom_bounds={
        n0.stc.Pressure.Glob: (100.0, 1e6),
        n0.stc.Temperature.Glob: (100.0, 1e3),
        n0.oth.ThrPressure.Glob: (10.0, 1e6),
        n0.oth.ThrTemperature.Glob: (100.0, 2e7),
    },
    ignore_defaults=False,
)

rootfinder_is = ntw.system.make_rootfinder(
    'ipopt',
    opts={
        'error_on_fail': False,
        'ipopt.max_wall_time': 25,
    },
)

print('*** SOLVING ISENTROPIC IMPELLER ***')
solution_is = solve_root_problem(
    rootfinder_is,
    x0,
    kn_is,
    bnd_is,
    suppress_output=False,
)
sol_is_dict = ntw.system.sol_to_dict(solution_is)


def seed_diffuser(sol: dict) -> dict:
    """From the default guess the diffuser falls on its trivial root (zero
    velocity): start it from the impeller exit state instead, with free vortex
    swirl and continuity for the meridional velocity"""
    seeded = dict(sol)
    for var in sol:
        if var.node < 2 or var.at_node(1) not in sol:
            continue
        i_rad = var.node // 2 - 1 + var.node % 2  # Position along DIFF_R
        value = np.asarray(sol[var.at_node(1)], dtype=float)
        if var == n0.kin.V_tan.at_node(var.node):
            value = value * DIFF_R[0] / DIFF_R[i_rad]
        elif var == n0.kin.V_mer.at_node(var.node):
            value = value * DIFF_R[0] * DIFF_H[0] / (DIFF_R[i_rad] * DIFF_H[i_rad])
        seeded[var] = value
    return seeded


solution_is = solve_root_problem(
    rootfinder_is,
    ntw.system.get_guess(seed_diffuser(sol_is_dict)),
    kn_is,
    bnd_is,
    suppress_output=False,
)
sol_is_dict = ntw.system.sol_to_dict(solution_is)
sol_loss_dict = sol_is_dict

if ENABLE_LOSSES:
    print('*** SOLVING WITH LOSSES ***')
    for eq, pos in EQS_ISENTROPIC.items():
        impeller.remove_equation(eq.__class__, pos)
    for eq, pos in EQS_WITH_LOSSES.items():
        impeller.add_equation(eq, pos)

    # Remove fixed wake fraction -> Dynamic
    ntw.system.data.boun_cond.pop(n1.oth.WakeFrac)
    ntw.system.add_equation(LossPicker(), (0, 1))
    ntw.build()

    rootfinder_loss = ntw.system.make_rootfinder(
        'ipopt',
        opts={'error_on_fail': False},
    )
    rtfn_kin = ntw.system.make_rootfinder('kinsol')
    x0_loss = ntw.system.get_guess(sol_is_dict, fallback=0.9)
    kn_loss = ntw.system.get_boundary_conds()
    solution_loss = solve_root_problem(
        rootfinder_loss,
        x0_loss,
        kn_loss,
        suppress_output=False,
    )
    solution_loss = solve_root_problem(rtfn_kin, solution_loss, kn_loss)
    sol_loss_dict = ntw.system.sol_to_dict(solution_loss)

if RUN_SPEEDLINES:
    print('*** RUNNING SPEEDLINES ***')
    # One speedline at a time, each with the gamma of its experimental data. The
    # gas constants are fixed when the network is built, hence the rebuild. Each
    # speedline restarts from the point of the previous one nearest to the start
    lines = {}
    guess = sol_loss_dict
    for rpm in sorted(SPEED_LINES, key=lambda r: abs(r - START_RPM)):
        set_gas(rpm)
        ntw.build()
        sub = compute_speedlines(
            ntw,
            impeller,
            {rpm: np.linspace(*SPEED_LINES[rpm], SPDL_PTS)},
            guess=guess,
            start_massflow=START_MASSFLOW,
            start_rpm=rpm,
            # Discard the spurious roots, TurboSim keeps 0.5 < eta_tt < 1
            accept=lambda pt: (
                pressure_ratio(pt) <= 8
                and 0.5 <= float(np.average(pt[n1.ndim.EtaTT])) < 1.0
            ),
            stop=stop_at_choke,
        )
        lines[rpm] = sub[rpm]
        done = [pt for pt in lines[rpm] if pt is not None]
        if done:
            guess = min(done, key=lambda pt: abs(pt.massflow - START_MASSFLOW)).data
    pmap = PerformanceMap(dict(sorted(lines.items())))
    print(pmap.summary())

    fig, axs = plt.subplots(1, 2, figsize=(13, 7))
    for ax, func, key, title in (
        (axs[0], pressure_ratio, 'TPR', 'Total pressure ratio'),
        (axs[1], temperature_rise_ratio, 'TTR', 'Temperature rise ratio'),
    ):
        plot_speedlines(
            ax,
            pmap,
            func,
            experimental={
                rpm: (exp['massflows'], exp[key]) for rpm, exp in EXP_DATA.items()
            },
            cfd={rpm: (res['massflows'], res[key]) for rpm, res in CFD_DATA.items()},
            label=lambda rpm: f'{rpm / HECC_DESIGN_RPM:.0%}',
            colors=SPEED_COLORS,
        )
        ax.set_xlabel('Mass flow [kg/s]')
        ax.set_ylabel(f'{key} [−]')
        ax.set_title(f'{title}, station 30', fontweight='bold')
        ax.grid(True, alpha=0.3)
    # Model, experiment and CFD of each speed in one column, below the plots,
    # with blank entries where there is no CFD
    handles, labels = axs[0].get_legend_handles_labels()
    columns = {}
    for handle, lab in zip(handles, labels):
        columns.setdefault(lab.split()[0], []).append((handle, lab))
    blank = (plt.Line2D([], [], linestyle='none'), '')
    entries = [entry for col in columns.values() for entry in (col + [blank] * 3)[:3]]
    fig.legend(
        *zip(*entries),
        loc='lower center',
        ncol=len(columns),
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))

    # Loss breakdown along the highest speedline
    design_line = pmap[SPEEDS[-1]]
    if design_line.num_converged:
        fig_loss, ax_loss = plt.subplots(figsize=(9, 7))
        plot_loss_breakdown(
            ax_loss,
            design_line,
            LOSS_LABELS,
            colors=[LOSS_COLORS[spec] for spec in LOSS_LABELS],
            alpha=1.0,
            edgecolor=SURFACE,
            linewidth=1.5,
        )
        ax_loss.set_xlabel(r'$\dot{m}$ [kg/s]', fontsize=24)
        ax_loss.set_ylabel(r'$\Delta h_{t,\mathrm{loss}}$ [kJ/kg]', fontsize=24)
        ax_loss.legend(loc='upper left', framealpha=0.5)
        ax_loss.grid(True, alpha=0.3, linestyle='--')
        ax_loss.tick_params(axis='both', labelsize=22)
        fig_loss.tight_layout()

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close('all')
