"""NASA's High Efficiency centrifugal compressor with the Aungier loss set

Impeller: the Aungier (1995) loss set, Wiesner slip. Vaneless diffuser: the
same model as `nasa_hecc.py`, Stanitz momentum equations with
Cf = 0.015 (1.8e5 / Re)^0.2, through the pinch to R3 / R2 = 1.415. Compared
with the baseline plastic inlet test (TD00) at the impeller exit rating
station (30) and at the diffuser outlet (70).
"""

import logging

import CoolProp as cp
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from pint import Quantity

from adet.assemblers import CasadiSystem
from adet.components import BladeRow
from adet.components.blade_row import RowGeometry, StanitzVanelessDiffuser
from adet.components.connections import Inlet, Shaft
from adet.components.network import ComponentNetwork
from adet.deviation import WiesnerSlip, ZeroDeviation
from adet.equations.base_equation import DeviationModel, EquationConfig, LossApplier
from adet.equations.control_volumes import (
    ChokingArea,
    OptimalIncidence,
)
from adet.equations.definitions import (
    EffectiveBladeNumber,
    IsentropicProperties,
)
from adet.equations.geometrical import (
    AnnularThroat,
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
    AungierThroat,
    BladeLoadingAungier,
    ClearanceAungier,
    DiskFrictionAungier,
    DistortionAungier,
    EntranceDiffusionAungier,
    HubShroudLoadingAungier,
    IncidenceAungier,
    LeakageAungier,
    RecirculationAungier,
    SkinFrictionAungier,
    SupercriticalAungier,
    WakeMixingAungier,
)
from adet.losses.stationary.diffuser import DiffuserFrictionCoefficient
from adet.solution import solve_root_problem
from adet.tools.data import HECC_DESIGN_RPM, hecc_speedline_data
from adet.tools.interpolation import resample_linear
from adet.tools.loggers import setup_logger
from adet.tools.performance_map import (
    OperatingPoint,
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
n2 = NodeVariables(2)
n3 = NodeVariables(3)


setup_mpl(
    {
        'font.family': 'serif',
        'font.size': 13,
    }
)

NUM_SPAN = 1
GAMMA = 1.4
CP_AIR = GAMMA * 287 / (GAMMA - 1)  # J / kg / K, of the ideal gas below
ENABLE_LOSSES = True
RUN_MULTI = True
RUN_SPEEDLINES = True
SPDL_PTS = 50  # Number of speedline points
RUN_PLOTS = True  # plotting section
SHOW_PLOTS = True  # non-interactive testing
BOUNDS = {
    n0.stc.Pressure.Glob: (100.0, 1e6),
    n0.stc.Temperature.Glob: (100.0, 1e3),
    # n0.kin.MachThroat.Glob: (0.0, 1.1),
    n0.oth.ThrPressure.Glob: (10.0, 1e6),
    n0.oth.ThrTemperature.Glob: (100.0, 2e7),
    # n0.ndim.EtaTT.Glob: (0.5, 1.0),
    # n0.ndim.PRatioTT.Glob: (2.0, 7.0),
}

# +++ Fluid settings
thrm = ThermoVariables()

ideal_state = IdealGasState(1.4, 287, 2e-5)

fluid_settings = FluidSettings(
    fluid_state=ideal_state,
    update_variables=(
        thrm.Pressure,
        thrm.Temperature,
    ),  # Thermodynamic iteration variables
    update_length=2,  # Single phase => Two update vars
)


# The losses are ramped up from zero: switching them on at once lands on the
# solution with supersonic discharge. Read when the system is built.
LOSS_FACTOR = 0.0
LOSS_RAMP = [0.2, 0.4, 0.6, 0.8, 1.0]


class LossPicker(LossApplier):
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
        dht_incidence1: n1.loss.Dht_incidence.Hint,
        dht_diffusion1: n1.loss.Dht_diffusion.Hint,
        dht_mixing1: n1.loss.Dht_mixing.Hint,
        dht_loading1: n1.loss.Dht_loading.Hint,
        dht_hubshroud1: n1.loss.Dht_hubshroud.Hint,
        dht_distortion1: n1.loss.Dht_distortion.Hint,
        dht_clearance1: n1.loss.Dht_clearance.Hint,
        dht_choking1: n1.loss.Dht_choking.Hint,
        dht_supercrit1: n1.loss.Dht_supercrit.Hint,
        dht_disk1: n1.loss.Dht_disk.Hint,
        dht_leakage1: n1.loss.Dht_leakage.Hint,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        T_rlt0: n0.rlt.Temperature.Hint,
        T_rlt1: n1.rlt.Temperature.Hint,
        p_rlt0: n0.rlt.Pressure.Hint,
        p0: n0.stc.Pressure.Hint,
        rho0: n0.stc.Density.Hint,
        w0: n0.kin.W_mag.Hint,
        eta_tt1: n1.ndim.EtaTT.Hint,
        pt1: n1.tot.Pressure.Hint,
    ):
        # Channel losses
        dht_int = LOSS_FACTOR * (
            dht_skin1
            + dht_incidence1
            + dht_diffusion1
            + dht_mixing1
            + dht_loading1
            + dht_hubshroud1
            + dht_distortion1
            + dht_clearance1
            + dht_choking1
            + dht_supercrit1
        )
        # Parasitic work
        dht_ext = LOSS_FACTOR * (dht_disk1 + dht_leakage1 + dht_recirc1)

        # Head loss correction, Eq. (32), the paper's stations 1 and 2 being
        # nodes 0 and 1 here
        f_c = (2 * T_rlt1 / (T_rlt0 + T_rlt1)) * (2 * (p_rlt0 - p0) / (rho0 * w0**2))

        tot_hmass_is1 = self.eos(pt1, s0)

        work = ht1 - ht0

        # Residuals
        # Eq. (33): the losses come off the total enthalpy at constant entropy,
        # which fixes the outlet total pressure
        r1 = tot_hmass_is1 - (ht1 - f_c * dht_int)
        r2 = (work + dht_ext) * eta_tt1 - (tot_hmass_is1 - ht0)

        return r1, r2


class FixedSlip(DeviationModel):
    """Slip factor imposed as a boundary condition, with the slip velocity of
    `WiesnerSlip` (American definition, u1 (1 - slip))"""

    def residual(
        self,
        slip1: n1.oth.SlipFactor.Hint,
        metal_ang1: n1.geo.MetalAngle.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        wm1: n1.kin.W_mer.Hint,
        wt1: n1.kin.W_tan.Hint,
    ):
        return wt1 - (wm1 * np.tan(metal_ang1) - u1 * (1 - slip1))


# +++ Boundary conditions


EQS_ISENTROPIC = {
    ZeroDeviation(): 1,  # No slip
    IsentropicLink(): (0, 1),
}

EQS_WITH_LOSSES = {
    # *** SLIP
    WiesnerSlip(): (0, 1),
    HydraulicQuantities(): (0, 1),
    # *** Auxiliary
    OptimalIncidence(): 0,
    AungierThroat(): 0,
    # *** LOSS MODELS
    IncidenceAungier(): (0, 1),
    EntranceDiffusionAungier(): (0, 1),
    SkinFrictionAungier(): (0, 1),
    BladeLoadingAungier(): (0, 1),
    HubShroudLoadingAungier(): (0, 1),
    DistortionAungier(): (0, 1),
    ClearanceAungier(): (0, 1),
    WakeMixingAungier(): (0, 1),
    AungierChoking(): (0, 1),
    SupercriticalAungier(): (0, 1),
    DiskFrictionAungier(): (0, 1),
    LeakageAungier(): (0, 1),
    RecirculationAungier(): (0, 1),
}

# *** Speedline definitions
R_HUB = 0.04064
R_TIP = 0.1076833
R_OUT = 0.2159
H_OUT = 0.01524
NUM_BLADES = 15
T_TE = (0.000889 + 0.003175) / 2  # Trailing edge thickness, hub and tip mean

# *** Vaneless diffuser: linear pinch from the impeller exit (0.600 in) through
# station 30 (R 9.108 in, 0.481 in) to 0.420 in at R 0.2418 m, then parallel
# walls to the diffuser outlet, R3 / R2 = 1.415, taken as station 70
R_30 = Quantity(9.108, 'inch').to('m').magnitude
R_PINCH = 0.241808
R_70 = 1.415312187 * R_OUT
H_30 = Quantity(0.481, 'inch').to('m').magnitude
H_PINCH = 0.010668
# Radial steps of the Stanitz model per segment
DIFF_R = np.concatenate(
    [
        np.linspace(R_OUT, R_30, 3),
        np.linspace(R_30, R_PINCH, 3)[1:],
        np.linspace(R_PINCH, R_70, 7)[1:],
    ]
)
DIFF_H = np.interp(
    DIFF_R, [R_OUT, R_30, R_PINCH, R_70], [H_OUT, H_30, H_PINCH, H_PINCH]
)
NUM_DIFF_STEPS = len(DIFF_R) - 1
DIFF_FRIC_CONST = 0.015  # k_diff
# Hydraulic diameter of the impeller exit passage
_pass_width = 2 * np.pi * R_OUT / (2 * NUM_BLADES) - T_TE
DIFF_HYD_DIAM = 4 * _pass_width * H_OUT / (2 * (_pass_width + H_OUT))

# *** Experimental speedlines, all in corrected values
PERC_SPEEDS = [0.75, 0.85, 0.9, 0.95, 1.0]
MASS_OFFSET = 0.05  # Widening of the experimental mass flow range
STATIONS = ('30', '70')

EXP_DATA = {}
for perc in PERC_SPEEDS:
    data = hecc_speedline_data(perc).sort_values('MDOTC')
    EXP_DATA[perc * HECC_DESIGN_RPM] = {
        'massflows': Quantity(data['MDOTC'].to_numpy(), 'lb/s').to('kg/s').magnitude,
        # Total pressure ratio and total temperature rise ratio (Tt - Tt0) / Tt0
        **{f'TPR{st}': data[f'TPR{st}'].to_numpy() for st in STATIONS},
        **{f'TTR{st}': data[f'TTR{st}'].to_numpy() for st in STATIONS},
    }

SPEEDS = list(EXP_DATA)

# *** Design point, where the slip factor is calibrated against TTR30
DESIGN_MASSFLOW = Quantity(11.0, 'lb/s').to('kg/s').magnitude
_exp_design = EXP_DATA[HECC_DESIGN_RPM]
TTR30_DESIGN = float(
    np.interp(DESIGN_MASSFLOW, _exp_design['massflows'], _exp_design['TTR30'])
)
CALIBRATE_SLIP = True
SPEED_LINES = {
    rpm: (
        (1 - MASS_OFFSET) * exp['massflows'].min(),
        (1 + MASS_OFFSET) * exp['massflows'].max(),
    )
    for rpm, exp in EXP_DATA.items()
}

# First solution: lowest mass flow of the 85% speed line, where the throat is far
# from choking and the solver settles on its subsonic root. At 75% speed the
# initial (isentropic, no slip) solution with the diffuser does not converge
START_RPM = SPEEDS[1]
START_MASSFLOW = SPEED_LINES[START_RPM][0]

# *** Metal angle definition
METAL_ANGLE = np.array(np.radians([-33, -44, -56]))
BLADE_THICKNESS = np.array([0.003048, 0.000762])

# *** Thickness distribution
angle_distr = resample_linear(METAL_ANGLE, NUM_SPAN + 1)
thick_distr = resample_linear(BLADE_THICKNESS, NUM_SPAN + 1)


def convert_to_cell_centers(distr: NDArray):
    return np.array([(distr[i] + distr[i + 1]) / 2 for i, _ in enumerate(distr[:-1])])


angle_distr = convert_to_cell_centers(angle_distr)
thick_distr = convert_to_cell_centers(thick_distr)

if NUM_SPAN == 1:
    angle_distr = np.array(np.radians([-44]))
    thick_distr = np.array([0.001905])


# Losses by physical mechanism, stacked from the impeller inlet to the exit,
# then the parasitic work. Aungier (1995) Eqs.: incidence (16), entrance
# diffusion (17), choking (21), shocks (28), skin friction (22), blade loading
# and hub-to-shroud (23), tip clearance (25), wake mixing (26), exit distortion
# (24), disk friction and tip leakage (10), recirculation (13)
LOSS_LABELS = {
    # Inlet: flow entering the blade row
    n1.loss.Dht_incidence: 'Incidence',
    n1.loss.Dht_diffusion: 'Entrance diffusion',
    n1.loss.Dht_choking: 'Choking',
    n1.loss.Dht_supercrit: 'Shocks',
    # Passage: through the blade channel
    n1.loss.Dht_skin: 'Skin friction',
    n1.loss.Dht_loading: 'Blade loading',
    n1.loss.Dht_hubshroud: 'Hub-to-shroud',
    n1.loss.Dht_clearance: 'Tip clearance',
    # Exit: mixing out of the discharge flow
    n1.loss.Dht_mixing: 'Wake mixing',
    n1.loss.Dht_distortion: 'Exit distortion',
    # Parasitic work: heats the flow without raising the total pressure
    n1.loss.Dht_disk: 'Disk friction',
    n1.loss.Dht_leakage: 'Tip leakage',
    n1.loss.Dht_recirculation: 'Recirculation',
}


# +++ Inlet
inlet = Inlet(
    boundary_conditions={
        n0.tot.Pressure: Quantity(14.696, 'psi'),
        n0.tot.Temperature: Quantity(518.67, 'degR'),
        n0.kin.FlowAngleAbs: Quantity(0.0, 'rad'),
        n0.oth.TotMassFlow: START_MASSFLOW,
        # n0.kin.MachThroat: 1.0,
    }
)
# +++ Shafts
shaft = Shaft(
    omega=Quantity(START_RPM, 'rpm'),
    is_constrained=True,
)

casing = Shaft(
    omega=Quantity(0, 'rpm'),
    is_constrained=True,
)

# +++ Flow Components
impeller = BladeRow(
    name='rotor',
    shaft=shaft,
    bound_cond={
        # *** Node 0 ***
        # > Geometry
        # - Meridional
        n0.geo.Rhub: R_HUB,
        n0.geo.Rtip: R_TIP,
        n0.geo.MeridionalAngle: Quantity(0, 'deg'),
        # - Blade
        n0.geo.MetalAngle: angle_distr[NUM_SPAN // 2],
        n0.geo.MetalAngleHub: METAL_ANGLE[0],
        n0.geo.MetalAngleTip: METAL_ANGLE[-1],
        n0.geo.BldThick: np.average(thick_distr),
        # *** Node 1 ***
        # > Geometry
        n1.geo.MeridionalAngle: Quantity(90, 'deg'),
        n1.geo.Rmid: R_OUT,
        n1.geo.Height: H_OUT,
        n1.geo.MetalAngle: Quantity(-30, 'deg'),
        n1.geo.ThickByPitch: 0.02,
        n1.geo.MerChord: Quantity(0.133879895, 'm'),
        # - Camberline, mid-span main blade section of the design-intent
        #   coordinates (hot, no fillets)
        n1.geo.MerLength: Quantity(8.234, 'inch'),
        n1.geo.CamberLength: Quantity(9.301, 'inch'),
        n1.geo.Chord: Quantity(9.301, 'inch'),
        n1.geo.NumBlades: NUM_BLADES,
        n1.geo.NumSplitters: NUM_BLADES,
        # > Loss coefficients contributors
        n1.geo.BackClearance: 0.001,
        n0.geo.TipClearance: Quantity(0.235, 'mm'),
        n1.geo.TipClearance: Quantity(0.304, 'mm'),
        n1.geo.AbsRoughness: Quantity(1.524, 'micron'),
    },
    extra_equations={
        EffectiveBladeNumber(): 1,
        # *** Enthalpy based Losses
        IsentropicProperties(): (0, 1),
        # *** Blockage (optional)
        # LeadingEdgeThroat(): 0,
        ChokingArea(): 0,
        AnnularThroat(): 0,
        # Definitions
        # WorkCoefficient(): (0, 1),
        **EQS_ISENTROPIC,
    },
)

# The camberline is prescribed above, instead of the one `BladeRow` computes from
# the metal angles and the axial chord
impeller.remove_equation(MinimalCamberLine, (0, 1))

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

# Rating stations of the test: outlets of the diffuser steps ending at R_30, R_70
STATION_NODES = {
    st: NodeVariables(2 * (int(np.argmin(np.abs(DIFF_R - r)))) + 1)
    for st, r in (('30', R_30), ('70', R_70))
}
n_out = STATION_NODES['70']


def pressure_ratio(pt: OperatingPoint, station: str = '70'):
    """Total-to-total, inlet to the rating station"""
    return pt[STATION_NODES[station].tot.Pressure] / pt[n0.tot.Pressure]


def temperature_rise_ratio(pt: OperatingPoint, station: str = '70'):
    """(Tt - Tt0) / Tt0 at the rating station. The node temperature only holds
    the Euler work: the rakes also see the parasitic work (ideal gas)"""
    dht_ext = (
        pt[n1.loss.Dht_disk] + pt[n1.loss.Dht_recirculation] + pt[n1.loss.Dht_leakage]
    )
    tt0 = pt[n0.tot.Temperature]
    tt_out = pt[STATION_NODES[station].tot.Temperature] + dht_ext / CP_AIR
    return (tt_out - tt0) / tt0


def efficiency(pt: OperatingPoint, station: str = '70'):
    """Total-to-total, inlet to the rating station (ideal gas)"""
    return (pressure_ratio(pt, station) ** ((GAMMA - 1) / GAMMA) - 1) / (
        temperature_rise_ratio(pt, station)
    )


def diffuser_loss(pt: OperatingPoint):
    """Total enthalpy loss of the vaneless diffuser: ht1 - h(pt_out, s1)
    (ideal gas)"""
    pt_ratio = pt[n_out.tot.Pressure] / pt[n1.tot.Pressure]
    return pt[n1.tot.Enthalpy] * (1 - pt_ratio ** ((GAMMA - 1) / GAMMA))


# Overall efficiency
ntw.system.add_equation(TotalTotalPressureRatio(), (0, 1))
# ntw.system.add_equation(TotalTotalCompressionEfficiency(), (0, 3))
ntw.system.add_spanwise_constants(n0.kin.V_mer, n0.geo.HDistr)
impeller.set_spanwise_constant(n1.stc.Pressure)
for step in diffuser_steps:
    step.set_spanwise_constant(n1.stc.Pressure)
ntw.build()


x0 = ntw.system.get_guess(fallback=0.5)
kn_is = ntw.system.get_boundary_conds()
bnd_is = ntw.system.get_bounds(
    custom_bounds=BOUNDS,
    ignore_defaults=False,
)

# IPOPT is more robust, takes variable limits into account -> For 'bi-stable' solutions
# KINSOL is faster, sometimes converges on problems where ipopt struggles

rootfinder_is = ntw.system.make_rootfinder(
    'ipopt',
    opts={
        'error_on_fail': False,
        'ipopt.max_wall_time': 10,
    },
)

print('*** SOLVING SINGLE SPAN ISENTROPIC***')
rtfn_kin = ntw.system.make_rootfinder('kinsol')
solution_is = solve_root_problem(
    rootfinder_is,
    x0,
    kn_is,
    bnd_is,
    suppress_output=False,
)
# solution_is = solve_root_problem(rtfn_kin, solution_is, kn_is)
sol_is_dict = ntw.system.sol_to_dict(solution_is)
# globals().update(residual_debugger(OptimalIncidence(), [0], sol_is_dict))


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

if RUN_MULTI:
    print('*** SOLVING MULTISPAN ISENTROPIC***')
    #  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
    ntw.system.num_span = NUM_SPAN
    impeller.set_boundary_cond(n0.geo.MetalAngle, angle_distr)
    impeller.set_boundary_cond(n0.geo.BldThick, thick_distr)

    ntw.build()
    #  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
    rootfinder_multi = ntw.system.make_rootfinder(
        'ipopt',
        opts={
            'error_on_fail': False,
            'ipopt.max_iter': 1000,
            'ipopt.max_wall_time': 25,
        },
    )
    rtfn_kin = ntw.system.make_rootfinder('kinsol')
    x0_multi = ntw.system.get_guess(sol_is_dict)
    kn_multi = ntw.system.get_boundary_conds()
    bnd_multi = ntw.system.get_bounds()
    solution_multi = solve_root_problem(
        rootfinder_multi,
        x0_multi,
        kn_multi,
        # bnd_multi,
        suppress_output=False,
    )
    solution_multi = solve_root_problem(
        rootfinder_multi,
        x0_multi,
        kn_multi,
        # bnd_multi,
        suppress_output=False,
    )

    sol_multi_dict = ntw.system.sol_to_dict(solution_multi)

    if ENABLE_LOSSES:
        print('*** SOLVING MULTISPAN WITH LOSSES***')
        #  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
        # Remove isentropic and add losses
        for eq, pos in EQS_ISENTROPIC.items():
            impeller.remove_equation(eq.__class__, pos)
        for eq, pos in EQS_WITH_LOSSES.items():
            impeller.add_equation(eq, pos)

        ntw.system.add_equation(LossPicker(), (0, 1))
        # ntw.system.add_equation(IsentropicLink(), (0, 1))
        ntw.build()

        rootfinder_loss = ntw.system.make_rootfinder(
            'ipopt',
            opts={'error_on_fail': False},
        )
        rtfn_kin = ntw.system.make_rootfinder('kinsol')
        rtfn_ip = ntw.system.make_rootfinder('ipopt')
        x0_loss = ntw.system.get_guess(sol_multi_dict, fallback=0.9)
        kn_loss = ntw.system.get_boundary_conds()
        bnd_loss = ntw.system.get_bounds(custom_bounds=BOUNDS)
        solution_loss = solve_root_problem(
            rootfinder_loss,
            x0_loss,
            kn_loss,
            # bnd_loss,
            suppress_output=False,
        )
        sol_loss_dict = ntw.system.sol_to_dict(solution_loss)

        for LOSS_FACTOR in LOSS_RAMP:  # noqa: B007 (read by LossPicker)
            ntw.build()
            rtfn_kin = ntw.system.make_rootfinder('kinsol')
            solution_loss = solve_root_problem(
                rtfn_kin,
                ntw.system.get_guess(sol_loss_dict),
                ntw.system.get_boundary_conds(),
            )
            sol_loss_dict = ntw.system.sol_to_dict(solution_loss)

        #  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -

        # Loss breakdown bar plot at design point
        # if RUN_PLOTS:
        # fig, ax = plt.subplots(figsize=(10, 6))
        #
        # # Extract loss components from node (spanwise average)
        # loss_components = {
        #     'Skin Friction': np.mean(n1.oth.delta_hmass_skin),
        #     'Incidence': np.mean(n1.oth.delta_hmass_incidence),
        #     'Clearance': np.mean(n1.oth.delta_hmass_clearance),
        #     'Mixing': np.mean(n1.oth.delta_hmass_mixing),
        #     'Loading': np.mean(n1.oth.delta_hmass_loading),
        #     'Leakage': np.mean(n1.oth.delta_hmass_leakage),
        #     'Recirculation': np.mean(
        #         n1.oth.delta_hmass_recirc + n1.oth.delta_hmass_lost
        #     ),
        #     'Disk Friction': np.mean(n1.oth.delta_hmass_disk),
        # }
        #
        # # Calculate work
        # work = np.mean(n1.tot.hmass) - np.mean(n0.tot.hmass)
        #
        # # Calculate dht_ext
        # dht_ext = (
        #     np.mean(n1.oth.delta_hmass_leakage)
        #     + np.mean(n1.oth.delta_hmass_recirc)
        #     + np.mean(n1.oth.delta_hmass_disk)
        # )
        #
        # # Normalize by (work + dht_ext)
        # denominator = work + dht_ext
        # normalized_losses = {
        #     k: v / denominator * 100 for k, v in loss_components.items()
        # }
        #
        # # Create bar plot
        # names = list(normalized_losses.keys())
        # values = list(normalized_losses.values())
        # colormap = plt.get_cmap('viridis')
        #
        # colors = colormap(np.linspace(0, 1, len(names)))
        #
        # bars = ax.bar(
        #     names,
        #     values,
        #     color=colors,
        #     # edgecolor='black',
        #     # linewidth=1.5,
        # )
        #
        # # Add value labels on bars
        # for bar in bars:
        #     height = bar.get_height()
        #     ax.text(
        #         bar.get_x() + bar.get_width() / 2.0,
        #         height,
        #         f'{height:.2f}%',
        #         ha='center',
        #         va='bottom',
        #
        #         fontweight='bold',
        #     )
        #
        # ax.set_ylabel('Loss / (Work + dht_ext) [%]',  fontweight='bold')
        # # ax.set_title(
        # #     'Loss Breakdown at Design Point\n'
        # #     f'Shaft Work: {work:.0f} J/kg, External Losses: {dht_ext:.0f} J/kg',
        # #
        # #     fontweight='bold',
        # # )
        # ax.grid(True, alpha=0.3, axis='y')
        # plt.xticks(rotation=45, ha='right')
        # fig.tight_layout()
        #
        # if SHOW_PLOTS:
        #     plt.show()
        # else:
        #     plt.close(fig)

    if RUN_SPEEDLINES:

        def accept(pt: OperatingPoint) -> bool:
            """Discard the spurious roots"""
            return pressure_ratio(pt) <= 8 and 0.8 <= pt.avg(n1.ndim.EtaTT) <= 1.0

        map_start = {
            'guess': sol_loss_dict,
            'start_massflow': START_MASSFLOW,
            'start_rpm': START_RPM,
        }

        if CALIBRATE_SLIP:
            print('*** CALIBRATING THE SLIP FACTOR AT THE DESIGN POINT ***')
            # March the Wiesner model to the design point, along the speedlines
            # from the starting one
            to_design = compute_speedlines(
                ntw,
                impeller,
                {
                    rpm: np.linspace(lims[0], DESIGN_MASSFLOW, 8)
                    for rpm, lims in SPEED_LINES.items()
                    if rpm >= START_RPM
                },
                **map_start,
                accept=accept,
            )
            design_pt = to_design[HECC_DESIGN_RPM].points[-1]
            if design_pt is None:
                raise RuntimeError('The Wiesner model does not reach the design point')
            slip_wiesner = design_pt.avg(n1.oth.SlipFactor)

            # Same impeller with the slip factor as a boundary condition
            impeller.remove_equation(WiesnerSlip, (0, 1))
            impeller.add_equation(FixedSlip(), 1)
            impeller.set_boundary_cond(n1.oth.SlipFactor, slip_wiesner)
            ntw.build()

            def design_ttr30(slip: float) -> tuple[OperatingPoint, float]:
                pt = compute_speedlines(
                    ntw,
                    impeller,
                    {HECC_DESIGN_RPM: [DESIGN_MASSFLOW]},
                    guess=design_pt.data,
                    start_rpm=HECC_DESIGN_RPM,
                    boundary_conds={HECC_DESIGN_RPM: {n1.oth.SlipFactor: slip}},
                )[HECC_DESIGN_RPM].points[0]
                if pt is None:
                    raise RuntimeError(f'No design point with slip factor {slip:.4f}')
                return pt, float(np.average(temperature_rise_ratio(pt, '30')))

            # Secant iterations on TTR30 - TTR30_DESIGN
            slips = [slip_wiesner, slip_wiesner - 0.01]
            errs = []
            for slip in slips:
                design_pt, ttr30 = design_ttr30(slip)
                errs.append(ttr30 - TTR30_DESIGN)
            while abs(errs[-1]) > 1e-5:
                slip = slips[-1] - errs[-1] * (slips[-1] - slips[-2]) / (
                    errs[-1] - errs[-2]
                )
                design_pt, ttr30 = design_ttr30(slip)
                slips.append(slip)
                errs.append(ttr30 - TTR30_DESIGN)
            slip_calibrated = slips[-1]
            print(
                f'Slip factor: Wiesner {slip_wiesner:.4f}, '
                f'calibrated {slip_calibrated:.4f} '
                f'(TTR30 = {TTR30_DESIGN:.4f} at {DESIGN_MASSFLOW:.3f} kg/s)'
            )

            impeller.set_boundary_cond(n1.oth.SlipFactor, slip_calibrated)
            ntw.build()
            map_start = {
                'guess': design_pt.solution,
                'start_massflow': DESIGN_MASSFLOW,
                'start_rpm': HECC_DESIGN_RPM,
            }

        print('*** RUNNING SPEEDLINES ***')
        pmap = compute_speedlines(
            ntw,
            impeller,
            {rpm: np.linspace(*lims, SPDL_PTS) for rpm, lims in SPEED_LINES.items()},
            **map_start,
            accept=accept,
        )
        print(pmap.summary())

        fig, axs = plt.subplots(2, 2, figsize=(13, 10), sharex=True)
        for row, station in enumerate(STATIONS):
            for ax, func, key, title in (
                (axs[row, 0], pressure_ratio, 'TPR', 'Total pressure ratio'),
                (
                    axs[row, 1],
                    temperature_rise_ratio,
                    'TTR',
                    'Temperature rise ratio',
                ),
            ):
                plot_speedlines(
                    ax,
                    pmap,
                    lambda pt, func=func, station=station: func(pt, station),
                    experimental={
                        rpm: (exp['massflows'], exp[key + station])
                        for rpm, exp in EXP_DATA.items()
                    },
                    label=lambda rpm: f'{rpm / HECC_DESIGN_RPM:.0%}',
                )
                ax.set_ylabel(f'{key}{station} [−]')
                ax.set_title(f'Station {station}: {title}', fontweight='bold')
                ax.grid(True, alpha=0.3)
        for ax in axs[-1]:
            ax.set_xlabel('Mass flow [kg/s]')
        axs[-1, 0].legend(loc='lower left', ncol=2, fontsize=8)
        fig.tight_layout()

        # Loss breakdown along the design speedline
        design_line = pmap[SPEEDS[-1]]
        if design_line.num_converged:
            fig_loss, ax_loss = plt.subplots(figsize=(11, 7))
            plot_loss_breakdown(ax_loss, design_line, LOSS_LABELS)
            ax_loss.set_xlabel(r'$\dot{m}$ [kg/s]', fontsize=20)
            ax_loss.set_ylabel(r'$\Delta h_{t,\mathrm{loss}}$ [kJ/kg]', fontsize=20)
            ax_loss.set_title(
                'Impeller losses, Aungier (1995), design speed', fontweight='bold'
            )
            # Legend in the stacking order, top of the stack first
            handles, labels = ax_loss.get_legend_handles_labels()
            ax_loss.legend(
                handles[::-1],
                labels[::-1],
                loc='center left',
                bbox_to_anchor=(1.01, 0.5),
                fontsize=11,
            )
            ax_loss.grid(True, alpha=0.3, linestyle='--')
            ax_loss.tick_params(axis='both', labelsize=18)
            fig_loss.tight_layout()

        # Vaneless diffuser loss, separate from the impeller losses (station 70)
        fig_diff, ax_diff = plt.subplots(figsize=(9, 7))
        plot_speedlines(
            ax_diff,
            pmap,
            lambda pt: diffuser_loss(pt) * 1e-3,
            label=lambda rpm: f'{rpm / HECC_DESIGN_RPM:.0%}',
        )
        ax_diff.set_xlabel(r'$\dot{m}$ [kg/s]')
        ax_diff.set_ylabel(r'$\Delta h_{t,\mathrm{diffuser}}$ [kJ/kg]')
        ax_diff.set_title('Vaneless diffuser loss, impeller exit to station 70')
        ax_diff.legend()
        ax_diff.grid(True, alpha=0.3, linestyle='--')
        fig_diff.tight_layout()

        if SHOW_PLOTS:
            plt.show()
        else:
            plt.close('all')

    # ---------------- PLOT ---------------------
    if RUN_PLOTS and not RUN_SPEEDLINES:
        from adet.tools.plotting import plot_velocity_triangles

        fig, axs = plt.subplots(1, 2, figsize=(8, 20))

        # Node pairs: (inlet, outlet) for each component
        node_pairs = [
            (n0, n1),
            # (n1, n2),
        ]
        for _plot_idx, (inlet_n, outlet_n) in enumerate(node_pairs):
            for node_idx, n in enumerate([inlet_n, outlet_n]):
                ax = axs[node_idx]
                ax.set_aspect('equal')

                plot_velocity_triangles(
                    sol_multi_dict[n.kin.V_tan],
                    sol_multi_dict[n.kin.V_mer],
                    sol_multi_dict[n.kin.BladeSpeed],
                    sol_multi_dict[n.geo.RDistr],
                    ax,
                )

        fig, ax = plt.subplots(figsize=(5, 6))
        ax.set_aspect('equal')

        # Plot meridional profile for impeller only
        inlet_n = n0
        outlet_n = n1

        r_in = float(sol_multi_dict[inlet_n.geo.Rmid][0])
        r_out = float(sol_multi_dict[outlet_n.geo.Rmid][0])
        height_in = float(sol_multi_dict[inlet_n.geo.Height][0])
        height_out = float(sol_multi_dict[outlet_n.geo.Height][0])
        mer_angle_in = float(sol_multi_dict[inlet_n.geo.MeridionalAngle][0])
        mer_angle_out = float(sol_multi_dict[outlet_n.geo.MeridionalAngle][0])
        axial_chord = float(sol_multi_dict[outlet_n.geo.MerChord][0])

        geom = RowGeometry(
            r_in=r_in,
            r_out=r_out,
            height_in=height_in,
            height_out=height_out,
            mer_angle_in=mer_angle_in,
            mer_angle_out=mer_angle_out,
            axial_chord=axial_chord,
        )
        lines = geom.plot_meridional_profile(color='k', ax=ax)
        [ln.set_linewidth(2.0) for ln in lines]

        # ax.set_title('Meridional profile')
        ax.set_xlabel(r'$z$ / [m]')
        ax.set_ylabel(r'$r$ / [m]')
        ax.set_ylim(-0.01, 1.02 * r_out)
        ax.hlines(0.0, 0.0, axial_chord, linestyles='-.', linewidth=1.5)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        if SHOW_PLOTS:
            plt.show()
        else:
            plt.close('all')

        # spanwise = np.arange(len(solution_loss[n1.loss.Dht_loading]))
        # plt.stackplot(
        #     spanwise,
        #     n1.oth.delta_hmass_loading,
        #     n1.oth.delta_hmass_clearance,
        #     n1.oth.delta_hmass_skin,
        #     n1.oth.delta_hmass_mixing,
        #     n1.oth.delta_hmass_incidence,
        #     n1.oth.delta_hmass_recirc,
        #     n1.oth.delta_hmass_leakage,
        #     n1.oth.delta_hmass_disk,
        #     labels=[
        #         'loading',
        #         'clearance',
        #         'skin',
        #         'mixing',
        #         'incidence',
        #         'recirculation',
        #         'leakage',
        #         'disk',
        #     ],
        # )
        # plt.ylabel('Enthalpy loss [J / kg / K]')
        # plt.xlabel('Spanwise station []')
        # plt.legend(loc='upper left')
        # plt.grid()

        if SHOW_PLOTS:
            plt.show()
        else:
            plt.close('all')
