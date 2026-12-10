"""NASA's High Efficiency centrifugal compressor with the Aungier loss set"""

from adet.tools.coolprop_utils import DebugAbstractState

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
from adet.equations.base_equation import EquationConfig, LossApplier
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
from adet.solution import solve_root_problem
from adet.tools.data import HECC_DESIGN_RPM, hecc_speedline_data
from adet.tools.interpolation import resample_linear
from adet.tools.loggers import setup_logger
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
CP_AIR = 1.4 * 287 / 0.4  # J / kg / K, of the ideal gas below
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

real_state = DebugAbstractState('HEOS', 'Air')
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
NUM_BLADES = 15
height = R_TIP - R_HUB

# *** Experimental speedlines, all in corrected values
PERC_SPEEDS = [0.75, 0.85, 0.9, 0.95, 1.0]
MASS_OFFSET = 0.05  # Widening of the experimental mass flow range

EXP_DATA = {}
for perc in PERC_SPEEDS:
    data = hecc_speedline_data(perc).sort_values('MDOTC')
    EXP_DATA[perc * HECC_DESIGN_RPM] = {
        'massflows': Quantity(data['MDOTC'].to_numpy(), 'lb/s').to('kg/s').magnitude,
        # Station 30: closest to the impeller outlet
        'pratios': data['TPR30'].to_numpy(),
        # Total temperature rise ratio, (Tt30 - Tt0) / Tt0
        'ttratios': data['TTR30'].to_numpy(),
    }

SPEEDS = list(EXP_DATA)
SPEED_LINES = {
    rpm: (
        (1 - MASS_OFFSET) * exp['massflows'].min(),
        (1 + MASS_OFFSET) * exp['massflows'].max(),
    )
    for rpm, exp in EXP_DATA.items()
}

# Design point: first point of the design speedline
DESIGN_MASSFLOW = (
    Quantity(hecc_speedline_data(1.0)['MDOTC'].iloc[0], 'lb/s').to('kg/s').magnitude
)

# *** Metal angle definition
METAL_ANGLE = np.array(np.radians([-33, -44, -56]))
BLADE_THICKNESS = np.array([0.003048, 0.000762])

# *** Thickness distribution
angle_distr = resample_linear(METAL_ANGLE, NUM_SPAN + 1)
thick_distr = resample_linear(BLADE_THICKNESS, NUM_SPAN + 1)
rad_distr = np.linspace(R_HUB, R_TIP, NUM_SPAN + 1)


def convert_to_cell_centers(distr: NDArray):
    return np.array([(distr[i] + distr[i + 1]) / 2 for i, _ in enumerate(distr[:-1])])


angle_distr = convert_to_cell_centers(angle_distr)
thick_distr = convert_to_cell_centers(thick_distr)
rad_distr = convert_to_cell_centers(rad_distr)

throat_area = (
    height
    * NUM_BLADES
    / NUM_SPAN
    * np.sum(2 * np.pi * rad_distr / NUM_BLADES * np.cos(angle_distr) - thick_distr)
)
throat_area = 0.0196555

if NUM_SPAN == 1:
    angle_distr = np.array(np.radians([-44]))
    thick_distr = np.array([0.001905])

# +++ Inlet
inlet = Inlet(
    boundary_conditions={
        n0.tot.Pressure: Quantity(14.696, 'psi'),
        n0.tot.Temperature: Quantity(518.67, 'degR'),
        n0.kin.FlowAngleAbs: Quantity(0.0, 'rad'),
        n0.oth.TotMassFlow: DESIGN_MASSFLOW,
        # n0.kin.MachThroat: 1.0,
    }
)
# +++ Shafts
shaft = Shaft(
    omega=Quantity(SPEEDS[-1], 'rpm'),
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
        # n0.geo.ThroatArea: throat_area,
        # - Blade
        n0.geo.MetalAngle: angle_distr[NUM_SPAN // 2],
        n0.geo.MetalAngleHub: METAL_ANGLE[0],
        n0.geo.MetalAngleTip: METAL_ANGLE[-1],
        n0.geo.BldThick: np.average(thick_distr),
        # *** Node 1 ***
        # > Geometry
        n1.geo.MeridionalAngle: Quantity(90, 'deg'),
        n1.geo.Rmid: Quantity(0.2159, 'm'),
        n1.geo.Height: Quantity(0.01524, 'm'),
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

# Up to the impeller exit rating station of the test (station 30), with the pinch
vaneless_space = StanitzVanelessDiffuser(
    'vaneless_space',
    bound_cond={
        n1.geo.Rmid: Quantity(9.108, 'inch'),
        n1.geo.HeightRatio: 0.481 / 0.600,
        # Wall skin friction, a typical value (not from the test)
        n0.oth.DiffFricCoeff: 0.005,
    },
)

ntw_hecc = ComponentNetwork(
    fluid_settings=fluid_settings,
    inlet=inlet,
    backend=CasadiSystem(num_span=1),
    components=[
        impeller,
        vaneless_space,
    ],
)


# Overall efficiency
ntw_hecc.system.add_equation(TotalTotalPressureRatio(), (0, 1))
# ntw_hecc.system.add_equation(TotalTotalCompressionEfficiency(), (0, 3))
ntw_hecc.system.add_spanwise_constants(n0.kin.V_mer, n0.geo.HDistr)
impeller.set_spanwise_constant(n1.stc.Pressure)
vaneless_space.set_spanwise_constant(n1.stc.Pressure)
ntw_hecc.build()


x0 = ntw_hecc.system.get_guess(fallback=0.5)
kn_hecc_is = ntw_hecc.system.get_boundary_conds()
bnd_hecc_is = ntw_hecc.system.get_bounds(
    custom_bounds=BOUNDS,
    ignore_defaults=False,
)

# IPOPT is more robust, takes variable limits into account -> For 'bi-stable' solutions
# KINSOL is faster, sometimes converges on problems where ipopt struggles

rootfinder_hecc_is = ntw_hecc.system.make_rootfinder(
    'ipopt',
    opts={
        'error_on_fail': False,
        'ipopt.max_wall_time': 10,
    },
)

print('*** SOLVING SINGLE SPAN ISENTROPIC***')
rtfn_kin = ntw_hecc.system.make_rootfinder('kinsol')
solution_hecc_is = solve_root_problem(
    rootfinder_hecc_is,
    x0,
    kn_hecc_is,
    bnd_hecc_is,
    suppress_output=False,
)
# solution_hecc_is = solve_root_problem(rtfn_kin, solution_hecc_is, kn_hecc_is)
sol_is_dict = ntw_hecc.system.sol_to_dict(solution_hecc_is)
# globals().update(residual_debugger(OptimalIncidence(), [0], sol_is_dict))

if RUN_MULTI:
    print('*** SOLVING MULTISPAN ISENTROPIC***')
    #  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
    ntw_hecc.system.num_span = NUM_SPAN
    impeller.set_boundary_cond(n0.geo.MetalAngle, angle_distr)
    impeller.set_boundary_cond(n0.geo.BldThick, thick_distr)

    ntw_hecc.build()
    #  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
    rootfinder_hecc_multi = ntw_hecc.system.make_rootfinder(
        'ipopt',
        opts={
            'error_on_fail': False,
            'ipopt.max_iter': 1000,
            'ipopt.max_wall_time': 25,
        },
    )
    rtfn_kin = ntw_hecc.system.make_rootfinder('kinsol')
    x0_multi = ntw_hecc.system.get_guess(sol_is_dict)
    kn_hecc_multi = ntw_hecc.system.get_boundary_conds()
    bnd_hecc_multi = ntw_hecc.system.get_bounds()
    solution_hecc_multi = solve_root_problem(
        rootfinder_hecc_multi,
        x0_multi,
        kn_hecc_multi,
        # bnd_hecc_multi,
        suppress_output=False,
    )
    solution_hecc_multi = solve_root_problem(
        rootfinder_hecc_multi,
        x0_multi,
        kn_hecc_multi,
        # bnd_hecc_multi,
        suppress_output=False,
    )

    sol_multi_dict = ntw_hecc.system.sol_to_dict(solution_hecc_multi)

    if ENABLE_LOSSES:
        print('*** SOLVING MULTISPAN WITH LOSSES***')
        #  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -  -
        # Remove isentropic and add losses
        for eq, pos in EQS_ISENTROPIC.items():
            impeller.remove_equation(eq.__class__, pos)
        for eq, pos in EQS_WITH_LOSSES.items():
            impeller.add_equation(eq, pos)

        ntw_hecc.system.add_equation(LossPicker(), (0, 1))
        # ntw_hecc.system.add_equation(IsentropicLink(), (0, 1))
        ntw_hecc.build()

        rootfinder_hecc_loss = ntw_hecc.system.make_rootfinder(
            'ipopt',
            opts={'error_on_fail': False},
        )
        rtfn_kin = ntw_hecc.system.make_rootfinder('kinsol')
        rtfn_ip = ntw_hecc.system.make_rootfinder('ipopt')
        x0_loss = ntw_hecc.system.get_guess(sol_multi_dict, fallback=0.9)
        kn_loss = ntw_hecc.system.get_boundary_conds()
        bnd_loss = ntw_hecc.system.get_bounds(custom_bounds=BOUNDS)
        solution_loss = solve_root_problem(
            rootfinder_hecc_loss,
            x0_loss,
            kn_loss,
            # bnd_loss,
            suppress_output=False,
        )
        sol_loss_dict = ntw_hecc.system.sol_to_dict(solution_loss)

        for LOSS_FACTOR in LOSS_RAMP:  # noqa: B007 (read by LossPicker)
            ntw_hecc.build()
            rtfn_kin = ntw_hecc.system.make_rootfinder('kinsol')
            solution_loss = solve_root_problem(
                rtfn_kin,
                ntw_hecc.system.get_guess(sol_loss_dict),
                ntw_hecc.system.get_boundary_conds(),
            )
            sol_loss_dict = ntw_hecc.system.sol_to_dict(solution_loss)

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
        speed_lines = {
            rpm * 2 * np.pi / 60: np.linspace(*k, SPDL_PTS)
            for rpm, k in SPEED_LINES.items()
        }

        omega_idx = list(ntw_hecc.system.data.boun_cond.keys()).index(n1.kin.Omega)
        omega_scl = ntw_hecc.system.constraints_scaling[omega_idx]

        mf_idx = list(ntw_hecc.system.data.boun_cond.keys()).index(n0.oth.TotMassFlow)
        mf_scl = ntw_hecc.system.constraints_scaling[mf_idx]

        print('*** RUNNING SPEEDLINES ***')

        # Find indices for loss components (active ones from LossPicker)
        loss_specs = [
            # Int
            n1.loss.Dht_skin,
            n1.loss.Dht_incidence,
            n1.loss.Dht_diffusion,
            n1.loss.Dht_mixing,
            n1.loss.Dht_loading,
            n1.loss.Dht_hubshroud,
            n1.loss.Dht_distortion,
            n1.loss.Dht_clearance,
            n1.loss.Dht_supercrit,
            # Ext
            n1.loss.Dht_disk,
            n1.loss.Dht_leakage,
            n1.loss.Dht_recirculation,
            n1.loss.Dht_choking,
        ]
        loss_indices = {}
        loss_scales = {}
        for loss_name in loss_specs:
            try:
                idx = ntw_hecc.system.data.free_args.index(loss_name)
                loss_indices[loss_name] = idx
                loss_scales[loss_name] = ntw_hecc.system.free_args_scaling[idx]
            except ValueError:
                # Loss variable might not be in free_args (could be pinned)
                pass

        fig, axs = plt.subplots(1, 2, figsize=(12, 7))
        loss_data_by_speed = {}  # Store losses for stackplot
        computed_speedline_data = {}  # Store computed results for comparison
        previous_line = []  # Converged solutions of the last speedline

        sol = ntw_hecc.system.get_guess(sol_loss_dict)
        kn = ntw_hecc.system.get_boundary_conds()
        # From the design speed downwards, each line starts from the one above
        for omega, massflows in reversed(speed_lines.items()):
            current_line = []
            pratios = []
            ttratio = []
            losses_dict = {name: [] for name in loss_indices.keys()}
            converged_count = 0
            kn[omega_idx] = np.array([omega / omega_scl])
            # Step outwards from the design massflow, so that every solve starts
            # from a neighbouring point
            order = np.argsort(np.abs(massflows - DESIGN_MASSFLOW))
            for mf in massflows[order]:
                kn[mf_idx] = np.array([mf / mf_scl])

                # Start from the closest mass flow of this speedline,
                # or of the previous one while this one has no solution yet
                seeds = current_line or previous_line
                if seeds:
                    sol = min(seeds, key=lambda seed: abs(mf - seed[0]))[1].copy()

                try:
                    sol = solve_root_problem(rtfn_kin, sol, kn, suppress_output=False)

                    sol_dict = ntw_hecc.system.sol_to_dict(sol)

                    # At station 30 (node 3), as the test data
                    pr = np.average(
                        sol_dict[n3.tot.Pressure] / sol_dict[n0.tot.Pressure]
                    )
                    # The node temperature only holds the Euler work: the rakes
                    # also see the parasitic work (ideal gas)
                    dht_ext = (
                        sol_dict[n1.loss.Dht_disk]
                        + sol_dict[n1.loss.Dht_leakage]
                        + sol_dict[n1.loss.Dht_recirculation]
                    )
                    ttr = np.average(
                        (
                            sol_dict[n3.tot.Temperature]
                            + dht_ext / CP_AIR
                            - sol_dict[n0.tot.Temperature]
                        )
                        / sol_dict[n0.tot.Temperature]
                    )
                    eta = np.average(sol_dict[n1.ndim.EtaTT])  # Impeller

                    if pr > 8 or eta > 1.0 or eta < 0.8:
                        raise RuntimeError  # Discard fake solutions

                    pratios.append(pr)
                    ttratio.append(ttr)

                    # Store converged solution
                    current_line.append((mf, sol.copy()))

                    # Calculate specific work for normalization from nodes
                    work = np.mean(sol_dict[n1.tot.Enthalpy]) - np.mean(
                        sol_dict[n0.tot.Enthalpy]
                    )

                    # Extract loss values normalized by work
                    for loss_name, idx in loss_indices.items():
                        loss_val = sol[idx][0] * loss_scales[loss_name]
                        normalized_loss = (
                            loss_val / 1000
                        )  # / work if work > 0 else np.nan
                        losses_dict[loss_name].append(normalized_loss)

                    converged_count += 1
                except Exception:
                    # raise e from e
                    logger.warning(
                        f'Convergence failed at mf={mf:.3f} kg/s, '
                        f'omega={omega * 60 / (2 * np.pi):.0f} RPM'
                    )
                    pratios.append(np.nan)
                    ttratio.append(np.nan)
                    for loss_name in loss_indices.keys():
                        losses_dict[loss_name].append(np.nan)

            previous_line = current_line or previous_line

            # Back to increasing massflow
            unsort = np.argsort(order)
            pratios = [pratios[i] for i in unsort]
            ttratio = [ttratio[i] for i in unsort]
            losses_dict = {k: [v[i] for i in unsort] for k, v in losses_dict.items()}

            print(
                f'Speed {omega:.0f} RPM:'
                f' {converged_count}/{len(massflows)} points converged'
            )
            print(
                f'  Pressure ratios:'
                f' {[f"{pr:.4f}" if not np.isnan(pr) else "nan" for pr in pratios]}'
            )
            rpm = omega / 2 / np.pi * 60

            # Store loss data for this speedline
            loss_data_by_speed[rpm] = {
                'massflows': massflows,
                'losses': losses_dict,
            }

            # Store only converged points in computed speedline data
            converged_mask = [not np.isnan(pr) for pr in pratios]
            converged_mf = [mf for mf, conv in zip(massflows, converged_mask) if conv]
            converged_pr = [
                float(pr) for pr, conv in zip(pratios, converged_mask) if conv
            ]
            converged_ttr = [
                float(ttr) for ttr, conv in zip(ttratio, converged_mask) if conv
            ]

            computed_speedline_data[f'{rpm:.0f}'] = {
                'massflows': converged_mf,
                'pratios': converged_pr,
                'ttratio': converged_ttr,
            }

            # `rpm` went through a unit conversion: match the experimental speed
            exp_rpm = min(EXP_DATA, key=lambda x: abs(x - rpm))
            exp = EXP_DATA[exp_rpm]

            for ax, key, computed in zip(
                axs, ('pratios', 'ttratios'), (pratios, ttratio)
            ):
                (line,) = ax.plot(
                    massflows,
                    computed,
                    label=f'{exp_rpm:.0f} RPM',
                    linewidth=2,
                )
                ax.plot(
                    exp['massflows'],
                    exp[key],
                    label=f'{exp_rpm:.0f} RPM (exp.)',
                    linestyle='none',
                    marker='s',
                    markersize=8,
                    markerfacecolor='none',
                    color=line.get_color(),
                )

        # Pressure ratio vs mass flow
        axs[0].set_xlabel(
            'Mass flow [kg/s]',
        )
        axs[0].set_ylabel(
            'Pressure ratio [−]',
        )
        axs[0].set_title('Compressor Map: Pressure Ratio', fontweight='bold')
        axs[0].legend(loc='best')
        axs[0].grid(True, alpha=0.3)

        axs[0].legend(loc='best')
        axs[0].grid(True, alpha=0.3)

        # Temperature rise ratio vs mass flow
        axs[1].set_xlabel(
            'Mass flow [kg/s]',
        )
        axs[1].set_ylabel(
            'Total temperature rise ratio [−]',
        )
        axs[1].set_title(
            'Compressor Map: Temperature Rise',
            fontweight='bold',
        )
        axs[1].legend(loc='best')
        axs[1].grid(True, alpha=0.3)

        plt.tight_layout()
        if SHOW_PLOTS:
            plt.show()
        else:
            print('Speedline performance plots generated (not shown)')
            plt.close(fig)

        # Create dedicated plot for 21k speedline (if converged)
        design_rpm = SPEEDS[-1]
        design_rpm_str = f'{design_rpm:.0f}'

        # Check if design speedline converged
        if design_rpm_str in computed_speedline_data:
            design_data = computed_speedline_data[design_rpm_str]
            # Check if any points converged
            if design_data['ttratio']:
                fig_21k, ax_21k = plt.subplots(figsize=(9, 7))

                closest_rpm = min(
                    loss_data_by_speed.keys(), key=lambda x: abs(x - design_rpm)
                )
                data_21k = loss_data_by_speed[closest_rpm]
                massflows_21k = data_21k['massflows']
                losses_21k = data_21k['losses']

                # Prepare data for stackplot
                loss_values_21k = []
                loss_labels_21k = []

                # Filter out non-converged points (where losses are NaN)
                first_loss_name = list(loss_indices.keys())[0]
                first_loss = np.array(losses_21k[first_loss_name])
                converged_mask = ~np.isnan(first_loss)
                massflows_21k_filtered = massflows_21k[converged_mask]

                NAMES = {
                    'skin': 'Skin friction',
                    'incidence': 'Incidence',
                    'diffusion': 'Entrance diffusion',
                    'mixing': 'Wake mixing',
                    'loading': 'Blade loading',
                    'hubshroud': 'Hub-to-shroud',
                    'distortion': 'Distortion',
                    'clearance': 'Tip clearance',
                    'chk': 'Choking',
                    'supercrit': 'Supercritical',
                    'disk': 'Disk friction',
                    'leakage': 'Leakage',
                    'recirculation': 'Recirculation',
                }
                for loss_name in loss_indices.keys():
                    loss_array = np.array(losses_21k[loss_name])
                    loss_array_filtered = loss_array[converged_mask]
                    loss_array_scaled = loss_array_filtered
                    loss_values_21k.append(loss_array_filtered)
                    label = loss_name.symbol.replace('dht_', '').replace('1', '')
                    label = NAMES[label]
                    loss_labels_21k.append(label)

                # Generate colors from colormap
                try:
                    colormap = plt.get_cmap('tab20')
                except Exception:
                    colormap = plt.get_cmap('viridis')

                stackplot_colors = colormap(np.linspace(0, 1, len(loss_labels_21k)))

                # Create stackplot with enhanced styling
                ax_21k.stackplot(
                    massflows_21k_filtered,
                    *loss_values_21k,
                    labels=loss_labels_21k,
                    colors=stackplot_colors,
                    alpha=0.95,
                )
                ax_21k.set_xlabel(
                    r'$\dot{m}$ [kg/s]',
                    fontsize=24,
                )
                ax_21k.set_ylabel(
                    r'$\Delta h_{t,\mathrm{loss}}$ [kJ/kg]',
                    fontsize=24,
                )
                # ax_21k.set_title(
                #     f'Loss Breakdown vs Mass Flow: {design_rpm:.0f} RPM (Des. Point)',
                #
                #     fontweight='bold',
                # )
                ax_21k.legend(loc='upper center', framealpha=0.5)
                ax_21k.grid(True, alpha=0.3, linestyle='--')
                ax_21k.tick_params(axis='both', labelsize=22)

                fig_21k.tight_layout()

                if SHOW_PLOTS:
                    plt.show()
                else:
                    print('Design speedline loss plot generated (not shown)')
                    plt.close(fig_21k)
            else:
                print(
                    f'Design speedline ({design_rpm:.0f} RPM) did not converge'
                    f', skipping plot'
                )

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
