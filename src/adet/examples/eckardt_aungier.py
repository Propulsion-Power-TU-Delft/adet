"""Eckardt's centrifugal impellers O and A with the Aungier loss set"""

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
    RecirculationOh,
    SkinFrictionAungier,
    SupercriticalAungier,
    WakeMixingAungier,
)
from adet.solution import solve_root_problem
from adet.tools.data import (
    eckardt_geometry,
    eckardt_speedline_data,
)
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

ROTOR = 'O'  # 'O' (radial blades) or 'A' (30 deg backsweep)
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
    RecirculationOh(): (0, 1),
}

# *** Speedline definitions
GEO = eckardt_geometry(ROTOR)
R_HUB = GEO['r1_hub'].to('m').magnitude
R_TIP = GEO['r1_tip'].to('m').magnitude
R_EXIT = GEO['r2'].to('m').magnitude
NUM_BLADES = int(GEO['num_blades'].magnitude)
DESIGN_RPM = int(GEO['design_rpm'].magnitude)

# *** Experimental speedlines
MASS_OFFSET = 0.05  # Widening of the experimental mass flow range

EXP_DATA = {}
for rpm, data in eckardt_speedline_data(ROTOR).items():
    EXP_DATA[rpm] = {
        'massflows': data['mdot_kg_s'].to_numpy(),
        # Vaneless diffuser exit
        'pratios': data['pr_tt'].to_numpy(),
        # Total temperature rise ratio, NaN where the efficiency is missing
        'ttratios': data['ttr'].to_numpy(),
    }

SPEEDS = list(EXP_DATA)

SPEED_LINES = {
    rpm: (
        (1 - MASS_OFFSET) * exp['massflows'].min(),
        (1 + MASS_OFFSET) * exp['massflows'].max(),
    )
    for rpm, exp in EXP_DATA.items()
}

# First solution: lowest mass flow of the lowest speed, where the throat is far
# from choking and the solver settles on its subsonic root
START_RPM = min(SPEEDS)
START_MASSFLOW = SPEED_LINES[START_RPM][0]

# *** Metal angle definition, negative is backswept
METAL_ANGLE = -np.array(
    [GEO[f'beta1_{span}'].to('rad').magnitude for span in ('hub', 'mid', 'tip')]
)
BLADE_THICKNESS = np.full(2, GEO['t_le'].to('m').magnitude)

# *** Thickness distribution
angle_distr = resample_linear(METAL_ANGLE, NUM_SPAN + 1)
thick_distr = resample_linear(BLADE_THICKNESS, NUM_SPAN + 1)


def convert_to_cell_centers(distr: NDArray):
    return np.array([(distr[i] + distr[i + 1]) / 2 for i, _ in enumerate(distr[:-1])])


angle_distr = convert_to_cell_centers(angle_distr)
thick_distr = convert_to_cell_centers(thick_distr)

if NUM_SPAN == 1:
    angle_distr = np.array([METAL_ANGLE[1]])


def pressure_ratio(pt: OperatingPoint):
    """Total-to-total, at the diffuser exit (node 3), as the test data"""
    return pt[n3.tot.Pressure] / pt[n0.tot.Pressure]


def temperature_rise_ratio(pt: OperatingPoint):
    """The node temperature only holds the Euler work: the rakes also see
    the parasitic work (ideal gas)"""
    dht_ext = (
        pt[n1.loss.Dht_disk] + pt[n1.loss.Dht_recirculation] + pt[n1.loss.Dht_leakage]
    )
    t_out = pt[n3.tot.Temperature] + dht_ext / CP_AIR
    return (t_out - pt[n0.tot.Temperature]) / pt[n0.tot.Temperature]


LOSS_LABELS = {
    n1.loss.Dht_skin: 'Skin friction',
    n1.loss.Dht_incidence: 'Incidence',
    n1.loss.Dht_diffusion: 'Entrance diffusion',
    n1.loss.Dht_mixing: 'Wake mixing',
    n1.loss.Dht_loading: 'Blade loading',
    n1.loss.Dht_hubshroud: 'Hub-to-shroud',
    n1.loss.Dht_distortion: 'Distortion',
    n1.loss.Dht_clearance: 'Tip clearance',
    n1.loss.Dht_supercrit: 'Supercritical',
    n1.loss.Dht_disk: 'Disk friction',
    n1.loss.Dht_leakage: 'Leakage',
    n1.loss.Dht_recirculation: 'Recirculation',
    n1.loss.Dht_choking: 'Choking',
}


# +++ Inlet
inlet = Inlet(
    boundary_conditions={
        n0.tot.Pressure: Quantity(101325, 'Pa'),
        n0.tot.Temperature: Quantity(288.15, 'K'),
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
        n0.geo.MeridionalAngle: GEO['chi1_mid'],
        # - Blade
        n0.geo.MetalAngle: angle_distr[NUM_SPAN // 2],
        n0.geo.MetalAngleHub: METAL_ANGLE[0],
        n0.geo.MetalAngleTip: METAL_ANGLE[-1],
        n0.geo.BldThick: np.average(thick_distr),
        # *** Node 1 ***
        # > Geometry
        n1.geo.MeridionalAngle: Quantity(90, 'deg'),
        n1.geo.Rmid: R_EXIT,
        n1.geo.Height: GEO['b2'],
        n1.geo.MetalAngle: -GEO['backsweep'],
        n1.geo.ThickByPitch: GEO['t_te'].to('m').magnitude
        / (2 * np.pi * R_EXIT / NUM_BLADES),
        n1.geo.MerChord: GEO['axial_length'],
        # - Camberline
        n1.geo.MerLength: GEO['mer_length'],
        n1.geo.CamberLength: GEO['camber_length'],
        n1.geo.Chord: GEO['camber_length'],
        n1.geo.NumBlades: NUM_BLADES,
        n1.geo.NumSplitters: 0,
        # > Loss coefficients contributors
        n1.geo.BackClearance: GEO['back_clearance'],
        n0.geo.TipClearance: GEO['tip_clearance_in'],
        n1.geo.TipClearance: GEO['tip_clearance_out'],
        n1.geo.AbsRoughness: GEO['roughness'],
        n1.oth.RecircDiffCoeff: 0.75,  # Oh et al. (1997), as TurboSim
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

# Up to the rating station of the test, the vaneless diffuser exit
vaneless_space = StanitzVanelessDiffuser(
    'vaneless_space',
    bound_cond={
        n1.geo.Rmid: GEO['r3'],
        n1.geo.HeightRatio: (GEO['b3'] / GEO['b2']).magnitude,
        n0.oth.DiffFricCoeff: GEO['diff_friction'].magnitude,
    },
)

ntw = ComponentNetwork(
    fluid_settings=fluid_settings,
    inlet=inlet,
    backend=CasadiSystem(num_span=1),
    components=[
        impeller,
        vaneless_space,
    ],
)


# Overall efficiency
ntw.system.add_equation(TotalTotalPressureRatio(), (0, 1))
# ntw.system.add_equation(TotalTotalCompressionEfficiency(), (0, 3))
ntw.system.add_spanwise_constants(n0.kin.V_mer, n0.geo.HDistr)
impeller.set_spanwise_constant(n1.stc.Pressure)
vaneless_space.set_spanwise_constant(n1.stc.Pressure)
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
        print('*** RUNNING SPEEDLINES ***')
        pmap = compute_speedlines(
            ntw,
            impeller,
            {rpm: np.linspace(*lims, SPDL_PTS) for rpm, lims in SPEED_LINES.items()},
            guess=sol_loss_dict,
            start_massflow=START_MASSFLOW,
            start_rpm=START_RPM,
            # Discard the spurious roots
            accept=lambda pt: (
                pressure_ratio(pt) <= 8 and 0.6 <= pt.avg(n1.ndim.EtaTT) <= 1.0
            ),
        )
        print(pmap.summary())

        fig, axs = plt.subplots(1, 2, figsize=(12, 8.5))
        for ax, func, key, title in (
            (axs[0], pressure_ratio, 'pratios', 'Pressure ratio'),
            (
                axs[1],
                temperature_rise_ratio,
                'ttratios',
                'Total temperature rise ratio',
            ),
        ):
            plot_speedlines(
                ax,
                pmap,
                func,
                experimental={
                    rpm: (exp['massflows'], exp[key]) for rpm, exp in EXP_DATA.items()
                },
            )
            ax.set_xlabel('Mass flow [kg/s]')
            ax.set_ylabel(f'{title} [−]')
            ax.set_title(f'Eckardt {ROTOR}: {title}', fontweight='bold')
            ax.legend(
                loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=10
            )
            ax.grid(True, alpha=0.3)
        fig.tight_layout()

        # Loss breakdown along the design speedline
        design_line = pmap[DESIGN_RPM]
        if design_line.num_converged:
            fig_loss, ax_loss = plt.subplots(figsize=(9, 7))
            plot_loss_breakdown(ax_loss, design_line, LOSS_LABELS)
            ax_loss.set_xlabel(r'$\dot{m}$ [kg/s]', fontsize=24)
            ax_loss.set_ylabel(r'$\Delta h_{t,\mathrm{loss}}$ [kJ/kg]', fontsize=24)
            ax_loss.legend(loc='upper center', framealpha=0.5)
            ax_loss.grid(True, alpha=0.3, linestyle='--')
            ax_loss.tick_params(axis='both', labelsize=22)
            fig_loss.tight_layout()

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
