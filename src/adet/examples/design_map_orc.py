"""
Compute the design map of a repeated stage axial turbine for ORC
applications. Uses physics-based loss modeling.
"""

# === IMPORTS
import logging
import pickle
import select
import sys
from copy import deepcopy
from pathlib import Path
from typing import Literal, Type

import CoolProp as cp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from pint import Quantity

from adet.assemblers import CasadiSystem
from adet.components import BladeRow, ComponentNetwork, Inlet, Shaft
from adet.deviation import ZeroDeviation
from adet.equations.base_equation import EquationBase, LossApplier
from adet.equations.definitions import (
    BoundaryLayerRatios,
    ClearanceByHeight,
    IsentropicProperties,
    RepeatedStage,
)
from adet.equations.geometrical import (
    FlareAngleLimitedAR,
    MeridionalGeometry,
    MeridionalRatios,
    ModifiedZweifel,
    OptNumBlades,
    ParabolicCamberline,
)
from adet.equations.nondimensional import (
    FlowCoefficient,
    StaticTotalDegreeOfReaction,
    TotalStaticLoadingCoefficient,
    TotalTotalExpansionEfficiency,
    VolumetricFlowRatio,
    WorkCoefficient,
)
from adet.fluid.settings import FluidSettings
from adet.losses.basic import IsentropicLink  # noqa: F401
from adet.losses.turbines.axial import (
    DentonMixingLoss,
    DentonTrapLeakage,
    DentonTrapProfile,
    SecondaryBSM,
)
from adet.losses.turbines.common import SieverdingBasePressure
from adet.solution import solve_root_problem
from adet.tools.coolprop_utils import DebugAbstractState
from adet.tools.design_map import sweep_design_map
from adet.tools.loggers import setup_logger
from adet.tools.plotting import (
    PAPER_TEXT_WIDTH,
    plot_camberline,
    setup_paper_mpl,
)
from adet.variables import NodeVariables, ThermoVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)
n2 = NodeVariables(2)
n3 = NodeVariables(3)

logger = logging.getLogger(__name__)

setup_logger(
    logger,
    logging.DEBUG,
    logging.INFO,
    banned_keywords=['STREAM', 'findfont', 'sBIT'],
)
plt.close('all')

# === SETTINGS
# Seconds to answer the rerun prompt when the design map exists (default: no)
PROMPT_TIMEOUT = 1.0
PLOT_LOSSES = True  # Also plot stator/rotor loss breakdown maps
ETA_MIN = 0.852  # Efficiency map clipped below this value

NUM_SPAN = 1
MAP_POINTS = 50  # Grid is the square of this
PHI_SPAN = np.linspace(0.5, 1.5, MAP_POINTS)
K_IS_SPAN = np.linspace(2.0, 10.0, MAP_POINTS)

# Volumetric flow ratio
REACT_DEGREE = 0.3
VOL_FLOW = 4.0
FLARE_ANGLE = 30  # deg
ASP_RATIO = 3.0
MIN_SOLIDITY = 0.0  # Minimum axial solidity in the Zweifel criterion (0: none)

# Axial chord specification
CHORD_METHOD: Literal['flare_angle', 'aspRatio', 'dynamic']
CHORD_METHOD = 'dynamic'
FLARE_MAX = 30  # deg - ONLY USED IN DYNAMIC !

# Loss used at first pass (isentropic)
INITIAL_LOSS = IsentropicLink()

# (phi, K_is) targets of the designs shown in the geometry figure: the
# closest grid point to each is plotted
EDGE_BUFFER = 0.1  # Fraction of the grid range kept from its edges
_phi_lo, _phi_hi = PHI_SPAN[[0, -1]] + np.array([1, -1]) * EDGE_BUFFER * np.ptp(
    PHI_SPAN
)
_k_hi = K_IS_SPAN[-1] - EDGE_BUFFER * np.ptp(K_IS_SPAN)
# The optimal design is always shown first, with these three: the high
# flow, low loading one is taken inwards, away from the unconverged corner
GEOMETRY_POINTS = [
    (1.3, 4.0),
    (_phi_lo, _k_hi),
    (_phi_hi, _k_hi),
]
# (phi, K_is) of the CFD reference design marked on the map. Read off the
# paper figure: the original value was not found in the repository
CFD_REFERENCE = (0.55, 3.0)

match CHORD_METHOD:
    case 'aspRatio':
        FILE_IDENTIFIER = f'aspRatio_{ASP_RATIO}'
    case 'flare_angle':
        FILE_IDENTIFIER = f'flare_angle_{FLARE_ANGLE}'
    case 'dynamic':
        FILE_IDENTIFIER = f'dyn_fmax{FLARE_MAX}_ar{ASP_RATIO}'

OUTPUT_DIR = Path(__file__).parents[3] / 'outputs' / 'design_maps'
DESIGN_MAP_PATH = OUTPUT_DIR / f'design_map_{FILE_IDENTIFIER}.pkl'


# ================================================
class AddAxialLosses(LossApplier):
    scaling_factor = (0.1, 0.1)

    def __init__(
        self,
        has_tip_gap: bool,
        scaling_factor: list[float] | None = None,
    ):
        super().__init__(scaling_factor)
        self._has_tip_gap = has_tip_gap

    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        s1: n1.stc.Entropy.Hint,
        ds_mixing1: n1.loss.Ds_mixing.Hint,
        ds_profile1: n1.loss.Ds_profile.Hint,
        ds_secondary1: n1.loss.Ds_secondary.Hint,
        ds_leakage1: n1.loss.Ds_leakage.Hint,
        ds_main1: n1.loss.Ds_main.Hint,
    ):
        main_loss = ds_mixing1 + ds_profile1 + ds_secondary1
        leak_loss = ds_leakage1

        r1 = ds_main1 - main_loss

        if self._has_tip_gap:
            r2 = s1 - (s0 + main_loss + leak_loss)
        else:
            r2 = s1 - (s0 + main_loss)

        return r1, r2


def compute_design_map(
    ntw: ComponentNetwork[CasadiSystem],
    first_sol,
    n_points,
    starter_keys=None,
    starter_solutions=None,
    custom_bounds={},
):
    """Thin wrapper around the shared ``sweep_design_map`` driver, fixed to
    this file's (phi, K_is) = (n3.ndim.FlowCoeff, n3.ndim.TSLoadCoeff) sweep
    keys, PHI_SPAN/K_IS_SPAN grid, and EtaTT sanity check."""
    assert n_points == len(PHI_SPAN) == len(K_IS_SPAN)
    return sweep_design_map(
        ntw,
        n3.ndim.FlowCoeff,
        n3.ndim.TSLoadCoeff,
        PHI_SPAN,
        K_IS_SPAN,
        first_sol,
        starter_keys=starter_keys,
        starter_solutions=starter_solutions,
        custom_bounds=custom_bounds,
        validity_check=lambda sd: 0.5 <= sd[n3.ndim.EtaTT] <= 1.0,
    )


# ================================================
def run_design_map():
    """Build the network, solve the isentropic and lossy design points,
    sweep the (phi, K_is) design map and pickle it to ``DESIGN_MAP_PATH``."""
    # This counts the number of updates in an attribute
    abs_state = DebugAbstractState('HEOS', 'MM')
    abs_state.debug_print = False

    # Stable solution
    DUTY_COEFFS = {
        n1.ndim.FlowCoeff: 0.4,
        n1.ndim.TSLoadCoeff: 3.0,
        n1.ndim.VolflowRatio: round(float(VOL_FLOW), 1),
        n1.ndim.DegreeOfReactionTS: round(float(REACT_DEGREE), 1),
    }

    INLET_PRESSURE = 1.3 * abs_state.p_critical()
    INLET_TEMPERATURE = 1.045 * abs_state.T_critical()
    abs_state.update(cp.PT_INPUTS, INLET_PRESSURE, INLET_TEMPERATURE)

    thrm = ThermoVariables()
    fluid_settings = FluidSettings(
        fluid_state=abs_state,
        update_variables=(thrm.Pressure, thrm.Enthalpy),
        update_length=2,
    )

    # ================================================
    # *** Bounds and Guesses
    CUSTOM_BOUNDS = {
        n0.kin.V_mag.Glob: (20.0, 300.0),
        n0.kin.BladeSpeed.Glob: (-0.1, 300.0),
        n0.loss.Ds_mixing.Glob: (0.0, 50.0),
        n0.loss.Ds_profile.Glob: (0.0, 50.0),
        n0.loss.Ds_secondary.Glob: (0.0, 50.0),
        n0.loss.Ds_leakage.Glob: (0.0, 50.0),
        n0.loss.Ds_main.Glob: (0.0, 50.0),
    }

    # Add Thermodynamic bounds
    if fluid_settings.fluid_state == abs_state:
        MAX_V = 250
        CUSTOM_BOUNDS.update(
            {
                n0.stc.Pressure.Glob: (
                    abs_state.p_critical() * 0.5,
                    1.5 * INLET_PRESSURE,
                ),
                n0.stc.Enthalpy.Glob: (
                    abs_state.hmass() - MAX_V**2,
                    abs_state.hmass() + MAX_V**2,
                ),
            }
        )

    # Only the guesses of free variables: the state is (p, h), so T and s
    # are not unknowns; the others were found to have no effect
    MANUAL_GUESSES = {
        n0.tot.Pressure.Glob: abs_state.p(),
        n0.tot.Enthalpy.Glob: abs_state.hmass(),
        n0.geo.NumBlades: 100,
    }

    # ================================================
    # *** Shafts
    casing = Shaft(0.0, is_constrained=True)
    shaft = Shaft(-1, is_constrained=False)

    LOSS_MODELS: dict[
        Type[EquationBase],
        int | tuple[int, ...],
    ] = {
        # *** Blade row losses
        IsentropicProperties: (0, 1),
        SecondaryBSM: (0, 1),
        DentonTrapLeakage: (0, 1),
        DentonTrapProfile: (0, 1),
        # DentonRectLeakage: (0, 1),
        # DentonRectProfile: (0, 1),
        # GammaPV: 1,  # needed at node 1 for DentonBaumgartnerMixingLoss
        # DentonBaumgartnerMixingLoss: 1,
        DentonMixingLoss: 1,
        ClearanceByHeight: 1,
        BoundaryLayerRatios: 1,
        SieverdingBasePressure: (0, 1),
        OptNumBlades: 1,
    }

    # ================================================
    # *** Inlet conditions
    inlet = Inlet(
        boundary_conditions={
            # n0.oth.CumMassFlow: 100,
            n0.geo.Rmid: 0.1,
            n0.geo.MeridionalAngle: Quantity(0, 'deg'),
            # n0.geo.HubTipRatio: 0.9,
            n0.tot.Pressure: abs_state.p(),
            n0.tot.Enthalpy: abs_state.hmass(),
        }
    )

    stator = BladeRow(
        name='Stator',
        shaft=casing,
        bound_cond={
            n0.geo.ThickByPitch: 0.04,
            n1.geo.MeridionalAngle: Quantity(0, 'deg'),
            n1.geo.ThickByPitch: 0.02,
            n1.geo.ClearanceByHeight: 0.01,
            n1.geo.NumBlades: 30,
            n1.oth.MomByBld: 0.075,
            n1.oth.DispByMom: 2,
            n1.oth.DispByHgt: 0.05,
            n1.oth.CdProfile: 0.002,
            n1.oth.XiCambLenA: 0.375,
            n1.oth.XiCambLenB: 0.675,
            n1.oth.DischCoeff: 0.35,
            # n1.stc.Pressure: 1.462617e6, # Legacy ?
        },
        extra_equations={
            ZeroDeviation(): 0,  # No incidence (design)
            ZeroDeviation(): 1,  # No deviation
            # MinimalCamberLine(): (0, 1),
            ParabolicCamberline(): (0, 1),
            INITIAL_LOSS: (0, 1),
        },
    )
    stator.set_constants(n0.geo.Rmid.Glob)

    # ============ Modify rotor
    rotor = deepcopy(stator)  # Reuse the stator as template
    rotor.shaft = shaft  # Assign the rotating shaft
    rotor.name = 'rotor'
    rotor.add_equation(WorkCoefficient(), (0, 1))

    # *** Duty coefficients
    rotor.set_boundary_cond(n1.geo.HubTipRatio, 0.818)
    rotor.set_bc_from_dict(DUTY_COEFFS)  # Duty coefficients at node 1

    # ================================================
    # Create network
    ntw = ComponentNetwork(
        fluid_settings,
        inlet,
        CasadiSystem(num_span=1),
        components=[stator, rotor],
    )

    rotor.set_spanwise_constant(n1.geo.MerChord)
    stator.set_spanwise_constant(n1.geo.MerChord, n0.geo.HDistr, n0.kin.V_mer)
    rotor.copy_from_previous(n0.geo.HDistr, n0.geo.RDistr)
    rotor.remove_equation(MeridionalGeometry, 0)

    # *** Flare angle hack ***
    ####
    match CHORD_METHOD:
        case 'aspRatio':
            stator.set_boundary_cond(n1.geo.AspectRatio, ASP_RATIO)
            rotor.set_boundary_cond(n1.geo.AspectRatio, ASP_RATIO)
        case 'flare_angle':
            stator.set_boundary_cond(n1.geo.FlareAngle, Quantity(FLARE_ANGLE, 'deg'))
            rotor.set_boundary_cond(n1.geo.FlareAngle, Quantity(FLARE_ANGLE, 'deg'))
        case 'dynamic':
            flare_max_rad = FLARE_MAX * np.pi / 180
            stator.remove_equation(MeridionalRatios, (0, 1))
            rotor.remove_equation(MeridionalRatios, (0, 1))
            stator.add_equation(
                FlareAngleLimitedAR(ASP_RATIO, flare_max_rad),
                (0, 1),
            )
            rotor.add_equation(
                FlareAngleLimitedAR(ASP_RATIO, flare_max_rad),
                (0, 1),
            )

    # OPTIONAL: Force constant flare angle
    # ntw.system.add_equalities(('geo_flare_angle1', 'geo_flare_angle3'))

    # Repeated stage definition
    ntw.system.add_equation(RepeatedStage(), (0, 1, 2, 3))
    ntw.system.add_equation(StaticTotalDegreeOfReaction(), (0, 1, 2, 3))
    # Inlet-to-outlet equations
    ntw.system.add_equation(FlowCoefficient(), (0, 3))
    ntw.system.add_equation(VolumetricFlowRatio(), (0, 3))
    ntw.system.add_equation(TotalStaticLoadingCoefficient(), (0, 3))
    ntw.system.add_equation(TotalTotalExpansionEfficiency(), (0, 3))

    # Build
    ntw.build()

    # ============ Isentropic Solution ============
    rootfinder_is = ntw.system.make_rootfinder(
        'ipopt',
        opts={
            'error_on_fail': False,
            'ipopt.hessian_approximation': 'limited-memory',
        },
    )

    rtfn_kinsol = ntw.system.make_rootfinder('kinsol')

    x0_is = ntw.system.get_guess(
        manual_values=MANUAL_GUESSES,
        fallback=0.5,
    )
    kn_is = ntw.system.get_boundary_conds()
    custom_bounds_is = CUSTOM_BOUNDS.copy()
    custom_bounds_is[n0.kin.FlowAngleAbs] = (-0.7, 0.7)
    bnd_is = ntw.system.get_bounds(custom_bounds=custom_bounds_is)
    solution = solve_root_problem(
        rootfinder_is,
        x0_is,
        kn_is,
        bnd_is,
        suppress_output=False,
    )
    solution = solve_root_problem(rtfn_kinsol, solution, kn_is)

    # Write solution to dict for reading for next solution
    sol_dict_is = ntw.system.sol_to_dict(solution)

    # ========================== LOSSES
    rotor.rm_boundary_cond(n1.geo.NumBlades)
    rotor.set_boundary_cond(n1.geo.ZweifelCoeff, 0.85)
    stator.rm_boundary_cond(n1.geo.NumBlades)
    stator.set_boundary_cond(n1.geo.ZweifelCoeff, 0.85)

    for eq, pos in LOSS_MODELS.items():
        stator.add_equation(eq(), pos)
        rotor.add_equation(eq(), pos)
    stator.add_equation(ModifiedZweifel(MIN_SOLIDITY), (0, 1))
    rotor.add_equation(ModifiedZweifel(MIN_SOLIDITY), (0, 1))
    # --- Remove the first computation loss
    rotor.remove_equation(INITIAL_LOSS.__class__, (0, 1))
    stator.remove_equation(INITIAL_LOSS.__class__, (0, 1))

    # --- Add loss applier function
    stator.add_equation(AddAxialLosses(has_tip_gap=False), (0, 1))
    rotor.add_equation(AddAxialLosses(has_tip_gap=True), (0, 1))

    ntw.build()

    print('*** SOLVING WITH LOSSES ***')

    x0_loss = ntw.system.get_guess(sol_dict_is, fallback=0.5)
    kn_loss = ntw.system.get_boundary_conds()

    rootfinder_loss = ntw.system.make_rootfinder(
        'ipopt',
        opts={
            'error_on_fail': True,
            'ipopt.hessian_approximation': 'limited-memory',
        },
    )
    rtfn_kn = ntw.system.make_rootfinder('kinsol')

    try:
        solution = solve_root_problem(rootfinder_loss, x0_loss, kn_loss)
    except RuntimeError:
        solution = solve_root_problem(rootfinder_loss, x0_loss, kn_loss)

    sol_loss = solve_root_problem(rtfn_kn, solution, kn_loss)

    keys_loss, solutions_loss, solution_dicts = compute_design_map(
        ntw, sol_loss, MAP_POINTS, custom_bounds=CUSTOM_BOUNDS
    )

    # ========================== SAVE DESIGN MAP DATA
    # Extract phi and K_is ranges (K_is stored as psi_vals)
    phi_vals = keys_loss[:, 0]
    psi_vals = keys_loss[:, 1]

    # Bundle all data into a single pickle file
    design_map_data = {
        'solution_dicts': solution_dicts,
        'keys_loss': keys_loss,
        'phi_vals': phi_vals,
        'psi_vals': psi_vals,
        'N_PTS': MAP_POINTS,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DESIGN_MAP_PATH, 'wb') as f:
        pickle.dump(design_map_data, f)
    logger.info(f'Saved design map data to {DESIGN_MAP_PATH}')


# ================================================
# *** Postprocessing: paper figures, same style as the HECC example
setup_paper_mpl()
# Labels at 90% of the 10 pt paper text, ticks and legend one point smaller
plt.rcParams.update(
    {
        'font.size': 9,
        'axes.labelsize': 9,
        'axes.titlesize': 9,
        'figure.titlesize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
    }
)
PHI_LABEL = r'Flow coefficient $\phi$'
K_IS_LABEL = r'Loading coefficient $K_\mathrm{is}$'
# Each map figure fills half the text width in the paper
HALF_WIDTH = PAPER_TEXT_WIDTH / 2


def _scalar(sol_dict, spec):
    """First (midspan) value of ``spec`` in a solution dict."""
    return float(np.ravel(sol_dict[spec])[0])


def _contour_map(design_map, spec, ax, z_label, levels=40, vmin=None):
    """Filled contours with labelled contour lines over (phi, K_is); failed
    points are left blank and values below ``vmin`` are clipped to it."""
    n_pts = design_map['N_PTS']
    phi = design_map['phi_vals'].reshape(n_pts, n_pts)
    k_is = design_map['psi_vals'].reshape(n_pts, n_pts)
    z = _grid(design_map, spec)
    if vmin is not None:
        z = np.maximum(z, vmin)  # NaN (failed) points stay blank

    cs = ax.contourf(phi, k_is, z, levels=levels, cmap='viridis')
    ax.figure.colorbar(cs, ax=ax, label=z_label)
    ax.set_xlabel(PHI_LABEL)
    ax.set_ylabel(K_IS_LABEL)
    lines = ax.contour(
        phi,
        k_is,
        z,
        levels=cs.levels,  # On every color band boundary
        colors='k',
        linewidths=0.3,
        alpha=0.5,
    )
    ax.clabel(lines, lines.levels[::2], inline=True, fontsize=4, fmt='%.3f')
    return cs


def _grid(design_map, spec, vmin=None):
    n_pts = design_map['N_PTS']
    z = [
        np.nan if sd is None else _scalar(sd, spec)
        for sd in design_map['solution_dicts']
    ]
    z = np.reshape(z, (n_pts, n_pts))
    return z if vmin is None else np.maximum(z, vmin)


def _nearest(design_map, targets):
    """Linear grid index of the converged point closest to each (phi, K_is)
    target."""
    phi, k_is = design_map['phi_vals'], design_map['psi_vals']
    failed = np.array([sd is None for sd in design_map['solution_dicts']])
    out = []
    for p, k in targets:
        dist = np.hypot(phi - p, k_is - k)
        dist[failed] = np.inf
        out.append(int(np.argmin(dist)))
    return out


def plot_efficiency_map(design_map):
    """Total-total efficiency map, optimal design and CFD reference marked."""
    fig, ax = plt.subplots(figsize=(HALF_WIDTH, HALF_WIDTH * 0.85))
    _contour_map(
        design_map,
        n3.ndim.EtaTT,
        ax,
        r'Total-total efficiency $\eta_\mathrm{tt}$',
        vmin=ETA_MIN,
    )

    eta = _grid(design_map, n3.ndim.EtaTT).ravel()
    i_opt = int(np.nanargmax(eta))
    ax.plot(
        design_map['phi_vals'][i_opt],
        design_map['psi_vals'][i_opt],
        '*',
        markersize=10,
        markerfacecolor='w',
        markeredgecolor='k',
        linestyle='none',
        label='Optimal design',
    )
    ax.plot(
        *CFD_REFERENCE,
        's',
        markersize=5,
        markerfacecolor='w',
        markeredgecolor='k',
        linestyle='none',
        label='CFD reference',
    )
    idx = _nearest(design_map, GEOMETRY_POINTS)
    ax.plot(
        design_map['phi_vals'][idx],
        design_map['psi_vals'][idx],
        '^',
        markersize=5,
        markerfacecolor='w',
        markeredgecolor='k',
        linestyle='none',
        clip_on=False,  # Visible even when EDGE_BUFFER = 0
        zorder=5,
        label='Extracted geometries',
    )
    ax.legend(loc='upper center')
    fig.tight_layout()
    return fig


def plot_stage_geometry(sol_dict, ax_mer, ax_cam):
    """Meridional channel (top) and two-passage camber lines (bottom) of the
    stator (nodes 0-1) and rotor (nodes 2-3), normalized by the mean radius."""
    nd = NodeVariables()
    row_nodes = [(0, 1), (2, 3)]
    colors = ['steelblue', 'coral']

    r_mean = np.mean([_scalar(sol_dict, nd.geo.RDistr.at_node(i)) for i in range(4)])

    offset = 0.0
    for (n_in, n_out), color in zip(row_nodes, colors):
        chord = _scalar(sol_dict, nd.geo.MerChord.at_node(n_out))
        x_in, x_out = offset / r_mean, (offset + chord) / r_mean

        # Meridional channel
        r_in = _scalar(sol_dict, nd.geo.RDistr.at_node(n_in))
        h_in = _scalar(sol_dict, nd.geo.Height.at_node(n_in))
        r_out = _scalar(sol_dict, nd.geo.RDistr.at_node(n_out))
        h_out = _scalar(sol_dict, nd.geo.Height.at_node(n_out))
        hub = np.array([r_in - h_in / 2, r_out - h_out / 2]) / r_mean
        tip = np.array([r_in + h_in / 2, r_out + h_out / 2]) / r_mean
        ax_mer.plot([x_in, x_out], hub, color=color, lw=0.8)
        ax_mer.plot([x_in, x_out], tip, color=color, lw=0.8)
        ax_mer.fill_between([x_in, x_out], hub, tip, color=color, alpha=0.2, lw=0)
        for x, lo, hi in ((x_in, hub[0], tip[0]), (x_out, hub[1], tip[1])):
            ax_mer.plot([x, x], [lo, hi], color=color, lw=0.5, ls='--', alpha=0.6)

        # Camber lines, two adjacent passages
        beta_in = _scalar(sol_dict, nd.geo.MetalAngle.at_node(n_in))
        beta_out = _scalar(sol_dict, nd.geo.MetalAngle.at_node(n_out))
        # Integer number of blades: the solved one is continuous
        n_blades = round(_scalar(sol_dict, nd.geo.NumBlades.at_node(n_out)))
        r_mid = _scalar(sol_dict, nd.geo.Rmid.at_node(n_out))
        pitch = 2 * np.pi * r_mid / n_blades
        for k in range(2):
            plot_camberline(
                beta_in,
                beta_out,
                chord / r_mean,
                ax_cam,
                color,
                axial_offset=x_in,
                tangential_offset=k * pitch / r_mean,
                linewidth=0.8,
            )

        offset += chord * 1.07

    for ax, ylabel in ((ax_mer, r'$\tilde{r}$'), (ax_cam, r'$\tilde{r}\theta$')):
        ax.set_aspect('equal')
        ax.set_xlabel(r'$\tilde{z}$')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, linestyle='--')


def plot_geometries(design_map, targets):
    """Stage geometry at the grid points closest to each (phi, K_is) target."""
    phi_vals = design_map['phi_vals']
    k_is_vals = design_map['psi_vals']

    fig = plt.figure(figsize=(HALF_WIDTH, HALF_WIDTH * 0.83))
    gs = GridSpec(2, len(targets) + 1, figure=fig, height_ratios=[1, 1.5])

    ax_mer0 = ax_cam0 = None
    eta = _grid(design_map, n3.ndim.EtaTT).ravel()
    idxs = [int(np.nanargmax(eta))] + _nearest(design_map, targets)
    for col, idx in enumerate(idxs):
        sol_dict = design_map['solution_dicts'][idx]

        # y-axes shared along each row, labelled on the first column only
        ax_mer = fig.add_subplot(gs[0, col], sharey=ax_mer0)
        ax_cam = fig.add_subplot(gs[1, col], sharex=ax_mer, sharey=ax_cam0)
        ax_mer0, ax_cam0 = ax_mer0 or ax_mer, ax_cam0 or ax_cam
        ax_mer.set_title(
            rf'$\phi={phi_vals[idx]:.2f}$'
            + '\n'
            + rf'$K_\mathrm{{is}}={k_is_vals[idx]:.2f}$'
        )
        if sol_dict is None:
            for ax in (ax_mer, ax_cam):
                ax.text(0.5, 0.5, 'No solution', ha='center', transform=ax.transAxes)
            continue
        plot_stage_geometry(sol_dict, ax_mer, ax_cam)
        if col == 0:
            ax_mer.text(
                0.5,
                0.5,
                'Optimal',
                ha='center',
                va='center',
                fontsize=7,
                color='#e57373',  # Light red
                transform=ax_mer.transAxes,
            )
        ax_mer.set_xticks([0.0, 0.1])
        if col > 0:
            for ax in (ax_mer, ax_cam):
                ax.set_ylabel('')
                ax.tick_params(labelleft=False)

    # Same axial range in every column, so that with equal aspect all the
    # panels of a row have the same size
    mer_axes = fig.axes[::2]  # Meridional and camber axes alternate
    x_max = max(ax.get_xlim()[1] for ax in mer_axes)
    for ax in mer_axes:
        ax.set_xlim(-0.01, x_max)
    # Camber lines up to 5% above the highest stator one, in every column
    cam_axes = fig.axes[1::2]
    y_max = max(
        np.max(line.get_ydata())
        for ax in cam_axes
        for line in ax.get_lines()
        if line.get_color() == 'steelblue'
    )
    for ax in cam_axes:
        ax.set_ylim(-0.05, 1.05 * y_max)
    fig.tight_layout(w_pad=0.3)
    return fig


def plot_loss_breakdown(design_map, mechanisms):
    """Entropy rise of each loss mechanism (columns) in the stator (top)
    and rotor (bottom), with one color scale per mechanism so that the two
    rows compare directly. A ``None`` stator spec leaves its panel blank."""
    n_pts = design_map['N_PTS']
    phi = design_map['phi_vals'].reshape(n_pts, n_pts)
    k_is = design_map['psi_vals'].reshape(n_pts, n_pts)

    fig, axes = plt.subplots(
        2,
        len(mechanisms),
        figsize=(PAPER_TEXT_WIDTH, PAPER_TEXT_WIDTH * 0.6),
        sharex=True,
        sharey=True,
        layout='constrained',
    )
    for col, (title, stator_spec, rotor_spec) in enumerate(mechanisms):
        grids = [
            None if spec is None else _grid(design_map, spec)
            for spec in (stator_spec, rotor_spec)
        ]
        z_all = np.concatenate([g.ravel() for g in grids if g is not None])
        levels = np.linspace(np.nanmin(z_all), np.nanmax(z_all), 21)

        for row, z in enumerate(grids):
            ax = axes[row, col]
            if z is None:
                ax.text(
                    0.5,
                    0.5,
                    'No tip gap',
                    ha='center',
                    va='center',
                    transform=ax.transAxes,
                )
                ax.tick_params(left=False, bottom=False)
                continue
            cs = ax.contourf(phi, k_is, z, levels=levels, cmap='viridis')
            lines = ax.contour(
                phi, k_is, z, levels=levels[::4], colors='k', linewidths=0.3
            )
            ax.clabel(lines, inline=True, fontsize=5, fmt='%.2f')
        axes[0, col].set_title(title)
        cbar = fig.colorbar(
            cs, ax=axes[:, col], orientation='horizontal', aspect=15, pad=0.02
        )
        cbar.set_label(r'$\Delta s$ [J/(kg K)]')
        cbar.locator = MaxNLocator(4)
        cbar.update_ticks()

    for row, name in enumerate(('Stator', 'Rotor')):
        axes[row, 0].set_ylabel(f'{name}\n' + r'$K_\mathrm{is}$')
    for ax in axes[-1]:
        ax.set_xlabel(r'$\phi$')
    return fig


# ================================================
# *** Main
def ask_rerun(timeout: float) -> bool:
    """Ask 0/1 on stdin whether to rerun; no answer within ``timeout`` s, an
    empty answer or no terminal mean 0 (no)."""
    if not sys.stdin.isatty():
        return False
    print(
        f'Design map found at {DESIGN_MAP_PATH}. Rerun? [0/1] '
        f'(default 0 in {timeout:g} s): ',
        end='',
        flush=True,
    )
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        print('0')
        return False
    return sys.stdin.readline().strip() == '1'


if not DESIGN_MAP_PATH.exists() or ask_rerun(PROMPT_TIMEOUT):
    run_design_map()
else:
    logger.info('Skipping computation, plotting the saved design map')

with open(DESIGN_MAP_PATH, 'rb') as f:
    loaded_map = pickle.load(f)

figures = {
    'design_map_orc': plot_efficiency_map(loaded_map),
    'design_geometries': plot_geometries(loaded_map, GEOMETRY_POINTS),
}
if PLOT_LOSSES:
    figures['losses_orc'] = plot_loss_breakdown(
        loaded_map,
        [
            ('Profile', n1.loss.Ds_profile, n3.loss.Ds_profile),
            ('Secondary', n1.loss.Ds_secondary, n3.loss.Ds_secondary),
            ('Mixing', n1.loss.Ds_mixing, n3.loss.Ds_mixing),
            ('Tip leakage', None, n3.loss.Ds_leakage),
        ],
    )
for name, fig in figures.items():
    fig.savefig(OUTPUT_DIR / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)
logger.info(f'Figures saved in {OUTPUT_DIR}')

plt.show()
