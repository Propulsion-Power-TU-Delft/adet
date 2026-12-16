"""NASA HECC impeller: performance at station 3 against the plastic inlet tests
(TD00, 12 mil exit clearance) and the CFD of Neri et al. (2026)."""

import logging
from pathlib import Path

import CoolProp as cp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from pint import Quantity

from adet.assemblers import CasadiSystem
from adet.components import BladeRow
from adet.components.blade_row import StanitzVanelessDiffuser
from adet.components.connections import Inlet, Shaft
from adet.components.network import ComponentNetwork
from adet.deviation import BackstromSlip, ZeroDeviation
from adet.equations.base_equation import EquationConfig, LossApplier
from adet.equations.control_volumes import ChokingArea
from adet.equations.definitions import (
    EffectiveBladeNumber,
    IsentropicProperties,
)
from adet.equations.fundamental import HalfClearanceBlockage, ZeroBlockage
from adet.equations.geometrical import (
    HydraulicQuantities,
    MinimalCamberLine,
)
from adet.equations.nondimensional import (
    TotalTotalPressureRatio,
)
from adet.fluid.settings import FluidSettings
from adet.losses.basic import IsentropicLink
from adet.losses.compressors.centrifugal import (
    AungierChoking,
    BladeLoadingCoppage,
    ClearanceJansen,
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
)
from adet.tools.plotting import setup_mpl
from adet.variables import NodeVariables, ThermoVariables

logger = logging.Logger(__name__)
setup_logger(logger)

n0 = NodeVariables(0)
n1 = NodeVariables(1)


# Paper figures at their printed size, in the fonts of the paper: TeX Gyre
# Termes (Times) for the text, STIX (Times-like) for the math
TEXT_WIDTH = 523.53 / 72.27  # Text width of the paper [in]
TEX_GYRE = Path('/usr/share/texmf/fonts/opentype/public/tex-gyre')
for _font in TEX_GYRE.glob('texgyretermes-*.otf'):
    font_manager.fontManager.addfont(str(_font))
setup_mpl(
    {
        'font.family': 'serif',
        'font.serif': ['TeX Gyre Termes', 'Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
    }
)

ENABLE_LOSSES = True
RUN_SPEEDLINES = True
SPDL_PTS = 200  # Number of speedline points
SHOW_PLOTS = True  # non-interactive testing
# Paper figures and speedline results
OUTPUT_DIR = Path(__file__).parents[3] / 'outputs' / 'nasa_hecc'

# +++ Fluid settings
thrm = ThermoVariables()

# Experimental speedlines, baseline plastic inlet
PERC_SPEEDS = [0.75, 0.85, 0.9, 0.95, 1.0]

# Real gas air, Helmholtz equation of state of CoolProp
abs_state = DebugAbstractState('HEOS', 'Air')
# Separate state for the post-processing, outside the solver
post_state = cp.AbstractState('HEOS', 'Air')

fluid_settings = FluidSettings(
    fluid_state=abs_state,
    update_variables=(
        thrm.Pressure,
        thrm.Temperature,
    ),  # Thermodynamic iteration variables
    update_length=2,  # Single phase => Two update vars
)


class LossPicker(LossApplier):
    """The internal losses come off the total enthalpy at the inlet entropy,
    which fixes the outlet total pressure. The parasitic work adds to the work
    input, not to the entropy rise"""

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
    BackstromSlip(): (0, 1),  # DONE: Spl len
    HydraulicQuantities(): (0, 1),  # DONE: Change number blades
    # *** Internal losses
    IncidenceGalvas(): (0, 1),  # DONE: Add RMS
    BladeLoadingCoppage(): (0, 1),  # DONE: Diffusion factor
    SkinFrictionJansen(): (0, 1),  # DONE: Rugosity + Wmean
    MixingJohnstonDean(): 1,  # DONE: Mixing volume
    ClearanceJansen(): (0, 1),  # DONE: Update and check model
    AungierChoking(): (0, 1),  # DONE: Use rms beta
    # *** External losses
    DiskFricDailyNece(): 1,  # DONE: New clearance + all modes
    RecirculationGalvas(): (0, 1),  # DONE: Diffusion factor
    LeakageAungier(): (0, 1),  # DONE: Check the gap flow
}

# *** Geometry
# Sources in the HECC data archive:
#   Read-Me: HECC Data Read-Me.pdf, NASA/TM-20240003692/REV1
#   CR: NASA/CR-2014-218114/REV1 (Medic et al.)
#   Design-intent / as-manufactured: impeller blade coordinates of those names
R_HUB = 0.0404368  # 1.592 in, as-manufactured LE hub radius, Read-Me Table 3
R_TIP = 0.1076833  # 8.479 in diameter / 2, CR Table 2
R_OUT = 0.2159  # 8.5 in, nominal; Read-Me Table 3 average exit radius 8.497 / 8.481
H_OUT = 0.01524  # 0.600 in, as-manufactured blade height, Read-Me Table 3
NUM_BLADES = 15  # Main blades (and as many splitters), Read-Me Table 3
TIP_CL_OUT = Quantity(0.3048, 'mm')  # Exit tip clearance, 12 mil, Read-Me Table 3
# Exact origin not found. Fits to the leading edge camber of the blade
# coordinates give about 29, 44, 57 deg (design intent) and 27, 39, 55 deg
# (as manufactured)
METAL_ANGLE = np.radians([-33, -44, -56])  # Hub, mid, tip
# Metal angle at the rms radius, the spanwise distribution being linear in radius
METAL_ANGLE_RMS = np.interp(
    np.sqrt((R_HUB**2 + R_TIP**2) / 2),
    np.linspace(R_HUB, R_TIP, len(METAL_ANGLE)),
    METAL_ANGLE,
)
METAL_ANGLE_OUT = np.radians(-30)  # Backsweep, Read-Me Table 3
T_TE = (0.000889 + 0.003175) / 2  # Mean trailing edge thickness. Source not found
BLD_THICK_IN = np.array([0.003048, 0.000762])  # Inlet, hub and tip. Source not found
# Thickness at the rms radius, linear from hub to tip
BLD_THICK_RMS = np.interp(
    np.sqrt((R_HUB**2 + R_TIP**2) / 2), [R_HUB, R_TIP], BLD_THICK_IN
)
WAKE_FRAC = 0.3  # Wake fraction of the mixing loss, constant

# Slip coefficient
SLIP_COEFF = 3.2
# Fraction of length occupied by splitters: splitter / main meridional length of
# the as-manufactured blade coordinates
SPLITTER_LEN_FRAC = 0.69

# *** Vaneless diffuser up to station 3 (impeller exit rating plane, at the end
# of the shroud pinch, Harrison et al. 2023 Fig. 4): linear pinch from the
# impeller exit
# Impeller exit rating plane, radius and span: Read-Me Table 6
R_3 = Quantity(9.108, 'inch').to('m').magnitude
H_3 = Quantity(0.481, 'inch').to('m').magnitude
NUM_DIFF_STEPS = 2  # Radial steps of the Stanitz model
DIFF_R = np.linspace(R_OUT, R_3, NUM_DIFF_STEPS + 1)
DIFF_H = np.linspace(H_OUT, H_3, NUM_DIFF_STEPS + 1)
DIFF_FRIC_CONST = 0.015  # k_diff
# Hydraulic diameter of the impeller exit passage
_pass_width = 2 * np.pi * R_OUT / (2 * NUM_BLADES) - T_TE
DIFF_HYD_DIAM = 4 * _pass_width * H_OUT / (2 * (_pass_width + H_OUT))

# *** Experimental speedlines, baseline plastic inlet, all in corrected values
MASS_OFFSET = 0.05  # Lower mass flow margin below the experimental and CFD minimum
# Upper mass flows past the experiment and the CFD, to reach the model's choke:
# each speedline is stopped where its pressure ratio steepens, just before the
# choking drop (see stop_at_choke)
CHOKE_SEARCH = 0.1
CHOKE_SLOPE_FACTOR = 15


EXP_DATA = {}
for perc in PERC_SPEEDS:
    data = hecc_speedline_data(perc).sort_values('MDOTC')
    EXP_DATA[perc * HECC_DESIGN_RPM] = {
        'massflows': Quantity(data['MDOTC'].to_numpy(), 'lb/s').to('kg/s').magnitude,
        # Total pressure and temperature ratios at station 3, the impeller exit
        # rating station (channels ending in 30 in the data). TTR30 is the rise
        # (Tt3 - Tt0) / Tt0, hence the ratio 1 + TTR30
        'TPR': data['TPR30'].to_numpy(),
        'TTR': 1 + data['TTR30'].to_numpy(),
    }

# *** CFD speedlines (Neri et al., 2026, metal inlet), impeller exit = station 3
CFD_DATA = {}
for perc in HECC_CFD_SPEEDS:
    data = hecc_cfd_data(perc)
    CFD_DATA[perc * HECC_DESIGN_RPM] = {
        'massflows': data['MDOT'].to_numpy(),
        'TPR': data['PR_IMP'].to_numpy(),
        'TTR': data['TR_IMP'].to_numpy(),  # Tt3 / Tt0
    }

# Throat area: opening between adjacent main blades, (2 pi r / Nbl) cos(beta) - t,
# summed over THROAT_STRIPS spanwise strips of the inlet height. Radius, metal
# angle (hub, mid, tip) and thickness (hub, tip) linear along the span, taken at
# the strip centres
THROAT_STRIPS = 20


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
THROAT_AREA *= 1.03

# Standard day, Read-Me Section 5.2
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
        n0.geo.MetalAngleRms: METAL_ANGLE_RMS,
        n0.geo.BldThick: BLD_THICK_IN.mean(),
        n0.geo.BldThickRms: BLD_THICK_RMS,
        n0.geo.ThroatArea: THROAT_AREA,
        # *** Node 1 ***
        n1.geo.MeridionalAngle: Quantity(90, 'deg'),
        n1.geo.Rmid: R_OUT,
        n1.geo.Height: H_OUT,
        n1.geo.MetalAngle: METAL_ANGLE_OUT,
        n1.geo.BldThick: T_TE,
        n1.geo.MerChord: Quantity(1.0, 'm'),  # TODO: Adjust or compute
        # Hub LE (x = -0.063 in) to hub TE (x = 5.257 in), main blade section01 of
        # the NASA archive: As-Manufactured Impeller Coordinates (Hot, With Fillets)
        n1.geo.AxialLength: Quantity(5.320, 'inch'),
        n1.geo.NumBlades: NUM_BLADES,
        n1.geo.NumSplitters: NUM_BLADES,
        n1.geo.SplitterLengthFrac: SPLITTER_LEN_FRAC,
        # > Loss coefficients contributors
        n0.oth.IncCoeff: 1.0,  # Galvas
        # Inlet, 9.7 mil: mean of channel TCIN1 in the TD00 12 mil tests
        # (plastic inlet)
        n0.geo.TipClearance: Quantity(0.2463, 'mm'),
        n1.geo.TipClearance: TIP_CL_OUT,
        # Surface finish 0.06 mil = 1.524 micron, CR Table 1 (rig), taken as rms.
        # Peak to valley height of a sine profile = rms * 2 sqrt(2) = rms / 0.3535
        n1.geo.AbsRoughness: Quantity(1.524 / 0.3535, 'micron'),
        n1.oth.SlipFactCoeff: SLIP_COEFF,
        # Parasitic losses
        # Impeller backface clearance, from CAD
        n1.geo.BackClearance: Quantity(3.74, 'mm'),
        # Leakage gap length: meridional length of the design-intent main blade
        # at mid span (section 06)
        n1.geo.MerLength: Quantity(8.234, 'inch'),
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
        # Passage area of the exit flow, half the tip clearance included
        HalfClearanceBlockage(): 1,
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
# Same passage on both sides of the impeller exit, else mass is not conserved
diffuser_steps[0].remove_equation(ZeroBlockage, 0)
diffuser_steps[0].add_equation(HalfClearanceBlockage(), 0)
diffuser_steps[0].set_boundary_cond(n0.geo.TipClearance, TIP_CL_OUT)

ntw = ComponentNetwork(
    fluid_settings=fluid_settings,
    inlet=inlet,
    backend=CasadiSystem(num_span=1),
    components=[
        impeller,
        *diffuser_steps,
    ],
)

# Station 3: outlet of the last diffuser step
n3 = NodeVariables(2 * NUM_DIFF_STEPS + 1)

ntw.system.add_equation(TotalTotalPressureRatio(), (0, 1))
ntw.system.add_spanwise_constants(n0.kin.V_mer, n0.geo.HDistr)
impeller.set_spanwise_constant(n1.stc.Pressure)
for step in diffuser_steps:
    step.set_spanwise_constant(n1.stc.Pressure)
ntw.build()


def pressure_ratio(pt: OperatingPoint):
    """Total-to-total, inlet to station 3"""
    return pt[n3.tot.Pressure] / pt[n0.tot.Pressure]


def temperature_ratio(pt: OperatingPoint):
    """Total-to-total, Tt3 / Tt0. The node total enthalpy only holds the Euler
    work: the rakes also see the parasitic work, added to it at the total
    pressure of station 3"""
    dht_ext = float(
        np.average(
            pt[n1.loss.Dht_disk]
            + pt[n1.loss.Dht_recirculation]
            + pt[n1.loss.Dht_leakage]
        )
    )
    post_state.update(
        cp.HmassP_INPUTS,
        float(np.average(pt[n3.tot.Enthalpy])) + dht_ext,
        float(np.average(pt[n3.tot.Pressure])),
    )
    return post_state.T() / float(np.average(pt[n0.tot.Temperature]))


def stop_at_choke(line: list[OperatingPoint], pt: OperatingPoint) -> bool:
    """Just before the choking drop: at the high mass flow end, the pressure
    ratio falls CHOKE_SLOPE_FACTOR times faster than on average along the
    speedline so far"""
    if any(p.massflow > pt.massflow for p in line):
        return False  # Not the high mass flow end
    lower = sorted(line, key=lambda p: p.massflow)
    if len(lower) < 2:
        return False

    def pr(p):
        return float(np.average(pressure_ratio(p)))

    first, last = lower[0], lower[-1]
    mean_slope = (pr(last) - pr(first)) / (last.massflow - first.massflow)
    slope = (pr(pt) - pr(last)) / (pt.massflow - last.massflow)
    return mean_slope < 0 and slope < CHOKE_SLOPE_FACTOR * mean_slope


# +++ Paper figures: one viridis color per speed, internal then parasitic losses
SPEED_COLORS = dict(
    zip(SPEEDS, plt.get_cmap('viridis')(np.linspace(0, 0.8, len(SPEEDS))))
)
# Internal losses first, then the parasitic ones (see the loss breakdown)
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


def speed_label(rpm: float) -> str:
    return f'{rpm / HECC_DESIGN_RPM:.0%}'


def plot_maps(pmap: PerformanceMap):
    """Pressure ratio and TTR side by side: model, experiment and CFD, one
    color per speed, one legend below both"""
    fig, axs = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 4.4))
    for ax, func, key, ylabel in (
        (axs[0], pressure_ratio, 'TPR', 'TPR [-]'),
        (axs[1], temperature_ratio, 'TTR', 'TTR [-]'),
    ):
        for line in pmap:
            color = SPEED_COLORS[line.rpm]
            label = speed_label(line.rpm)
            exp = EXP_DATA[line.rpm]
            ax.plot(
                exp['massflows'],
                exp[key],
                'o',
                color=color,
                label=f'{label} (exp.)',
                markersize=3.5,
                alpha=0.7,
            )
            if line.rpm in CFD_DATA:
                cfd = CFD_DATA[line.rpm]
                ax.plot(
                    cfd['massflows'],
                    cfd[key],
                    '^',
                    color=color,
                    markeredgecolor='k',
                    markeredgewidth=0.5,
                    label=f'{label} (CFD)',
                    markersize=4,
                    alpha=0.7,
                )
            massflow, values = line.valid(line.evaluate(func))
            ax.plot(
                massflow,
                values,
                '-',
                color=color,
                label=f'{label} (comp.)',
                linewidth=1.3,
                alpha=0.8,
            )
        ax.set_xlabel(r'$\dot{m}$ [kg/s]')
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, linestyle='--')
    # One column per speed with experiment, CFD and model, a blank entry where
    # there is no CFD
    columns = {}
    for handle, lab in zip(*axs[0].get_legend_handles_labels()):
        columns.setdefault(lab.split()[0], {})[lab.split()[1]] = (handle, lab)
    blank = (plt.Line2D([], [], linestyle='none'), '')
    entries = [
        col.get(tag, blank)
        for col in columns.values()
        for tag in ('(exp.)', '(CFD)', '(comp.)')
    ]
    fig.legend(
        *zip(*entries),
        loc='lower center',
        ncol=len(columns),
        frameon=False,
        columnspacing=1.5,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


def plot_losses(line):
    """Internal losses (outlet total pressure) and parasitic ones (work input)
    in two stacks with a common y axis, in kJ/kg"""
    fig, axs = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.3), sharey=True)
    # Colors of the stack of all losses, split between the two
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, len(LOSS_LABELS)))
    specs = list(LOSS_LABELS)
    for ax, part, title in (
        (axs[0], slice(0, 6), 'Internal losses'),
        (axs[1], slice(6, None), 'External (parasitic) losses'),
    ):
        plot_loss_breakdown(
            ax,
            line,
            {spec: LOSS_LABELS[spec] for spec in specs[part]},
            colors=colors[part],
        )
        ax.set_xlabel(r'$\dot{m}$ [kg/s]')
        ax.set_title(title)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, -0.2),
            ncol=3,
            frameon=False,
        )
    # Common y axis, labelled on both sides
    for ax in axs:
        ax.set_ylabel(r'$\Delta h_{\mathrm{t}}$ [kJ/kg]')
        ax.tick_params(labelleft=True)
    fig.tight_layout()
    return fig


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
    # One speedline at a time, each restarting from the point of the previous
    # one nearest to the start
    lines = {}
    guess = sol_loss_dict
    for rpm in sorted(SPEED_LINES, key=lambda r: abs(r - START_RPM)):
        sub = compute_speedlines(
            ntw,
            impeller,
            {rpm: np.linspace(*SPEED_LINES[rpm], SPDL_PTS)},
            guess=guess,
            start_massflow=START_MASSFLOW,
            start_rpm=rpm,
            # Discard the spurious roots, keeping 0.5 <= eta_tt < 1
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

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figures = {'HECC_maps': plot_maps(pmap)}
    # Loss breakdown along the design speedline
    design_line = pmap[SPEEDS[-1]]
    if design_line.num_converged:
        figures['loss_breakdown_hecc'] = plot_losses(design_line)
    for name, fig in figures.items():
        # Cropped to the drawing, the legends outside the axes included
        fig.savefig(OUTPUT_DIR / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02)

    # Results of the converged points, for the comparison with the experiment
    for line in pmap:
        columns = {
            'massflow': line.massflow,
            'TPR': line.evaluate(pressure_ratio),
            'TTR': line.evaluate(temperature_ratio),
            'eta_tt': line.get(n1.ndim.EtaTT),
            **{lab: line.get(spec) for spec, lab in LOSS_LABELS.items()},
        }
        mask = line.converged
        np.savetxt(
            OUTPUT_DIR
            / f'speedline_{line.rpm / HECC_DESIGN_RPM:.0%}.csv'.replace('%', 'pct'),
            np.column_stack([col[mask] for col in columns.values()]),
            delimiter=',',
            header=','.join(columns),
            comments='',
        )
    print(f'Figures and results saved in {OUTPUT_DIR}')

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close('all')
