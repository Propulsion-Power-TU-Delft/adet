"""
Humid-air expansion through the W1 Laval nozzle of Wisniewski (2022, PhD
thesis, Silesian University of Technology, Sec. 4.2.2), with three
condensation models, compared with the centre-line CFD of the thesis
(Fig. 6.10) for the supersonic-outlet cases W1.1SS and W1.2SS:

- ``frozen``: no phase change (``FrozenComposition``), isentropic;
- ``equilibrium``: homogeneous equilibrium condensation from the
  saturation crossing on (``EquilibriumComposition``), isentropic;
- ``kantrowitz``: frozen until condensation onset after Kantrowitz (1951),
  then equilibrium (``KantrowitzComposition`` with the frozen supercooling
  and the time since saturation, see ``adet.equations.condensation``).

The nozzle is a quasi-1D chain of stations, one ``CasadiSystem`` node per
station, x = 0 at the geometric throat, from the inlet (x = -50 mm) to the
end of the measured section (x = 75 mm). The area is ``A = 2 |y(x)| W``,
with the bottom-wall contour ``y(x)`` of the thesis (Table 4-4) and the
nozzle width W = 20 mm.

- Per station: ``Kinematics``, ``TotalStaticMatching``,
  ``MassAreaRelation``.
- Per interval: ``MassConservation``, ``EulerEquation`` (adiabatic, no
  work), a composition model, and ``IsentropicLink`` (frozen, equilibrium:
  reversible processes) or ``QuasiOneDMomentum`` (Kantrowitz: the
  relaxation of the supersaturated vapour at onset generates entropy).
- Inlet: stagnation state (p0, T0, relative humidity), dry. The mass flow is
  fixed by choking at the throat: frozen Mach number 1 (frozen, Kantrowitz:
  onset is downstream of the throat) or equilibrium Mach number 1
  (equilibrium: saturation is crossed upstream of the throat).

The total state at every station is the stagnation state at that station's
(frozen) composition, so the total temperature rises with the latent heat
released, as in the CFD.

Solution path, per case: frozen chain from an ideal-gas guess; equilibrium
from the frozen solution moved to the saturated state; Kantrowitz from the
frozen chain with the onset diagnostics (supercooling and clock), marched
station by station downstream of the throat across the onset, and finally
solved as a whole chain.

At the highest humidity of the thesis (W1.3SS, 51.5 %) the heat released at
onset exceeds what the weakly supersonic 1D stream can absorb: the model with
Kantrowitz onset goes in thermal choking (the CFD shows a condensation shock), so
that case is left out.
"""

import logging
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from adet.assemblers import CasadiSystem
from adet.equations import EquationBase
from adet.equations.condensation import (
    KANTROWITZ_C,
    KANTROWITZ_LINKED,
    EquilibriumComposition,
    EquilibriumMachNumber,
    FrozenComposition,
    QuasiOneDMomentum,
    kantrowitz_equations,
)
from adet.equations.fundamental import (
    EulerEquation,
    Kinematics,
    MassAreaRelation,
    MassConservation,
    TotalStaticMatching,
)
from adet.equations.nondimensional import AbsoluteMachNumber
from adet.fluid.humid_mixture import HumidAirMixture
from adet.fluid.settings import FluidSettings
from adet.losses.basic import IsentropicLink
from adet.solution import solve_root_problem
from adet.tools.iter import ensure_tuple
from adet.tools.loggers import setup_logger
from adet.variables import NodeVariables
from adet.varspec import VarSpec

logger = logging.getLogger(__name__)
setup_logger(logger, banned_keywords=['Solving the system with'])

ROOT = Path(__file__).parents[3]
CFD_FILE = ROOT / 'data' / 'validation' / 'wisniewski2022_fig6_10.csv'
OUTPUT_DIR = ROOT / 'outputs' / 'condensing_nozzles'

Model = Literal['frozen', 'equilibrium', 'kantrowitz']
MODELS: tuple[Model, ...] = ('frozen', 'equilibrium', 'kantrowitz')

# Ideal vapour option True: the frozen expansion reaches large supersaturation
# (p_v / p_sat up to ~50) at which the metastable real-gas vapour has no solution.
# 'HEOS' (CoolProp) or 'REFPROP'
mix = HumidAirMixture(backend='HEOS', ideal_vapour=True)

P0 = 99.7e3  # inlet stagnation pressure [Pa] (thesis Table 4-3)
T0 = 296.65  # inlet stagnation temperature [K]
WIDTH = 0.020  # nozzle width [m]
CASES = {'W1.1SS': 0.25, 'W1.2SS': 0.375}  # inlet relative humidity [-]

# Onset switch parameters --> if relaxed (== higher band), the onset moves
# upstream and smears the condensation shock
ONSET_BAND, ONSET_BETA_REF = 0.02, 0.05

# Thesis Table 4-4: x [m] (x = 0 at the throat), bottom wall |y| [m]
X_WALL = np.array([
    -0.050, -0.025, -0.006, -0.003, 0.000, 0.003, 0.006, 0.009, 0.012, 0.015,
    0.018, 0.021, 0.024, 0.027, 0.030, 0.033, 0.036, 0.039, 0.042, 0.045,
    0.048, 0.051, 0.054, 0.057, 0.060, 0.063, 0.066, 0.069, 0.072, 0.075,
    0.078, 0.090, 0.120, 0.150, 0.200, 0.235, 0.250,
])  # fmt: skip
Y_WALL = np.array([
    0.020345, 0.011726, 0.010080, 0.010020, 0.009996, 0.010002, 0.010034,
    0.010089, 0.010161, 0.010248, 0.010348, 0.010457, 0.010574, 0.010697,
    0.010825, 0.010956, 0.011090, 0.011226, 0.011363, 0.011502, 0.011643,
    0.011785, 0.011929, 0.012076, 0.012225, 0.012377, 0.012533, 0.012694,
    0.012859, 0.013031, 0.013209, 0.013999, 0.016680, 0.020357, 0.026678,
    0.029933, 0.031885,
])  # fmt: skip
# Monotone interpolation: no spurious second throat in the sparse
# convergent part
HALF_HEIGHT = PchipInterpolator(X_WALL, Y_WALL)

# Stations: 2 mm in the convergent part, 1 mm from just upstream of the
# throat to the end of the measured section
X_NODES = np.round(
    np.r_[np.arange(-0.050, -0.009, 0.002), np.arange(-0.008, 0.0755, 0.001)], 6
)
I_THROAT = int(np.argmin(np.abs(X_NODES)))
NODES = [NodeVariables(i) for i in range(len(X_NODES))]


def area(x: float) -> float:
    return float(2 * HALF_HEIGHT(x) * WIDTH)


def interval_equations(
    model: Model, equilibrium: bool = False, onset: bool = True, first: bool = False
) -> dict[EquationBase, int | tuple[int, ...]]:
    """
    Equations of one interval, on local nodes (0, 1): conservation, a
    composition model and the closure. ``equilibrium``: equilibrium model
    only, the interval is past the saturation crossing. ``onset``: Kantrowitz
    model only, ``False`` keeps the composition frozen with the onset
    diagnostics (initialization). ``first``: the interval starts at the
    inlet.
    """
    equations: dict[EquationBase, int | tuple[int, ...]] = {
        MassConservation(): (0, 1),
        EulerEquation(): (0, 1),
    }
    if model == 'kantrowitz':
        equations[QuasiOneDMomentum()] = (0, 1)
        equations |= kantrowitz_equations(
            first=first, onset=onset, band=ONSET_BAND, beta_ref=ONSET_BETA_REF
        )
        if not onset:
            equations[FrozenComposition()] = (0, 1)
    else:
        equations[IsentropicLink()] = (0, 1)
        composition = EquilibriumComposition() if equilibrium else FrozenComposition()
        equations[composition] = (0, 1)
    return equations


def station_bcs(i: int, node: NodeVariables, kantrowitz: bool) -> dict:
    """Geometry and kinematic boundary conditions of station ``i`` on
    ``node``."""
    bcs = {
        node.geo.EffArea: area(X_NODES[i]),
        node.geo.RDistr: 1.0,
        node.kin.Omega: 0.0,
        node.kin.FlowAngleAbs: 0.0,
    }
    if kantrowitz and i > 0:  # path length of the saturation clock
        bcs[node.geo.MerPathLength] = float(X_NODES[i] - X_NODES[i - 1])
    return bcs


def humid_air_system() -> CasadiSystem:
    system = CasadiSystem(1)
    system.fluid_settings = FluidSettings(
        fluid_state=mix,
        update_variables=(NODES[0].stc.Pressure.Glob, NODES[0].stc.Temperature.Glob),
    )
    return system


def build_nozzle(
    model: Model, omega0: float, i_sat: int = 0, onset: bool = True
) -> CasadiSystem:
    """
    Nozzle chain for one model and inlet humidity ratio. ``i_sat``:
    equilibrium model only, first station past the saturation crossing.
    ``onset``: see :func:`interval_equations`.
    """
    kantrowitz = model == 'kantrowitz'
    system = humid_air_system()
    for i in range(len(X_NODES)):
        for eq in (Kinematics(), TotalStaticMatching(), MassAreaRelation()):
            system.add_equation(eq, i)
        if i == 0:
            continue
        equilibrium = model == 'equilibrium' and i >= i_sat
        equations = interval_equations(model, equilibrium, onset, first=i == 1)
        for eq, local in equations.items():
            pos = tuple(i - 1 + k for k in ensure_tuple(local))
            system.add_equation(eq, pos)

    nt, n0 = NODES[I_THROAT], NODES[0]
    if model == 'equilibrium':
        system.add_equation(EquilibriumMachNumber(), I_THROAT)
        bcs: dict[VarSpec, float] = {nt.mix.EqMach: 1.0}
    else:
        system.add_equation(AbsoluteMachNumber(), I_THROAT)
        bcs = {nt.kin.Mach: 1.0}
    bcs |= {
        n0.tot.Pressure: P0,
        n0.tot.Temperature: T0,
        n0.mix.HumidityRatio: omega0,
        n0.mix.Wetness: 0.0,
    }
    if kantrowitz:
        bcs[n0.mix.SaturationTime] = 0.0  # subsaturated inlet
    for i, node in enumerate(NODES):
        bcs |= station_bcs(i, node, kantrowitz)
    system.add_boundary_conditions(bcs)
    system.build()
    return system


def solve_nozzle(system: CasadiSystem, guess: dict, tol: float = 1e-8) -> dict:
    """Solve from ``guess`` (Newton, then IPOPT) and check the residual."""
    x0 = system.get_guess(manual_values=guess, fallback=0.5)
    knowns = system.get_boundary_conds()
    residual = system.make_residual_function()
    max_res = np.nan
    for method, opts in (('newton', {'abstol': 1e-9, 'max_iter': 40}), ('ipopt', {})):
        try:
            rootfinder = system.make_rootfinder(method, opts)
            sol = solve_root_problem(rootfinder, x0, knowns, suppress_output=True)
        except RuntimeError:
            continue
        sol = np.asarray(sol).ravel()
        max_res = float(np.max(np.abs(residual(sol, np.concatenate(knowns)))))
        if np.isfinite(max_res) and max_res < tol:
            return system.sol_to_dict(sol)
    raise RuntimeError(f'nozzle not converged: max|r| = {max_res:.1e}')


def ideal_gas_guess(omega0: float) -> dict[VarSpec, float]:
    """Ideal-gas (gamma = 1.4) isentropic expansion through the area
    distribution: subsonic upstream of the throat, supersonic downstream."""
    g, R = 1.4, mix.R_a

    def area_ratio(m: float) -> float:
        return ((2 + (g - 1) * m**2) / (g + 1)) ** ((g + 1) / (2 * (g - 1))) / m

    guess: dict[VarSpec, float] = {}
    mass_flow = 0.0
    for i, (n, x) in enumerate(zip(NODES, X_NODES)):
        ar = max(area(x) / area(0.0), 1.0)
        if i == I_THROAT or ar == 1.0:
            m = 1.0
        else:  # subsonic branch upstream of the throat, supersonic downstream
            bracket = (1e-3, 1.0) if i < I_THROAT else (1.0, 5.0)
            m = brentq(lambda m, ar: area_ratio(m) - ar, *bracket, args=(ar,))
        T = T0 / (1 + 0.5 * (g - 1) * m**2)
        p = P0 * (T / T0) ** (g / (g - 1))
        V = m * np.sqrt(g * R * T)
        if i == I_THROAT:
            mass_flow = p / (R * T) * V * area(x)
        guess |= {n.stc.Pressure: p, n.stc.Temperature: T}
        for st in (n.tot, n.rlt):
            guess |= {st.Pressure: P0, st.Temperature: T0}
        guess |= dict.fromkeys((n.kin.V_mag, n.kin.V_mer, n.kin.W_mag, n.kin.W_mer), V)
        guess |= dict.fromkeys(
            (n.kin.V_tan, n.kin.W_tan, n.kin.BladeSpeed, n.kin.FlowAngleRel), 0.0
        )
        guess |= {n.mix.HumidityRatio: omega0, n.mix.Wetness: 0.0}
    guess |= dict.fromkeys((n.oth.StreamMassFlow for n in NODES), mass_flow)
    guess |= {NODES[I_THROAT].kin.Mach: 1.0, NODES[I_THROAT].kin.MerMach: 1.0}
    return guess


def dew_point(p: float, omega: float) -> float:
    """Dew point [K] of humid air at pressure ``p`` (over liquid water)."""
    return brentq(lambda t: mix.evaluate(p, t, omega)['phi'] - 1, 150.0, 330.0)


def equilibrium_guess(frozen: dict, omega0: float, i_sat: int) -> dict:
    """
    Frozen solution with the stations from ``i_sat`` on moved to the
    saturated state with the inlet entropy at the same pressure (bisection on
    the temperature along the saturation curve), velocity from the total
    enthalpy.
    """
    inlet = mix.evaluate(P0, T0, omega0)
    guess = dict(frozen)
    for n in NODES[i_sat:]:
        p = frozen[n.stc.Pressure][0]

        def saturated(T: float, p: float = p) -> tuple[float, float, dict]:
            omega = min(float(mix.omega_from_phi(p, T, 1.0)), omega0)
            beta = 1 - omega / omega0
            return omega, beta, mix.evaluate(p, T, omega, beta)

        T = brentq(lambda T: saturated(T)[2]['s'] - inlet['s'], 150.0, T0)
        omega, beta, state = saturated(T)
        V = np.sqrt(2 * (inlet['h'] - state['h']))
        guess |= {n.stc.Temperature: T, n.mix.HumidityRatio: omega, n.mix.Wetness: beta}
        guess |= dict.fromkeys((n.kin.V_mag, n.kin.V_mer, n.kin.W_mag, n.kin.W_mer), V)
    return guess


def onset_diagnostics_guess(frozen: dict, omega0: float) -> dict:
    """
    Frozen solution plus the Kantrowitz diagnostics evaluated on it: frozen
    temperature (the station's own), dew point, supercooling and time since
    saturation (``int dx / V`` from the saturation crossing).
    """
    p = np.array([frozen[n.stc.Pressure][0] for n in NODES])
    T = np.array([frozen[n.stc.Temperature][0] for n in NODES])
    V = np.array([frozen[n.kin.V_mag][0] for n in NODES])
    T_dew = np.array([dew_point(pi, omega0) for pi in p])
    dT = T_dew - T
    t = np.r_[0.0, np.cumsum(0.5 * (1 / V[1:] + 1 / V[:-1]) * np.diff(X_NODES))]
    i = int(np.argmax(dT > 0))
    x_sat = np.interp(0.0, dT[i - 1 : i + 1], X_NODES[i - 1 : i + 1])
    t_sat = np.where(dT > 0, t - np.interp(x_sat, X_NODES, t), 0.0)
    guess = dict(frozen)
    for i, n in enumerate(NODES):
        guess |= {
            n.mix.FrozenTemperature: T[i],
            n.mix.FrozenDewPoint: T_dew[i],
            n.mix.FrozenSupercooling: dT[i],
            n.mix.SaturationTime: t_sat[i],
        }
    return guess


# Upstream-node variables of a marching step, fixed by boundary conditions
# (the relative-total state is not used, but the assembler declares it)
_n0, _n1 = NodeVariables(0), NodeVariables(1)
STEP_INPUTS = (
    _n0.stc.Pressure, _n0.stc.Temperature, _n0.tot.Pressure, _n0.tot.Temperature,
    _n0.rlt.Pressure, _n0.rlt.Temperature, _n0.kin.V_mer, _n0.kin.V_tan,
    _n0.kin.BladeSpeed, _n0.oth.StreamMassFlow, _n0.mix.HumidityRatio,
    _n0.mix.Wetness, *KANTROWITZ_LINKED,
)  # fmt: skip


def march_kantrowitz(diagnostics: dict) -> dict:
    """
    Kantrowitz stations downstream of the throat, marched one interval at a
    time from the throat state of ``diagnostics`` (frozen composition: onset
    is downstream of the throat). With the mass flow fixed by the choked
    throat the supersonic chain is lower-triangular, so marching solves the
    same equations as the whole chain, but each step starts close to its
    solution, also across the onset.
    """
    step = humid_air_system()
    for eq in (Kinematics(), TotalStaticMatching(), MassAreaRelation()):
        step.add_equation(eq, 1)
    for eq, pos in interval_equations('kantrowitz').items():
        step.add_equation(eq, pos)
    step.add_boundary_conditions(
        dict.fromkeys(STEP_INPUTS, 1.0)
        | station_bcs(I_THROAT + 1, _n1, kantrowitz=True)
        | {_n0.geo.EffArea: 1.0}
    )
    step.build()

    data = dict(diagnostics)
    for i in range(I_THROAT + 1, len(X_NODES)):
        step.add_boundary_conditions(
            {v: data[v.at_node(i - 1)][0] for v in STEP_INPUTS}
            | station_bcs(i, _n1, kantrowitz=True)
            | {_n0.geo.EffArea: area(X_NODES[i - 1])}
        )
        guess = {
            spec.at_node(1): data[spec.at_node(i - 1)][0]
            for spec in step.data.free_args
            if spec.at_node(i - 1) in data
        }
        local = solve_nozzle(step, guess)
        data |= {spec.at_node(i): val for spec, val in local.items() if spec.node == 1}
    return data


def profiles(data: dict) -> dict[str, np.ndarray]:
    """Static/total p [Pa] and T [K], Mach number (frozen speed of sound) and
    liquid mass fraction y = m_l / (m_a + m_v + m_l) along the nozzle."""

    def get(spec_of):
        return np.array([data[spec_of(n)][0] for n in NODES])

    omega = get(lambda n: n.mix.HumidityRatio)
    beta = get(lambda n: n.mix.Wetness)
    water = omega / (1 - beta)  # total water per kg of dry air
    return {
        'x': X_NODES,
        'p': get(lambda n: n.stc.Pressure),
        'pt': get(lambda n: n.tot.Pressure),
        'T': get(lambda n: n.stc.Temperature),
        'Tt': get(lambda n: n.tot.Temperature),
        'M': get(lambda n: n.kin.V_mag) / get(lambda n: n.stc.SpeedSound),
        'y': water * beta / (1 + water),
    }


def run_case(rh0: float, start: dict | None) -> tuple[dict, dict]:
    """
    Profiles of the three models for one inlet relative humidity, and the
    frozen solution (start of the next case). ``start``: frozen solution of
    another case, else an ideal-gas guess.
    """
    omega0 = float(mix.omega_from_phi(P0, T0, rh0))
    if start is None:
        start = ideal_gas_guess(omega0)
    else:
        start = start | {n.mix.HumidityRatio: omega0 for n in NODES}
    frozen = solve_nozzle(build_nozzle('frozen', omega0), start)

    phi = np.array([frozen[n.stc.RelHumidity][0] for n in NODES])
    i_sat = int(np.argmax(phi > 1.0))
    logger.info(f'RH0 = {rh0}: saturation crossed at x = {1e3 * X_NODES[i_sat]:.0f} mm')
    equilibrium = solve_nozzle(
        build_nozzle('equilibrium', omega0, i_sat),
        equilibrium_guess(frozen, omega0, i_sat),
    )

    diagnostics = solve_nozzle(
        build_nozzle('kantrowitz', omega0, onset=False),
        onset_diagnostics_guess(frozen, omega0),
    )
    kantrowitz = solve_nozzle(
        build_nozzle('kantrowitz', omega0), march_kantrowitz(diagnostics)
    )
    results = {'frozen': frozen, 'equilibrium': equilibrium, 'kantrowitz': kantrowitz}
    return {model: profiles(data) for model, data in results.items()}, frozen


def cfd_profiles(name: str) -> dict[str, np.ndarray]:
    """Centre-line CFD of Wisniewski (2022), Fig. 6.10 (digitized): x [m],
    p, pt [Pa], T, Tt [K]."""
    data = np.genfromtxt(CFD_FILE, delimiter=',', names=True)
    tag = name.replace('.', '')
    return {
        'x': data['x_m'],
        'p': 1e3 * data[f'p_{tag}_kPa'],
        'pt': 1e3 * data[f'p0_{tag}_kPa'],
        'T': data[f'T_{tag}_K'],
        'Tt': data[f'T0_{tag}_K'],
    }


MODEL_STYLE = {
    'frozen': ('#257de0', 'ADeT, frozen'),
    'equilibrium': ('#f47230', 'ADeT, equilibrium'),
    'kantrowitz': ('#00b894', 'ADeT, Kantrowitz onset + equilibrium'),
}
ROWS = (  # key, label, scale
    ('p', 'Static pressure $p$ [kPa]', 1e-3),
    ('pt', 'Total pressure $p_t$ [kPa]', 1e-3),
    ('T', 'Static temperature $T$ [K]', 1.0),
    ('Tt', 'Total temperature $T_t$ [K]', 1.0),
)


def plot_profiles(results: dict[str, dict[str, dict[str, np.ndarray]]]) -> None:
    """Static and total p and T along the nozzle, one column per case."""
    fig, axes = plt.subplots(
        len(ROWS), len(results), figsize=(5 * len(results), 10), sharex=True,
        sharey='row', squeeze=False,
    )  # fmt: skip
    for j, (name, case) in enumerate(results.items()):
        cfd = cfd_profiles(name)
        for (key, ylabel, scale), ax in zip(ROWS, axes[:, j]):
            for model, (color, label) in MODEL_STYLE.items():
                pr = case[model]
                ax.plot(1e3 * pr['x'], scale * pr[key], color=color, lw=2, label=label)
            ax.plot(1e3 * cfd['x'], scale * cfd[key], color='#333333', lw=1.2,
                    ls='--', label='CFD centre line, Wiśniewski (2022)')  # fmt: skip
            ax.axvline(0.0, color='#9c9c9c', lw=0.8)
            ax.grid(alpha=0.3)
            if j == 0:
                ax.set_ylabel(ylabel)
        axes[0, j].set_title(rf'{name} ($\varphi_0$ = {100 * CASES[name]:.1f} %)')
        axes[-1, j].set(xlabel='$x$ [mm] (throat at 0)', xlim=(-20, 75))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=2,
               frameon=False)  # fmt: skip
    fig.suptitle(
        'W1 nozzle, supersonic outlet: condensation models along the nozzle\n'
        f'(Kantrowitz C = {KANTROWITZ_C:.0f} s K$^4$)'
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / 'wisniewski_nozzle_profiles.png', dpi=150)
    logger.info(f'Figure saved to {OUTPUT_DIR / "wisniewski_nozzle_profiles.png"}')


def plot_geometry() -> None:
    """Wall contour of the thesis (Table 4-4 points) against the one of the
    model: the monotone interpolation of those points, sampled at the
    stations, over the computed range only."""
    ink, model_color = '#333333', '#257de0'
    x_fine = np.linspace(X_NODES[0], X_NODES[-1], 600)
    fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(10, 7.5))

    # Full nozzle: both walls (symmetric), computed range shaded
    ax_full.axvspan(1e3 * X_NODES[0], 1e3 * X_NODES[-1], color='#eef3fb', lw=0,
                    label='computed range')  # fmt: skip
    for sign in (1, -1):
        ax_full.plot(1e3 * X_WALL, sign * 1e3 * Y_WALL, 'o', ms=4, color=ink,
                     label='wall points, Wiśniewski (2022) Table 4-4'
                     if sign == 1 else None)  # fmt: skip
        ax_full.plot(1e3 * x_fine, sign * 1e3 * HALF_HEIGHT(x_fine), lw=2,
                     color=model_color,
                     label='model wall (PCHIP)' if sign == 1 else None)  # fmt: skip
    ax_full.axhline(0.0, color='#9c9c9c', lw=0.8, ls='-.')
    ax_full.set(xlabel='$x$ [mm] (throat at 0)', ylabel='$y$ [mm]',
                )  # fmt: skip
    ax_full.set_title('W1 nozzle: full contour (symmetric about the axis)', pad=24)
    ax_full.set_aspect('equal')
    ax_full.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3,
                   frameon=False, fontsize=9)  # fmt: skip

    # Computed range: half-height at the stations against the table points
    in_range = (X_WALL >= X_NODES[0]) & (X_WALL <= X_NODES[-1])
    station_label = f'stations ({len(X_NODES)}: 2 mm, then 1 mm from x = -8 mm)'
    zoom_title = f'Computed range: area $A = 2|y|W$, $W$ = {1e3 * WIDTH:.0f} mm'
    ax_zoom.plot(1e3 * x_fine, 1e3 * HALF_HEIGHT(x_fine), lw=2, color=model_color,
                 label='model wall (PCHIP)')  # fmt: skip
    ax_zoom.plot(1e3 * X_NODES, 1e3 * HALF_HEIGHT(X_NODES), '|', ms=8, mew=1,
                 color=model_color,
                 label=station_label)  # fmt: skip
    ax_zoom.plot(1e3 * X_WALL[in_range], 1e3 * Y_WALL[in_range], 'o', ms=6,
                 mfc='none', mew=1.5, color=ink,
                 label='wall points, Wiśniewski (2022) Table 4-4')  # fmt: skip
    ax_zoom.axvline(0.0, color='#9c9c9c', lw=0.8)
    ax_zoom.set(xlabel='$x$ [mm] (throat at 0)', ylabel='half-height $|y|$ [mm]',
                title=zoom_title)  # fmt: skip
    ax_zoom.grid(alpha=0.3)
    ax_zoom.legend(loc='upper center', frameon=False, fontsize=9)

    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / 'wisniewski_nozzle_geometry.png', dpi=150)
    logger.info(f'Figure saved to {OUTPUT_DIR / "wisniewski_nozzle_geometry.png"}')


if __name__ == '__main__':
    plot_geometry()
    results, start = {}, None
    for name, rh0 in CASES.items():
        results[name], start = run_case(rh0, start)
        cfd = cfd_profiles(name)
        for model, pr in results[name].items():
            logger.info(
                f'{name} {model:<11}: outlet p = {1e-3 * pr["p"][-1]:5.1f} kPa '
                f'(CFD {1e-3 * cfd["p"][-1]:.1f}), pt = {1e-3 * pr["pt"][-1]:5.1f} '
                f'kPa (CFD {1e-3 * cfd["pt"][-1]:.1f}), T = {pr["T"][-1]:5.1f} K '
                f'(CFD {cfd["T"][-1]:.1f}), y = {pr["y"][-1]:.5f}'
            )
    plot_profiles(results)
    plt.show()
