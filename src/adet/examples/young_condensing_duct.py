"""
Thermal choking of humid air in a parallel duct, with equilibrium
condensation, compared with Young (1995), "Condensation in Jet Engine Intake
Ducts During Stationary Operation", J. Eng. Gas Turbines Power 117, 227-236,
Figs. 5 and 6.

Humid air at ``p0`` = 1013.25 mbar, stagnation temperature ``T0`` and
relative humidity ``phi0`` expands from rest into a constant-area duct. Once
the vapour is supersaturated it condenses, and the heat released
decelerates the flow: above a limiting Mach number the condensation chokes
the duct. Stations::

    1: dry (metastable) humid air, expanded isentropically from the
       stagnation state at frozen composition
       |  condensation zone: conservation of mass, momentum, energy, water
    2: thermodynamic equilibrium (saturated vapour + liquid), choked

Two choking closures at station 2 are compared:

- ``Me2``: M = 1 on the *equilibrium* (two-phase) speed of sound, as in
  Young (1995) (``EquilibriumMachNumber``, BC on ``EqMach``);
- ``M2``: M = 1 on the *frozen* speed of sound (``AbsoluteMachNumber``, BC
  on ``Mach``), for reference.

The model is a regular ``CasadiSystem`` with the compositional
``HumidAirMixture`` fluid: each node carries its humidity ratio ``omega``
and wetness ``beta`` (liquid fraction of the water), and the condensation
equations come from ``adet.equations.condensation``. Like Young, the
condensate is liquid, supercooled below 0 C.

Each operating point warm-starts from its neighbours: temperatures are swept
from warm to cold and humidities from wet to dry (see ``sweep``). At
``T0`` = 30 C and ``phi0`` = 0.05 the flow chokes before the vapour
saturates, so there is no condensing solution.

The reference data in ``data/validation/young1995_fig5_fig6.csv`` were
digitized from the published figures (about +-0.002 on M1 and +-0.005 on
y2).
"""

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from adet.assemblers import CasadiSystem
from adet.equations.condensation import (
    ConstantAreaMomentum,
    EquilibriumMachNumber,
    PhaseEquilibrium,
    WaterConservation,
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
from adet.solution import solve_root_problem
from adet.tools.loggers import setup_logger
from adet.variables import NodeVariables
from adet.varspec import VarSpec

logger = logging.getLogger(__name__)
# One solve per start point and operating point: keep the solver quiet
setup_logger(logger, banned_keywords=['Solving the system with'])

ROOT = Path(__file__).parents[3]
DATA_FILE = ROOT / 'data' / 'validation' / 'young1995_fig5_fig6.csv'
OUTPUT_DIR = ROOT / 'outputs' / 'young_condensing_duct'

# 'HEOS' (CoolProp) or 'REFPROP' (located automatically, see
# adet.tools.coolprop_utils.configure_refprop)
mix = HumidAirMixture(backend='HEOS')
n1, n2 = NodeVariables(1), NodeVariables(2)

P0 = 101325.0  # stagnation pressure [Pa]
AREA = 1.0  # duct area [m^2], arbitrary
PHI0 = np.round(np.arange(1.0, 0.04, -0.05), 3)  # wet -> dry
CASES = {  # T0 [C]: (CSV column suffix, color, marker)
    -10: ('Tm10', 'tab:blue', '^'),
    0: ('T0', 'tab:cyan', 's'),
    10: ('T10', 'tab:green', 'D'),
    20: ('T20', 'tab:orange', 'o'),
    30: ('T30', 'tab:red', 'v'),
}
# Choking closure: Mach-number equation at station 2, Mach variable set to 1,
# line style
CLOSURES = {
    'Me2': (EquilibriumMachNumber, n2.mix.EqMach, '-'),
    'M2': (AbsoluteMachNumber, n2.kin.Mach, '--'),
}


def build_duct(closure: str) -> CasadiSystem:
    """Duct system choked with ``closure`` (``'Me2'`` or ``'M2'``)."""
    mach_eq, mach_var, _ = CLOSURES[closure]
    system = CasadiSystem(1)
    system.fluid_settings = FluidSettings(
        fluid_state=mix,
        update_variables=(n1.stc.Pressure.Glob, n1.stc.Temperature.Glob),
    )
    equations = {
        # Station 1: dry metastable state, total state = stagnation
        Kinematics(): 1,
        TotalStaticMatching(): 1,
        MassAreaRelation(): 1,
        # Station 2: equilibrium state, choked
        Kinematics(): 2,
        TotalStaticMatching(): 2,
        MassAreaRelation(): 2,
        PhaseEquilibrium(): 2,
        mach_eq(): 2,
        # Condensation zone 1 -> 2
        MassConservation(): (1, 2),
        ConstantAreaMomentum(): (1, 2),
        EulerEquation(): (1, 2),  # total enthalpy, no work
        WaterConservation(): (1, 2),
    }
    for eq, pos in equations.items():
        system.add_equation(eq, pos)

    bcs: dict[VarSpec, float] = {
        n1.tot.Pressure: P0,
        n1.tot.Temperature: 293.15,  # set per point, see set_inlet
        n1.mix.HumidityRatio: 0.01,  # set per point, see set_inlet
        n1.mix.Wetness: 0.0,
        mach_var: 1.0,  # choking
    }
    for n in (n1, n2):
        bcs |= {
            n.geo.EffArea: AREA,
            n.geo.RDistr: 1.0,
            n.kin.Omega: 0.0,
            n.kin.FlowAngleAbs: 0.0,
        }
    system.add_boundary_conditions(bcs)
    system.build()
    return system


def ideal_gas_guess(T0: float, omega0: float, mach1: float) -> dict:
    """Rough station estimates: ideal-gas expansion to M1, mild condensation."""
    g, R = 1.4, mix.R_a
    T1 = T0 / (1 + (g - 1) / 2 * mach1**2)
    p1 = P0 * (T1 / T0) ** (g / (g - 1))
    V1 = mach1 * np.sqrt(g * R * T1)
    rho1 = p1 / (R * T1)
    p2, T2, V2 = 0.95 * p1, T1 + 2.0, 1.1 * V1
    guess = {}
    for n, p, T, V in ((n1, p1, T1, V1), (n2, p2, T2, V2)):
        guess |= {n.stc.Pressure: p, n.stc.Temperature: T}
        for st in (n.tot, n.rlt):
            guess |= {st.Pressure: P0, st.Temperature: T0}
        guess |= {
            n.kin.V_mag: V, n.kin.V_mer: V, n.kin.W_mag: V, n.kin.W_mer: V,
            n.kin.V_tan: 0.0, n.kin.W_tan: 0.0, n.kin.BladeSpeed: 0.0,
            n.kin.FlowAngleRel: 0.0, n.oth.StreamMassFlow: rho1 * V1 * AREA,
        }  # fmt: skip
    guess |= {n2.mix.HumidityRatio: 0.5 * omega0, n2.mix.Wetness: 0.5}
    return guess


def solve_point(
    system: CasadiSystem,
    rootfinder: Callable,
    residual: Callable,
    T0: float,
    omega0: float,
    starts: Iterable[dict] = (),
    tol: float = 1e-8,
) -> dict | None:
    """
    Solve the duct for one stagnation state. Tries the warm starts
    ``starts`` (solutions of nearby points) first, then ideal-gas guesses at
    a few upstream Mach numbers. Returns the solution (``sol_to_dict``), or
    ``None`` if no start converges to ``max|r| < tol``.
    """
    # Updating the stored BCs also makes sol_to_dict back-fill the node
    # properties with this point's inlet composition
    system.add_boundary_conditions(
        {n1.tot.Temperature: T0, n1.mix.HumidityRatio: omega0}
    )
    knowns = system.get_boundary_conds()
    guesses = [*starts, *(ideal_gas_guess(T0, omega0, m) for m in (0.8, 0.9, 0.7))]
    for guess in guesses:
        try:
            x0 = system.get_guess(manual_values=guess)
            sol = solve_root_problem(rootfinder, x0, knowns, suppress_output=True)
        except RuntimeError:
            continue
        sol = np.asarray(sol).ravel()
        max_res = np.max(np.abs(residual(sol, np.concatenate(knowns))))
        if np.isfinite(max_res) and max_res < tol:
            return system.sol_to_dict(sol)
    return None


class ClosureSweep:
    """
    Duct system of one choking closure, swept along ``PHI0`` at successive
    stagnation temperatures with continuation: each point starts from the
    previous temperature at the same ``phi0``, then from the previous
    ``phi0`` at this temperature, then from ideal-gas guesses.
    """

    def __init__(self, closure: str):
        self.closure = closure
        self.system = build_duct(closure)
        self.rootfinder = self.system.make_rootfinder(
            'newton', {'abstol': 1e-10, 'max_iter': 100}
        )
        self.residual = self.system.make_residual_function()
        self.previous_T0: list[dict | None] = [None] * len(PHI0)

    def sweep(self, T0: float) -> tuple[np.ndarray, np.ndarray]:
        """Upstream Mach number M1 and condensed fraction y2 along PHI0."""
        M1, y2 = np.full(PHI0.shape, np.nan), np.full(PHI0.shape, np.nan)
        previous_phi = None
        for i, phi0 in enumerate(PHI0):
            omega0 = float(mix.omega_from_phi(P0, T0, phi0))
            starts = [s for s in (self.previous_T0[i], previous_phi) if s is not None]
            sol = solve_point(
                self.system, self.rootfinder, self.residual, T0, omega0, starts
            )
            if sol is not None:
                M1[i] = sol[n1.kin.V_mag][0] / sol[n1.stc.SpeedSound][0]
                y2[i] = sol[n2.mix.Wetness][0]
            else:
                logger.warning(
                    f'{self.closure}, T0 = {T0 - 273.15:.0f} C, '
                    f'phi0 = {phi0:.2f}: no solution'
                )
            previous_phi = self.previous_T0[i] = sol
        return M1, y2


def at_reference_points(values: np.ndarray, phi_ref: np.ndarray) -> np.ndarray:
    """Values on the PHI0 grid at the reference ``phi0`` (NaN where unsolved)."""
    idx = [int(np.argmin(np.abs(PHI0 - p))) for p in phi_ref]
    return np.where(np.isclose(PHI0[idx], phi_ref), values[idx], np.nan)


if __name__ == '__main__':
    young = np.genfromtxt(DATA_FILE, delimiter=',', names=True)
    sweeps = {closure: ClosureSweep(closure) for closure in CLOSURES}

    fig, (ax_m, ax_y) = plt.subplots(1, 2, figsize=(13, 5.5))
    # Warm to cold: the cold cases start from the warmer solutions
    for t0_c, (suffix, color, marker) in reversed(CASES.items()):
        results = {c: s.sweep(273.15 + t0_c) for c, s in sweeps.items()}

        ref_m, ref_y = young[f'M1_{suffix}'], young[f'y2_{suffix}']
        mod_m = at_reference_points(results['Me2'][0], young['phi0'])
        mod_y = at_reference_points(results['Me2'][1], young['phi0'])
        table = '\n'.join(
            f'  {p:.1f}   {a:.3f}  {b:.3f}   {c:.3f}  {d:.3f}'
            for p, a, b, c, d in zip(young['phi0'], ref_m, mod_m, ref_y, mod_y)
        )
        logger.info(
            f'T0 = {t0_c} C, Me2 = 1: max |dM1| = '
            f'{np.nanmax(np.abs(mod_m - ref_m)):.3f}, max |dy2| = '
            f'{np.nanmax(np.abs(mod_y - ref_y)):.3f} vs Young (1995)\n'
            f'  phi0  M1_Y   M1      y2_Y   y2\n{table}'
        )

        for k, (ax, ref) in enumerate(((ax_m, ref_m), (ax_y, ref_y))):
            for closure, (*_, ls) in CLOSURES.items():
                lw, alpha = (1.8, 1.0) if closure == 'Me2' else (1.0, 0.6)
                ax.plot(PHI0, results[closure][k], ls, lw=lw, alpha=alpha, color=color)
            ax.plot(young['phi0'], ref, marker, ms=6, mfc='none', mew=1.5, color=color)

    ax_m.set(
        xlabel=r'Stagnation relative humidity $\phi_0$',
        ylabel=r'Upstream Mach number $M_1$',
        xlim=(0, 1),
        ylim=(0.6, 1.02),
        title='Limiting Mach number for choking (Young Fig. 5)',
    )
    ax_y.set(
        xlabel=r'Stagnation relative humidity $\phi_0$',
        ylabel=r'Fraction of water vapour condensed $y_2$',
        xlim=(0, 1),
        ylim=(0, 1.02),
        title='Fraction of water vapour condensed (Young Fig. 6)',
    )

    def legend_entry(label: str, **style) -> Line2D:
        return Line2D([], [], label=label, **({'color': 'k'} | style))

    handles = [
        *(
            legend_entry(f'$T_0$ = {t} °C', color=c, marker=m, mfc='none')
            for t, (_, c, m) in CASES.items()
        ),
        legend_entry(r'ADeT, $M_{e,2}$ = 1 (equilibrium)', lw=1.8),
        legend_entry(r'ADeT, $M_2$ = 1 (frozen)', lw=1.0, ls='--', alpha=0.6),
        legend_entry('Young (1995)', ls='none', marker='o', mfc='none'),
    ]
    for ax in (ax_m, ax_y):
        ax.grid(alpha=0.4)
    ax_m.legend(handles=handles, loc='lower left', fontsize=9)
    fig.suptitle(r'Thermal choking in a parallel duct, $p_0$ = 1013.25 mbar')
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / 'young1995_fig5_fig6.png', dpi=120)
    logger.info(f'Figure saved to {OUTPUT_DIR / "young1995_fig5_fig6.png"}')
    plt.show()
