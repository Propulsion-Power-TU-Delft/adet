"""Headless backend of the single-stage axial turbine design GUI.

A stator and a rotor are solved on the mean line (``num_span=1``) from the duty
coefficients of lecture 5 (flow coefficient ``phi``, work coefficient ``psi`` and
degree of reaction ``R``), the inlet total conditions and the mass flow. The network
is built once and solved with Ipopt and KINSOL; afterwards every parameter change
only overwrites an entry of the known-parameters vector and Newton re-solves from the
last solution, like ``RowBackend``.

The public workflow is ``set_param(name, value)``, ``solve() -> bool``, ``results()``,
``loss_breakdown()`` and ``snapshot()`` (all of them in one plain object, which is the
thread-safe way to hand the solution to a GUI).

Nodes: stator ``0 -> 1``, rotor ``2 -> 3`` (``0`` stator inlet, ``1`` stator exit,
``2`` rotor inlet, ``3`` rotor exit). Angles follow the lecture (``tan(alpha) =
V_t / V_m``), the work coefficient ``psi = w / U**2`` is positive for a turbine.
"""

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import CoolProp as cp
import numpy as np
from numpy.typing import NDArray

from adet.assemblers import CasadiSystem
from adet.components import BladeRow, Inlet
from adet.components.connections import Shaft
from adet.components.network import ComponentNetwork
from adet.deviation import ZeroDeviation
from adet.equations import EquationBase
from adet.equations.base_equation import EquationConfig, LossApplier
from adet.equations.definitions import RepeatedStage
from adet.equations.geometrical import ModifiedZweifel, OptNumBlades
from adet.equations.nondimensional import (
    FlowCoefficientMid,
    StaticTotalDegreeOfReaction,
    TotalStaticExpansionEfficiency,
    TotalTotalExpansionEfficiency,
    WorkCoefficientMid,
)
from adet.fluid.settings import FluidSettings
from adet.gui.row_backend import SOLVER_WALL_TIME, FluidChoice, _run_with_timeout
from adet.solution import solve_root_problem
from adet.tools.loggers import setup_logger
from adet.variables import NodeVariables, ThermoVariables
from adet.varspec import VarSpec

n0 = NodeVariables(0)
n1 = NodeVariables(1)
n2 = NodeVariables(2)
n3 = NodeVariables(3)
thrm = ThermoVariables()
NODES = (n0, n1, n2, n3)

logger = logging.getLogger(__name__)
setup_logger(logger)

LossModelName = Literal['simple', 'traupel']
PitchMode = Literal['zweifel', 'fixed', 'traupel']
SpeedMode = Literal['radius', 'rpm']
SwirlMode = Literal['repeated', 'fixed']

# Kinetic-energy loss coefficient of the placeholder loss, a known parameter
ZETA = VarSpec('zeta_ke', '', 0.05, scalar=True)
ZETA_N1 = ZETA.at_node(1)  # at the outlet of the row, as annotations need a name

RPM = 60.0 / (2.0 * math.pi)  # rad/s to rpm

# [s] limit of the ipopt solve from the initial guess: the bounded default stage takes
# about 2 s (the warm start solves two stages), the limit leaves room for slow machines
INITIAL_WALL_TIME = 30.0
TIGHT_WALL_TIME = 3.0

# Recommended limits shown as warnings
MAX_FLARE_DEG = 30.0
MAX_MACH = 1.4
ZWEIFEL_RANGE = (0.6, 1.1)
MIN_HUB_TIP = 0.4


# === Smith chart and mean-line relations of the lecture
def smith_lewis(phi: Any) -> Any:
    """Optimum work coefficient of a 0.5 reaction stage, Smith and Lewis (slide 13)."""
    return np.sqrt(4.0 * np.asarray(phi) ** 2 + 1.0)


def rolls_royce(phi: Any) -> Any:
    """Optimum work coefficient estimated from Rolls-Royce data (slide 13)."""
    return 0.65 * smith_lewis(phi)


def psi_opt(phi: Any, reaction: Any) -> Any:
    """Optimum work coefficient for any degree of reaction (slide 13)."""
    return 2.0 * np.sqrt(
        np.asarray(phi) ** 2 + 0.5 + np.asarray(reaction) * (np.asarray(reaction) - 1.0)
    )


def stage_angles(phi: float, psi: float, reaction: float) -> dict[str, float]:
    """Mean-line flow angles (rad) of a repeated stage from the duty coefficients.

    Slide 10: ``tan(a2) = tan(b2) + 1/phi``, ``tan(b1) = tan(a1) - 1/phi``,
    ``psi = phi (tan a1 - tan b2) - 1`` and ``R = psi/2 - phi tan(a1) + 1``. The
    angles ``alpha1``/``beta1`` belong to the stator exit and rotor inlet, ``beta2``/
    ``alpha2`` to the rotor exit (the lecture's station numbering).
    """
    tan_a1 = (psi / 2.0 + 1.0 - reaction) / phi
    tan_b2 = tan_a1 - (psi + 1.0) / phi
    return {
        'alpha_stator_exit': math.atan(tan_a1),
        'beta_rotor_inlet': math.atan(tan_a1 - 1.0 / phi),
        'beta_rotor_exit': math.atan(tan_b2),
        'alpha_rotor_exit': math.atan(tan_b2 + 1.0 / phi),
    }


# === Equations that only the backend needs
class KineticEnergyLoss(LossApplier):
    """Placeholder loss: kinetic-energy loss coefficient of a row.

    .. math::
        \\zeta = \\frac{h_1 - h_{1,is}}{h_{t0}^{r} - h_{1,is}}

    with ``h_{1,is}`` the enthalpy at the exit static pressure and the inlet entropy.
    The relative total enthalpy makes it valid for stator and rotor. It is the
    definition of ``zeta_S`` and ``zeta_R`` of slide 54.
    """

    config = EquationConfig(
        input_pair=cp.PSmass_INPUTS,
        out_properties=(thrm.Enthalpy,),
    )

    def residual(
        self,
        h_rlt0: n0.rlt.Enthalpy.Hint,
        s0: n0.stc.Entropy.Hint,
        p1: n1.stc.Pressure.Hint,
        h1: n1.stc.Enthalpy.Hint,
        zeta1: ZETA_N1.Hint,
    ):
        h_is1 = self.eos(p1, s0)
        return (h1 - h_is1) - zeta1 * (h_rlt0 - h_is1)


class ConstantMeridionalVelocity(EquationBase):
    """Stage with a constant meridional velocity in each row (no repeated-stage
    condition on the swirl): ``Vm1 = Vm0`` and ``Vm3 = Vm2``."""

    def residual(
        self,
        vm0: n0.kin.V_mer.Hint,
        vm1: n1.kin.V_mer.Hint,
        vm2: n2.kin.V_mer.Hint,
        vm3: n3.kin.V_mer.Hint,
    ):
        return vm1[0] - vm0[0], vm3[0] - vm2[0]


# === Parameters
@dataclass(frozen=True)
class TurbineParam:
    """Description of a design parameter of the stage (values in ``unit``)."""

    name: str
    label: str
    unit: str
    group: str
    default: float
    low: float
    high: float
    step: float
    tooltip: str = ''
    decimals: int = 3
    # Scale between the backend unit and the one a GUI shows (display = value * scale)
    display_scale: float = 1.0
    display_unit: str | None = None
    # Build option (and its value) that makes the parameter active; ``None`` always
    mode: tuple[str, str] | None = None
    # The loss model that uses it, ``None`` for any
    loss: str | None = None

    @property
    def shown_unit(self) -> str:
        return self.unit if self.display_unit is None else self.display_unit


PARAMS: dict[str, TurbineParam] = {
    p.name: p
    for p in (
        # *** Duty coefficients
        TurbineParam(
            'phi',
            'Flow coefficient φ',
            '-',
            'Duty',
            0.5,
            0.2,
            1.4,
            0.01,
            'Vm / U at the mean radius (lecture 5, slide 10)',
            3,
        ),
        TurbineParam(
            'psi',
            'Work coefficient ψ',
            '-',
            'Duty',
            1.5,
            0.4,
            3.5,
            0.01,
            'Δh0 / U² (positive for a turbine)',
            3,
        ),
        TurbineParam(
            'reaction',
            'Reaction R',
            '-',
            'Duty',
            0.5,
            0.0,
            0.9,
            0.01,
            'Static enthalpy drop of the rotor over the stage work',
            3,
        ),
        TurbineParam(
            'alpha0',
            'Inlet swirl α0',
            'deg',
            'Duty',
            0.0,
            -60.0,
            60.0,
            0.5,
            'Absolute inlet flow angle (only with a fixed swirl)',
            1,
            mode=('swirl', 'fixed'),
        ),
        # *** Inlet
        TurbineParam(
            'mass_flow',
            'Mass flow',
            'kg/s',
            'Inlet',
            10.0,
            0.01,
            1000.0,
            0.1,
            'Total mass flow rate',
            2,
        ),
        TurbineParam(
            'pt0',
            'Total pressure',
            'Pa',
            'Inlet',
            4e5,
            1e4,
            5e7,
            1e4,
            'Inlet total pressure',
            2,
            display_scale=1e-5,
            display_unit='bar',
        ),
        TurbineParam(
            'tt0',
            'Total temperature',
            'K',
            'Inlet',
            900.0,
            100.0,
            1800.0,
            5.0,
            'Inlet total temperature',
            1,
        ),
        # *** Mean line
        TurbineParam(
            'rmid',
            'Mean radius',
            'm',
            'Annulus',
            0.15,
            0.01,
            2.0,
            0.005,
            'Mean radius of the stage',
            3,
            mode=('speed', 'radius'),
        ),
        TurbineParam(
            'rpm',
            'Rotational speed',
            'rpm',
            'Annulus',
            18000.0,
            100.0,
            1e5,
            100.0,
            'Rotational speed of the rotor',
            0,
            mode=('speed', 'rpm'),
        ),
        TurbineParam(
            'hub_tip',
            'Hub-tip ratio',
            '-',
            'Annulus',
            0.7,
            0.3,
            0.95,
            0.01,
            'Hub to tip radius ratio at the stator inlet',
            3,
        ),
        TurbineParam(
            'aspect_s',
            'Stator h/c',
            '-',
            'Annulus',
            2.0,
            0.3,
            8.0,
            0.05,
            'Mean blade height over meridional chord of the stator',
            2,
        ),
        TurbineParam(
            'aspect_r',
            'Rotor h/c',
            '-',
            'Annulus',
            2.5,
            0.3,
            8.0,
            0.05,
            'Mean blade height over meridional chord of the rotor',
            2,
        ),
        # *** Cascades
        TurbineParam(
            'zweifel_s',
            'Stator Zweifel',
            '-',
            'Cascade',
            0.8,
            0.4,
            1.4,
            0.01,
            'Zweifel loading coefficient, sets the stator pitch',
            2,
            mode=('pitch', 'zweifel'),
        ),
        TurbineParam(
            'zweifel_r',
            'Rotor Zweifel',
            '-',
            'Cascade',
            0.8,
            0.4,
            1.4,
            0.01,
            'Zweifel loading coefficient, sets the rotor pitch',
            2,
            mode=('pitch', 'zweifel'),
        ),
        TurbineParam(
            'nblades_s',
            'Stator blades',
            '-',
            'Cascade',
            30.0,
            5.0,
            150.0,
            1.0,
            'Number of stator blades',
            0,
            mode=('pitch', 'fixed'),
        ),
        TurbineParam(
            'nblades_r',
            'Rotor blades',
            '-',
            'Cascade',
            50.0,
            5.0,
            200.0,
            1.0,
            'Number of rotor blades',
            0,
            mode=('pitch', 'fixed'),
        ),
        TurbineParam(
            'te_thick',
            'TE thickness',
            'm',
            'Cascade',
            0.5e-3,
            0.0,
            5e-3,
            0.05e-3,
            'Trailing-edge thickness of both rows',
            2,
            display_scale=1e3,
            display_unit='mm',
        ),
        TurbineParam(
            'roughness',
            'Roughness',
            'm',
            'Cascade',
            10e-6,
            0.0,
            200e-6,
            1e-6,
            'Absolute surface roughness of the blades',
            1,
            display_scale=1e6,
            display_unit='µm',
        ),
        TurbineParam(
            'tip_clearance',
            'Tip clearance',
            'm',
            'Cascade',
            0.4e-3,
            0.0,
            5e-3,
            0.05e-3,
            'Rotor tip clearance',
            2,
            display_scale=1e3,
            display_unit='mm',
        ),
        # *** Placeholder losses
        TurbineParam(
            'zeta_s',
            'Stator ζ',
            '-',
            'Losses',
            0.06,
            0.0,
            0.5,
            0.005,
            'Kinetic-energy loss coefficient of the stator',
            3,
            loss='simple',
        ),
        TurbineParam(
            'zeta_r',
            'Rotor ζ',
            '-',
            'Losses',
            0.08,
            0.0,
            0.5,
            0.005,
            'Kinetic-energy loss coefficient of the rotor',
            3,
            loss='simple',
        ),
    )
}

# Spec of the boundary conditions behind each parameter: (spec, factor). The value
# in the vector of knowns is ``value * factor``.
PARAM_SPECS: dict[str, list[tuple[VarSpec, float]]] = {
    'phi': [(n3.ndim.FlowCoeffMid, 1.0)],
    'psi': [(n3.ndim.WorkCoeffMid, -1.0)],
    'reaction': [(n3.ndim.DegreeOfReactionTS, 1.0)],
    'alpha0': [(n0.kin.FlowAngleAbs, math.pi / 180)],
    'mass_flow': [(n0.oth.TotMassFlow, 1.0)],
    'pt0': [(n0.tot.Pressure, 1.0)],
    'tt0': [(n0.tot.Temperature, 1.0)],
    'rmid': [(n0.geo.Rmid, 1.0)],
    'rpm': [(n3.kin.Omega, 1.0 / RPM)],
    'hub_tip': [(n0.geo.HubTipRatio, 1.0)],
    'aspect_s': [(n1.geo.AspectRatio, 1.0)],
    'aspect_r': [(n3.geo.AspectRatio, 1.0)],
    'zweifel_s': [(n1.geo.ZweifelCoeff, 1.0)],
    'zweifel_r': [(n3.geo.ZweifelCoeff, 1.0)],
    'nblades_s': [(n1.geo.NumBlades, 1.0)],
    'nblades_r': [(n3.geo.NumBlades, 1.0)],
    'te_thick': [(n1.geo.BldThick, 1.0), (n3.geo.BldThick, 1.0)],
    'roughness': [(n1.geo.AbsRoughness, 1.0), (n3.geo.AbsRoughness, 1.0)],
    'tip_clearance': [(n2.geo.TipClearance, 1.0), (n3.geo.TipClearance, 1.0)],
    'zeta_s': [(ZETA.at_node(1), 1.0)],
    'zeta_r': [(ZETA.at_node(3), 1.0)],
}


@dataclass(frozen=True)
class TurbineConfig:
    """Options that change the structure of the network (a change rebuilds it)."""

    fluid: FluidChoice = field(
        default_factory=lambda: FluidChoice(ideal=False, name='Air', backend='HEOS')
    )
    loss_model: LossModelName = 'traupel'
    pitch_mode: PitchMode = 'traupel'
    speed_mode: SpeedMode = 'radius'
    swirl_mode: SwirlMode = 'repeated'

    def option(self, key: str) -> str:
        return {
            'swirl': self.swirl_mode,
            'speed': self.speed_mode,
            'pitch': self.pitch_mode,
        }[key]


def active_params(config: TurbineConfig) -> list[str]:
    """Names of the parameters that act with the given build options."""
    return [
        name
        for name, par in PARAMS.items()
        if (par.mode is None or config.option(par.mode[0]) == par.mode[1])
        and (par.loss is None or par.loss == config.loss_model)
    ]


# === Snapshot
@dataclass
class TurbineSnapshot:
    """Plain copy of the solution that is safe to use in another thread."""

    converged: bool
    config: TurbineConfig
    params: dict[str, float]
    results: dict[str, float]
    # Per station 0..3: V_tan, V_mer, U, alpha, beta (rad), height, radius, ...
    stations: list[dict[str, float]]
    loss_breakdown: dict[str, Any]
    warnings: list[str]
    geometry: dict[str, Any]


class TurbineBackend:
    """Solved stator + rotor stage with parameter updates by Newton."""

    def __init__(
        self,
        config: TurbineConfig | None = None,
        params: Mapping[str, float] | None = None,
        guess: Mapping[VarSpec, NDArray] | None = None,
        tight_bounds: bool = True,
    ):
        """``tight_bounds``: first try ipopt with tight bounds and a short time limit
        (about twice as fast), and redo the whole initial solve (warm start included)
        with the loose bounds if that fails: the path of ipopt is sensitive to them.
        """
        self.config = config or TurbineConfig()
        if self.config.loss_model == 'traupel' and self.config.fluid.ideal:
            raise ValueError(
                'The Traupel losses need a CoolProp fluid, not an ideal gas'
            )
        # Parameter values in the units of ``PARAMS`` (also the inactive ones)
        self.params: dict[str, float] = {n: p.default for n, p in PARAMS.items()}
        self.params.update(params or {})
        self._tight = tight_bounds
        self._guess = guess or {}
        self.converged = False
        try:
            self._initialize()
        except RuntimeError as err:
            if not tight_bounds:
                raise
            logger.debug(f'Initial solve with tight bounds failed ({err}), loosening')
            self._tight = False
            self._guess = guess or {}
            self._initialize()

    def _initialize(self):
        if (
            self.config.pitch_mode != 'fixed' or self.config.loss_model != 'simple'
        ) and not self._guess:
            self._guess = self._warm_start()
        self._build()
        try:
            if not (self._guess and self._solve_from_guess()):
                self._solve_initial()
        except RuntimeError as err:
            if not self._solve_from_isentropic():
                raise
            logger.info(f'Direct start failed ({err}); isentropic start converged')

    def _solve_from_isentropic(self) -> bool:
        """Retry the initial solve from the isentropic stage (zero loss coefficients).

        The lossless stage is solved first, then the loss coefficients are moved to
        their values with Newton and continuation. Only for the simple loss model.
        It is a fallback: as a first choice it lands on reversed-rotor roots in
        cases that the direct start solves.
        """
        names = ('zeta_s', 'zeta_r')
        if self.config.loss_model != 'simple' or not all(
            n in active_params(self.config) for n in names
        ):
            return False
        targets = {n: self.params[n] for n in names}
        if all(v == 0.0 for v in targets.values()):
            return False
        self.params.update(dict.fromkeys(names, 0.0))
        try:
            self._build()
            self._solve_initial()
            self.set_params(targets)
            return self.solve()
        except RuntimeError:
            return False
        finally:
            self.params.update(targets)

    # === Setup
    def _warm_start(self) -> dict[VarSpec, NDArray]:
        """Solution to start from when the blade counts are unknowns.

        Ipopt does not find the loading-criterion solution from a generic guess (the
        blade count drifts to zero). The stage is solved with the blade counts
        imposed instead, once with the guess of the counts and once with the counts
        that give the requested Zweifel coefficient (``N_opt = N Zw / Zw_target``).
        """
        pre = TurbineBackend(
            replace(self.config, pitch_mode='fixed', loss_model='simple'),
            self.params,
            tight_bounds=self._tight,
        )
        for _ in range(2):
            for tag, row in (('s', 0), ('r', 1)):
                target = self.params[f'zweifel_{tag}']
                pre.set_param(
                    f'nblades_{tag}',
                    pre.params[f'nblades_{tag}'] * pre.zweifel(row) / target,
                )
            pre.solve()
        return pre.sol_dict

    def _extra_equations(
        self, kind: Literal['stator', 'rotor']
    ) -> dict[EquationBase, Any]:
        """Extra equations of a row (``kind`` is ``'stator'`` or ``'rotor'``)."""
        config = self.config
        extra: dict[EquationBase, Any] = {ZeroDeviation(): 0}  # no incidence
        traupel_pitch = config.pitch_mode == 'traupel'
        if config.loss_model == 'simple':
            extra[KineticEnergyLoss()] = (0, 1)
        else:
            from adet.losses.turbines.traupel import traupel_equations

            extra.update(
                traupel_equations(
                    kind,
                    optimal_solidity=traupel_pitch,
                    impose_blade_count=traupel_pitch,
                )
            )
        if config.pitch_mode == 'zweifel':
            extra[ModifiedZweifel()] = (0, 1)
            extra[OptNumBlades()] = 1
        return extra

    def _build(self):
        config = self.config
        active = set(active_params(config))
        values = self.params

        # Inlet conditions with the parameters of node 0
        inlet_bc: dict[VarSpec, Any] = {n0.geo.MeridionalAngle: 0.0}
        for name in ('mass_flow', 'pt0', 'tt0', 'rmid', 'hub_tip', 'alpha0'):
            if name in active:
                for spec, factor in PARAM_SPECS[name]:
                    inlet_bc[spec] = values[name] * factor

        def row_bc(first: int, params: tuple[str, ...]) -> dict[VarSpec, Any]:
            """Row-local boundary conditions of the parameters of nodes ``first``
            (inlet) and ``first + 1`` (outlet)."""
            bc: dict[VarSpec, Any] = {n1.geo.MeridionalAngle: 0.0}
            for name in params:
                if name not in active:
                    continue
                for spec, factor in PARAM_SPECS[name]:
                    if spec.node in (first, first + 1):
                        bc[spec.at_node(spec.node - first)] = values[name] * factor
            return bc

        stator_bc = row_bc(
            0, ('aspect_s', 'zweifel_s', 'nblades_s', 'te_thick', 'roughness', 'zeta_s')
        )
        rotor_bc = row_bc(
            2,
            (
                'aspect_r',
                'zweifel_r',
                'nblades_r',
                'te_thick',
                'roughness',
                'tip_clearance',
                'zeta_r',
            ),
        )
        # Blade counts in the Zweifel mode come out of the loading criterion
        rotor_shaft = (
            Shaft(values['rpm'] / RPM, is_constrained=True)
            if config.speed_mode == 'rpm'
            else Shaft(-1.0, is_constrained=False)
        )
        stator = BladeRow(
            name='stator',
            shaft=Shaft(0, is_constrained=True),
            bound_cond=stator_bc,
            extra_equations=self._extra_equations('stator'),
            constant_variables=[n0.geo.Rmid],
            spanwise_constants=[n1.geo.MerChord],
        )
        rotor = BladeRow(
            name='rotor',
            shaft=rotor_shaft,
            bound_cond=rotor_bc,
            extra_equations=self._extra_equations('rotor'),
            constant_variables=[n0.geo.Rmid],
            spanwise_constants=[n1.geo.MerChord],
        )
        stator.set_spanwise_constant(n0.kin.V_mer, n0.geo.HDistr)

        self.fluid_state = config.fluid.make_state()
        fluid_settings = FluidSettings(
            fluid_state=self.fluid_state,
            update_variables=(n0.stc.Pressure, n0.stc.Temperature),
        )
        self.ntw = ComponentNetwork(
            fluid_settings=fluid_settings,
            inlet=Inlet(boundary_conditions=inlet_bc),
            backend=CasadiSystem(num_span=1),
            components=[stator, rotor],
        )
        system = self.ntw.system
        system.add_equation(FlowCoefficientMid(), (0, 3))
        system.add_equation(WorkCoefficientMid(), (0, 3))
        system.add_equation(StaticTotalDegreeOfReaction(), (0, 1, 2, 3))
        system.add_equation(TotalTotalExpansionEfficiency(), (0, 3))
        system.add_equation(TotalStaticExpansionEfficiency(), (0, 3))
        if config.swirl_mode == 'repeated':
            system.add_equation(RepeatedStage(), (0, 1, 2, 3))
        else:
            system.add_equation(ConstantMeridionalVelocity(), (0, 1, 2, 3))

        # Stage-level boundary conditions go through the rotor row (global nodes)
        stage_bc = {
            spec.at_node(spec.node - 2): values[name] * factor
            for name in ('phi', 'psi', 'reaction')
            for spec, factor in PARAM_SPECS[name]
        }
        rotor.set_bc_from_dict(stage_bc)

        self.ntw.build()
        self.x0 = system.get_guess({n3.kin.Omega: 1000.0, **self._guess}, fallback=0.8)
        self.kn = system.get_boundary_conds()
        loose = {
            n0.geo.Chord.Glob: (0.0, 1e5),
            n0.kin.V_mag.Glob: (0.0, 2e3),
            n0.stc.Pressure.Glob: (10.0, 1e8),
            n0.stc.Temperature.Glob: (60.0, 2500),
            n0.stc.Density.Glob: (1e-3, 1e4),
            n0.stc.SpeedSound.Glob: (10.0, 5e3),
            n0.tot.Pressure.Glob: (10.0, 1e8),
            n0.tot.Temperature.Glob: (60.0, 2500),
        }
        self.bnd = system.get_bounds(loose, ignore_defaults=False)
        # Tight bounds keep ipopt away from the unphysical roots (zero pitch, blade
        # count or meridional velocity): about twice as fast when they work, but the
        # path of ipopt is sensitive to them, so the loose set is the fallback
        self.bnd_tight = system.get_bounds(
            {
                **loose,
                n0.geo.Pitch.Glob: (1e-5, 10.0),
                n0.geo.Rhub.Glob: (1e-3, 10.0),
                n0.geo.Rtip.Glob: (1e-3, 10.0),
                n0.geo.NumBlades.Glob: (2.0, 500.0),
                n0.kin.V_mer.Glob: (1.0, 2e3),
            },
            ignore_defaults=False,
        )
        self._kn_index = {spec: i for i, spec in enumerate(system.data.boun_cond)}
        self._postproc_state = config.fluid.make_state()

    def _solve_from_guess(self) -> bool:
        """KINSOL from the warm-start solution (the first point solved by ipopt).

        As in the row GUI: ipopt solves the first point, the converged solution
        starts the following solves. Returns False (nothing stored) if KINSOL does
        not give a physical root, then ipopt solves the full problem.
        """
        system = self.ntw.system
        residual_finder: Any = getattr(system, 'make_rootfinder')(
            'ipopt', {'error_on_fail': False}
        )
        self._residual_fn = residual_finder.get_function('nlp_g')
        rtfn = system.make_rootfinder('kinsol', {'max_iter': 200})
        try:
            sol = _run_with_timeout(
                lambda: solve_root_problem(
                    rtfn, self.x0, self.kn, suppress_output=True
                ),
                SOLVER_WALL_TIME,
            )
        except (RuntimeError, TimeoutError):
            return False
        if not np.all(np.isfinite(sol)) or not self._small_residual(sol):
            return False
        sol_dict = system.sol_to_dict(sol)
        if not self._physical(sol_dict):
            return False
        self.sol_dict = sol_dict
        self._sol = sol
        self._newton = system.make_rootfinder('newton', {'max_iter': 25})
        self._kn_ok = [k.copy() for k in self.kn]
        self.converged = True
        return True

    def _solve_initial(self):
        if self._tight:
            self._solve_initial_with(self.bnd_tight, TIGHT_WALL_TIME, retry=False)
            # A reversed blade row (negative axial length) is a root of the equations
            # that the tight bounds do not exclude
            axial = self.sol_dict.get(n1.geo.AxialLength)
            if axial is not None and not np.all(np.asarray(axial) > 0):
                raise RuntimeError('Tight-bounds solution has a reversed stator')
        else:
            self._solve_initial_with(self.bnd, INITIAL_WALL_TIME)

    def _solve_initial_with(self, bnd, wall_time: float, retry: bool = True):
        system = self.ntw.system
        # The bounds keep the iterates in the range of the fluid model: without them
        # ipopt steps into temperatures above the CoolProp limit and takes the whole
        # wall-time budget to fail
        try:
            rtfn = system.make_rootfinder(
                'ipopt',
                {'error_on_fail': True, 'ipopt.max_wall_time': wall_time},
            )
            sol = solve_root_problem(rtfn, self.x0, self.kn, bnd, suppress_output=True)
        except RuntimeError:
            if not retry:
                raise
            rtfn = system.make_rootfinder(
                'ipopt',
                {'error_on_fail': False, 'ipopt.max_wall_time': wall_time},
            )
            sol = solve_root_problem(rtfn, self.x0, self.kn, bnd, suppress_output=True)
        if not np.all(np.isfinite(sol)):
            raise RuntimeError('Ipopt returned a non-finite solution')

        rtfn = system.make_rootfinder('kinsol', {'max_iter': 100})
        try:
            sol = _run_with_timeout(
                lambda: solve_root_problem(rtfn, sol, self.kn), SOLVER_WALL_TIME
            )
        except TimeoutError as err:
            raise RuntimeError(f'KINSOL timed out ({err})') from err
        except RuntimeError as err:
            logger.warning(f'KINSOL failed ({err}), trying Newton...')
            rtfn = system.make_rootfinder('newton', {'max_iter': 25})
            sol = solve_root_problem(rtfn, sol, self.kn)

        # A genuine root: Newton must converge from here (KINSOL may stall on NaNs)
        residual_finder: Any = getattr(system, 'make_rootfinder')(
            'ipopt', {'error_on_fail': False}
        )
        self._residual_fn = residual_finder.get_function('nlp_g')
        if not self._small_residual(sol):
            checked = self._newton_solve_with(system, sol)
            if checked is None or not self._small_residual(checked):
                raise RuntimeError('The initial solve did not converge')
            sol = checked
        self.sol_dict = system.sol_to_dict(sol)
        if not self._physical(self.sol_dict):
            raise RuntimeError('The first solution is not a physical design')
        self._sol: NDArray = sol
        self._newton = system.make_rootfinder('newton', {'max_iter': 25})
        self._kn_ok = [k.copy() for k in self.kn]
        self.converged = True

    # === Parameters
    def active(self) -> list[str]:
        return active_params(self.config)

    def set_param(self, name: str, value: float):
        """Change a parameter (units of ``PARAMS``); ``solve`` applies it."""
        if name not in PARAMS:
            raise KeyError(f'Unknown parameter {name!r}')
        self.params[name] = float(value)
        if name in self.active():
            self._write_kn(name, float(value))

    def set_params(self, values: Mapping[str, float]):
        for name, value in values.items():
            self.set_param(name, value)

    def _write_kn(self, name: str, value: float):
        scales = self.ntw.system.constraints_scaling
        for spec, factor in PARAM_SPECS[name]:
            idx = self._kn_index.get(spec)
            if idx is None:
                logger.debug(f'{spec} is not a boundary condition, not overwritten')
                continue
            self.kn[idx] = (
                np.atleast_1d(value * factor) / scales[idx] * np.ones_like(self.kn[idx])
            )

    def _small_residual(self, sol: NDArray, tol: float = 1e-6) -> bool:
        """Whether the (scaled) residual of the system vanishes at ``sol``."""
        try:
            res = np.array(self._residual_fn(np.ravel(sol), np.concatenate(self.kn)))
        except RuntimeError:
            return False
        return bool(np.all(np.isfinite(res)) and np.max(np.abs(res)) < tol)

    def _newton_solve_with(self, system, start: NDArray) -> NDArray | None:
        newton = system.make_rootfinder('newton', {'max_iter': 25})
        try:
            sol = solve_root_problem(newton, start, self.kn, suppress_output=True)
        except RuntimeError:
            return None
        return sol if np.all(np.isfinite(sol)) else None

    def _newton_solve(self, start: NDArray, kn) -> NDArray | None:
        try:
            sol = solve_root_problem(self._newton, start, kn, suppress_output=True)
        except RuntimeError as err:
            logger.debug(f'Newton did not converge: {err}')
            return None
        return sol if np.all(np.isfinite(sol)) else None

    def solve(self, ipopt: bool = True) -> bool:
        """Re-solve with Newton from the last converged solution.

        If Newton fails the parameters are approached in steps from the last
        converged ones, and as a last resort with Ipopt. Returns whether it
        converged; on failure the last good solution stays available. ``ipopt=False``
        skips the slow last resort.
        """
        attempts: list[Callable[[], NDArray | None]] = [
            lambda: self._newton_solve(self._sol, self.kn),
            self._continuation,
            lambda: self._continuation(24),
        ]
        if ipopt:
            attempts.append(self._ipopt_recover)
        for attempt in attempts:
            sol = attempt()
            if sol is not None and self._accept(sol):
                return True
        self.converged = False
        return False

    # Variables that must be positive (at the stations where they are defined)
    _POSITIVE = (
        'geo.Height',
        'geo.Rhub',
        'geo.Rtip',
        'kin.V_mer',
        'stc.Pressure',
        'stc.Temperature',
        'stc.Density',
    )
    _POSITIVE_ROW = (
        'geo.NumBlades',
        'geo.Pitch',
        'geo.Chord',
        'geo.MerChord',
    )

    def _physical(self, sol_dict: Mapping[VarSpec, NDArray]) -> bool:
        """Whether a solution is a design that can be built.

        The equations have other roots (negative heights, blade counts or chords)
        that Newton may land on after a large step; they are rejected.
        """

        def values(node: NodeVariables, path: str) -> NDArray | None:
            group, name = path.split('.')
            spec = getattr(getattr(node, group), name)
            if spec in sol_dict:
                return np.ravel(sol_dict[spec])
            if spec in self._kn_index:
                return np.array([self.get_value(spec)])
            return None

        for node in NODES:
            for path in self._POSITIVE:
                val = values(node, path)
                if val is not None and not np.all(val > 0):
                    return False
        for node in (n1, n3):
            for path in self._POSITIVE_ROW:
                val = values(node, path)
                if val is not None and not np.all(val > 0):
                    return False
        return True

    def _accept(self, sol: NDArray) -> bool:
        """Store ``sol`` if it is physical; returns whether it was."""
        if not self._small_residual(sol, 1e-5):
            return False
        sol_dict = self.ntw.system.sol_to_dict(sol)
        if not self._physical(sol_dict):
            logger.debug('Rejected a non-physical solution')
            return False
        self._sol = sol
        self.sol_dict = sol_dict
        self._kn_ok = [k.copy() for k in self.kn]
        self.converged = True
        return True

    def _continuation(self, steps: int = 6) -> NDArray | None:
        """Newton along the straight path in ``kn`` from the converged to the target."""
        start = self._sol
        for fraction in np.linspace(0, 1, steps + 1)[1:]:
            kn = [a + fraction * (b - a) for a, b in zip(self._kn_ok, self.kn)]
            sol = self._newton_solve(start, kn)
            if sol is None:
                return None
            start = sol
        return start

    def _ipopt_recover(self) -> NDArray | None:
        system = self.ntw.system
        try:
            rtfn = system.make_rootfinder(
                'ipopt',
                {'error_on_fail': True, 'ipopt.max_wall_time': SOLVER_WALL_TIME},
            )
            sol = solve_root_problem(rtfn, self._sol, self.kn, suppress_output=True)
        except RuntimeError as err:
            logger.debug(f'Ipopt did not converge: {err}')
            return None
        return sol if np.all(np.isfinite(sol)) else None

    def reset_params(self):
        """Back to the default parameters; returns whether the solve converged."""
        for name, par in PARAMS.items():
            self.set_param(name, par.default)
        return self.solve()

    # === Rebuilding
    def rebuild(
        self,
        config: TurbineConfig | None = None,
        params: Mapping[str, float] | None = None,
    ):
        """Rebuild with other build options, keeping the parameters and the solution
        (as the guess). The error is raised and the backend stays as it was if the
        new network cannot be solved."""
        new = TurbineBackend(
            config or self.config,
            {**self.params, **(params or {})},
            guess=self.sol_dict,
        )
        self.__dict__.update(new.__dict__)

    def set_fluid(self, fluid: FluidChoice):
        self.rebuild(replace(self.config, fluid=fluid))

    # === Results
    def get_value(self, spec: VarSpec) -> float:
        """Scalar of any variable of the solution (base units)."""
        if spec in self._kn_index:
            idx = self._kn_index[spec]
            return float(self.kn[idx][0] * self.ntw.system.constraints_scaling[idx])
        return float(np.ravel(self.sol_dict[spec])[0])

    def _has(self, spec: VarSpec) -> bool:
        return spec in self.sol_dict or spec in self._kn_index

    def _isentropic_enthalpy(self, pressure: float, entropy: float) -> float:
        state = self._postproc_state
        state.update(cp.PSmass_INPUTS, pressure, entropy)
        return float(state.hmass())

    def station(self, k: int) -> dict[str, float]:
        """Values of node ``k`` (0..3) used for the plots (SI, rad)."""
        node, get = NODES[k], self.get_value
        # Raw solution: a rotor turning the other way (negative Omega) simply gives
        # the mirrored triangles and camber lines
        v_tan, v_mer, speed = (
            get(node.kin.V_tan),
            get(node.kin.V_mer),
            get(node.kin.BladeSpeed),
        )
        data = {
            'V_tan': v_tan,
            'V_mer': v_mer,
            'U': speed,
            'W_tan': v_tan - speed,
            'V': get(node.kin.V_mag),
            'W': get(node.kin.W_mag),
            'alpha': math.atan2(v_tan, v_mer),
            'beta': math.atan2(v_tan - speed, v_mer),
            'mach': get(node.kin.Mach),
            'mach_rel': get(node.kin.RelMach),
            'p': get(node.stc.Pressure),
            'T': get(node.stc.Temperature),
            'pt': get(node.tot.Pressure),
            'Tt': get(node.tot.Temperature),
            'rho': get(node.stc.Density),
            'height': get(node.geo.Height),
            'r_mid': get(node.geo.Rmid),
            'r_hub': get(node.geo.Rhub),
            'r_tip': get(node.geo.Rtip),
            'mu': self._viscosity(node),
            'a': get(node.stc.SpeedSound),
        }
        return data

    def _viscosity(self, node: NodeVariables) -> float:
        """Dynamic viscosity (the ideal gas model has no thermodynamic one)."""
        mu = self.get_value(node.stc.Viscosity)
        return mu if math.isfinite(mu) else self.config.fluid.viscosity

    def zweifel(self, row: int) -> float:
        """Zweifel coefficient of the stator (0) or rotor (1) from the solution."""
        i0, i1 = (0, 1) if row == 0 else (2, 3)
        a, b, get = NODES[i0], NODES[i1], self.get_value
        delta_wt = max(
            abs(get(b.kin.W_tan) - get(a.kin.W_tan)), 0.01 * abs(get(a.kin.W_tan))
        )
        flux = get(a.stc.Density) * get(a.kin.W_mer) + get(b.stc.Density) * get(
            b.kin.W_mer
        )
        solidity_ax = get(b.geo.MerChord) / get(b.geo.Pitch)
        dp = get(a.rlt.Pressure) - get(b.stc.Pressure)
        return flux * delta_wt * 0.5 / (solidity_ax * dp)

    def results(self) -> dict[str, float]:
        """Stage and row results in SI units (angles in degrees where named ``*_deg``)."""
        get = self.get_value
        deg = math.degrees
        s = [self.station(k) for k in range(4)]
        h0t = get(n0.tot.Enthalpy)
        s0 = get(n0.stc.Entropy)
        # Loss coefficients of slide 54 (isentropic expansion in each row)
        h1_is = self._isentropic_enthalpy(s[1]['p'], s0)
        zeta_s = (get(n1.stc.Enthalpy) - h1_is) / (h0t - h1_is)
        h3_is = self._isentropic_enthalpy(s[3]['p'], get(n2.stc.Entropy))
        zeta_r = (get(n3.stc.Enthalpy) - h3_is) / (get(n2.rlt.Enthalpy) - h3_is)
        work = h0t - get(n3.tot.Enthalpy)
        omega = get(n3.kin.Omega)
        res = {
            'eta_tt': get(n3.ndim.EtaTT),
            'eta_ts': get(n3.ndim.EtaTS),
            'phi': get(n3.ndim.FlowCoeffMid),
            'psi': -get(n3.ndim.WorkCoeffMid),
            'reaction': get(n3.ndim.DegreeOfReactionTS),
            'zeta_s': zeta_s,
            'zeta_r': zeta_r,
            'power': work * get(n0.oth.TotMassFlow),
            'work': work,
            'pr_tt': s[0]['pt'] / s[3]['pt'],
            'pr_ts': s[0]['pt'] / s[3]['p'],
            'omega': abs(omega),
            'rotation': -1.0 if omega < 0 else 1.0,  # direction of the rotor
            'rpm': abs(omega) * RPM,
            'u_mid': s[3]['U'],
            'r_mid': s[0]['r_mid'],
            'r_tip_max': max(x['r_tip'] for x in s),
            'hub_tip_in': s[0]['r_hub'] / s[0]['r_tip'],
            'hub_tip_out': s[3]['r_hub'] / s[3]['r_tip'],
            'alpha1_deg': deg(s[1]['alpha']),
            'beta2_in_deg': deg(s[2]['beta']),
            'beta3_deg': deg(s[3]['beta']),
            'alpha0_deg': deg(s[0]['alpha']),
            'alpha3_deg': deg(s[3]['alpha']),
            'mach_1': s[1]['mach'],
            'mach_rel_2': s[2]['mach_rel'],
            'mach_rel_3': s[3]['mach_rel'],
            'mach_3': s[3]['mach'],
            'zweifel_s': self.zweifel(0),
            'zweifel_r': self.zweifel(1),
        }
        for tag, row_nodes, vel in (('s', (0, 1), 'V'), ('r', (2, 3), 'W')):
            k_in, k_out = row_nodes
            out = NODES[k_out]
            chord = get(out.geo.Chord)
            res[f'chord_{tag}'] = chord
            res[f'mer_chord_{tag}'] = get(out.geo.MerChord)
            res[f'nblades_{tag}'] = get(out.geo.NumBlades)
            res[f'pitch_{tag}'] = get(out.geo.Pitch)
            res[f'solidity_{tag}'] = get(out.geo.Solidity)
            res[f'h_by_c_{tag}'] = get(out.geo.Height) / chord
            res[f're_{tag}'] = s[k_out]['rho'] * s[k_out][vel] * chord / s[k_out]['mu']
            res[f'flare_{tag}_deg'] = deg(get(out.geo.FlareAngle))
            res[f'height_in_{tag}'] = s[k_in]['height']
            res[f'height_out_{tag}'] = s[k_out]['height']
        return res

    def warnings(self, results: Mapping[str, float] | None = None) -> list[str]:
        """Design warnings of the current solution."""
        res = results or self.results()
        out = []
        for tag, name in (('s', 'stator'), ('r', 'rotor')):
            if abs(res[f'flare_{tag}_deg']) > MAX_FLARE_DEG:
                out.append(
                    f'{name} flare angle {res[f"flare_{tag}_deg"]:.1f}° exceeds {MAX_FLARE_DEG:.0f}°'
                )
            zw = res[f'zweifel_{tag}']
            if not ZWEIFEL_RANGE[0] <= zw <= ZWEIFEL_RANGE[1]:
                out.append(
                    f'{name} Zweifel {zw:.2f} outside {ZWEIFEL_RANGE[0]}-{ZWEIFEL_RANGE[1]}'
                )
        for key, label in (
            ('mach_1', 'stator exit Mach'),
            ('mach_rel_3', 'rotor exit relative Mach'),
        ):
            if res[key] > MAX_MACH:
                out.append(f'{label} {res[key]:.2f} exceeds {MAX_MACH}')
        if res['hub_tip_in'] < MIN_HUB_TIP:
            out.append(f'hub-tip ratio {res["hub_tip_in"]:.2f} is low (strong twist)')
        if not 0.0 <= res['reaction'] <= 1.0:
            out.append(f'reaction {res["reaction"]:.2f} outside 0-1')
        return out

    # === Losses
    LOSS_SPECS: tuple[tuple[str, str], ...] = (
        ('profile', 'Ds_profile'),
        ('mixing', 'Ds_mixing'),
        ('shock', 'Ds_shock'),
        ('incidence', 'Ds_incidence'),
        ('secondary', 'Ds_secondary'),
        ('endwall', 'Ds_endwall'),
        ('leakage', 'Ds_leakage'),
    )

    def loss_breakdown(self) -> dict[str, Any]:
        """Entropy generation and share of the stage inefficiency per row.

        Returns ``{'stator': {...}, 'rotor': {...}, 'eta_loss': 1 - eta_tt}``; each row
        holds ``ds`` (static entropy rise, J/kg/K), ``share`` (of the stage entropy
        rise), ``eta_loss`` (its part of ``1 - eta_tt``) and ``mechanisms``: the
        entropy rise of each mechanism the loss model exposes in ``n.loss`` (empty
        for the placeholder loss, where only ``zeta`` is known; the remainder is
        ``other``).
        """
        get = self.get_value
        ds_row = {
            'stator': get(n1.stc.Entropy) - get(n0.stc.Entropy),
            'rotor': get(n3.stc.Entropy) - get(n2.stc.Entropy),
        }
        total = sum(ds_row.values()) or 1e-30
        eta_loss = 1.0 - get(n3.ndim.EtaTT)
        out: dict[str, Any] = {'eta_loss': eta_loss}
        for row, node in (('stator', n1), ('rotor', n3)):
            mechanisms = {}
            for label, attr in self.LOSS_SPECS:
                spec = getattr(node.loss, attr)
                if self._has(spec):
                    mechanisms[label] = get(spec)
            known = sum(mechanisms.values())
            if mechanisms and abs(ds_row[row] - known) > 1e-3 * abs(ds_row[row]) + 1e-9:
                mechanisms['other'] = ds_row[row] - known
            out[row] = {
                'ds': ds_row[row],
                'share': ds_row[row] / total,
                'eta_loss': eta_loss * ds_row[row] / total,
                'mechanisms': mechanisms,
            }
        return out

    # === Geometry for the plots
    def geometry(self) -> dict[str, Any]:
        """Meridional and cascade data of the two rows (raw signs)."""
        get = self.get_value
        rows = []
        offset = 0.0
        for k_in, k_out in ((0, 1), (2, 3)):
            a, b = NODES[k_in], NODES[k_out]
            rows.append(
                {
                    'r_in': get(a.geo.Rmid),
                    'r_out': get(b.geo.Rmid),
                    'height_in': get(a.geo.Height),
                    'height_out': get(b.geo.Height),
                    'mer_angle_in': get(a.geo.MeridionalAngle),
                    'mer_angle_out': get(b.geo.MeridionalAngle),
                    'mer_chord': get(b.geo.MerChord),
                    'axial_length': abs(get(b.geo.AxialLength)),
                    'metal_in': get(a.geo.MetalAngle),
                    'metal_out': get(b.geo.MetalAngle),
                    'pitch': get(b.geo.Pitch),
                    'r_mid': get(b.geo.Rmid),
                    'axial_offset': offset,
                    'te_thick': get(b.geo.BldThick),
                }
            )
            offset += abs(get(b.geo.AxialLength))
        return {'rows': rows}

    def snapshot(self) -> TurbineSnapshot:
        """Everything the GUI shows, as plain data (call it in the solver thread)."""
        res = self.results()
        return TurbineSnapshot(
            converged=self.converged,
            config=self.config,
            params=dict(self.params),
            results=res,
            stations=[self.station(k) for k in range(4)],
            loss_breakdown=self.loss_breakdown(),
            warnings=self.warnings(res),
            geometry=self.geometry(),
        )

    # === Smith chart
    def efficiency_map(
        self,
        phis: NDArray,
        psis: NDArray,
        progress: Callable[[float], bool | None] | None = None,
    ) -> NDArray:
        """Total-total efficiency on a ``phi`` x ``psi`` grid (NaN where unsolved).

        Newton is continued along the grid, row by row in a snake pattern, from the
        current design point; the design point is restored afterwards. ``progress``
        gets the fraction done and may return ``True`` to cancel.
        """
        saved = (
            dict(self.params),
            [k.copy() for k in self.kn],
            self._sol,
            self.sol_dict,
            self._kn_ok,
            self.converged,
        )
        eta = np.full((len(psis), len(phis)), np.nan)
        total = eta.size
        done = 0
        try:
            for i, psi in enumerate(psis):
                order = range(len(phis)) if i % 2 == 0 else range(len(phis) - 1, -1, -1)
                for j in order:
                    self.set_param('phi', float(phis[j]))
                    self.set_param('psi', float(psi))
                    if self.solve(ipopt=False):
                        eta[i, j] = self.get_value(n3.ndim.EtaTT)
                    done += 1
                    if progress is not None and progress(done / total):
                        return eta
        finally:
            params, kn, sol, sol_dict, kn_ok, converged = saved
            self.params.update(params)
            self.kn = kn
            self._sol, self.sol_dict = sol, sol_dict
            self._kn_ok, self.converged = kn_ok, converged
        return eta
