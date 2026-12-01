"""Headless backend of the single-stage centrifugal compressor design GUI.

An impeller (``BladeRow`` 0 -> 1) and a vaneless diffuser (nodes 2 -> 3) are solved on
the mean line (``num_span=1``) from the duty coefficients of the Casey and Rusch method
(Lecture 8, slides 16-19 and 51-63): swallowing capacity ``phi_t1``, work coefficient
``psi``, shape factor ``k``, outlet flow angle ``alpha2`` and the total pressure ratio
``beta_tt`` of the stage, plus the inlet total conditions and the mass flow. The
rotational speed, the impeller size and the optimal inlet blade angle (slides 55-56) are
results.

The network is built once and solved with Ipopt (from an analytic preliminary design
used as the initial guess); afterwards every parameter change only overwrites an
entry of the known-parameters vector and Newton re-solves from the last solution, like
``RowBackend``. The public workflow is ``set_param(name, value)``, ``solve() -> bool``,
``results()``, ``loss_breakdown()`` and ``snapshot()`` (everything in one plain object,
the thread-safe way to hand the solution to a GUI).

Conventions: the work coefficient is ``psi = dht / U2**2``, angles of the parameters are
in degrees from the meridional direction (``alpha2``), the tip clearance in mm and the
roughness in micrometres; the values of the ``results()`` are in SI units and angles in
degrees. Nodes: impeller ``0 -> 1``, diffuser ``2 -> 3``.

Loss closures (``CompressorConfig.loss_model``):

- ``'simple'``: fixed total-total efficiency of the impeller ``eta_imp`` and total
  pressure loss coefficient of the diffuser ``diff_loss`` (placeholder).
- ``'casey'``: polytropic efficiency of Casey and Rusch (slide 59, ``phi_t1`` and the
  tip Mach number), a share ``diff_share`` of its entropy generation is made in the
  diffuser (slide 46: 30-40%), the rest in the impeller
  (:class:`~adet.losses.compressors.casey.CaseyEfficiencyLoss`).
"""

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import CoolProp as cp
import numpy as np
from numpy.typing import NDArray

from adet.assemblers import CasadiSystem
from adet.components import BladeRow, Inlet
from adet.components.blade_row import StanitzVanelessDiffuser
from adet.components.connections import Shaft
from adet.components.network import ComponentNetwork
from adet.deviation import ZeroDeviation
from adet.equations import EquationBase
from adet.equations.base_equation import LossApplier
from adet.equations.fundamental import (
    ConstantAngMomentum,
    ConstRelEnthalpy,
    MassConservation,
    ZeroBlockage,
)
from adet.equations.geometrical import MeridionalGeometry, RadialGeometry
from adet.fluid.settings import FluidSettings
from adet.gui.row_backend import SOLVER_WALL_TIME, FluidChoice
from adet.solution import solve_root_problem
from adet.tools.loggers import setup_logger
from adet.variables import NodeVariables
from adet.varspec import NodeStates, VarSpec

n0 = NodeVariables(0)
n1 = NodeVariables(1)
n2 = NodeVariables(2)
n3 = NodeVariables(3)
NODES = (n0, n1, n2, n3)

logger = logging.getLogger(__name__)
setup_logger(logger)

LossModelName = Literal['simple', 'casey']
SlipName = Literal['wiesner', 'backstrom']

RPM = 60.0 / (2.0 * math.pi)  # rad/s to rpm
RESIDUAL_TOL = 1e-6  # largest scaled residual of a converged solution

# Recommended limits shown as warnings (lecture 8, slides 17, 57, 62)
MIN_ALPHA2_DEG = 65.0  # diffuser stability
MAX_MACH_W1 = 1.3
MAX_MACH_U2 = 1.8
MIN_R1_HUB = 2e-3  # [m]
MIN_B2 = 1e-3  # [m]
MAX_CLEARANCE_BY_B2 = 0.1

# Total pressure loss coefficient of the vaneless diffuser of the simple loss closure
DIFF_LOSS = VarSpec('diff_loss_coeff', '', 0.1, node=0, scalar=True)
# Fraction of the entropy generation of the Casey correlation made in the diffuser
DIFF_SHARE = VarSpec('diff_loss_share', '', 0.35, node=0, scalar=True)
DIFF_SHARE_N3 = DIFF_SHARE.at_node(3)


# === Equations that only the backend needs
class DiffuserTotalPressureLoss(LossApplier):
    """Total pressure loss of the vaneless diffuser, ``Y = (pt2 - pt3) / (pt2 - p2)``.

    The coefficient ``Y`` is a known parameter (a boundary condition) of the inlet node
    of the diffuser, so that it changes without rebuilding the network.
    """

    def residual(
        self,
        pt0: n0.tot.Pressure.Hint,
        p0: n0.stc.Pressure.Hint,
        pt1: n1.tot.Pressure.Hint,
        y0: DIFF_LOSS.Hint,
    ):
        return (pt0 - pt1) - (pt0 - p0) * y0


class DiffuserEntropyShare(EquationBase):
    """Share ``f`` of the stage entropy generation made in the diffuser.

    With the impeller generating ``(1 - f)`` of it (``CaseyEfficiencyLoss`` with
    ``loss_fraction = 1 - f``), the stage has the efficiency of the correlation:
    ``s3 - s2 = f / (1 - f) (s1 - s0)``. A four-node equation, stage level.
    """

    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        s1: n1.stc.Entropy.Hint,
        s2: n2.stc.Entropy.Hint,
        s3: n3.stc.Entropy.Hint,
        share3: DIFF_SHARE_N3.Hint,
    ):
        return (s3 - s2) * (1 - share3) - share3 * (s1 - s0)


class VanelessDiffuser(StanitzVanelessDiffuser):
    """Vaneless diffuser of constant angular momentum and total enthalpy.

    The loss comes from the extra equations of the component. The radius ratio is the
    boundary condition ``n1.geo.RadiusRatio`` and the height ratio ``n1.geo.HeightRatio``.
    """

    base_equations = [
        (ConstRelEnthalpy, (0, 1)),
        (ConstantAngMomentum, (0, 1)),
        (MassConservation, (0, 1)),
        (MeridionalGeometry, 1),
        (ZeroBlockage, 0),
        (ZeroBlockage, 1),
        (RadialGeometry, (0, 1)),
    ]


# === Parameters
@dataclass(frozen=True)
class CompressorParam:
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
    # The loss closure that uses it, ``None`` for any
    loss: str | None = None
    # The slip model that uses it, ``None`` for any
    slip: str | None = None

    @property
    def shown_unit(self) -> str:
        return self.unit if self.display_unit is None else self.display_unit


PARAMS: dict[str, CompressorParam] = {
    p.name: p
    for p in (
        # *** Inlet and mass flow
        CompressorParam(
            'mass_flow',
            'Mass flow',
            'kg/s',
            'Inlet',
            0.1,
            0.001,
            100.0,
            0.005,
            'Mass flow rate through the stage',
            4,
        ),
        CompressorParam(
            'pt_in',
            'Total pressure',
            'Pa',
            'Inlet',
            244e3,
            1e3,
            1e7,
            1e3,
            'Inlet total pressure',
            0,
            1e-3,
            'kPa',
        ),
        CompressorParam(
            'tt_in',
            'Total temperature',
            'K',
            'Inlet',
            273.15,
            100.0,
            1000.0,
            1.0,
            'Inlet total temperature',
            2,
        ),
        # *** Duty
        CompressorParam(
            'beta_tt',
            'Pressure ratio βtt',
            '-',
            'Duty',
            3.65,
            1.2,
            7.0,
            0.05,
            'Total-to-total pressure ratio of the stage (impeller and vaneless diffuser)',
            2,
        ),
        CompressorParam(
            'phi_t1',
            'Swallowing capacity φt1',
            '-',
            'Duty',
            0.064,
            0.03,
            0.25,
            0.001,
            'm / (ρt1 D2² U2), slide 17 (0.03 to 0.25)',
            4,
        ),
        CompressorParam(
            'psi',
            'Work coefficient ψ',
            '-',
            'Duty',
            0.64,
            0.5,
            1.0,
            0.01,
            'Δht / U2², slide 17 (0.5 to 1.0)',
            3,
        ),
        CompressorParam(
            'k_shape',
            'Shape factor k',
            '-',
            'Impeller',
            0.9,
            0.7,
            0.95,
            0.005,
            '1 - (R1,hub / R1,tip)², slide 17 (0.7 to 0.95)',
            3,
        ),
        CompressorParam(
            'alpha2',
            'Outlet flow angle α2',
            'deg',
            'Impeller',
            68.0,
            50.0,
            80.0,
            0.5,
            'Absolute flow angle at the impeller outlet from the meridional '
            'direction; above 65° for the stability of the vaneless diffuser '
            '(slide 57)',
            1,
        ),
        CompressorParam(
            'n_blades',
            'Blades',
            '-',
            'Impeller',
            9.0,
            5.0,
            24.0,
            1.0,
            'Number of full blades',
            0,
        ),
        CompressorParam(
            'n_splitters',
            'Splitter blades',
            '-',
            'Impeller',
            9.0,
            0.0,
            24.0,
            1.0,
            'Number of splitter blades',
            0,
        ),
        CompressorParam(
            'lax_by_r2',
            'Lax / R2',
            '-',
            'Impeller',
            0.7,
            0.2,
            1.5,
            0.01,
            'Axial length of the impeller over its outlet radius',
            2,
        ),
        CompressorParam(
            'tip_clearance',
            'Tip clearance',
            'm',
            'Impeller',
            5e-5,
            0.0,
            5e-4,
            5e-6,
            'Tip clearance of the unshrouded impeller',
            2,
            1e3,
            'mm',
        ),
        CompressorParam(
            'roughness',
            'Roughness',
            'm',
            'Impeller',
            1e-5,
            0.0,
            1e-4,
            1e-6,
            'Absolute roughness of the passages',
            1,
            1e6,
            'µm',
        ),
        CompressorParam(
            'slip_coeff',
            'Slip coefficient',
            '-',
            'Impeller',
            5.0,
            1.0,
            10.0,
            0.1,
            'Coefficient of the Backstrom slip model',
            2,
            slip='backstrom',
        ),
        # *** Diffuser
        CompressorParam(
            'dr',
            'Diffuser radius ratio',
            '-',
            'Diffuser',
            1.5,
            1.1,
            2.2,
            0.01,
            'R3 / R2, slide 17 (1.2 to 2)',
            3,
        ),
        # *** Losses
        CompressorParam(
            'eta_imp',
            'Impeller efficiency',
            '-',
            'Losses',
            0.82,
            0.5,
            0.95,
            0.005,
            'Total-to-total efficiency of the impeller (simple loss model)',
            3,
            loss='simple',
        ),
        CompressorParam(
            'diff_loss',
            'Diffuser loss Y',
            '-',
            'Losses',
            0.1,
            0.0,
            0.5,
            0.01,
            'Total pressure loss over (pt2 - p2) of the diffuser (simple loss model)',
            3,
            loss='simple',
        ),
        CompressorParam(
            'diff_share',
            'Diffuser loss share',
            '-',
            'Losses',
            0.35,
            0.0,
            0.7,
            0.01,
            'Share of the Casey stage entropy generation made in the diffuser '
            '(30 to 40 %, slide 46)',
            2,
            loss='casey',
        ),
    )
}

# Boundary conditions of each parameter: (spec at global node, factor to base units)
PARAM_SPECS: dict[str, tuple[tuple[VarSpec, float], ...]] = {
    'beta_tt': (),  # imposes the outlet total pressure with pt_in, see _write_pt_out
    'mass_flow': ((n0.oth.TotMassFlow, 1.0),),
    'pt_in': ((n0.tot.Pressure, 1.0),),
    'tt_in': ((n0.tot.Temperature, 1.0),),
    'phi_t1': ((n0.ndim.SwallowingCap, 1.0),),
    'psi': ((n1.ndim.WorkCoeff, 1.0),),
    'k_shape': ((n0.geo.ShapeCoeff, 1.0),),
    'alpha2': ((n1.kin.FlowAngleAbs, math.pi / 180.0),),
    'n_blades': ((n1.geo.NumBlades, 1.0),),
    'n_splitters': ((n1.geo.NumSplitters, 1.0),),
    'lax_by_r2': ((n1.ndim.LaxByOutRadius, 1.0),),
    'tip_clearance': ((n0.geo.TipClearance, 1.0), (n1.geo.TipClearance, 1.0)),
    'roughness': ((n1.geo.AbsRoughness, 1.0),),
    'slip_coeff': ((n1.oth.SlipFactCoeff, 1.0),),
    'dr': ((n3.geo.RadiusRatio, 1.0),),
    'eta_imp': ((n1.ndim.EtaTT, 1.0),),
    'diff_loss': ((DIFF_LOSS.at_node(2), 1.0),),
    'diff_share': ((DIFF_SHARE.at_node(3), 1.0),),
}


@dataclass
class CompressorConfig:
    """Options that change the structure of the network (a change rebuilds it)."""

    fluid: FluidChoice = field(
        default_factory=lambda: FluidChoice(
            ideal=False, name='R134a', backend='HEOS', gamma=1.12, gas_constant=81.5
        )
    )
    loss_model: LossModelName = 'casey'
    slip_model: SlipName = 'wiesner'


def active_params(config: CompressorConfig) -> list[str]:
    """Names of the parameters that act with the given build options."""
    return [
        name
        for name, par in PARAMS.items()
        if (par.loss is None or par.loss == config.loss_model)
        and (par.slip is None or par.slip == config.slip_model)
    ]


# === Thermodynamic properties for the preliminary design and the post-processing
class Props:
    """Fluid properties for the pre- and post-processing (not the network's EoS).

    An ideal gas (the algebraic state of the network) or a CoolProp fluid. Each
    instance owns its CoolProp state, use one per thread.
    """

    def __init__(self, fluid: FluidChoice):
        self.ideal = fluid.ideal
        if self.ideal:
            self.gamma = fluid.gamma
            self.gas_constant = fluid.gas_constant
            self.cp = self.gamma * self.gas_constant / (self.gamma - 1.0)
            self.viscosity = fluid.viscosity
        else:
            self.state = cp.AbstractState(fluid.backend, fluid.name)

    # Enthalpy, entropy, density and speed of sound of (p, T) and of (p, s) or (p, h)
    def h_pt(self, p: float, t: float) -> float:
        if self.ideal:
            return self.cp * t
        self.state.update(cp.PT_INPUTS, p, t)
        return self.state.hmass()

    def s_pt(self, p: float, t: float) -> float:
        if self.ideal:
            return self.cp * math.log(t) - self.gas_constant * math.log(p)
        self.state.update(cp.PT_INPUTS, p, t)
        return self.state.smass()

    def rho_pt(self, p: float, t: float) -> float:
        if self.ideal:
            return p / (self.gas_constant * t)
        self.state.update(cp.PT_INPUTS, p, t)
        return self.state.rhomass()

    def a_pt(self, p: float, t: float) -> float:
        if self.ideal:
            return math.sqrt(self.gamma * self.gas_constant * t)
        self.state.update(cp.PT_INPUTS, p, t)
        return self.state.speed_sound()

    def gamma_pt(self, p: float, t: float) -> float:
        if self.ideal:
            return self.gamma
        self.state.update(cp.PT_INPUTS, p, t)
        return self.state.cpmass() / self.state.cvmass()

    def h_ps(self, p: float, s: float) -> float:
        if self.ideal:
            t = math.exp((s + self.gas_constant * math.log(p)) / self.cp)
            return self.cp * t
        self.state.update(cp.PSmass_INPUTS, p, s)
        return self.state.hmass()

    def hs_state(self, h: float, s: float) -> tuple[float, float, float]:
        """Density, speed of sound and pressure of the state (h, s)."""
        if self.ideal:
            t = h / self.cp
            p = math.exp((self.cp * math.log(t) - s) / self.gas_constant)
            return p / (self.gas_constant * t), self.a_pt(p, t), p
        self.state.update(cp.HmassSmass_INPUTS, h, s)
        return self.state.rhomass(), self.state.speed_sound(), self.state.p()

    def v_ph(self, p: float, h: float) -> float:
        """Specific volume of (p, h)."""
        if self.ideal:
            return self.gas_constant * (h / self.cp) / p
        self.state.update(cp.HmassP_INPUTS, h, p)
        return 1.0 / self.state.rhomass()

    def polytropic_efficiency(
        self, p0: float, h0: float, p1: float, h1: float, steps: int = 20
    ) -> float:
        """Polytropic efficiency of the compression (p0, h0) to (p1, h1).

        The efficiency that makes the path with ``dh = v dp / eta`` (midpoint
        integration in ``steps`` steps of equal pressure ratio) end at ``h1``.
        """
        ratio = (p1 / p0) ** (1.0 / steps)

        def end_enthalpy(eta: float) -> float:
            p, h = p0, h0
            for _ in range(steps):
                p_next = p * ratio
                dp = p_next - p
                h_mid = h + 0.5 * self.v_ph(p, h) * dp / eta
                h += self.v_ph(0.5 * (p + p_next), h_mid) * dp / eta
                p = p_next
            return h

        # dh ~ 1/eta: fixed point on the enthalpy rise converges in a few passes
        eta = 0.8
        for _ in range(8):
            new = eta * (end_enthalpy(eta) - h0) / (h1 - h0)
            if abs(new - eta) < 1e-9:
                return new
            eta = new
        return eta


# === Preliminary design for the initial guess
def preliminary_design(
    props: Props, par: Mapping[str, float], eta: float = 0.8
) -> dict[str, float]:
    """Closed-form mean-line design of the impeller (slides 55-58), SI units, rad.

    Ideal-gas relations for the optimal inlet, with the real fluid used for the inlet
    and total-to-total enthalpies. It is only used as an initial guess of the network
    and returns the sizes, speeds and angles of the design.
    """
    mdot, pt1, tt1 = par['mass_flow'], par['pt_in'], par['tt_in']
    phi, psi, k = par['phi_t1'], par['psi'], par['k_shape']
    alpha2 = math.radians(par['alpha2'])
    ht0 = props.h_pt(pt1, tt1)
    s0 = props.s_pt(pt1, tt1)
    rho_t0 = props.rho_pt(pt1, tt1)
    gamma = props.gamma_pt(pt1, tt1)
    dh_is = props.h_ps(pt1 * par['beta_tt'], s0) - ht0

    u2 = math.sqrt(dh_is / eta / psi)
    d2 = math.sqrt(mdot / (rho_t0 * u2 * phi))
    r2 = d2 / 2
    omega = u2 / r2
    vt2 = psi * u2
    vm2 = vt2 / math.tan(alpha2)

    def static(v: float) -> tuple[float, float]:
        """Density and sound speed at the isentropic static state of velocity v."""
        rho, a, _ = props.hs_state(ht0 - v**2 / 2, s0)
        return rho, a

    # Optimal inlet: tip angle and relative Mach number by fixed point iteration
    beta = math.radians(60.0)
    vm1 = 0.3 * u2
    mach = 1.0
    r_tip = r2 * 0.5
    for _ in range(40):
        rho1, a1 = static(vm1)
        r_tip = (mdot * math.tan(beta) / (math.pi * k * rho1 * omega)) ** (1 / 3)
        u1 = omega * r_tip
        vm1 = u1 / math.tan(beta)
        mach = math.hypot(vm1, u1) / a1
        rhs = (
            math.sqrt(3 + gamma * mach**2 + 2 * mach)
            - math.sqrt(3 + gamma * mach**2 - 2 * mach)
        ) / (2 * mach)
        beta = 0.5 * beta + 0.5 * math.acos(min(rhs, 0.999))
    r_hub = r_tip * math.sqrt(1 - k)

    # Outlet width from continuity with an approximate static density
    v2 = math.hypot(vt2, vm2)
    ht1 = ht0 + psi * u2**2
    s1 = s0 + (1 - eta) * psi * u2**2 / tt1
    rho2, a2, p2 = props.hs_state(ht1 - v2**2 / 2, s1)
    b2 = mdot / (rho2 * vm2 * 2 * math.pi * r2)
    return {
        'u2': u2,
        'r2': r2,
        'omega': omega,
        'vt2': vt2,
        'vm2': vm2,
        'b2': b2,
        'p2': p2,
        'rho2': rho2,
        'r_tip': r_tip,
        'r_hub': r_hub,
        'u1_tip': omega * r_tip,
        'vm1': vm1,
        'beta_tip': beta,
        'mach_w1': mach,
        'rho_t0': rho_t0,
        'ht0': ht0,
        's0': s0,
        'ht1': ht1,
        's1': s1,
        'gamma': gamma,
        'dh_is': dh_is,
    }


# === Snapshot
@dataclass
class CompressorSnapshot:
    """Plain copy of the solution that is safe to use in another thread."""

    converged: bool
    config: CompressorConfig
    params: dict[str, float]
    results: dict[str, float]
    # Per station 0..3: velocities, angles, radii, heights, thermodynamic state
    stations: list[dict[str, float]]
    loss_breakdown: dict[str, Any]
    warnings: list[str]
    geometry: dict[str, Any]
    light: bool = False  # no loss breakdown nor warnings (dragging)


class CompressorBackend:
    """Solved impeller + vaneless diffuser stage with parameter updates by Newton."""

    light = False  # coarse results while a point is dragged (see ``snapshot``)

    def __init__(
        self,
        config: CompressorConfig | None = None,
        params: Mapping[str, float] | None = None,
        guess: Mapping[VarSpec, NDArray] | None = None,
    ):
        self.config = config or CompressorConfig()
        # Parameter values in the units of ``PARAMS`` (also the inactive ones)
        self.params: dict[str, float] = {n: p.default for n, p in PARAMS.items()}
        self.params.update(params or {})
        self.converged = False
        self._guess_in = dict(guess or {})
        self.props = Props(self.config.fluid)
        self._solve_initial()

    # === Setup
    @property
    def pt_out(self) -> float:
        """Target total pressure at the outlet of the diffuser."""
        return self.params['pt_in'] * self.params['beta_tt']

    def _impeller_equations(self, loss: LossModelName) -> dict[EquationBase, Any]:
        from adet.losses.compressors.casey import casey_row_equations

        slip = self.config.slip_model
        if loss == 'casey':
            return casey_row_equations(
                'casey', slip, loss_fraction=1.0 - self.params['diff_share']
            )
        # Fixed efficiency: the equations of the Casey row without its loss model
        eqs = casey_row_equations('casey', slip)
        return {
            eq: pos
            for eq, pos in eqs.items()
            if type(eq).__name__ != 'CaseyEfficiencyLoss'
        }

    def _components(self, full: bool, loss: LossModelName) -> list[Any]:
        """Impeller, and the diffuser if ``full``."""
        from adet.losses.compressors.casey import casey_row_bound_cond

        par = self.params
        bc = casey_row_bound_cond(
            phi_t1=par['phi_t1'],
            psi=par['psi'],
            shape_k=par['k_shape'],
            alpha2=math.radians(par['alpha2']),
            p_t2=self.pt_out * (1.0 if full else 1.05),
            n_blades=par['n_blades'],
            n_splitters=par['n_splitters'],
            lax_by_r2=par['lax_by_r2'],
            tip_clearance=par['tip_clearance'],
            roughness=par['roughness'],
            slip_coeff=par['slip_coeff'],
        )
        if full:
            del bc[n1.tot.Pressure]  # the target is imposed at the diffuser outlet
        if loss == 'simple':
            bc[n1.ndim.EtaTT] = par['eta_imp']
        rotor = BladeRow(
            name='impeller',
            shaft=Shaft(-1.0, is_constrained=False),
            bound_cond=bc,
            extra_equations=self._impeller_equations(loss),
        )
        if self.config.slip_model == 'backstrom':
            # The base outlet ZeroDeviation (node 1) is not overridden by the
            # Backstrom slip, which spans nodes 0 and 1: it would be a surplus
            # equation (as in examples/centr_compr_design.py)
            rotor.remove_equation(ZeroDeviation, 1)
        components: list[Any] = [rotor]
        if full:
            diff_bc: dict[VarSpec, Any] = {
                n1.geo.RadiusRatio: par['dr'],
                n1.geo.HeightRatio: 1.0,
                n1.tot.Pressure: self.pt_out,
            }
            extra: dict[EquationBase, Any] = {}
            if loss == 'simple':
                diff_bc[DIFF_LOSS.at_node(0)] = par['diff_loss']
                extra[DiffuserTotalPressureLoss()] = (0, 1)
            else:
                diff_bc[DIFF_SHARE.at_node(1)] = par['diff_share']
            diffuser = VanelessDiffuser(
                'diffuser', bound_cond=diff_bc, extra_equations=extra
            )
            components.append(diffuser)
        return components

    def _build(self, full: bool, loss: LossModelName, guess: Mapping[VarSpec, Any]):
        components = self._components(full, loss)
        fluid_settings = FluidSettings(
            fluid_state=self.config.fluid.make_state(),
            update_variables=(n0.stc.Pressure, n0.stc.Temperature),
        )
        par = self.params
        inlet = Inlet(
            boundary_conditions={
                n0.tot.Pressure: par['pt_in'],
                n0.tot.Temperature: par['tt_in'],
                n0.kin.FlowAngleAbs: 0.0,
                n0.oth.TotMassFlow: par['mass_flow'],
            }
        )
        self.ntw = ComponentNetwork(
            fluid_settings=fluid_settings,
            inlet=inlet,
            backend=CasadiSystem(num_span=1),
            components=components,
        )
        system = self.ntw.system
        if full and loss == 'casey':
            # Share of the entropy generation of the stage made in the diffuser
            system.add_equation(DiffuserEntropyShare(), (0, 1, 2, 3))
        self.ntw.build()
        self.x0 = system.get_guess(guess, fallback=0.8)
        self.kn = system.get_boundary_conds()
        pre = self.preliminary
        self.bnd = system.get_bounds(
            {
                n0.kin.BladeSpeed.Glob: (-1.0, 4 * pre['u2']),
                n0.kin.Omega.Glob: (-1.0, 10 * pre['omega']),
                n0.kin.FlowAngleRel.Glob: (-1.5, 0.0),
                n0.kin.Beta_tip.Glob: (-1.5, 0.0),
                n0.geo.Rhub: (0.1 * pre['r_hub'], 10 * pre['r_hub']),
                n0.geo.Rtip: (0.1 * pre['r_tip'], 10 * pre['r_tip']),
                n1.geo.Rmid: (0.1 * pre['r2'], 10 * pre['r2']),
                n1.geo.Height: (0.02 * pre['b2'], 50 * pre['b2']),
            },
            ignore_defaults=False,
        )
        self._kn_index = {spec: i for i, spec in enumerate(system.data.boun_cond)}
        self._residual_fn = system.make_residual_function()
        self._newton = system.make_rootfinder('newton', {'max_iter': 30})

    # === Initial solve
    def _guess_dict(self, pre: Mapping[str, float]) -> dict[VarSpec, float]:
        """Initial guess of the impeller variables from the preliminary design."""
        par = self.params
        r_tip, r_hub = pre['r_tip'], pre['r_hub']
        guess: dict[VarSpec, float] = {
            n0.kin.BladeSpeed: 0.8 * pre['u1_tip'],
            n1.kin.BladeSpeed: pre['u2'],
            n0.kin.Omega: pre['omega'],
            n1.kin.Omega: pre['omega'],
            n1.geo.Rmid: pre['r2'],
            n0.geo.Rtip: r_tip,
            n0.geo.Rhub: r_hub,
            n0.geo.Rmid: 0.5 * (r_tip + r_hub),
            n0.geo.Height: r_tip - r_hub,
            n1.kin.V_tan: pre['vt2'],
            n1.kin.V_mer: pre['vm2'],
            n0.kin.V_mer: pre['vm1'],
            n0.kin.RelMach_tip: pre['mach_w1'],
            n0.kin.Beta_tip: -pre['beta_tip'],
            n0.kin.FlowAngleRel: -math.radians(50.0),
            n1.geo.Height: pre['b2'],
            n1.ndim.MachU2: pre['u2'] / self.props.a_pt(par['pt_in'], par['tt_in']),
        }
        return guess

    def _stage_guess(
        self, sol: Mapping[VarSpec, NDArray], pre: Mapping[str, float]
    ) -> dict[VarSpec, NDArray]:
        """Guess of the diffuser nodes (2, 3) from the solved impeller (nodes 0, 1)."""
        guess = dict(sol)
        dr = self.params['dr']
        for spec, value in sol.items():
            if spec.node == 1:
                guess[spec.at_node(2)] = value
                guess[spec.at_node(3)] = value
        for node in (n2, n3):
            guess[node.kin.Omega] = np.zeros(1)
            guess[node.kin.BladeSpeed] = np.zeros(1)
            guess[node.kin.W_tan] = sol[n1.kin.V_tan]
            guess[node.kin.W_mer] = sol[n1.kin.V_mer]
            guess[node.kin.W_mag] = sol[n1.kin.V_mag]
            for spec, value in sol.items():
                if spec.node == 1 and spec.state == NodeStates.TOTAL:
                    guess[spec._with_state(NodeStates.RELTOT).at_node(node._node)] = (
                        value
                    )
        guess[n3.kin.V_tan] = sol[n1.kin.V_tan] / dr
        guess[n3.kin.V_mer] = sol[n1.kin.V_mer] / dr
        guess[n3.kin.V_mag] = np.hypot(sol[n1.kin.V_tan], sol[n1.kin.V_mer]) / dr
        guess[n3.geo.Rmid] = sol[n1.geo.Rmid] * dr
        guess[n3.geo.RDistr] = sol[n1.geo.RDistr] * dr
        guess[n3.kin.W_tan] = guess[n3.kin.V_tan]
        guess[n3.kin.W_mer] = guess[n3.kin.V_mer]
        guess[n3.kin.W_mag] = guess[n3.kin.V_mag]
        guess[DIFF_LOSS.at_node(2)] = np.array([self.params['diff_loss']])
        guess[DIFF_SHARE.at_node(3)] = np.array([self.params['diff_share']])
        del pre
        return guess

    def _ipopt(self, x0: list[NDArray], kn: list[NDArray], bounded: bool = False):
        system = self.ntw.system
        rtfn = system.make_rootfinder(
            'ipopt',
            {
                'error_on_fail': False,
                'ipopt.max_wall_time': 4 * SOLVER_WALL_TIME,
                'ipopt.print_level': 0,
            },
        )
        args = (rtfn, x0, kn, self.bnd) if bounded else (rtfn, x0, kn)
        return solve_root_problem(*args, suppress_output=True)

    def _residual(self, sol: NDArray, kn: list[NDArray]) -> float:
        """Largest scaled residual of ``sol`` (``inf`` if not finite)."""
        if not np.all(np.isfinite(np.concatenate([np.ravel(s) for s in sol]))):
            return float('inf')
        import casadi as cs

        res = np.array(self._residual_fn(cs.vertcat(*sol), cs.vertcat(*kn))).ravel()
        return float(np.max(np.abs(res))) if np.all(np.isfinite(res)) else float('inf')

    def _solve_initial(self):
        par = self.params
        pre = preliminary_design(self.props, par)
        self.preliminary = pre
        loss = self.config.loss_model
        guess = {**self._guess_dict(pre), **self._guess_in}

        # Impeller alone with a fixed efficiency, from the analytic guess
        self._build(False, 'simple', guess)
        sol = self._ipopt(self.x0, self.kn, bounded=True)
        if self._residual(sol, self.kn) > 1e-4:
            raise RuntimeError('The impeller design did not converge')
        sol_dict = self.ntw.system.sol_to_dict(sol)

        # Whole stage, from the impeller solution
        stage_guess = self._stage_guess(sol_dict, pre)
        stage_guess[n1.ndim.MachU2] = np.array(
            [float(self._guess_dict(pre)[n1.ndim.MachU2])]
        )
        stage_guess[n1.ndim.EtaPoly] = np.array([0.8])
        self._build(True, loss, stage_guess)
        sol = None
        for method in ('newton', 'ipopt'):
            if method == 'newton':
                sol = self._newton_solve(self.x0, self.kn)
            else:
                try:
                    trial = self._ipopt(self.x0, self.kn, bounded=True)
                except RuntimeError:
                    break
                sol = trial if self._residual(trial, self.kn) < RESIDUAL_TOL else None
            if sol is not None:
                break
        if sol is None:
            raise RuntimeError('The stage design did not converge')
        self._accept(sol)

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
        if name in ('pt_in', 'beta_tt'):
            self._write_pt_out()

    def set_params(self, values: Mapping[str, float]):
        for name, value in values.items():
            self.set_param(name, value)

    def _write_spec(self, spec: VarSpec, value: float):
        idx = self._kn_index.get(spec)
        if idx is None:
            logger.debug(f'{spec} is not a boundary condition, not overwritten')
            return
        system = self.ntw.system
        scale = system.constraints_scaling[idx]
        self.kn[idx] = np.atleast_1d(value) / scale * np.ones_like(self.kn[idx])

    def _write_kn(self, name: str, value: float):
        for spec, factor in PARAM_SPECS[name]:
            self._write_spec(spec, value * factor)

    def _write_pt_out(self):
        self._write_spec(n3.tot.Pressure, self.pt_out)

    def _newton_solve(
        self, start: list[NDArray], kn: list[NDArray]
    ) -> list[NDArray] | None:
        try:
            sol = solve_root_problem(self._newton, start, kn, suppress_output=True)
        except RuntimeError as err:
            logger.debug(f'Newton did not converge: {err}')
            return None
        # Newton may return without error an unconverged iterate
        return sol if self._residual(sol, kn) < RESIDUAL_TOL else None

    def solve(self) -> bool:
        """Re-solve with Newton from the last converged solution.

        If Newton fails the parameters are approached in steps from the last
        converged ones, and as a last resort with Ipopt. Returns whether it
        converged; on failure the last good solution stays available.
        """
        sol = self._newton_solve(self._sol, self.kn)
        if sol is None:
            sol = self._continuation()
        if sol is None:
            sol = self._ipopt_recover()
        if sol is None:
            return self._solve_from_scratch()
        self._accept(sol)
        return True

    def _solve_from_scratch(self) -> bool:
        """Last resort: design again with the current parameters (about a second)."""
        try:
            new = CompressorBackend(self.config, self.params)
        except (RuntimeError, ValueError, ArithmeticError) as err:
            logger.warning(f'The stage could not be designed again: {err}')
            self.converged = False
            return False
        self.__dict__.update(new.__dict__)
        return True

    def _accept(self, sol):
        system = self.ntw.system
        self._sol = sol
        self._kn_ok = [k.copy() for k in self.kn]
        self._params_ok = dict(self.params)
        # ``sol_to_dict`` derives the thermodynamic properties of the known states
        # from this registry, which has to follow the changes of the known values
        scales = system.constraints_scaling
        for spec, idx in self._kn_index.items():
            system.data.boun_cond[spec] = float(np.ravel(self.kn[idx])[0] * scales[idx])
        self.sol_dict = system.sol_to_dict(sol)
        self.converged = True

    def _continuation(self, steps: int = 6):
        """Newton along the straight path in ``kn`` from the converged to the target."""
        start = self._sol
        for fraction in np.linspace(0, 1, steps + 1)[1:]:
            kn = [a + fraction * (b - a) for a, b in zip(self._kn_ok, self.kn)]
            sol = self._newton_solve(start, kn)
            if sol is None:
                return None
            start = sol
        return start

    def _ipopt_recover(self):
        try:
            sol = self._ipopt(self._sol, self.kn, bounded=True)
        except RuntimeError as err:  # e.g. a two-phase state in the EoS
            logger.debug(f'Ipopt failed: {err}')
            return None
        return sol if self._residual(sol, self.kn) < RESIDUAL_TOL else None

    def reset_params(self) -> bool:
        """Back to the default parameters; returns whether the solve converged."""
        for name, par in PARAMS.items():
            self.set_param(name, par.default)
        return self.solve()

    # === Rebuilding
    def rebuild(
        self,
        config: CompressorConfig | None = None,
        params: Mapping[str, float] | None = None,
    ):
        """Rebuild with other build options, keeping the parameters and the solution
        (as the guess). The error is raised and the backend stays as it was if the
        new network cannot be solved."""
        new = CompressorBackend(
            config or self.config,
            {**self.params, **(params or {})},
            guess=None,
        )
        self.__dict__.update(new.__dict__)

    def set_fluid(self, fluid: FluidChoice):
        self.rebuild(replace(self.config, fluid=fluid))

    # === Results
    def get_value(self, spec: VarSpec) -> float:
        """Scalar of any variable of the solution (base units)."""
        if spec in self._kn_index:
            idx = self._kn_index[spec]
            return float(self._kn_ok[idx][0] * self.ntw.system.constraints_scaling[idx])
        return float(np.ravel(self.sol_dict[spec])[0])

    def _has(self, spec: VarSpec) -> bool:
        return spec in self.sol_dict or spec in self._kn_index

    def station(self, k: int) -> dict[str, float]:
        """Mean-line state of node ``k`` (0..3), SI units and radians."""
        node = NODES[k]
        get = self.get_value
        vt, vm = get(node.kin.V_tan), get(node.kin.V_mer)
        u = get(node.kin.BladeSpeed)
        out = {
            'v_tan': vt,
            'v_mer': vm,
            'v': math.hypot(vt, vm),
            'u': u,
            'w_tan': vt - u,
            'w': math.hypot(vt - u, vm),
            'alpha': math.atan2(vt, vm),
            'beta': math.atan2(vt - u, vm),
            'r': get(node.geo.Rmid),
            'height': get(node.geo.Height),
            'p': get(node.stc.Pressure),
            't': get(node.stc.Temperature),
            'pt': get(node.tot.Pressure),
            'tt': get(node.tot.Temperature),
            'ht': get(node.tot.Enthalpy),
            's': get(node.stc.Entropy),
            'rho': get(node.stc.Density),
            'a': get(node.stc.SpeedSound),
            'omega': get(node.kin.Omega),
        }
        if k == 0:
            # The solution holds the derived properties of the build-time inlet
            out['ht'] = self.props.h_pt(out['pt'], out['tt'])
        out['mach'] = out['v'] / out['a']
        out['mach_rel'] = out['w'] / out['a']
        return out

    def inlet_tip(self) -> dict[str, float]:
        """Velocity triangle of the inlet at the tip (the critical one)."""
        get = self.get_value
        omega = get(n0.kin.Omega)
        r_tip, r_hub = get(n0.geo.Rtip), get(n0.geo.Rhub)
        vm = get(n0.kin.V_mer)
        u_tip, u_hub = omega * r_tip, omega * r_hub
        return {
            'r_tip': r_tip,
            'r_hub': r_hub,
            'u_tip': u_tip,
            'u_hub': u_hub,
            'v_mer': vm,
            'w_tip': math.hypot(vm, u_tip),
            'w_hub': math.hypot(vm, u_hub),
            'beta_tip': math.atan2(-u_tip, vm),
            'beta_hub': math.atan2(-u_hub, vm),
            'mach_w_tip': get(n0.kin.RelMach_tip),
        }

    def results(self) -> dict[str, float]:
        """Design results in SI units and degrees; see the keys for the meaning."""
        props = self.props
        par = self._params_ok
        get = self.get_value
        s_in = self.station(0)
        s_imp, s_dif_in, s_out = self.station(1), self.station(2), self.station(3)
        pt_in, tt_in = par['pt_in'], par['tt_in']
        ht_in = s_in['ht']
        entropy_in = props.s_pt(pt_in, tt_in)
        a_t1 = props.a_pt(pt_in, tt_in)
        rho_t1 = props.rho_pt(pt_in, tt_in)

        # Efficiencies
        dht = s_out['ht'] - ht_in
        dh_is = props.h_ps(s_out['pt'], entropy_in) - ht_in
        eta_tt = dh_is / dht
        eta_p = props.polytropic_efficiency(
            pt_in, ht_in, s_out['pt'], s_out['ht'], steps=5 if self.light else 20
        )
        dh_is_imp = props.h_ps(s_imp['pt'], entropy_in) - ht_in
        eta_imp = dh_is_imp / (s_imp['ht'] - ht_in)
        # Static-to-total efficiency of the stage (exit static pressure)
        eta_ts = (props.h_ps(s_out['p'], entropy_in) - ht_in) / dht

        u2 = s_imp['u']
        omega = s_imp['omega']
        r2 = s_imp['r']
        tip = self.inlet_tip()
        q_t1 = par['mass_flow'] / rho_t1
        # Specific speed and diameter (isentropic enthalpy rise, inlet total flow)
        spec_speed = omega * math.sqrt(q_t1) / dh_is**0.75
        spec_diam = 2 * r2 * dh_is**0.25 / math.sqrt(q_t1)
        # Pressure recovery of the diffuser, slide 60
        cp_diff = (s_out['p'] - s_dif_in['p']) / (s_dif_in['pt'] - s_dif_in['p'])

        res = {
            'eta_tt': eta_tt,
            'eta_ts': eta_ts,
            'eta_p': eta_p,
            'eta_impeller': eta_imp,
            'beta_tt': s_out['pt'] / pt_in,
            'beta_ts': s_out['p'] / pt_in,
            'beta_impeller': s_imp['pt'] / pt_in,
            'psi': dht / u2**2,
            'phi_t1': par['phi_t1'],
            'gamma': props.gamma_pt(pt_in, tt_in),
            'mach_u2': u2 / a_t1,
            'mach_w1_tip': tip['mach_w_tip'],
            'mach_1_tip': tip['mach_w_tip'] * math.cos(tip['beta_tip']),
            'mach_2': s_imp['mach'],
            'mach_w2': s_imp['mach_rel'],
            'mach_3': s_out['mach'],
            'u2': u2,
            'u1_tip': tip['u_tip'],
            'omega': omega,
            'rpm': omega * RPM,
            'd2': 2 * r2,
            'd1s': 2 * tip['r_tip'],
            'd1h': 2 * tip['r_hub'],
            'd1s_by_d2': tip['r_tip'] / r2,
            'hub_by_tip': tip['r_hub'] / tip['r_tip'],
            'beta_tip_deg': math.degrees(tip['beta_tip']),
            'beta_hub_deg': math.degrees(tip['beta_hub']),
            'alpha2_deg': math.degrees(s_imp['alpha']),
            'beta2_deg': math.degrees(s_imp['beta']),
            'beta2_blade_deg': math.degrees(get(n1.geo.MetalAngle)),
            'slip_factor': get(n1.oth.SlipFactor),
            'b2': s_imp['height'],
            'b2_by_d2': s_imp['height'] / (2 * r2),
            'r3': s_out['r'],
            'd3': 2 * s_out['r'],
            'alpha3_deg': math.degrees(s_out['alpha']),
            'v2_by_u2': s_imp['v'] / u2,
            'vm2_by_u2': s_imp['v_mer'] / u2,
            'vt2_by_u2': s_imp['v_tan'] / u2,
            'cp_diffuser': cp_diff,
            'spec_speed': spec_speed,
            'spec_diameter': spec_diam,
            'dht': dht,
            'dh_is': dh_is,
            'power': dht * par['mass_flow'],
            'tt_out': s_out['tt'],
            'pt_out': s_out['pt'],
            'lax': get(n1.geo.AxialLength),
            'n_blades_eff': get(n1.geo.NumBladesEff),
            'clearance_by_b2': par['tip_clearance'] / s_imp['height'],
            'residual': self._residual(self._sol, self.kn),
        }
        if self.config.loss_model == 'casey' and self._has(n1.ndim.EtaPoly):
            res['eta_p_casey'] = get(n1.ndim.EtaPoly)
        return res

    def warnings(self, results: Mapping[str, float] | None = None) -> list[str]:
        res = dict(results or self.results())
        out: list[str] = []
        if res['alpha2_deg'] < MIN_ALPHA2_DEG:
            out.append(
                f'α2 = {res["alpha2_deg"]:.1f}° is below {MIN_ALPHA2_DEG:.0f}°: '
                'the vaneless diffuser risks rotating stall'
            )
        if res['mach_w1_tip'] > MAX_MACH_W1:
            out.append(f'Inlet tip relative Mach {res["mach_w1_tip"]:.2f} is high')
        if res['mach_u2'] > MAX_MACH_U2:
            out.append(f'Tip Mach number {res["mach_u2"]:.2f} is beyond the chart')
        if res['d1h'] / 2 < MIN_R1_HUB:
            out.append(f'Inlet hub radius {res["d1h"] * 500:.1f} mm is below 2 mm')
        if res['b2'] < MIN_B2:
            out.append(f'Outlet width {res["b2"] * 1e3:.2f} mm is below 1 mm')
        if res['clearance_by_b2'] > MAX_CLEARANCE_BY_B2:
            out.append(
                f'Tip clearance is {res["clearance_by_b2"] * 100:.0f} % of the outlet width'
            )
        if res['mach_3'] > 1.0:
            out.append('The diffuser outlet is supersonic')
        if res['eta_tt'] < 0.6:
            out.append('Very low efficiency: the point is outside the design space')
        return out

    def loss_breakdown(self) -> dict[str, Any]:
        """Lost work of the stage by component, J/kg.

        The lost work is ``T * ds`` with the log-mean temperature, scaled so that the
        sum is the lost work of the stage, ``dht (1 - eta_tt)``.
        """
        s = [self.station(k) for k in range(4)]
        res = self.results()
        lost = res['dht'] * (1.0 - res['eta_tt'])

        def t_lm(a: dict[str, float], b: dict[str, float]) -> float:
            if abs(b['tt'] - a['tt']) < 1e-9:
                return a['tt']
            return (b['tt'] - a['tt']) / math.log(b['tt'] / a['tt'])

        ds_imp = s[1]['s'] - s[0]['s']
        ds_dif = s[3]['s'] - s[2]['s']
        raw = {
            'Impeller': max(ds_imp * t_lm(s[0], s[1]), 0.0),
            'Diffuser': max(ds_dif * s[2]['tt'], 0.0),
        }
        total = sum(raw.values())
        scale = lost / total if total > 0 else 0.0
        values = {name: value * scale for name, value in raw.items()}
        return {
            'values': values,
            'unit': 'J/kg',
            'total': lost,
            'work': res['dht'],
            'fractions': {k: v / res['dht'] for k, v in values.items()},
        }

    def geometry(self) -> dict[str, Any]:
        """Meridional geometry of the stage (m, rad) for plotting."""
        get = self.get_value
        s = [self.station(k) for k in range(4)]
        return {
            'r_in': s[0]['r'],
            'height_in': s[0]['height'],
            'mer_angle_in': get(n0.geo.MeridionalAngle),
            'r_out': s[1]['r'],
            'height_out': s[1]['height'],
            'mer_angle_out': get(n1.geo.MeridionalAngle),
            'axial_length': get(n1.geo.AxialLength),
            'r_diffuser': s[3]['r'],
            'height_diffuser': s[3]['height'],
            'r_tip': get(n0.geo.Rtip),
            'r_hub': get(n0.geo.Rhub),
        }

    def snapshot(self, light: bool = False) -> CompressorSnapshot:
        """Everything the GUI shows, as plain data (call it in the solver thread).

        ``light`` skips the loss breakdown and warnings and uses a coarser polytropic
        efficiency, for the real-time feedback while a point is dragged.
        """
        self.light = light
        try:
            res = self.results()
        finally:
            self.light = False
        if light:
            return CompressorSnapshot(
                converged=self.converged,
                config=self.config,
                params=dict(self._params_ok),
                results=res,
                stations=[self.station(k) for k in range(4)],
                loss_breakdown={},
                warnings=[],
                geometry=self.geometry(),
                light=True,
            )
        return CompressorSnapshot(
            converged=self.converged,
            config=self.config,
            params=dict(self._params_ok),
            results=res,
            stations=[self.station(k) for k in range(4)],
            loss_breakdown=self.loss_breakdown(),
            warnings=self.warnings(res),
            geometry=self.geometry(),
        )


if __name__ == '__main__':
    backend = CompressorBackend()
    for key, value in backend.results().items():
        print(f'{key:>18s} = {value:.5g}')
