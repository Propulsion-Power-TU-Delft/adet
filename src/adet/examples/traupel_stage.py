"""
Axial turbine stage (stator + rotor) with the Traupel loss model.

The stage is specified through the duty coefficients (flow coefficient phi,
work coefficient psi and total-to-static degree of reaction R) as in
``adet.tutorials.axial_turbine``, with the Traupel losses of
:mod:`adet.losses.turbines.traupel` in place of a prescribed loss coefficient.
The number of blades follows from Traupel's optimal solidity criterion.

Running the script solves the design point and sweeps the loading coefficient at
three flow coefficients to compare the trend of the stage efficiency with the
Smith chart (optimum loading coefficient grows with the flow coefficient, see
the "Smith lines" of the lecture).
"""

import logging
from copy import deepcopy

import numpy as np
from CoolProp import AbstractState
from numpy.typing import NDArray
from pint import Quantity

from adet.assemblers import CasadiSystem
from adet.components import BladeRow, Inlet
from adet.components.connections import Shaft
from adet.components.network import ComponentNetwork
from adet.deviation import ZeroDeviation
from adet.equations.definitions import RepeatedStage
from adet.equations.fundamental import FreeVortexDistribution
from adet.equations.nondimensional import (
    FlowCoefficientMid,
    StaticTotalDegreeOfReaction,
    TotalStaticExpansionEfficiency,
    TotalTotalExpansionEfficiency,
    WorkCoefficientMid,
)
from adet.fluid.settings import FluidSettings
from adet.losses.turbines.traupel import traupel_bound_cond, traupel_equations
from adet.solution import solve_root_problem
from adet.tools.loggers import setup_logger
from adet.variables import NodeVariables
from adet.varspec import VarSpec

logger = logging.getLogger(__name__)
setup_logger(logger)

n0, n1, n2, n3 = (NodeVariables(i) for i in range(4))

LOSS_NAMES = (
    'ZetaProfile',
    'ZetaTE',
    'ZetaShock',
    'ZetaSecondary',
    'ZetaAnnulus',
    'ZetaFlare',
    'ZetaTraupel',
)


class TraupelStage:
    """
    Stator + rotor mean-line stage with Traupel losses.

    Parameters
    ----------
    flow_coeff, work_coeff, reaction : float
        Duty coefficients at the mean line. The work coefficient is
        positive for a turbine (:math:`\\psi = \\Delta h_t / U^2`).
    aspect_ratio : float
        Blade height to axial chord ratio of both rows
    te_thickness, abs_roughness : float
        Trailing-edge thickness and blade roughness [m]
    num_span : int
        Number of streamlines, a free vortex distribution is imposed if above one
    """

    def __init__(
        self,
        flow_coeff: float = 0.5,
        work_coeff: float = 1.5,
        reaction: float = 0.5,
        aspect_ratio: float = 3.0,
        te_thickness: float = 0.3e-3,
        abs_roughness: float = 2e-6,
        massflow: float = 20.0,
        mean_radius: float = 0.25,
        total_pressure: float = 10e5,
        total_temperature: float = 500.0,
        fluid: str = 'Air',
        optimal_solidity: bool = True,
        num_span: int = 1,
    ):
        self.phi, self.psi, self.reaction = flow_coeff, work_coeff, reaction

        inlet = Inlet(
            boundary_conditions={
                n0.oth.TotMassFlow: massflow,
                n0.geo.Rmid: mean_radius,
                n0.geo.HubTipRatio: 0.65,
                n0.geo.MeridionalAngle: Quantity(0, 'deg'),
                n0.tot.Pressure: total_pressure,
                n0.tot.Temperature: total_temperature,
            }
        )

        stator = BladeRow(
            name='stator',
            shaft=Shaft(0, is_constrained=True),
            bound_cond={
                n1.geo.MeridionalAngle: Quantity(0, 'deg'),
                n1.geo.AspectRatio: aspect_ratio,
                **traupel_bound_cond(abs_roughness, te_thickness),
            },
            extra_equations={
                ZeroDeviation(): 0,  # No incidence (design)
                **traupel_equations('stator', impose_blade_count=optimal_solidity),
            },
            constant_variables=[n0.geo.Rmid],
            spanwise_constants=[n1.geo.MerChord],
        )
        rotor = deepcopy(stator)
        rotor.shaft = Shaft(-1, is_constrained=False)
        rotor.name = 'rotor'
        stator.set_spanwise_constant(n0.kin.V_mer, n0.geo.HDistr)

        self.ntw = ComponentNetwork(
            fluid_settings=FluidSettings(
                fluid_state=AbstractState('HEOS', fluid),
                update_variables=(n0.stc.Pressure, n0.stc.Temperature),
            ),
            inlet=inlet,
            backend=CasadiSystem(num_span=num_span),
            components=[stator, rotor],
        )
        system = self.ntw.system
        system.add_equation(FlowCoefficientMid(), (0, 3))
        system.add_equation(WorkCoefficientMid(), (0, 3))
        system.add_equation(RepeatedStage(), (0, 1, 2, 3))
        system.add_equation(StaticTotalDegreeOfReaction(), (0, 1, 2, 3))
        system.add_equation(TotalTotalExpansionEfficiency(), (0, 3))
        system.add_equation(TotalStaticExpansionEfficiency(), (0, 3))
        rotor.set_bc_from_dict(
            {
                n1.ndim.FlowCoeffMid: flow_coeff,
                n1.ndim.WorkCoeffMid: -work_coeff,
                n1.ndim.DegreeOfReactionTS: reaction,
            }
        )
        if num_span > 1:  # Free vortex radial equilibrium
            stator.add_equation(FreeVortexDistribution(), 1)
            rotor.add_equation(FreeVortexDistribution(), 1)
        self.ntw.build()

        self.kn = system.get_boundary_conds()
        self._kn_index = {spec: i for i, spec in enumerate(system.data.boun_cond)}
        self._sol: NDArray = self._solve_initial()
        self._newton = system.make_rootfinder('newton', {'max_iter': 25})
        self.sol_dict = system.sol_to_dict(self._sol)

    def _solve_initial(self) -> NDArray:
        system = self.ntw.system
        x0 = system.get_guess(fallback=0.8)
        rtfn = system.make_rootfinder(
            'ipopt', {'error_on_fail': False, 'ipopt.max_wall_time': 20}
        )
        sol = solve_root_problem(rtfn, x0, self.kn, suppress_output=True)
        rtfn = system.make_rootfinder('kinsol')
        return solve_root_problem(rtfn, sol, self.kn)

    # === Interaction
    def set_param(self, spec: VarSpec, value: float):
        """Overwrite a boundary condition (base units) of the built network"""
        idx = self._kn_index[spec]
        scale = self.ntw.system.constraints_scaling[idx]
        self.kn[idx] = np.atleast_1d(value) / scale * np.ones_like(self.kn[idx])

    def set_duty(self, flow_coeff: float, work_coeff: float, reaction: float):
        self.set_param(n3.ndim.FlowCoeffMid, flow_coeff)
        self.set_param(n3.ndim.WorkCoeffMid, -work_coeff)
        self.set_param(n3.ndim.DegreeOfReactionTS, reaction)

    def solve(self) -> bool:
        """
        Re-solve from the last solution with Newton, falling back to Ipopt.
        Returns False if none converged (the last solution is then kept).
        """
        system = self.ntw.system
        for method in ('newton', 'ipopt'):
            if method == 'newton':
                rtfn = self._newton
            else:
                rtfn = system.make_rootfinder(
                    'ipopt', {'error_on_fail': True, 'ipopt.max_wall_time': 5}
                )
            try:
                sol = solve_root_problem(rtfn, self._sol, self.kn, suppress_output=True)
            except RuntimeError as err:
                logger.debug(f'{method} did not converge: {err}')
                continue
            if np.all(np.isfinite(sol)):
                self._sol = sol
                self.sol_dict = system.sol_to_dict(sol)
                return True
        return False

    def value(self, spec: VarSpec) -> float:
        return float(self.sol_dict[spec][0])

    def loss_coefficients(self, node: NodeVariables) -> dict[str, float]:
        """Traupel coefficients of the row that ends at ``node`` (n1 or n3)"""
        return {name: self.value(getattr(node.oth, name)) for name in LOSS_NAMES}

    def efficiencies(self) -> tuple[float, float]:
        return self.value(n3.ndim.EtaTT), self.value(n3.ndim.EtaTS)


def move_to(
    stage: TraupelStage,
    flow_coeff: float,
    work_coeff: float,
    reaction: float = 0.5,
    max_step: float = 0.1,
) -> bool:
    """Walk to a new duty in small steps, Newton re-solving at each of them"""
    start = np.array([stage.phi, stage.psi, stage.reaction])
    end = np.array([flow_coeff, work_coeff, reaction])
    num_steps = max(1, int(np.ceil(np.max(np.abs(end - start)) / max_step)))
    for frac in np.linspace(0, 1, num_steps + 1)[1:]:
        phi, psi, react = start + frac * (end - start)
        stage.set_duty(phi, psi, react)
        if not stage.solve():
            logger.warning(f'No convergence for phi={phi:.2f}, psi={psi:.2f}')
            stage.set_duty(*start)  # Back to the last converged duty
            return False
        stage.phi, stage.psi, stage.reaction = phi, psi, react
    return True


def smith_sweep(
    flow_coeffs=(0.4, 0.6, 0.8), work_coeffs=np.arange(0.6, 2.41, 0.2)
) -> dict[float, list[tuple[float, float]]]:
    """Total-to-total efficiency versus loading for several flow coefficients"""
    stage = TraupelStage()
    out: dict[float, list[tuple[float, float]]] = {}
    for phi in flow_coeffs:
        out[phi] = []
        # Sweep outwards from a mid loading, restoring the start in between
        mid = float(np.median(work_coeffs))
        move_to(stage, phi, mid)
        mid_state = (stage._sol, stage.sol_dict)
        for sweep in (
            [psi for psi in work_coeffs if psi >= mid],
            [psi for psi in work_coeffs[::-1] if psi < mid],
        ):
            for psi in sweep:
                if move_to(stage, phi, float(psi)):
                    out[phi].append((float(psi), stage.efficiencies()[0]))
            stage._sol, stage.sol_dict = mid_state
            stage.psi = mid
        out[phi].sort()
    return out


if __name__ == '__main__':
    stage = TraupelStage(flow_coeff=0.5, work_coeff=1.5, reaction=0.5)
    eta_tt, eta_ts = stage.efficiencies()
    print(f'Design point: eta_tt = {eta_tt:.4f}, eta_ts = {eta_ts:.4f}')
    for name, node in (('stator', n1), ('rotor', n3)):
        coeffs = ', '.join(
            f'{k} = {v:.4f}' for k, v in stage.loss_coefficients(node).items()
        )
        print(f'  {name}: {coeffs}')
    print(
        f'  blades: stator {stage.value(n1.geo.NumBlades):.1f}, '
        f'rotor {stage.value(n3.geo.NumBlades):.1f}'
    )

    print('\nSmith-chart trend (R = 0.5), eta_tt over psi:')
    for phi, curve in smith_sweep().items():
        best = max(curve, key=lambda point: point[1])
        row = ' '.join(f'{eta:.3f}' for _, eta in curve)
        print(f'  phi = {phi:.1f}: {row}  -> best psi = {best[0]:.1f}')
