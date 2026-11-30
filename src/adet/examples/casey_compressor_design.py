"""
Preliminary design of the fuel cell air compressor with the Casey and Rusch
method: impeller only, the network equations come from
:mod:`adet.losses.compressors.casey`.

Methodology of Rusch and Casey (2013), J. Turbomach. 135(3), as taught in
Lecture 8 (Radial Compressors), slides 51-59. The same case is solved with
the impeller-plus-vaneless-diffuser model in ``centr_compr_design.py``.
"""

# Design problem (same as centr_compr_design.py):
# Tt1 = -22.5 degC
# pt1 = 0.45 barA
# pt2 = 2.025 barA
# m_flow = 1.5 kg/s

# swallowing capacity phi_t1 = 0.05
# work coefficient psi = 0.5
# shape factor k = 1 - (Rh1/Rs1)^2 = 0.9
# outlet flow angle alpha2 = 65 deg
# ratio axial length to impeller outlet radius Lax/R2 = 0.7

import logging
import math
from typing import Literal

import matplotlib.pyplot as plt
from pint import Quantity

from adet.assemblers import CasadiSystem
from adet.components import BladeRow
from adet.components.blade_row import RowGeometry
from adet.components.connections import Inlet, Shaft
from adet.components.network import ComponentNetwork
from adet.fluid.algebraic_eos import IdealGasState
from adet.fluid.settings import FluidSettings
from adet.losses.compressors.casey import (
    casey_preliminary_design,
    casey_row_bound_cond,
    casey_row_equations,
)
from adet.solution import solve_root_problem
from adet.tools.loggers import setup_logger
from adet.tools.plotting import plot_velocity_triangles
from adet.variables import NodeVariables

logger = logging.getLogger(__name__)
setup_logger(logger)

n0 = NodeVariables(0)
n1 = NodeVariables(1)

NUM_SPAN = 1

# Design point
MASS_FLOW = 1.5  # kg/s
P_T1 = 0.45e5  # Pa
T_T1 = 273.15 - 22.5  # K
P_T2 = 2.025e5  # Pa
PHI_T1 = 0.05
PSI = 0.5
SHAPE_K = 0.9
ALPHA2 = math.radians(65.0)
LAX_BY_R2 = 0.7

GAMMA = 1.4
GAS_CONSTANT = 287.0

# Shafts
shaft = Shaft(
    omega=-1,
    is_constrained=False,
)

# Fluid settings: ideal gas, as in the Casey and Rusch relations
idealgas_state = IdealGasState(GAMMA, GAS_CONSTANT, 1.8e-5)
fluid_settings = FluidSettings(
    fluid_state=idealgas_state,
    update_variables=(n0.stc.Pressure, n0.stc.Temperature),
)

inlet = Inlet(
    boundary_conditions={
        n0.tot.Pressure: Quantity(P_T1, 'Pa'),
        n0.tot.Temperature: Quantity(T_T1, 'K'),
        n0.kin.FlowAngleAbs: Quantity(0.0, 'deg'),
        n0.oth.TotMassFlow: MASS_FLOW,
    }
)

# Bounds: the impeller tip speed is ~590 m/s for this case
BOUNDS = {
    n0.kin.BladeSpeed.Glob: (0.0, 1000),
    n0.kin.Omega.Glob: (0.0, 1e4),
    n0.kin.FlowAngleRel.Glob: (-1.5, 0.0),
    n0.kin.Beta_tip.Glob: (-1.5, 0.0),
    n0.geo.Rhub: (0.01, 10.0),
    #
    n0.stc.Pressure.Glob: (100, 1e8),
    n0.stc.Temperature.Glob: (10, 1e8),
}


def build_network(
    loss: Literal['casey', 'isentropic'], slip: Literal['wiesner', 'zero'] = 'wiesner'
) -> ComponentNetwork:
    """Impeller network with the given closure, see ``casey_row_equations``."""
    rotor = BladeRow(
        name='impeller',
        shaft=shaft,
        bound_cond=casey_row_bound_cond(
            phi_t1=PHI_T1,
            psi=PSI,
            shape_k=SHAPE_K,
            alpha2=ALPHA2,
            p_t2=P_T2,
            lax_by_r2=LAX_BY_R2,
        ),
        extra_equations=casey_row_equations(loss, slip, lax_by_radius=True),
    )
    ntw = ComponentNetwork(
        fluid_settings=fluid_settings,
        inlet=inlet,
        backend=CasadiSystem(num_span=NUM_SPAN),
        components=[rotor],
    )
    ntw.build()
    return ntw


# Preliminary design in closed form, used to check the numerical solution
prelim = casey_preliminary_design(
    mass_flow=MASS_FLOW,
    p_t1=P_T1,
    t_t1=T_T1,
    beta_tt=P_T2 / P_T1,
    phi_t1=PHI_T1,
    psi=PSI,
    shape_k=SHAPE_K,
    alpha2=ALPHA2,
    n_blades_eff=15,
    gamma=GAMMA,
    gas_constant=GAS_CONSTANT,
)
logger.info(
    'Closed form: eta_p %.3f, M_u2 %.3f, u2 %.1f m/s, D2 %.4f m, b2 %.4f m',
    prelim.eta_p,
    prelim.mach_u2,
    prelim.u2,
    prelim.d2,
    prelim.b2,
)

# Step 1: isentropic impeller, the robust starting point
ntw_is = build_network('isentropic')
system_is = ntw_is.system
x0_is = system_is.get_guess(fallback=0.6)
kn_is = system_is.get_boundary_conds()
bnd_is = system_is.get_bounds(BOUNDS, ignore_defaults=False)

# IPOPT is very robust, KINSOL faster but fails more easily
solution_is = solve_root_problem(
    system_is.make_rootfinder(
        'ipopt',
        opts={
            'error_on_fail': False,
            'ipopt.tol': 1e-6,
            'ipopt.max_iter': 300,
            'ipopt.max_wall_time': 30,
        },
    ),
    x0_is,
    kn_is,
    bnd_is,
    suppress_output=False,
)
sol_is_dict = system_is.sol_to_dict(solution_is)
solution_is = solve_root_problem(
    system_is.make_rootfinder('kinsol'), solution_is, kn_is
)

# Step 2: Casey efficiency and Wiesner slip, started from the isentropic solution
ntw = build_network('casey', 'wiesner')
system = ntw.system
x0_loss = system.get_guess(sol_is_dict, fallback=0.8)
kn_loss = system.get_boundary_conds()
bnd_loss = system.get_bounds(BOUNDS, ignore_defaults=False)
solution_loss = solve_root_problem(
    system.make_rootfinder(
        'ipopt',
        opts={
            'error_on_fail': False,
            'ipopt.tol': 1e-7,
            'ipopt.max_iter': 300,
            'ipopt.max_wall_time': 30,
        },
    ),
    x0_loss,
    kn_loss,
    bnd_loss,
    suppress_output=False,
)
sol_dict = system.sol_to_dict(solution_loss)

# Results against the closed form
eta_tt = float(sol_dict[n1.ndim.EtaTT][0])
print('\n*** Casey compressor design: numerical network vs closed form')
print(f'  total-to-total efficiency  {eta_tt:8.4f}  (closed form {prelim.eta_tt:.4f})')
print(
    f'  impeller tip speed u2 [m/s] {float(sol_dict[n1.kin.BladeSpeed][0]):8.1f}  '
    f'(closed form {prelim.u2:.1f})'
)
print(
    f'  outlet width b2 [m]        {float(sol_dict[n1.geo.Height][0]):8.5f}  '
    f'(closed form {prelim.b2:.5f})'
)
print(
    f'  outlet radius r2 [m]       {float(sol_dict[n1.geo.Rmid][0]):8.5f}  '
    f'(closed form {prelim.d2 / 2:.5f})'
)

# Plots
fig, axs = plt.subplots(1, 2, figsize=(10, 5))
for node_idx, n in enumerate([n0, n1]):
    ax = axs[node_idx]
    ax.set_aspect('equal')
    plot_velocity_triangles(
        sol_dict[n.kin.V_tan],
        sol_dict[n.kin.V_mer],
        sol_dict[n.kin.BladeSpeed],
        sol_dict[n.geo.RDistr],
        ax,
    )

fig, ax = plt.subplots(figsize=(10, 7))
ax.set_aspect('equal')

geom = RowGeometry(
    r_in=float(sol_dict[n0.geo.Rmid][0]),
    r_out=float(sol_dict[n1.geo.Rmid][0]),
    height_in=float(sol_dict[n0.geo.Height][0]),
    height_out=float(sol_dict[n1.geo.Height][0]),
    mer_angle_in=float(sol_dict[n0.geo.MeridionalAngle][0]),
    mer_angle_out=float(sol_dict[n1.geo.MeridionalAngle][0]),
    axial_chord=float(sol_dict[n1.geo.AxialLength][0]),
)
geom.plot_meridional_profile(color='k', ax=ax)

ax.set_title('Meridional Profile')
ax.set_xlabel(r'$z$ / [m]')
ax.set_ylabel(r'$r$ / [m]')
ax.grid(True, alpha=0.3)

fig.tight_layout()

show_plots = input('Show plots? [y/N] ').strip().lower() == 'y'
if show_plots:
    plt.show()
else:
    plt.close('all')
