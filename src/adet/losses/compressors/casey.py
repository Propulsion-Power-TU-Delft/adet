"""
Casey and Rusch preliminary design of high-speed centrifugal compressors.

Methodology of Rusch and Casey (2013) - The Design Space Boundaries for High
Flow Capacity Centrifugal Compressors, J. Turbomach. 135(3), as taught in
Lecture 8 (Radial Compressors), slides 16-19 and 51-63, see also Casey and
Robinson (2021), Radial Flow Turbocompressors, Cambridge University Press.

The module has two layers:

1. Pure NumPy helpers (no network needed), vectorised over their arguments.
   They reproduce the chart of slide 18 and give a closed form
   preliminary design for an ideal gas, e.g. to feed a GUI or to initialise
   a network:

   - :func:`casey_eta_p`: polytropic efficiency correlation, slide 59
   - :func:`inlet_flow_function`, :func:`optimal_beta_tip_for_mach`,
     :func:`optimal_inlet`, :func:`optimal_beta_tip`: optimal tip blade angle,
     slides 55-56
   - :func:`casey_rusch_map`: eta_p, M_u2, M_w1 and D_1s/D_2 on a
     (phi_t1, beta_tt) grid, slide 18
   - :func:`wiesner_slip_factor`, :func:`impeller_outlet_triangle`: slides 57-58
   - :func:`vaneless_diffuser_ideal_cp`, :func:`vaneless_diffuser_ideal_gas`:
     slides 44-45 and 60
   - :func:`casey_preliminary_design`: all of the above for one design point

2. Equations for the ADeT network (CasADi, real gas through the EoS):

   - :class:`CaseyEfficiencyLoss`: loss closure ``LossApplier``. The
     polytropic efficiency of the correlation is converted into the entropy
     generated across the impeller (or the whole stage), so that the
     network efficiency is the one predicted by Casey
   - :class:`ImpellerLossSum`: alternative closure that sums the detailed
     enthalpy losses of ``adet.losses.compressors.centrifugal``
   - :class:`WiesnerSlip`: slip factor of slide 57
   - :class:`DiffuserPressureRecovery`: diffuser closed by the pressure
     recovery coefficient C_p, slide 60
   - :func:`casey_row_equations`, :func:`casey_row_bound_cond`: ready-made
     ``extra_equations`` and boundary conditions for the impeller ``BladeRow``

Conventions
-----------
Angles are in radians, measured from the meridional direction. The impeller
inlet tip blade angle is returned as a positive magnitude by the helpers
(``beta_tip``), the network uses negative angles (backsweep, counter-swirl
relative flow). ``mach_u2`` is :math:`U_2 / a_{t1}`, based on the total speed of
sound of the inlet. The numerical helpers assume an ideal gas with constant
:math:`\\gamma`; the equations use the real EoS except for
:class:`~adet.losses.compressors.centrifugal.CaseyRushInletFunc`, which is
ideal-gas by construction.

Notes
-----
- Casey and Rusch define :math:`\\eta` of the chart as the polytropic
  total-to-total efficiency of a stage with a vaneless diffuser, impeller inlet
  to diffuser outlet (volute excluded). :class:`CaseyEfficiencyLoss` can be
  attached to the impeller row (all stage loss generated in the impeller) or
  with ``loss_fraction`` < 1 together with a diffuser closure.
- The polytropic efficiency is converted into an entropy increase with
  :math:`ds = (1-\\eta_p)\\,dh_t/T`, which for constant :math:`c_p` is exact with the
  log-mean temperature. The real gas deviation is the variation of c_p along
  the compression, usually small.
- The contours of slide 18 are reproduced from closed form relations only:
  the efficiency of the correlation, the work coefficient of the chart
  (psi = 0.75, k = 0.9) and the optimal inlet. The original chart has been drawn
  with detailed loss models, hence the surface is qualitatively but not
  exactly the same, see :func:`casey_rusch_map`.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Literal

import CoolProp as cp
import numpy as np
from numpy.typing import ArrayLike, NDArray

from adet.deviation import (
    BackstromSlip,
    DeviationModel,
    QiuSlip,
    ZeroDeviation,
)
from adet.equations.base_equation import EquationBase, EquationConfig
from adet.equations.definitions import EffectiveBladeNumber
from adet.equations.geometrical import LaxByOutRadius
from adet.equations.nondimensional import (
    SwallowingCapacity,
    TotalTotalCompressionEfficiency,
    WorkCoefficient,
)
from adet.equations.utils import get_midspan_idx, safe_if_else, safe_max
from adet.losses.base_loss import LossModel
from adet.losses.basic import IsentropicLink
from adet.losses.compressors.centrifugal import (
    BladeLoadingCoppage,
    CaseyRushInletFunc,
    ClearanceJansen,
    CompressorShapeFactor,
    RecirculationCoppage,
    SkinFrictionJansen,
)
from adet.losses.shared import DiskFricDailyNece
from adet.variables import NodeVariables, ThermoVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)
thrm = ThermoVariables()

# *** Coefficients of the efficiency correlation, slide 59
ETA_MAX = 0.86
PHI_MAX = 0.08
K1, K2, K3 = 27.0, 5000.0, 10.0
K4, K5 = 0.05, 3.0
MACH_U2_THRES = 0.8  # Loading correction starts above this tip Mach number
PHI_SPLIT = 0.08  # Low/high flow coefficient branches of the correlation

DEFAULT_GAMMA = 1.4
# Lower limit of the efficiency in the fixed point iterations of the helpers
# (the correlation is meaningless far from the chart)
ETA_P_FLOOR = 0.3


# ============================================================================
# *** Efficiency correlation
# ============================================================================
def _casey_eta_p_expr(phi, mach_u2, where, maximum):
    """
    Casey correlation written once for NumPy and CasADi.
    ``where(cond, a, b)`` and ``maximum(a, b)`` are the array library functions.
    """
    d_phi = PHI_MAX - phi
    eta_low = ETA_MAX * (1 - K1 * d_phi**2 - K2 * d_phi**4)
    eta_high = ETA_MAX * (1 - K3 * d_phi**2)
    eta_base = where(phi < PHI_SPLIT, eta_low, eta_high)

    load = phi * maximum(mach_u2 - MACH_U2_THRES, 0.0)
    d_eta = -K4 * load - K5 * load**2

    return eta_base + d_eta


def casey_eta_p(phi_t1: ArrayLike, mach_u2: ArrayLike) -> NDArray | float:
    """
    Polytropic total-to-total efficiency of Casey and Rusch, slide 59.

    .. math::
        \\eta_p = \\eta_{max}\\left[1 - k_1 (\\phi_{max}-\\phi_{t1})^2
        - k_2 (\\phi_{max}-\\phi_{t1})^4\\right] + \\delta\\eta_p
        \\quad (\\phi_{t1} < 0.08)

        \\eta_p = \\eta_{max}\\left[1 - k_3 (\\phi_{t1}-\\phi_{max})^2\\right]
        + \\delta\\eta_p \\quad (\\phi_{t1} \\geq 0.08)

        \\delta\\eta_p = -k_4 P - k_5 P^2,\\quad P = \\phi_{t1}(M_{u2} - 0.8)
        \\quad (M_{u2} \\geq 0.8)

    with :math:`\\eta_{max} = 0.86`, :math:`\\phi_{max} = 0.08`, :math:`k_1 = 27`,
    :math:`k_2 = 5000`, :math:`k_3 = 10`, :math:`k_4 = 0.05`, :math:`k_5 = 3`.

    Parameters
    ----------
    phi_t1
        Swallowing capacity :math:`\\dot m / (\\rho_{t1} D_2^2 U_2)`
    mach_u2
        Tip speed Mach number :math:`U_2 / a_{t1}`
    """
    phi, mach = np.broadcast_arrays(
        np.asarray(phi_t1, dtype=float), np.asarray(mach_u2, dtype=float)
    )
    eta = _casey_eta_p_expr(phi, mach, np.where, np.maximum)
    return float(eta) if eta.ndim == 0 else eta


# ============================================================================
# *** Thermodynamic relations of the ideal gas compression
# ============================================================================
def mach_u2_from_duty(
    beta_tt: ArrayLike,
    psi: ArrayLike,
    eta_p: ArrayLike,
    gamma: float = DEFAULT_GAMMA,
) -> NDArray | float:
    """
    Tip Mach number that gives the pressure ratio ``beta_tt`` with the work
    coefficient ``psi`` and polytropic efficiency ``eta_p`` (ideal gas).

    .. math::
        M_{u2}^2 = \\frac{\\beta_{tt}^{(\\gamma-1)/(\\gamma\\eta_p)} - 1}
        {(\\gamma-1)\\,\\psi}
    """
    beta_tt, psi, eta_p = (np.asarray(x, dtype=float) for x in (beta_tt, psi, eta_p))
    exponent = (gamma - 1) / (gamma * eta_p)
    mach_sq = (beta_tt**exponent - 1) / ((gamma - 1) * psi)
    mach = np.sqrt(mach_sq)
    return float(mach) if mach.ndim == 0 else mach


def polytropic_to_total_efficiency(
    eta_p: ArrayLike, beta_tt: ArrayLike, gamma: float = DEFAULT_GAMMA
) -> NDArray | float:
    """Total-to-total isentropic efficiency from the polytropic one (ideal gas)"""
    eta_p, beta_tt = np.asarray(eta_p, dtype=float), np.asarray(beta_tt, dtype=float)
    ex = (gamma - 1) / gamma
    eta = (beta_tt**ex - 1) / (beta_tt ** (ex / eta_p) - 1)
    return float(eta) if eta.ndim == 0 else eta


def total_to_polytropic_efficiency(
    eta_tt: ArrayLike, beta_tt: ArrayLike, gamma: float = DEFAULT_GAMMA
) -> NDArray | float:
    """Polytropic efficiency from the total-to-total isentropic one (ideal gas)"""
    eta_tt, beta_tt = np.asarray(eta_tt, dtype=float), np.asarray(beta_tt, dtype=float)
    ex = (gamma - 1) / gamma
    t_ratio = 1 + (beta_tt**ex - 1) / eta_tt
    eta = ex * np.log(beta_tt) / np.log(t_ratio)
    return float(eta) if eta.ndim == 0 else eta


# ============================================================================
# *** Optimal inlet, slides 55-56
# ============================================================================
def inlet_flow_function(
    mach_w1: ArrayLike, beta_tip: ArrayLike, gamma: float = DEFAULT_GAMMA
) -> NDArray | float:
    """
    Equivalent flow function :math:`\\phi'` as a function of the relative Mach
    number at the inlet tip and the tip blade angle (the curves of slide 55).

    .. math::
        \\phi' = \\frac{4\\,\\phi_{t1} M_{u2}^3}{\\pi k}
        = M_{w1}^3\\cos\\beta\\sin^2\\beta\\,
        \\left(1 + \\tfrac{\\gamma-1}{2}M_{w1}^2\\cos^2\\beta\\right)^{-\\frac{3\\gamma-1}{2(\\gamma-1)}}

    Axial inlet, ideal gas. ``beta_tip`` is the magnitude of the relative flow
    angle from the meridional direction [rad].
    """
    mach_w1, beta = np.asarray(mach_w1, dtype=float), np.asarray(beta_tip, dtype=float)
    m1_sq = (mach_w1 * np.cos(beta)) ** 2
    expo = (3 * gamma - 1) / (2 * (gamma - 1))
    phi_p = (
        mach_w1**3
        * np.cos(beta)
        * np.sin(beta) ** 2
        * (1 + (gamma - 1) / 2 * m1_sq) ** (-expo)
    )
    return float(phi_p) if phi_p.ndim == 0 else phi_p


def optimal_beta_tip_for_mach(
    mach_w1: ArrayLike, gamma: float = DEFAULT_GAMMA
) -> NDArray | float:
    """
    Tip blade angle [rad, magnitude] that maximises the flow capacity at a given
    relative Mach number (equivalently minimises :math:`M_{w1}` at given flow),
    the same relation imposed in the network by
    :class:`~adet.losses.compressors.centrifugal.CaseyRushInletFunc`.

    .. math::
        \\cos\\beta = \\frac{\\sqrt{3+\\gamma M^2+2M} - \\sqrt{3+\\gamma M^2-2M}}{2M}
    """
    m = np.asarray(mach_w1, dtype=float)
    first = np.sqrt(3 + gamma * m**2 + 2 * m)
    second = np.sqrt(3 + gamma * m**2 - 2 * m)
    beta = np.arccos((first - second) / (2 * m))
    return float(beta) if beta.ndim == 0 else beta


@lru_cache(maxsize=16)
def _optimal_flow_table(gamma: float) -> tuple[NDArray, NDArray]:
    """M_w1 and the maximum phi' over beta on the branch where it increases with M_w1"""
    mach = np.linspace(0.02, 3.0, 6000)
    phi_p = np.asarray(
        inlet_flow_function(mach, optimal_beta_tip_for_mach(mach, gamma), gamma)
    )
    peak = int(np.argmax(phi_p))
    return mach[: peak + 1], phi_p[: peak + 1]


@dataclass
class CaseyInlet:
    """Optimal inlet of the impeller (ideal gas), see :func:`optimal_inlet`"""

    phi_prime: NDArray | float
    mach_w1: NDArray | float  # Relative Mach at the tip, minimum for the flow
    beta_tip: NDArray | float  # [rad] magnitude, from the meridional direction
    mach_1: NDArray | float  # Absolute Mach at the inlet tip
    d1s_by_d2: NDArray | float  # Tip diameter ratio D_1s / D_2
    hub_by_tip: NDArray | float  # R_1h / R_1s = sqrt(1 - k)
    valid: NDArray | bool  # False if phi' is beyond the choking limit


def optimal_inlet(
    phi_t1: ArrayLike,
    mach_u2: ArrayLike,
    shape_k: ArrayLike = 0.9,
    gamma: float = DEFAULT_GAMMA,
) -> CaseyInlet:
    """
    Inlet tip relative Mach number and blade angle that minimise :math:`M_{w1}`
    for given swallowing capacity, tip Mach number and shape factor, slide 55.

    ``phi' = 4 phi_t1 M_u2^3 / (pi k)`` is computed and the table of the
    maximum flow function over beta is inverted for :math:`M_{w1}`. Points
    with :math:`\\phi'` above the maximum of the table (the choke boundary of
    the chart) are returned as ``nan`` with ``valid=False``.
    """
    phi_t1, mach_u2, shape_k = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (phi_t1, mach_u2, shape_k))
    )
    phi_p = 4 * phi_t1 * mach_u2**3 / (np.pi * shape_k)

    mach_tab, phi_tab = _optimal_flow_table(float(gamma))
    valid = (phi_p <= phi_tab[-1]) & (phi_p > 0)
    mach_w1 = np.where(valid, np.interp(phi_p, phi_tab, mach_tab), np.nan)
    beta = optimal_beta_tip_for_mach(mach_w1, gamma)
    m1 = mach_w1 * np.cos(beta)
    c1_by_ct = (1 + (gamma - 1) / 2 * m1**2) ** -0.5
    d1s_by_d2 = c1_by_ct * mach_w1 * np.sin(beta) / mach_u2
    hub_by_tip = np.sqrt(1 - shape_k)

    def out(x):
        return np.asarray(x).item() if np.ndim(x) == 0 else x

    return CaseyInlet(
        phi_prime=out(phi_p),
        mach_w1=out(mach_w1),
        beta_tip=out(beta),
        mach_1=out(m1),
        d1s_by_d2=out(d1s_by_d2),
        hub_by_tip=out(hub_by_tip),
        valid=out(valid),
    )


def optimal_beta_tip(
    phi_t1: ArrayLike,
    mach_u2: ArrayLike,
    shape_k: ArrayLike = 0.9,
    gamma: float = DEFAULT_GAMMA,
) -> NDArray | float:
    """Optimal tip blade angle [rad, magnitude] of :func:`optimal_inlet`"""
    return optimal_inlet(phi_t1, mach_u2, shape_k, gamma).beta_tip


# ============================================================================
# *** phi_t1 - beta_tt map, slide 18
# ============================================================================
@dataclass
class CaseyRuschMap:
    """
    Fields on the grid. 2D arrays have shape ``(len(beta_tt), len(phi_t1))``, i.e.
    ``plt.contourf(phi_t1, beta_tt, eta_p)`` works directly.
    """

    phi_t1: NDArray
    beta_tt: NDArray
    eta_p: NDArray  # Polytropic total-to-total efficiency
    eta_tt: NDArray  # Isentropic total-to-total efficiency
    mach_u2: NDArray
    mach_w1: NDArray  # Inlet tip relative Mach number (nan if not feasible)
    beta_tip: NDArray  # [rad] optimal tip blade angle magnitude
    d1s_by_d2: NDArray
    valid: NDArray  # Feasible inlet, and mach_w1 <= mach_w1_max if given
    psi: float
    shape_k: float
    gamma: float


def casey_rusch_map(
    phi_t1: ArrayLike,
    beta_tt: ArrayLike,
    psi: float = 0.75,
    shape_k: float = 0.9,
    gamma: float = DEFAULT_GAMMA,
    mach_w1_max: float | None = None,
    n_iter: int = 30,
) -> CaseyRuschMap:
    """
    Efficiency and Mach number maps of the (phi_t1, beta_tt) design chart of
    Casey and Rusch (slide 18; default psi = 0.75, k = 0.9, the values of the chart).

    For each point the tip Mach number follows from the pressure ratio, the
    work coefficient and the efficiency, which in turn depends on :math:`M_{u2}`:
    the pair is solved by fixed point iteration. The inlet is then the optimal one
    (:func:`optimal_inlet`).

    The chart of the lecture is obtained by Rusch and Casey with detailed loss
    models and is slightly different in absolute value (the efficiency drops
    faster at high flow, where the inlet Mach number limits the design). What
    this function reproduces analytically are the trends:
    efficiency peak around phi_t1 = 0.08, decay with pressure ratio through
    :math:`M_{u2}`, :math:`M_{u2}` almost vertical contours growing with
    :math:`\\beta_{tt}`, :math:`M_{w1}` growing with phi_t1, and the choke
    boundary on the right. Compare ``mach_w1`` contours qualitatively.

    Parameters
    ----------
    phi_t1, beta_tt
        1D arrays, the grid axes
    mach_w1_max
        If given, points above this inlet relative Mach number are flagged invalid
    """
    phi_ax = np.atleast_1d(np.asarray(phi_t1, dtype=float))
    beta_ax = np.atleast_1d(np.asarray(beta_tt, dtype=float))
    phi, beta = np.meshgrid(phi_ax, beta_ax)

    eta_p = np.full_like(phi, 0.85)
    for _ in range(n_iter):
        mach_u2 = mach_u2_from_duty(beta, psi, eta_p, gamma)
        eta_new = casey_eta_p(phi, mach_u2)
        eta_p = np.clip(0.5 * eta_p + 0.5 * np.asarray(eta_new), ETA_P_FLOOR, 0.95)
    mach_u2 = np.asarray(mach_u2_from_duty(beta, psi, eta_p, gamma))

    inlet = optimal_inlet(phi, mach_u2, shape_k, gamma)
    valid = np.asarray(inlet.valid, dtype=bool)
    if mach_w1_max is not None:
        with np.errstate(invalid='ignore'):
            valid &= np.asarray(inlet.mach_w1) <= mach_w1_max

    return CaseyRuschMap(
        phi_t1=phi_ax,
        beta_tt=beta_ax,
        eta_p=eta_p,
        eta_tt=np.asarray(polytropic_to_total_efficiency(eta_p, beta, gamma)),
        mach_u2=mach_u2,
        mach_w1=np.asarray(inlet.mach_w1),
        beta_tip=np.asarray(inlet.beta_tip),
        d1s_by_d2=np.asarray(inlet.d1s_by_d2),
        valid=valid,
        psi=psi,
        shape_k=shape_k,
        gamma=gamma,
    )


# ============================================================================
# *** Impeller outlet, slides 57-58
# ============================================================================
def wiesner_slip_factor(beta_blade: ArrayLike, n_blades: ArrayLike) -> NDArray | float:
    """
    Wiesner slip factor, slide 57.

    .. math::
        \\sigma = 1 - \\frac{\\sqrt{\\cos\\beta_{2,bl}}}{N_{bl}^{0.7}}

    ``beta_blade``: blade angle at the outlet from the meridional direction [rad]
    (sign irrelevant); ``n_blades``: number of blades (effective, if splitters).
    """
    beta, n = np.asarray(beta_blade, dtype=float), np.asarray(n_blades, dtype=float)
    sigma = 1 - np.sqrt(np.cos(beta)) / n**0.7
    return float(sigma) if sigma.ndim == 0 else sigma


def impeller_outlet_triangle(
    psi: float,
    alpha2: float,
    n_blades: float,
    slip: Literal['wiesner', 'none'] = 'wiesner',
    n_iter: int = 50,
) -> dict[str, float]:
    """
    Outlet velocity triangle normalised with :math:`U_2` for a given work
    coefficient and absolute flow angle, slides 57-58.

    The actual tangential velocity is :math:`V_{t2} = \\psi U_2` (axial inlet).
    The meridional velocity follows from the flow angle, :math:`V_{m2} = V_{t2}/\\tan\\alpha_2`.
    The blade angle that produces this triangle is found by iteration with the
    slip factor (slide 58: start from beta_2,bl = beta_2, correct with the
    slip, go ahead).

    Returns
    -------
    dict
        ``vt2``, ``vm2``, ``v2``, ``wt2``, ``w2`` (all by U_2), ``phi2``
        (:math:`V_{m2}/U_2`), ``beta2`` (relative flow angle, negative [rad]),
        ``beta2_blade`` (metal angle, negative [rad]), ``slip`` (sigma),
        ``alpha2`` [rad], ``vt2_inf`` (:math:`= \\sigma`-corrected ideal
        tangential velocity)
    """
    vt2 = psi
    vm2 = vt2 / np.tan(alpha2)
    wt2 = vt2 - 1.0
    beta2 = np.arctan2(wt2, vm2)

    beta_bl = beta2
    sigma = 1.0
    for _ in range(n_iter if slip == 'wiesner' else 0):
        sigma = float(wiesner_slip_factor(beta_bl, n_blades))
        # Vt2 = sigma U2 + Vm2 tan(beta_bl)
        beta_new = float(np.arctan((vt2 - sigma) / vm2))
        if abs(beta_new - beta_bl) < 1e-12:
            beta_bl = beta_new
            break
        beta_bl = beta_new
    if slip != 'wiesner':
        beta_bl = beta2

    return {
        'vt2': vt2,
        'vm2': vm2,
        'v2': float(np.hypot(vt2, vm2)),
        'wt2': wt2,
        'w2': float(np.hypot(wt2, vm2)),
        'phi2': vm2,
        'beta2': float(beta2),
        'beta2_blade': float(beta_bl),
        'slip': sigma,
        'alpha2': float(alpha2),
        'vt2_inf': vm2 * float(np.tan(beta_bl)) + 1.0,
    }


# ============================================================================
# *** Vaneless diffuser, slides 44-46 and 60
# ============================================================================
def vaneless_diffuser_ideal_cp(radius_ratio: ArrayLike) -> NDArray | float:
    """
    Pressure recovery of the inviscid incompressible vaneless diffuser of
    constant width, slide 44. The flow angle is constant and :math:`C_p = 1 - (R_2/R_3)^2`.
    """
    rr = np.asarray(radius_ratio, dtype=float)
    cp_ = 1 - 1 / rr**2
    return float(cp_) if cp_.ndim == 0 else cp_


def vaneless_diffuser_ideal_gas(
    mach2: float,
    alpha2: float,
    radius_ratio: ArrayLike,
    gamma: float = DEFAULT_GAMMA,
    width_ratio: ArrayLike = 1.0,
) -> dict[str, NDArray | float]:
    """
    Inviscid compressible vaneless diffuser of an ideal gas, slide 45: mass,
    angular momentum and energy balances (:math:`\\rho_2 V_{m2} R_2 b_2 = \\rho V_m R b`,
    :math:`V_t R = const`, :math:`h_t = const`). The flow angle is not constant
    and the pressure recovery :math:`C_p = (p_3 - p_2)/(p_{t2} - p_2)` differs
    from the incompressible one at equal radius ratio, see :func:`vaneless_diffuser_ideal_cp`.

    Friction (slide 46) is not included here, use the network components
    ``VanelessDiffuser`` / ``StanitzVanelessDiffuser`` for that.

    Parameters
    ----------
    mach2, alpha2
        Absolute Mach number and flow angle [rad] at the impeller outlet
    radius_ratio
        R_3 / R_2, scalar or array
    width_ratio
        b_3 / b_2

    Returns
    -------
    dict
        ``alpha`` [rad], ``mach``, ``cp`` and ``pt_ratio`` (always 1 here), for each
        radius ratio, and ``p_ratio`` = p_3 / p_2
    """
    rr = np.atleast_1d(np.asarray(radius_ratio, dtype=float))
    wr = np.broadcast_to(np.asarray(width_ratio, dtype=float), rr.shape)

    def t_ratio(m):
        return 1 + (gamma - 1) / 2 * m**2

    # Reference: total speed of sound^2 = 1, a2^2 = 1 / t_ratio(M2)
    a2_sq = 1 / t_ratio(mach2)
    v2 = mach2 * np.sqrt(a2_sq)
    vt2 = v2 * np.sin(alpha2)
    vm2 = v2 * np.cos(alpha2)
    rho_ratio = lambda m: t_ratio(m) ** (-1 / (gamma - 1))  # rho / rho_t

    alphas, machs, cps, p_ratios = [], [], [], []
    for r, w in zip(rr, wr):
        vt3 = vt2 / r
        mflux2 = rho_ratio(mach2) * vm2
        lo, hi = 1e-9, np.sqrt(2 / (gamma - 1) - vt3**2) * (1 - 1e-12)

        # Residual of the mass balance in Vm3 (V^2 = Vt^2 + Vm^2, a^2 = 1 - (g-1)/2 V^2)
        def mass(vm3):
            v3_sq = vt3**2 + vm3**2
            m_sq = v3_sq / (1 - (gamma - 1) / 2 * v3_sq)
            return rho_ratio(np.sqrt(m_sq)) * vm3 * r * w - mflux2

        # Subsonic branch: mass is increasing in Vm3 up to the sonic point
        v_sonic = np.sqrt(2 / (gamma + 1))
        hi = np.sqrt(max(v_sonic**2 - vt3**2, 1e-12))
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if mass(mid) > 0:
                hi = mid
            else:
                lo = mid
        vm3 = 0.5 * (lo + hi)
        v3_sq = vt3**2 + vm3**2
        m3 = np.sqrt(v3_sq / (1 - (gamma - 1) / 2 * v3_sq))
        alphas.append(np.arctan2(vt3, vm3))
        machs.append(m3)
        p_ratio = (t_ratio(mach2) / t_ratio(m3)) ** (gamma / (gamma - 1))
        p_ratios.append(p_ratio)
        pt_by_p2 = t_ratio(mach2) ** (gamma / (gamma - 1))
        cps.append((p_ratio - 1) / (pt_by_p2 - 1))

    def out(x):
        x = np.array(x)
        return float(x[0]) if np.ndim(radius_ratio) == 0 else x

    return {
        'alpha': out(alphas),
        'mach': out(machs),
        'cp': out(cps),
        'p_ratio': out(p_ratios),
        'pt_ratio': out(np.ones(rr.shape)),
    }


# ============================================================================
# *** Preliminary design of the stage for an ideal gas
# ============================================================================
@dataclass
class CaseyPreliminaryDesign:
    """Result of :func:`casey_preliminary_design`, SI units, angles in radians"""

    eta_p: float
    eta_tt: float
    mach_u2: float
    mach_w1: float
    beta_tip: float  # magnitude
    u2: float
    d2: float
    omega: float  # [rad/s]
    d1s: float
    d1h: float
    d1s_by_d2: float
    b2: float
    b2_by_d2: float
    psi: float
    phi2: float
    alpha2: float
    beta2: float
    beta2_blade: float
    slip: float
    spec_speed: float
    spec_diameter: float
    delta_ht: float
    pt2: float
    tt2: float
    valid: bool

    def asdict(self) -> dict[str, Any]:
        return asdict(self)


def casey_preliminary_design(
    mass_flow: float,
    p_t1: float,
    t_t1: float,
    beta_tt: float,
    phi_t1: float,
    psi: float,
    shape_k: float,
    alpha2: float,
    n_blades_eff: float,
    gamma: float = DEFAULT_GAMMA,
    gas_constant: float = 287.0,
    slip: Literal['wiesner', 'none'] = 'wiesner',
) -> CaseyPreliminaryDesign:
    """
    One-dimensional design of the impeller of slides 55-58 for an ideal gas.

    The efficiency of the correlation (slide 59) depends on the tip Mach number,
    which depends on the efficiency through the pressure ratio: solved by
    iteration. Then the tip speed, impeller diameter and speed follow from the
    swallowing capacity, the inlet from the optimal tip angle and the outlet
    width from continuity with the outlet static state.

    Specific speed and diameter use the isentropic total-to-total enthalpy
    rise and the inlet total volume flow:
    :math:`\\omega_s = \\Omega \\sqrt{Q}/\\Delta h_{is}^{3/4}`,
    :math:`D_s = D_2 \\Delta h_{is}^{1/4}/\\sqrt{Q}`.
    """
    cp_ = gamma / (gamma - 1) * gas_constant
    a_t1 = np.sqrt(gamma * gas_constant * t_t1)
    rho_t1 = p_t1 / (gas_constant * t_t1)

    eta_p = 0.85
    for _ in range(100):
        mach_u2 = float(mach_u2_from_duty(beta_tt, psi, eta_p, gamma))
        eta_new = float(casey_eta_p(phi_t1, mach_u2))
        if abs(eta_new - eta_p) < 1e-12:
            break
        eta_p = float(np.clip(0.5 * eta_p + 0.5 * eta_new, ETA_P_FLOOR, 0.95))
    eta_p = float(np.clip(eta_new, ETA_P_FLOOR, 0.95))
    mach_u2 = float(mach_u2_from_duty(beta_tt, psi, eta_p, gamma))
    eta_tt = float(polytropic_to_total_efficiency(eta_p, beta_tt, gamma))

    u2 = mach_u2 * a_t1
    d2 = float(np.sqrt(mass_flow / (rho_t1 * phi_t1 * u2)))
    omega = 2 * u2 / d2

    inlet = optimal_inlet(phi_t1, mach_u2, shape_k, gamma)
    d1s = float(inlet.d1s_by_d2) * d2
    d1h = d1s * float(inlet.hub_by_tip)

    tri = impeller_outlet_triangle(psi, alpha2, n_blades_eff, slip)
    delta_ht = psi * u2**2
    tt2 = t_t1 + delta_ht / cp_
    pt2 = p_t1 * beta_tt
    v2 = tri['v2'] * u2
    t2 = tt2 - v2**2 / (2 * cp_)
    p2 = pt2 * (t2 / tt2) ** (gamma / (gamma - 1))
    rho2 = p2 / (gas_constant * t2)
    b2 = mass_flow / (rho2 * tri['vm2'] * u2 * np.pi * d2)

    dh_is = cp_ * t_t1 * (beta_tt ** ((gamma - 1) / gamma) - 1)
    q_t1 = mass_flow / rho_t1

    return CaseyPreliminaryDesign(
        eta_p=eta_p,
        eta_tt=eta_tt,
        mach_u2=mach_u2,
        mach_w1=float(inlet.mach_w1),
        beta_tip=float(inlet.beta_tip),
        u2=float(u2),
        d2=d2,
        omega=float(omega),
        d1s=d1s,
        d1h=d1h,
        d1s_by_d2=float(inlet.d1s_by_d2),
        b2=float(b2),
        b2_by_d2=float(b2 / d2),
        psi=psi,
        phi2=tri['phi2'],
        alpha2=alpha2,
        beta2=tri['beta2'],
        beta2_blade=tri['beta2_blade'],
        slip=tri['slip'],
        spec_speed=float(omega * np.sqrt(q_t1) / dh_is**0.75),
        spec_diameter=float(d2 * dh_is**0.25 / np.sqrt(q_t1)),
        delta_ht=float(delta_ht),
        pt2=float(pt2),
        tt2=float(tt2),
        valid=bool(inlet.valid),
    )


# ============================================================================
# *** Network equations
# ============================================================================
def _log_mean_factor(t0, t1):
    """
    :math:`\\ln(T_1/T_0)/(T_1 - T_0)`, i.e. :math:`\\int dh/T / \\Delta h` of a
    constant-:math:`c_p` compression. Series of the inverse hyperbolic tangent
    in :math:`z = (T_1-T_0)/(T_1+T_0)`, valid at :math:`T_1 = T_0` (no work) where the
    closed form is 0/0, error below 1e-6 for temperature ratios up to 2.5.
    """
    z = (t1 - t0) / (t1 + t0)
    z2 = z * z
    return 2 / (t0 + t1) * (1 + z2 / 3 + z2**2 / 5 + z2**3 / 7 + z2**4 / 9)


class CaseyEfficiencyLoss(LossModel):
    """
    Loss closure from the efficiency correlation of Casey and Rusch (slide 59),
    in place of ``IsentropicLink`` or of the detailed loss models.

    Equations
    ---------
    - ``mach_u2 a_t0 = U``: tip Mach number with the total speed of sound at the
      inlet, :math:`a_t^2 = a^2 + (\\gamma-1)V^2/2` from the static state (exact for an
      ideal gas, a fraction of a percent off for a real gas at the low inlet Mach
      number; avoids a second derivative of the EoS in the Jacobian)
    - ``eta_p = casey_eta_p(phi_t1, mach_u2)``, polytropic efficiency
    - The polytropic efficiency fixes the entropy generation of the compression,
      :math:`ds = (1-\\eta_p)\\,dh_t/T`

      .. math::
          s_1 - s_0 = f_{loss}\\,(1-\\eta_p)\\,(h_{t1} - h_{t0})
          \\frac{\\ln(T_{t1}/T_{t0})}{T_{t1}-T_{t0}}

    The efficiency of the network
    (:class:`~adet.equations.nondimensional.TotalTotalCompressionEfficiency`) then
    equals the one of the correlation. The swallowing capacity :math:`\\phi_{t1}`
    (``n0.ndim.SwallowingCap``) is defined at the inlet node,
    ``SwallowingCapacity(): (0, 1)``.

    Parameters
    ----------
    loss_fraction
        Fraction of the entropy generation of the correlation applied in this row.
        1.0 for an impeller that carries the whole stage loss (the correlation
        is a stage efficiency, impeller + vaneless diffuser). With a lossy
        diffuser downstream choose the share of the impeller, e.g. 0.65, since
        the vaneless diffuser accounts for 30-40% of the loss (slide 46).

    Two-node equation across the impeller, ``CaseyEfficiencyLoss(): (0, 1)``.
    """

    def __init__(self, loss_fraction: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.loss_fraction = loss_fraction

    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        s1: n1.stc.Entropy.Hint,
        a0: n0.stc.SpeedSound.Hint,
        v0: n0.kin.V_mag.Hint,
        cp0: n0.stc.Cp.Hint,
        cv0: n0.stc.Cv.Hint,
        ht0: n0.tot.Enthalpy.Hint,
        ht1: n1.tot.Enthalpy.Hint,
        tt0: n0.tot.Temperature.Hint,
        tt1: n1.tot.Temperature.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        phi0: n0.ndim.SwallowingCap.Hint,
        mach_u2: n1.ndim.MachU2.Hint,
        eta_p: n1.ndim.EtaPoly.Hint,
    ):
        mid = get_midspan_idx(u1)
        # Total speed of sound of the inlet, a_t^2 = a^2 + (gamma - 1) V^2 / 2
        a_t0 = (a0[mid] ** 2 + (cp0[mid] / cv0[mid] - 1) * v0[mid] ** 2 / 2) ** 0.5

        r_mach = mach_u2 * a_t0 - u1[mid]
        r_eta = eta_p - _casey_eta_p_expr(phi0[mid], mach_u2, safe_if_else, safe_max)

        ds = self.loss_fraction * (1 - eta_p) * (ht1 - ht0) * _log_mean_factor(tt0, tt1)
        r_ds = s1 - s0 - ds

        return r_mach, r_eta, r_ds


class ImpellerLossSum(LossModel):
    """
    Closure that adds the detailed enthalpy losses of the impeller: Coppage blade
    loading, Jansen clearance, Jansen skin friction, Coppage recirculation and Daily
    and Nece disk friction (``adet.losses.compressors.centrifugal`` and
    ``adet.losses.shared``).

    .. math::
        s_1 - s_0 = \\frac{\\sum \\Delta h_{loss}}{T_{lm}},\\quad
        T_{lm} = \\frac{T_{t1} - T_{t0}}{\\ln (T_{t1}/T_{t0})}

    All losses are internal, i.e. the total enthalpy rise is the Euler work, as in
    ``examples/nasa_hecc.py``. Incidence, mixing and choking are left out on
    purpose: the design is at zero incidence, mixing needs the wake fraction
    schedule and choking the throat geometry. The matching set of models is
    returned by :func:`casey_row_equations` with ``loss='detailed'``.

    Two-node equation across the impeller.
    """

    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        s1: n1.stc.Entropy.Hint,
        tt0: n0.tot.Temperature.Hint,
        tt1: n1.tot.Temperature.Hint,
        dht_skin1: n1.loss.Dht_skin.Hint,
        dht_loading1: n1.loss.Dht_loading.Hint,
        dht_clearance1: n1.loss.Dht_clearance.Hint,
        dht_recirc1: n1.loss.Dht_recirculation.Hint,
        dht_disk1: n1.loss.Dht_disk.Hint,
    ):
        dht_int = dht_skin1 + dht_loading1 + dht_clearance1 + dht_recirc1 + dht_disk1
        return s1 - s0 - dht_int * _log_mean_factor(tt0, tt1)


class InletMetalAngles(EquationBase):
    """
    Zero incidence at the inlet hub and tip: the metal angles used by the
    hydraulic quantities of the loss models are the inlet relative flow angles.
    """

    def residual(
        self,
        beta_hub0: n0.kin.Beta_hub.Hint,
        beta_tip0: n0.kin.Beta_tip.Hint,
        metal_hub0: n0.geo.MetalAngleHub.Hint,
        metal_tip0: n0.geo.MetalAngleTip.Hint,
    ):
        return metal_hub0 - beta_hub0, metal_tip0 - beta_tip0


class WiesnerSlip(DeviationModel):
    """
    Wiesner slip factor, as in Lecture 8 slide 57.

    .. math::
        \\sigma = 1 - \\frac{\\sqrt{\\cos\\beta_{2,bl}}}{N_{bl}^{0.7}},\\quad
        V_{t2} = V_{t2,\\infty} - (1-\\sigma) U_2

    The number of blades is the effective one (``EffectiveBladeNumber``, splitters
    counted with a weight 0.75). Same conventions as
    :class:`~adet.deviation.BackstromSlip`: the metal angle is negative for
    backsweep, the slip velocity is subtracted from the relative tangential
    velocity of the ideal flow along the blade, :math:`W_{t} = W_m\\tan\\beta_{bl} - (1-\\sigma) U`.

    Not included: Wiesner's correction for radius ratios above the limit
    :math:`\\epsilon_{lim} = \\exp(-8.16\\cos\\beta_{2,bl}/N_{bl})`, nor the
    blade thickness.

    Single-node equation at the impeller outlet, ``WiesnerSlip(): 1``.
    """

    def residual(
        self,
        slip1: n1.oth.SlipFactor.Hint,
        n_bl_eff1: n1.geo.NumBladesEff.Hint,
        metal_ang1: n1.geo.MetalAngle.Hint,
        u1: n1.kin.BladeSpeed.Hint,
        wm1: n1.kin.W_mer.Hint,
        wt1: n1.kin.W_tan.Hint,
    ):
        r1 = slip1 - (1 - np.cos(metal_ang1) ** 0.5 / n_bl_eff1**0.7)
        r2 = wt1 - (wm1 * np.tan(metal_ang1) - u1 * (1 - slip1))
        return r1, r2


class DiffuserPressureRecovery(EquationBase):
    """
    Vaneless diffuser closed with its pressure recovery coefficient, slide 60.

    .. math::
        C_p = \\frac{p_3 - p_2}{p_{t2} - p_2}

    Together with the mass balance, the conservation of angular momentum
    (``ConstantAngMomentum``) and of the total enthalpy (``ConstRelEnthalpy``) the
    diffuser state is determined. The loss follows from the real EoS. Use it in
    an ``Interspace`` (no momentum equation of its own)::

        Interspace(
            'diffuser',
            bound_cond={
                n1.geo.RadiusRatio: 1.5,
                n1.geo.HeightRatio: 1.0,
                n1.ndim.PressRecovery: 0.5,
            },
            extra_equations={
                ConstantAngMomentum(): (0, 1),
                DiffuserPressureRecovery(): (0, 1),
            },
        )

    For the whole radial vaneless diffuser from the radius ratio, see
    :func:`vaneless_diffuser_ideal_cp` and :func:`vaneless_diffuser_ideal_gas`.
    """

    def residual(
        self,
        p0: n0.stc.Pressure.Hint,
        p1: n1.stc.Pressure.Hint,
        pt0: n0.tot.Pressure.Hint,
        cp_rec1: n1.ndim.PressRecovery.Hint,
    ):
        return p1 - p0 - cp_rec1 * (pt0 - p0)


def casey_row_equations(
    loss: Literal['casey', 'detailed', 'isentropic'] = 'casey',
    slip: Literal['wiesner', 'backstrom', 'qiu', 'zero'] = 'wiesner',
    loss_fraction: float = 1.0,
    lax_by_radius: bool = True,
) -> dict[EquationBase, int | tuple[int, ...]]:
    """
    ``extra_equations`` for the impeller ``BladeRow`` of the design of slides 51-58:
    swallowing capacity, work coefficient, shape factor, optimal inlet angle,
    effective blade number, zero incidence, compression efficiency definition,
    plus the chosen slip model and loss closure::

        rotor = BladeRow(
            'rotor', shaft=shaft,
            bound_cond=casey_row_bound_cond(phi_t1=0.064, psi=0.64, ...),
            extra_equations=casey_row_equations('casey', 'wiesner'),
        )

    Parameters
    ----------
    loss
        - ``'casey'``: :class:`CaseyEfficiencyLoss`, the efficiency of the correlation
        - ``'detailed'``: the loss models of :class:`ImpellerLossSum`
        - ``'isentropic'``: no loss (``IsentropicLink``), the first step of a
          robust solution sequence
    slip
        ``'wiesner'`` (slide 57), ``'backstrom'`` and ``'qiu'`` from
        ``adet.deviation`` or ``'zero'`` (no slip, no deviation). The isentropic
        closure uses no slip regardless of this option.
    loss_fraction
        Share of the Casey loss generated in the impeller, see :class:`CaseyEfficiencyLoss`
    lax_by_radius
        Include ``LaxByOutRadius`` (the axial length is a boundary condition, :func:`casey_row_bound_cond`)
    """
    eqs: dict[EquationBase, int | tuple[int, ...]] = {
        SwallowingCapacity(): (0, 1),
        WorkCoefficient(): (0, 1),
        CompressorShapeFactor(): 0,
        CaseyRushInletFunc(): (0, 1),
        EffectiveBladeNumber(): 1,
        ZeroDeviation(): 0,  # Zero incidence
        TotalTotalCompressionEfficiency(): (0, 1),
    }
    if lax_by_radius:
        eqs[LaxByOutRadius()] = 1

    if loss == 'isentropic' or slip == 'zero':
        eqs[ZeroDeviation()] = 1
    elif slip == 'wiesner':
        eqs[WiesnerSlip()] = 1
    elif slip == 'backstrom':
        eqs[BackstromSlip()] = (0, 1)
    elif slip == 'qiu':
        eqs[QiuSlip()] = 1
    else:
        raise ValueError(f'Unknown slip model {slip!r}')

    if loss == 'isentropic':
        eqs[IsentropicLink()] = (0, 1)
    elif loss == 'casey':
        eqs[CaseyEfficiencyLoss(loss_fraction)] = (0, 1)
    elif loss == 'detailed':
        from adet.equations.geometrical import HydraulicQuantities

        eqs.update(
            {
                HydraulicQuantities(): (0, 1),
                InletMetalAngles(): 0,
                BladeLoadingCoppage(): (0, 1),
                ClearanceJansen(): (0, 1),
                SkinFrictionJansen(): (0, 1),
                RecirculationCoppage(): (0, 1),
                DiskFricDailyNece(): (0, 1),
                ImpellerLossSum(): (0, 1),
            }
        )
    else:
        raise ValueError(f'Unknown loss closure {loss!r}')

    return eqs


def casey_row_bound_cond(
    phi_t1: float,
    psi: float,
    shape_k: float,
    alpha2: float,
    p_t2: float,
    n_blades: float = 15,
    n_splitters: float = 15,
    lax_by_r2: float = 0.7,
    thick_by_pitch: float = 0.02,
    tip_clearance: float = 1e-4,
    back_clearance: float = 1e-4,
    roughness: float = 1e-5,
    slip_coeff: float = 5.0,
    loading_coeff: float = 0.75,
    recirc_coeff: float = 0.75,
) -> dict[Any, Any]:
    """
    Boundary conditions of the impeller ``BladeRow`` for the Casey design
    (SI units, angles in rad): swallowing capacity, work coefficient, shape factor,
    outlet flow angle, outlet total pressure (the compression ratio) and blade
    counts, plus the coefficients of the detailed losses and of the Backstrom slip.
    Coefficients that the chosen equations do not use (e.g. the ones of the
    detailed losses with the Casey closure) only produce a warning of the assembler.
    """
    return {
        n0.geo.MeridionalAngle: 0.0,
        n0.geo.ThickByPitch: thick_by_pitch,
        n1.kin.FlowAngleAbs: alpha2,
        n1.geo.MeridionalAngle: np.pi / 2,
        n1.geo.ThickByPitch: thick_by_pitch,
        n1.geo.NumBlades: n_blades,
        n1.geo.NumSplitters: n_splitters,
        # Design parameters
        n0.geo.ShapeCoeff: shape_k,
        n0.ndim.SwallowingCap: phi_t1,
        n1.ndim.WorkCoeff: psi,
        n1.ndim.LaxByOutRadius: lax_by_r2,
        n1.tot.Pressure: p_t2,
        # Losses
        n0.geo.TipClearance: tip_clearance,
        n1.geo.TipClearance: tip_clearance,
        n1.geo.BackClearance: back_clearance,
        n1.geo.AbsRoughness: roughness,
        n1.oth.SlipFactCoeff: slip_coeff,
        n1.oth.BlLoadingCoeff: loading_coeff,
        n1.oth.RecircDiffCoeff: recirc_coeff,
    }
