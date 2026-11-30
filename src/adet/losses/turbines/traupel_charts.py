"""Digitized charts of the Traupel axial-turbine loss model.

The charts come from the TU Delft lecture ``pdfs/Lecture 5 - Axial Turbines.pdf`` (slides 88-92, i.e. PDF
pages 87-91). They were digitized at 300 dpi (grid-rectified calibration, curve tracing, overlay check) and are
stored as CSV files with documented headers in ``data/traupel``. This module turns them into smooth,
differentiable CasADi functions (clamped flat outside the chart range) plus plain numpy evaluation.

Angle convention (Traupel / chart level)
----------------------------------------
Angles are in **degrees** and measured from the cascade front (the circumferential/tangential direction), not
from the axial direction. ``alpha0, alpha1`` are the stator inlet/outlet flow angles and ``beta1, beta2`` the rotor
inlet/outlet relative flow angles; a purely axial inlet is ``alpha0 = 90``. The flow deflection is
``delta_alpha = 180 - alpha0 - alpha1`` (see the sketch of the secondary-loss chart). Charts are drawn for the
stator names and apply to a rotor with ``alpha0 -> beta1``, ``alpha1 -> beta2``, ``c -> w``.

What each chart means in Traupel's method
-----------------------------------------
``zeta_2D = zeta_p0 * chi_Re * chi_M + zeta_TE + zeta_SW``
    ``zeta_p0(alpha_in, alpha_out)`` is the basic profile loss coefficient at zero incidence (slide 88, left):
    a function of the inlet and outlet flow angles, i.e. of the deflection. ``chi_Re`` (slide 89, left) corrects it for
    Reynolds number and surface roughness; ``chi_M`` (slide 89, right) for the exit Mach number, with curve *a*
    (solid) and curve *b* (dashed); the lecture does not say what distinguishes the two curves (interpretation left
    to the user: ``variant`` 0 / 1 selects them).
``eps_te(alpha_in, alpha_out)`` (slide 88, right, ordinate only labelled epsilon)
    Trailing-edge loss factor. The lecture gives no formula tying it to ``zeta_TE`` (presumably to be combined with the
    relative trailing-edge thickness ``Delta_a`` sketched in the inset); the charts only provide the number.
``f_sec(delta_alpha, vel_ratio)`` (slide 90)
    The flow-turning factor ``F`` of ``zeta_3D = zeta_2D / zeta_2D0 * F * (s/h) + zeta_ANS``; its argument is the deflection
    ``delta_alpha`` and the velocity ratio ``c0/c1`` (stator) or ``w1/w2`` (rotor).
``f_z(flare_angle)`` (slide 91)
    End-wall flare factor in ``zeta_eps = dh/h * (zeta_2D + zeta_3D) * F_z``; design rule ``eps < 30 deg``.
``c_by_t_opt(alpha_in, alpha_out)`` (slide 92)
    Traupel loading criterion: optimum solidity ``(c/t)_opt`` (chord over pitch; the chart ordinate is labelled
    ``(s/t)_opt`` with ``s`` the chord and ``t`` the pitch in the inset). The three circle-started curves that merge in a
    bundle near alpha_in = 40 deg were assigned to alpha_out = 15, 20, 25 by circle order (interpretation). The dashed
    straight lines in the lower right of the chart are not digitized.

Book charts (Traupel, Thermische Turbomaschinen, section 8.4): ``zeta_h`` (trailing-edge base-pressure nomogram, Abb. 8.4.5) and
``k_delta`` (tip-clearance factor, Abb. 8.4.16). NOTE: ``eps_te`` is Traupel's mean glide ratio (Gleitzahl), not a TE loss.
Charts that could not be taken from the lecture: there is no chart or formula for ``zeta_TE``, ``zeta_SW`` (trailing-edge
shock loss) and ``zeta_ANS`` (annulus loss) in the lecture; these have to be modelled elsewhere.

Public API
----------
``CHART_NAMES``
    tuple with the chart names.
``chart(name, **opts)``
    CasADi ``Function`` (differentiable, MX) with named inputs/outputs; ``method`` option ``'bspline'`` (default, C2) or
    ``'linear'``. Inputs are clamped to the digitized chart range (flat extrapolation).
``evaluate(name, *args)``
    Same data evaluated with numpy (scalar or array broadcasting).
``in_domain(name, *args)``
    True where the arguments lie inside the range actually printed in the chart.
``chart_series(name)``
    Raw digitized curves (for plotting): ``{curve_parameter: (x, y)}``.
``CHART_DOC``
    Per chart: input order, units, source page and validity range.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

import casadi as cs
import numpy as np
from numpy.typing import NDArray

CHART_NAMES = (
    'zeta_p0',
    'eps_te',
    'chi_re',
    'chi_m',
    'f_sec',
    'f_z',
    'c_by_t_opt',
    'zeta_h',
    'k_delta',
)

DATA_FOLDER = Path(__file__).resolve().parents[4] / 'data' / 'traupel'

# ---------------------------------------------------------------------------------------------------------
# documentation
# ---------------------------------------------------------------------------------------------------------
CHART_DOC: dict[str, str] = {
    'zeta_p0': (
        'zeta_p0(alpha_in_deg, alpha_out_deg) -> zeta_p0 [-]. Basic profile loss coefficient at zero incidence. '
        'Source: lecture 5, slide 88 (PDF p.87), left chart. alpha_in = alpha0 (stator) / beta1 (rotor), alpha_out = '
        'alpha1 / beta2, degrees from the cascade front. Printed curves: alpha_out = 10,15,20,25,30,35,45 deg; '
        'alpha_in 20..155 deg with a curve-dependent lower limit (see in_domain). Flat clamped outside.'
    ),
    'eps_te': (
        'eps_te(alpha_in_deg, alpha_out_deg) -> eps [-]. Trailing-edge chart (right chart, ordinate only labelled epsilon, '
        '0.004..0.018). Source: lecture 5, slide 88 (PDF p.87). Printed curves: alpha_out = 15,20,25,30,35,45 deg, '
        'alpha_in 20..155 deg. No formula in the lecture links it to zeta_TE.'
    ),
    'chi_re': (
        'chi_re(re, roughness_by_chord_x1e3) -> chi_Re [-]. Reynolds/roughness correction of zeta_p0. Source: lecture 5, '
        'slide 89 (PDF p.88), left chart. re = Reynolds number (1e4..1e7, flat clamped), roughness_by_chord_x1e3 = '
        '1000 * eps/l (roughness over chord) printed for 0.02..5.0 (smaller values blend towards the hydraulically smooth curve, which is placed at 0.005 and is the lower clamp). '
        'Interpolated in log10(Re), log10(eps/l).'
    ),
    'chi_m': (
        'chi_m(mach_out, variant) -> chi_M [-]. Mach number correction of zeta_p0. Source: lecture 5, slide 89 (PDF p.88), '
        'right chart. mach_out = exit Mach number M1 (0.6..1.6; curve a to ~1.57, curve b to 1.4, clamped flat), '
        'variant 0 = curve a (solid), 1 = curve b (dashed); values in between blend linearly.'
    ),
    'f_sec': (
        'f_sec(delta_alpha_deg, vel_ratio) -> F [-]. Secondary-loss flow-turning factor. Source: lecture 5, slide 90 '
        '(PDF p.89). delta_alpha = flow deflection 180 - alpha0 - alpha1 (deg, 0..140), vel_ratio = c0/c1 (stator) or w1/w2 '
        '(rotor), curves 0.2..1.0. Flat clamped outside.'
    ),
    'f_z': (
        'f_z(flare_angle_deg) -> F_z [-]. End-wall flare factor, zeta_eps = dh/h (zeta_2D + zeta_3D) F_z. Source: '
        'lecture 5, slide 91 (PDF p.90). flare angle 0..50 deg (design rule < 30 deg). Flat clamped outside.'
    ),
    'c_by_t_opt': (
        'c_by_t_opt(alpha_in_deg, alpha_out_deg) -> (c/t)_opt [-]. Traupel optimum solidity (chord over pitch). Source: '
        'lecture 5, slide 92 (PDF p.91). Printed curves alpha_out = 10,15,20,25,30,35,45 deg over alpha_in 15..165 deg (10 deg curve 62..132). '
        'Flat clamped outside.'
    ),
    'zeta_h': (
        'zeta_h(x) -> Y [-]. Trailing-edge base-pressure nomogram curve of Traupel (book Abb. 8.4.5, top left), '
        'x = Delta_a / (chi_M chi_R zeta_p0), 0..10; zeta_h = 0.28 Delta_a Y. Source: Traupel, Thermische '
        'Turbomaschinen, p. 407. Flat clamped above 9.9.'
    ),
    'k_delta': (
        'k_delta(sin_out, x_clear, load) -> K_delta [-]. Tip-clearance factor for free-ending blades (book '
        'Abb. 8.4.16). sin_out = sin of the outlet angle from the circumferential direction (0.30..0.50), x_clear = '
        'delta/s - 0.002 (0.01..0.06), load = Delta c_u / c_m (1..4). Curves extended linearly over the load axis '
        '(K_delta >= 0.5), clamped in sin_out and x_clear. Source: Traupel, Thermische Turbomaschinen, p. 417.'
    ),
}

_ARGS = {
    'zeta_p0': ('alpha_in_deg', 'alpha_out_deg'),
    'eps_te': ('alpha_in_deg', 'alpha_out_deg'),
    'chi_re': ('re', 'roughness_by_chord_x1e3'),
    'chi_m': ('mach_out', 'variant'),
    'f_sec': ('delta_alpha_deg', 'vel_ratio'),
    'f_z': ('flare_angle_deg',),
    'c_by_t_opt': ('alpha_in_deg', 'alpha_out_deg'),
    'zeta_h': ('x',),
    'k_delta': ('sin_out', 'x_clear', 'load'),
}


# ---------------------------------------------------------------------------------------------------------
# data access
# ---------------------------------------------------------------------------------------------------------
def _read_csv(fname: str) -> NDArray:
    """Read a data CSV (``#`` comment lines, one header row)."""
    rows = []
    header_seen = False
    for line in (DATA_FOLDER / fname).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if not header_seen:
            header_seen = True
            continue
        rows.append([float(v) for v in line.split(',')])
    return np.array(rows)


def _split_series(data: NDArray) -> dict[float, tuple[NDArray, NDArray]]:
    """Columns (series, x, y) -> {series: (x, y)} sorted by series and x."""
    out: dict[float, tuple[NDArray, NDArray]] = {}
    for s in np.unique(data[:, 0]):
        sel = data[data[:, 0] == s]
        sel = sel[np.argsort(sel[:, 1])]
        out[float(s)] = (sel[:, 1], sel[:, 2])
    return out


_SERIES_FILE = {
    'zeta_p0': 'zeta_p0.csv',
    'eps_te': 'eps_te.csv',
    'f_sec': 'f_sec.csv',
    'c_by_t_opt': 'c_by_t_opt.csv',
    'chi_m': 'chi_m.csv',
    'chi_re': 'chi_re.csv',
}


@lru_cache(maxsize=None)
def _series(name: str) -> dict[float, tuple[NDArray, NDArray]]:
    return _split_series(_read_csv(_SERIES_FILE[name]))


def chart_series(
    name: str,
) -> dict[float | tuple[float, float], tuple[NDArray, NDArray]]:
    """Raw digitized curves ``{curve_parameter: (x, y)}`` of a chart (copy)."""
    _check(name)
    if name in ('f_z', 'zeta_h'):
        d = _read_csv(f'{name}.csv')
        return {0.0: (d[:, 0], d[:, 1])}
    if name == 'k_delta':
        d = _read_csv('k_delta.csv')
        return {
            (float(a), float(b)): (d[sel, 2], d[sel, 3])
            for a, b in {(r[0], r[1]) for r in d}
            for sel in [(d[:, 0] == a) & (d[:, 1] == b)]
        }
    return {k: (x.copy(), y.copy()) for k, (x, y) in _series(name).items()}


def _check(name: str) -> None:
    if name not in CHART_NAMES:
        raise KeyError(f'Unknown Traupel chart {name!r}; choose one of {CHART_NAMES}')


# ---------------------------------------------------------------------------------------------------------
# tables on regular grids
# ---------------------------------------------------------------------------------------------------------
GRID_STEP = 2.5  # [deg]
SMOOTH_ROUGHNESS = (
    0.005  # roughness_by_chord_x1e3 assigned to the hydraulically smooth curve
)


def _table_2d(
    name: str, step: float = GRID_STEP, param_step: float = 1.0
) -> tuple[NDArray, NDArray, NDArray]:
    """Grid ``x`` (regular), ``y`` = curve parameters, values[nx, ny] with flat extension of each curve."""
    ser = _series(name)
    keys = np.array(sorted(ser))
    lo = min(x[0] for x, _ in ser.values())
    hi = max(x[-1] for x, _ in ser.values())
    xg = np.arange(np.floor(lo / step) * step, np.ceil(hi / step) * step + 1e-9, step)
    vals = np.column_stack([np.interp(xg, ser[k][0], ser[k][1]) for k in keys])
    keys, vals = _densify(keys, vals, param_step)
    return xg, keys, vals


def _pchip_axis1(x: NDArray, v: NDArray, xn: NDArray) -> NDArray:
    """Monotone cubic (Fritsch-Carlson) interpolation of ``v[:, j]`` given at ``x[j]`` onto ``xn`` along axis 1."""
    h = np.diff(x)
    d = np.diff(v, axis=1) / h
    n = len(x)
    m = np.zeros_like(v)
    for j in range(1, n - 1):
        same = d[:, j - 1] * d[:, j] > 0
        w1 = 2 * h[j] + h[j - 1]
        w2 = h[j] + 2 * h[j - 1]
        with np.errstate(divide='ignore', invalid='ignore'):
            hm = (w1 + w2) / (w1 / d[:, j - 1] + w2 / d[:, j])
        m[:, j] = np.where(same, hm, 0.0)
    for j, (hh0, hh1, d0, d1) in (
        (0, (h[0], h[1], d[:, 0], d[:, 1])),
        (n - 1, (h[-1], h[-2], d[:, -1], d[:, -2])),
    ):
        e = ((2 * hh0 + hh1) * d0 - hh0 * d1) / (hh0 + hh1)
        e = np.where(np.sign(e) != np.sign(d0), 0.0, e)
        e = np.where(
            (np.sign(d0) != np.sign(d1)) & (np.abs(e) > 3 * np.abs(d0)), 3 * d0, e
        )
        m[:, j] = e
    idx = np.clip(np.searchsorted(x, xn) - 1, 0, n - 2)
    t = (xn - x[idx]) / h[idx]
    t = t[None, :]
    h0 = 2 * t**3 - 3 * t**2 + 1
    h1 = t**3 - 2 * t**2 + t
    h2 = -2 * t**3 + 3 * t**2
    h3 = t**3 - t**2
    return (
        h0 * v[:, idx]
        + h1 * (h[idx] * m[:, idx])
        + h2 * v[:, idx + 1]
        + h3 * (h[idx] * m[:, idx + 1])
    )


def _densify(keys: NDArray, vals: NDArray, step: float) -> tuple[NDArray, NDArray]:
    """Resample the curve-parameter axis of vals[nx, ny] on a fine regular grid (monotone cubic)."""
    kn = np.arange(keys[0], keys[-1] + 1e-9, step)
    return kn, _pchip_axis1(keys, vals, kn)


def _domain_limits(name: str) -> tuple[NDArray, NDArray, NDArray]:
    ser = _series(name)
    keys = np.array(sorted(ser))
    return (
        keys,
        np.array([ser[k][0][0] for k in keys]),
        np.array([ser[k][0][-1] for k in keys]),
    )


def _interpolant(
    name: str, axes: list[NDArray], values: NDArray, method: str
) -> cs.Function:
    """CasADi interpolant of values[nx, ny, ...] on ``axes`` (first axis varies fastest)."""
    return cs.interpolant(
        name, method, [list(map(float, a)) for a in axes], values.ravel('F').tolist()
    )


def _clamp(x, lo: float, hi: float):
    return cs.fmin(cs.fmax(x, lo), hi)


@lru_cache(maxsize=None)
def _build(name: str, method: str) -> cs.Function:
    names = _ARGS[name]
    syms = [cs.MX.sym(n) for n in names]
    if name in ('zeta_p0', 'eps_te', 'c_by_t_opt', 'f_sec'):
        xg, keys, vals = _table_2d(name, param_step=0.05 if name == 'f_sec' else 1.0)
        itp = _interpolant(name, [xg, keys], vals, method)
        out = itp(
            cs.vertcat(
                _clamp(syms[0], xg[0], xg[-1]), _clamp(syms[1], keys[0], keys[-1])
            )
        )
    elif name == 'chi_re':
        ser = _series('chi_re')
        keys = np.array(sorted(ser))
        lre = np.arange(4.0, 7.0 + 1e-9, 0.05)
        vals = np.column_stack(
            [np.interp(lre, np.log10(ser[k][0]), ser[k][1]) for k in keys]
        )
        lrough = np.log10(np.where(keys > 0, keys, SMOOTH_ROUGHNESS))
        lrough, vals = _densify(lrough, vals, 0.05)
        itp = _interpolant('chi_re', [lre, lrough], vals, method)
        out = itp(
            cs.vertcat(
                _clamp(cs.log10(cs.fmax(syms[0], 1.0)), lre[0], lre[-1]),
                _clamp(cs.log10(cs.fmax(syms[1], 1e-9)), lrough[0], lrough[-1]),
            )
        )
    elif name == 'chi_m':
        ser = _series('chi_m')
        mg = np.arange(0.6, 1.6 + 1e-9, 0.02)
        va = np.interp(mg, *ser[0.0])
        vb = np.interp(mg, *ser[1.0])
        ia = _interpolant('chi_m_a', [mg], va, method)
        ib = _interpolant('chi_m_b', [mg], vb, method)
        m = _clamp(syms[0], mg[0], mg[-1])
        v = _clamp(syms[1], 0.0, 1.0)
        out = (1 - v) * ia(m) + v * ib(m)
    elif name == 'f_z':
        d = _read_csv('f_z.csv')
        fg = np.arange(0.0, d[-1, 0] + 1e-9, 1.0)
        itp = _interpolant('f_z', [fg], np.interp(fg, d[:, 0], d[:, 1]), method)
        out = itp(_clamp(syms[0], fg[0], fg[-1]))
    elif name == 'zeta_h':
        d = _read_csv('zeta_h.csv')
        xg = np.arange(0.0, d[-1, 0] + 1e-9, 0.1)
        itp = _interpolant('zeta_h', [xg], np.interp(xg, d[:, 0], d[:, 1]), method)
        out = itp(_clamp(syms[0], xg[0], xg[-1]))
    elif name == 'k_delta':
        axes, vals = _k_delta_table()
        itp = _interpolant('k_delta', list(axes), vals, method)
        out = itp(
            cs.vertcat(*[_clamp(s, a[0], a[-1]) for s, a in zip(syms[::-1], axes)])
        )
    else:  # pragma: no cover
        raise KeyError(name)
    if name == 'c_by_t_opt':
        out = cs.fmax(out, 0.0)  # cubic spline can undershoot on the steep tails
    return cs.Function(f'traupel_{name}', syms, [out], list(names), [name])


def _k_delta_table() -> tuple[tuple[NDArray, NDArray, NDArray], NDArray]:
    """K_delta on a (load, x_clear, sin_out) grid: linear in load per curve, extended linearly."""
    d = _read_csv('k_delta.csv')
    sins = np.unique(d[:, 0])
    xcl = np.unique(d[:, 1])
    load = np.arange(0.5, 4.5 + 1e-9, 0.25)
    vals = np.zeros((len(load), len(xcl), len(sins)))
    for k, sn in enumerate(sins):
        for j, xc in enumerate(xcl):
            sel = (d[:, 0] == sn) & (d[:, 1] == xc)
            lx, ky = d[sel, 2], d[sel, 3]
            inner = np.interp(load, lx, ky)
            lo = ky[0] + (load - lx[0]) * (ky[1] - ky[0]) / (lx[1] - lx[0])
            hi = ky[-1] + (load - lx[-1]) * (ky[-1] - ky[-2]) / (lx[-1] - lx[-2])
            v = np.where(load < lx[0], lo, np.where(load > lx[-1], hi, inner))
            vals[:, j, k] = np.maximum(v, 0.5)
    return (load, xcl, sins), vals


def chart(name: str, **opts) -> cs.Function:
    """Differentiable CasADi function of a Traupel chart (angles in degrees, flat clamped outside the chart).

    Options: ``method='bspline'`` (default, cubic, smooth) or ``'linear'``.
    """
    _check(name)
    method = opts.pop('method', 'bspline')
    if opts:
        raise TypeError(f'Unknown chart options {sorted(opts)}')
    return _build(name, method)


def evaluate(name: str, *args, **opts) -> float | NDArray:
    """Numpy evaluation of a chart (scalars or broadcastable arrays), same data as ``chart``."""
    func = chart(name, **opts)
    if len(args) != func.n_in():
        raise TypeError(
            f'{name} expects {func.n_in()} arguments {_ARGS[name]}, got {len(args)}'
        )
    arrs = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in args])
    shape = arrs[0].shape
    flat = [a.reshape(1, -1) for a in arrs]
    res = np.array(func.map(flat[0].shape[1])(*flat)).reshape(shape)
    return float(res) if shape == () else res


def in_domain(name: str, *args) -> bool | NDArray:
    """True where the arguments lie inside the printed range of the chart."""
    _check(name)
    arrs = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in args])
    checks: dict[str, Callable] = {
        'zeta_p0': lambda a, b: _in_dom2('zeta_p0', a, b),
        'eps_te': lambda a, b: _in_dom2('eps_te', a, b),
        'c_by_t_opt': lambda a, b: _in_dom2('c_by_t_opt', a, b),
        'chi_re': lambda re, r: (re >= 1e4) & (re <= 1e7) & (r >= 0.02) & (r <= 5.0),
        'chi_m': lambda m, v: (m >= 0.6) & (m <= 1.6) & (v >= 0) & (v <= 1),
        'f_sec': lambda d, r: (d >= 0) & (d <= 140) & (r >= 0.2) & (r <= 1.0),
        'f_z': lambda e: (e >= 0) & (e <= 50),
        'zeta_h': lambda x: (x >= 1.0) & (x <= 9.9),
        'k_delta': lambda sn, xc, ld: (sn >= 0.3)
        & (sn <= 0.5)
        & (xc >= 0.01)
        & (xc <= 0.06)
        & (ld >= 1.0)
        & (ld <= 4.0),
    }
    res = checks[name](*arrs)
    return bool(res) if np.ndim(res) == 0 else res


def _in_dom2(name: str, a_in, a_out):
    keys, lo, hi = _domain_limits(name)
    in_range = (a_out >= keys[0]) & (a_out <= keys[-1])
    # limits interpolated over the curve parameter
    lo_i = np.interp(a_out, keys, lo)
    hi_i = np.interp(a_out, keys, hi)
    return in_range & (a_in >= lo_i) & (a_in <= hi_i)
