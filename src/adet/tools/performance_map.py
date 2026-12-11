"""
Off-design performance maps: sweep the speedlines of a rotor and store every
converged operating point.

    pmap = compute_speedlines(ntw, impeller, {rpm: massflows, ...}, guess=sol_dict)
    line = pmap[rpm]
    line.massflow, line.get(n1.ndim.EtaTT)
    line.evaluate(lambda pt: pt[n1.tot.Pressure] / pt[n0.tot.Pressure])
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from adet.components import BladeRow
from adet.components.network import ComponentNetwork
from adet.solution import solve_root_problem
from adet.variables import KinematicVariables, NodeVariables
from adet.varspec import DEF_NODE, VarSpec

logger = logging.getLogger(__name__)

RPM_TO_RADS = np.pi / 30
INLET_MASSFLOW = NodeVariables(0).oth.TotMassFlow


@dataclass
class OperatingPoint:
    """A converged solution of the network"""

    rpm: float
    massflow: float
    data: dict[VarSpec, NDArray]  # Dimensional, as `sol_to_dict`
    solution: NDArray = field(repr=False)  # Scaled solver vector, to restart from

    def __getitem__(self, spec: VarSpec) -> NDArray:
        return self.data[spec]

    def __contains__(self, spec: VarSpec) -> bool:
        return spec in self.data

    def avg(self, spec: VarSpec) -> float:
        """Spanwise average of a variable"""
        return float(np.average(self.data[spec]))


@dataclass
class Speedline:
    """Points of a constant speed line, sorted by increasing mass flow.
    Failed points are kept as ``None``: the arrays this class returns have
    the length of the requested mass flows, NaN where the solver failed."""

    rpm: float
    massflow: NDArray
    points: list[OperatingPoint | None]

    def __len__(self) -> int:
        return len(self.points)

    def __iter__(self) -> Iterator[OperatingPoint | None]:
        return iter(self.points)

    @property
    def converged(self) -> NDArray:
        """Mask of the converged points"""
        return np.array([pt is not None for pt in self.points], dtype=bool)

    @property
    def num_converged(self) -> int:
        return int(self.converged.sum())

    def evaluate(
        self,
        func: Callable[[OperatingPoint], ArrayLike],
        reduce: Callable[[NDArray], float] | None = np.average,
    ) -> NDArray:
        """Apply ``func`` to every converged point, NaN elsewhere. ``reduce``
        collapses the spanwise values (``None`` keeps them: one row per point)"""
        values = [
            None if pt is None else np.atleast_1d(np.asarray(func(pt), dtype=float))
            for pt in self.points
        ]

        if reduce is not None:
            return np.array([np.nan if v is None else float(reduce(v)) for v in values])

        # One row per point, the failed ones padded to the spanwise length
        span = max((v.size for v in values if v is not None), default=1)
        return np.array([np.full(span, np.nan) if v is None else v for v in values])

    def get(
        self,
        spec: VarSpec,
        reduce: Callable[[NDArray], float] | None = np.average,
    ) -> NDArray:
        """Values of a variable along the speedline (spanwise average by default)"""
        return self.evaluate(lambda pt: pt[spec], reduce)

    def valid(self, values: NDArray) -> tuple[NDArray, NDArray]:
        """Mass flows and values of the converged points only"""
        mask = self.converged
        return self.massflow[mask], np.asarray(values)[mask]


@dataclass
class PerformanceMap:
    """Speedlines of the map, sorted by increasing speed"""

    speedlines: dict[float, Speedline]

    @property
    def speeds(self) -> list[float]:
        return list(self.speedlines)

    def __iter__(self) -> Iterator[Speedline]:
        return iter(self.speedlines.values())

    def __len__(self) -> int:
        return len(self.speedlines)

    def __getitem__(self, rpm: float) -> Speedline:
        """Speedline with the closest speed: tolerant to unit conversions"""
        closest = min(self.speedlines, key=lambda s: abs(s - rpm))
        if not np.isclose(closest, rpm, rtol=1e-3):
            raise KeyError(f'No speedline at {rpm} rpm, available: {self.speeds}')
        return self.speedlines[closest]

    def summary(self) -> str:
        return '\n'.join(
            f'{line.rpm:8.0f} rpm: {line.num_converged}/{len(line)} converged'
            for line in self
        )

    def get(self, spec: VarSpec, reduce=np.average) -> dict[float, NDArray]:
        return {rpm: line.get(spec, reduce) for rpm, line in self.speedlines.items()}

    def evaluate(self, func, reduce=np.average) -> dict[float, NDArray]:
        return {
            rpm: line.evaluate(func, reduce) for rpm, line in self.speedlines.items()
        }

    def to_dataframe(
        self,
        columns: Mapping[str, VarSpec | Callable[[OperatingPoint], ArrayLike]],
        converged_only: bool = True,
    ):
        """Long table, one row per point: ``rpm``, ``massflow`` and the
        spanwise averages of ``columns`` (name -> variable or function)"""
        import pandas as pd

        frames = []
        for line in self:
            table: dict[str, Any] = {
                'rpm': np.full(len(line), line.rpm),
                'massflow': line.massflow,
            }
            for name, col in columns.items():
                table[name] = (
                    line.get(col) if isinstance(col, VarSpec) else line.evaluate(col)
                )
            frame = pd.DataFrame(table)
            frames.append(frame[line.converged] if converged_only else frame)

        return pd.concat(frames, ignore_index=True)


def compute_speedlines(
    network: ComponentNetwork,
    rotor: BladeRow,
    speedlines: Mapping[float, ArrayLike],
    guess: Mapping[VarSpec, ArrayLike] | Sequence[NDArray] | NDArray | None = None,
    *,
    massflow_spec: VarSpec = INLET_MASSFLOW,
    start_massflow: float | None = None,
    start_rpm: float | None = None,
    boundary_conds: Mapping[float, Mapping[VarSpec, ArrayLike]] | None = None,
    accept: Callable[[OperatingPoint], bool] | None = None,
    stop: Callable[[Sequence[OperatingPoint], OperatingPoint], bool] | None = None,
    rootfinder: Any = None,
    verbose: bool = False,
) -> PerformanceMap:
    """
    Sweep the speedlines of ``rotor`` on the built ``network``.

    Each speedline is marched outwards from ``start_massflow``, so that every
    solve starts from a neighbouring converged point. The speedlines are run
    from ``start_rpm`` outwards, each one starting from the closest mass flow
    of the previous one.

    Parameters
    ----------
    network
        The built network, already holding the off-design equations.
    rotor
        The blade row whose shaft speed is swept.
    speedlines
        Speed [rpm] -> mass flows [kg/s] of the speedline.
    guess
        Solution of a nearby point: a ``sol_to_dict`` dictionary or a solver
        vector. Defaults to the guess registry.
    massflow_spec
        The boundary condition swept along each speedline.
    start_massflow
        Mass flow the speedlines start from, typically the design one.
        Defaults to the middle of each speedline.
    start_rpm
        Speed the sweep starts from, defaults to the highest one.
    boundary_conds
        Speed [rpm] -> other boundary conditions changing with the speed.
    accept
        Discards a converged point when it returns ``False`` (spurious roots).
    stop
        Called with the converged points of the speedline so far and a new
        accepted point. When it returns ``True`` the point is discarded and the
        speedline is not marched further on that side of ``start_massflow``
        (e.g. past choke).
    rootfinder
        Defaults to KINSOL.
    verbose
        Print the solver output.
    """
    system = network.system
    _, out_idx = network._get_abs_indices(rotor)
    omega_spec = KinematicVariables(DEF_NODE).Omega.at_node(out_idx)

    bc_keys = list(system.data.boun_cond)
    bc_scales = system.constraints_scaling

    knowns = [np.array(k, dtype=float) for k in system.get_boundary_conds()]

    def set_bc(spec: VarSpec, value: ArrayLike):
        try:
            idx = bc_keys.index(spec)
        except ValueError:
            raise KeyError(f'{spec} is not a boundary condition') from None
        value = np.broadcast_to(np.asarray(value, dtype=float), knowns[idx].shape)
        knowns[idx] = value / bc_scales[idx]

    if rootfinder is None:
        rootfinder = system.make_rootfinder('kinsol')

    if guess is None:
        initial = system.get_guess()
    elif isinstance(guess, Mapping):
        initial = system.get_guess(guess)
    else:
        initial = guess
    initial = np.concatenate(initial) if isinstance(initial, list) else initial

    speeds = sorted(float(s) for s in speedlines)
    start_rpm = max(speeds) if start_rpm is None else start_rpm
    boundary_conds = boundary_conds or {}

    results: dict[float, Speedline] = {}
    previous: list[OperatingPoint] = []  # Converged points of the last speedline

    for rpm in sorted(speeds, key=lambda s: abs(s - start_rpm)):
        massflows = np.sort(np.asarray(speedlines[rpm], dtype=float))

        set_bc(omega_spec, rpm * RPM_TO_RADS)
        for spec, value in _lookup(boundary_conds, rpm).items():
            set_bc(spec, value)

        anchor = np.median(massflows) if start_massflow is None else start_massflow
        order = np.argsort(np.abs(massflows - anchor))

        points: list[OperatingPoint | None] = [None] * len(massflows)
        current: list[OperatingPoint] = []
        mf_low, mf_high = -np.inf, np.inf  # Mass flows where the line was stopped
        for i in order:
            mf = massflows[i]
            if not mf_low < mf < mf_high:
                continue
            set_bc(massflow_spec, mf)

            seeds = current or previous
            x0 = (
                min(seeds, key=lambda pt: abs(pt.massflow - mf)).solution
                if seeds
                else initial
            )

            try:
                sol = solve_root_problem(
                    rootfinder, x0, knowns, suppress_output=not verbose
                )
                point = OperatingPoint(rpm, mf, system.sol_to_dict(sol), sol.copy())
                if accept is not None and not accept(point):
                    raise RuntimeError('Point rejected')
            except Exception as err:
                logger.warning(f'No solution at {mf:.3f} kg/s, {rpm:.0f} rpm')
                logger.debug(err)
                continue

            if stop is not None and stop(current, point):
                logger.info(f'Speedline {rpm:.0f} rpm stopped at {mf:.3f} kg/s')
                if mf >= anchor:
                    mf_high = mf
                else:
                    mf_low = mf
                continue

            points[i] = point
            current.append(point)

        previous = current or previous
        results[rpm] = Speedline(rpm, massflows, points)
        logger.info(
            f'Speedline {rpm:.0f} rpm: {len(current)}/{len(massflows)} converged'
        )

    return PerformanceMap(dict(sorted(results.items())))


def _lookup(table: Mapping[float, Any], rpm: float) -> Mapping:
    for key, value in table.items():
        if np.isclose(key, rpm, rtol=1e-6):
            return value
    return {}


# +++ Plotting


def plot_speedlines(
    ax,
    pmap: PerformanceMap,
    func: VarSpec | Callable[[OperatingPoint], ArrayLike],
    experimental: Mapping[float, tuple[ArrayLike, ArrayLike]] | None = None,
    label: Callable[[float], str] = lambda rpm: f'{rpm:.0f} rpm',
    cfd: Mapping[float, tuple[ArrayLike, ArrayLike]] | None = None,
    colors: Mapping[float, Any] | None = None,
    **line_kw,
):
    """One line per speed of ``func`` (a variable or a function of the point)
    against the mass flow, with the experimental ``rpm -> (massflows, values)``
    as hollow markers of the same color, and the ``cfd`` ones, given in the
    same form, as filled triangles. ``colors`` maps each speed [rpm] to its
    color, defaulting to the axes color cycle"""
    line_kw = {'linewidth': 2, **line_kw}
    for line in pmap:
        values = line.get(func) if isinstance(func, VarSpec) else line.evaluate(func)
        color = _lookup(colors or {}, line.rpm)
        color_kw = {} if isinstance(color, Mapping) else {'color': color}
        (artist,) = ax.plot(
            line.massflow, values, label=label(line.rpm), **color_kw, **line_kw
        )

        for data, tag, marker_kw in (
            (experimental, 'exp.', {'marker': 's', 'markerfacecolor': 'none'}),
            (cfd, 'CFD', {'marker': '^', 'markeredgecolor': 'k'}),
        ):
            if not data:
                continue
            ref_rpm = min(data, key=lambda s: abs(s - line.rpm))
            if not np.isclose(ref_rpm, line.rpm, rtol=1e-3):
                continue
            ax.plot(
                *data[ref_rpm],
                label=f'{label(ref_rpm)} ({tag})',
                linestyle='none',
                markersize=8,
                color=artist.get_color(),
                **marker_kw,
            )


def plot_loss_breakdown(
    ax,
    line: Speedline,
    losses: Mapping[VarSpec, str],
    scale: float = 1e-3,
    cmap: str = 'tab20',
    colors: Sequence[Any] | None = None,
    **stack_kw,
):
    """Stacked losses (variable or function of the point -> label) along a
    speedline, in kJ/kg by default. ``colors``, one per loss in the order of
    ``losses``, overrides ``cmap``"""
    import matplotlib.pyplot as plt

    mask = line.converged
    if colors is None:
        colors = plt.get_cmap(cmap)(np.linspace(0, 1, len(losses)))
    elif len(colors) != len(losses):
        raise ValueError(f'{len(colors)} colors for {len(losses)} losses')
    stack_kw = {'alpha': 0.95, **stack_kw}
    ax.stackplot(
        line.massflow[mask],
        *(
            (line.get(spec) if isinstance(spec, VarSpec) else line.evaluate(spec))[mask]
            * scale
            for spec in losses
        ),
        labels=list(losses.values()),
        colors=colors,
        **stack_kw,
    )
