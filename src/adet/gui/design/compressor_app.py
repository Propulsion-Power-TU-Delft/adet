"""Design-loop GUI of a single centrifugal compressor stage (lecture 8, Casey and Rusch).

The user sets the duty (swallowing capacity ``phi_t1``, work coefficient ``psi``,
pressure ratio ``beta_tt``), the shape factor, the outlet flow angle, the blade count,
the diffuser radius ratio, the inlet total conditions and the fluid; the stage
(impeller + vaneless diffuser, mean line) is re-solved after every change. It is shown on
the ``phi_t1 - beta_tt`` chart of Casey and Rusch (efficiency map with ``M_u2`` and
``M_w1`` contours and a draggable design point), as velocity triangles, the meridional
channel, the loss breakdown and a table of results and warnings.

Run with ``uv run run_design_gui.py compressor`` or
``python -m adet.gui.design.compressor_app``.
"""

import logging
import math
import sys
from dataclasses import replace
from typing import Any, cast

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PyQt6.QtCore import QEvent, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from adet.components.blade_row import RowGeometry
from adet.gui.design.common import (
    COLORS,
    DesignWindow,
    FluidChoice,
    LossBarChart,
    MplCanvas,
    ParamSpec,
    ResultSpec,
    SolveFailed,
    run_app,
)
from adet.gui.design.compressor_backend import (
    PARAMS,
    CompressorBackend,
    CompressorConfig,
    CompressorSnapshot,
    LossModelName,
    SlipName,
    active_params,
)
from adet.gui.views import VelocityTriangleView
from adet.losses.compressors.casey import casey_rusch_map

logger = logging.getLogger(__name__)

# The inlet conditions come from the inlet panel, not from the parameter panel
INLET_PARAMS = ('pt_in', 'tt_in')
# Starting design of the GUI: air, scaled from the NASA HECC compressor (4.3 kg/s,
# 101.35 kPa, 288.16 K, 15 + 15 blades); the Casey slide 53 case is the library default
DEFAULT_INLET = (101353.0, 288.16)  # total pressure [Pa] and temperature [K]
GUI_FLUID = FluidChoice(
    ideal=False, name='Air', backend='HEOS', gamma=1.4, gas_constant=287.0
)
GUI_DEFAULTS: dict[str, float] = {
    'mass_flow': 4.3,
    'beta_tt': 4.0,
    'phi_t1': 0.05,
    'psi': 0.65,
    'n_blades': 15.0,
    'n_splitters': 15.0,
    'tip_clearance': 3e-4,
}
# Build options of the network shown as choices: name, label, choices, tooltip
MODEL_CHOICES: dict[str, tuple[str, tuple[str, ...], str]] = {
    'loss_model': (
        'Loss model',
        ('simple', 'casey'),
        'Fixed efficiencies of the impeller and loss of the diffuser, or the '
        'efficiency correlation of Casey and Rusch (slide 59)',
    ),
    'slip_model': (
        'Slip model',
        ('wiesner', 'backstrom'),
        'Wiesner slip factor (slide 57) or the Backstrom model',
    ),
}
# Chart of Casey and Rusch (slide 18)
CHART_PHI = (0.02, 0.25)
CHART_BETA = (1.5, 7.0)
CHART_POINTS = (70, 60)
STATION_TITLES = (
    'Impeller inlet, tip (0)',
    'Impeller outlet (1)',
    'Diffuser outlet (3)',
)
GROUP_ORDER = ['Duty', 'Model', 'Impeller', 'Diffuser', 'Losses', 'Inlet']


def build_param_specs(
    default_config: CompressorConfig | None = None,
) -> list[ParamSpec]:
    """Parameter specs of the panel: backend parameters plus the build options."""
    config = default_config or CompressorConfig()
    options = {'loss_model': config.loss_model, 'slip_model': config.slip_model}
    by_group: dict[str, list[ParamSpec]] = {g: [] for g in GROUP_ORDER}
    for par in PARAMS.values():
        if par.name in INLET_PARAMS:
            continue
        by_group.setdefault(par.group, []).append(
            ParamSpec(
                par.name,
                par.label,
                unit=par.shown_unit,
                min=par.low,
                max=par.high,
                step=par.step,
                default=GUI_DEFAULTS.get(par.name, par.default),
                tooltip=par.tooltip,
                decimals=par.decimals,
                scale=par.display_scale,
                group=par.group,
            )
        )
    for name, (label, choices, tip) in MODEL_CHOICES.items():
        by_group['Model'].append(
            ParamSpec(
                name,
                label,
                default=choices.index(options[name]),
                choices=choices,
                tooltip=tip,
                group='Model',
            )
        )
    return [spec for group in by_group for spec in by_group[group]]


def results_specs() -> list[ResultSpec]:
    """Rows of the results table (read column by column)."""
    k = 1e-3
    return [
        # Performance
        ResultSpec('eta_tt', 'η tt', '-', '.4f', lo=0.7, tooltip='Total-total'),
        ResultSpec('eta_p', 'η polytropic', '-', '.4f', lo=0.7),
        ResultSpec('eta_impeller', 'η impeller', '-', '.4f'),
        ResultSpec('eta_ts', 'η ts', '-', '.4f'),
        ResultSpec('beta_tt', 'β tt', '-', '.3f'),
        ResultSpec('beta_impeller', 'β impeller', '-', '.3f'),
        ResultSpec('power', 'Power', 'kW', '.4g', scale=k),
        ResultSpec('dht', 'Work', 'kJ/kg', '.4g', scale=k),
        # Speed and size
        ResultSpec('mach_u2', 'M u2', '-', '.3f', hi=1.8, tooltip='U2 / a_t1'),
        ResultSpec('mach_w1_tip', 'M w1,tip', '-', '.3f', hi=1.3),
        ResultSpec('rpm', 'Speed', 'rpm', '.0f'),
        ResultSpec('u2', 'U2', 'm/s', '.1f'),
        ResultSpec('d2', 'D2', 'mm', '.3f', scale=1e3),
        ResultSpec('d1s_by_d2', 'D1s / D2', '-', '.3f'),
        ResultSpec('d1s', 'D1s', 'mm', '.3f', scale=1e3),
        ResultSpec('d1h', 'D1h', 'mm', '.3f', scale=1e3, lo=4e-3),
        ResultSpec('d3', 'D3', 'mm', '.3f', scale=1e3),
        ResultSpec('b2', 'b2', 'mm', '.3f', scale=1e3, lo=1e-3),
        # Angles and flow
        ResultSpec('beta_tip_deg', 'β1,tip', 'deg', '.2f'),
        ResultSpec('beta2_blade_deg', 'β2,blade', 'deg', '.2f'),
        ResultSpec('alpha2_deg', 'α2', 'deg', '.2f', lo=65.0),
        ResultSpec('alpha3_deg', 'α3', 'deg', '.2f'),
        ResultSpec('slip_factor', 'Slip σ', '-', '.4f'),
        ResultSpec('mach_2', 'M2', '-', '.3f'),
        ResultSpec('mach_3', 'M3', '-', '.3f', hi=1.0),
        ResultSpec('cp_diffuser', 'Cp diffuser', '-', '.3f'),
        ResultSpec('spec_speed', 'Ωs', '-', '.3f'),
        ResultSpec('spec_diameter', 'Ds', '-', '.3f'),
        ResultSpec('n_blades_eff', 'Eff. blades', '-', '.2f'),
        ResultSpec('lax', 'Lax', 'mm', '.3f', scale=1e3),
    ]


# === Views
class CaseyChart(MplCanvas):
    """``phi_t1 - beta_tt`` chart of Casey and Rusch (lecture 8, slide 18).

    Colors the polytropic efficiency of the correlation (slide 59) with the optimal
    inlet of slides 55-56, with contours of the tip Mach number ``M_u2`` (dotted) and
    of the inlet relative Mach number ``M_w1`` (solid). The map is the closed form of
    :func:`~adet.losses.compressors.casey.casey_rusch_map` for ideal gas ``gamma``,
    ``psi`` and ``k``. The design point can be dragged (or the chart clicked);
    ``point_moved(phi_t1, beta_tt)`` fires while it moves.
    """

    point_moved = pyqtSignal(float, float)
    released = pyqtSignal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, figsize=(5.5, 4.5))
        self.phi, self.beta = 0.064, 3.65
        self._key: tuple | None = None
        self._artists: list[Any] = []
        self._dragging = False
        self._mappable = ScalarMappable(Normalize(0.6, 0.86), cmap='viridis')
        self._colorbar = self.figure.colorbar(
            self._mappable, ax=self.ax, label='η polytropic (Casey)', pad=0.02
        )
        self._colorbar.ax.tick_params(colors=COLORS['text'])
        self.ax.set_xlim(*CHART_PHI)
        self.ax.set_ylim(*CHART_BETA)
        self.ax.set_xlabel('Swallowing capacity φt1')
        self.ax.set_ylabel('Pressure ratio βtt')
        (self._point,) = self.ax.plot(
            [self.phi],
            [self.beta],
            'o',
            ms=11,
            mfc='white',
            mec=COLORS['accent'],
            mew=2.5,
            zorder=10,
        )
        self._background = None
        self._label = self.ax.annotate(
            '',
            (self.phi, self.beta),
            xytext=(12, 12),
            textcoords='offset points',
            color=COLORS['text'],
            fontsize=9,
            zorder=11,
        )
        self.ax.text(
            0.99,
            0.01,
            'dotted: M u2, solid: M w1',
            transform=self.ax.transAxes,
            ha='right',
            va='bottom',
            fontsize=8,
            color=COLORS['dim'],
        )
        # Point and label are blitted over a cached map: dragging never redraws the map
        self._point.set_animated(True)
        self._label.set_animated(True)
        self.mpl_connect('draw_event', self._on_draw)
        self.mpl_connect('button_press_event', self._on_press)
        self.mpl_connect('motion_notify_event', self._on_motion)
        self.mpl_connect('button_release_event', self._on_release)

    def set_map(self, psi: float, shape_k: float, gamma: float):
        """Recompute the map if its inputs changed."""
        key = (round(psi, 4), round(shape_k, 4), round(gamma, 4))
        if key == self._key:
            return
        self._key = key
        for artist in self._artists:
            try:
                artist.remove()
            except (ValueError, AttributeError, NotImplementedError):
                pass
        self._artists = []
        phi = np.linspace(*CHART_PHI, CHART_POINTS[0])
        beta = np.linspace(*CHART_BETA, CHART_POINTS[1])
        chart = casey_rusch_map(phi, beta, psi=psi, shape_k=shape_k, gamma=gamma)
        eta = np.where(chart.valid, chart.eta_p, np.nan)
        levels = np.linspace(0.6, 0.86, 14)
        filled = self.ax.contourf(
            phi,
            beta,
            np.ma.masked_invalid(eta),
            levels=levels,
            extend='both',
            cmap='viridis',
            norm=Normalize(0.6, 0.86),
            zorder=0,
        )
        mach_u = self.ax.contour(
            phi,
            beta,
            chart.mach_u2,
            levels=np.arange(0.6, 2.2, 0.2),
            colors='white',
            linestyles=':',
            linewidths=0.9,
            zorder=1,
        )
        mach_w = self.ax.contour(
            phi,
            beta,
            np.ma.masked_invalid(chart.mach_w1),
            levels=np.arange(0.6, 1.6, 0.1),
            colors='black',
            linewidths=0.8,
            zorder=1,
        )
        labels = [
            *self.ax.clabel(mach_u, fmt='%.1f', fontsize=7),
            *self.ax.clabel(mach_w, fmt='%.1f', fontsize=7),
        ]
        self._artists = [filled, mach_u, mach_w, *labels]
        self.ax.set_title(f'ψ = {psi:.2f}, k = {shape_k:.2f}, γ = {gamma:.2f}')
        self.redraw()

    def set_design(self, phi: float, beta: float, eta_p: float | None = None):
        self.phi, self.beta = phi, beta
        self._point.set_data([phi], [beta])
        self._label.xy = (phi, beta)
        self._label.set_text(f'η p = {eta_p:.3f}' if eta_p is not None else '')
        if self._background is None:
            self.redraw()
            return
        self.restore_region(self._background)
        self.ax.draw_artist(self._point)
        self.ax.draw_artist(self._label)
        self.blit(self.figure.bbox)

    def _on_draw(self, _event):
        self._background = self.copy_from_bbox(self.figure.bbox)
        self.ax.draw_artist(self._point)
        self.ax.draw_artist(self._label)

    # --- mouse interaction
    def _move_to(self, event):
        if event.xdata is None or event.ydata is None:
            return
        phi = min(max(event.xdata, CHART_PHI[0]), CHART_PHI[1])
        beta = min(max(event.ydata, CHART_BETA[0]), CHART_BETA[1])
        self.point_moved.emit(float(phi), float(beta))

    def _on_press(self, event):
        if event.inaxes is self.ax and event.button == 1:
            self._dragging = True
            self._move_to(event)

    def _on_motion(self, event):
        if self._dragging:
            self._move_to(event)

    def _on_release(self, _event):
        if self._dragging:
            self._dragging = False
            self.released.emit()


class TriangleRow(QWidget):
    """Velocity triangles of the stage side by side with a common scale."""

    def __init__(self):
        super().__init__()
        self.views = [VelocityTriangleView(title) for title in STATION_TITLES]
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        for view in self.views:
            view.group = self.views
            column = QVBoxLayout()
            column.setContentsMargins(0, 0, 0, 0)
            column.addWidget(view.title_label)
            column.addWidget(view, 1)
            layout.addLayout(column, 1)
            view.title_label.setStyleSheet(
                f'font-weight: bold; color: {COLORS["text"]};'
            )

    def update_stations(self, snap: CompressorSnapshot):
        """Inlet tip (relative frame at the tip speed), impeller and diffuser outlets."""
        st = snap.stations
        tip = snap.results['u1_tip']
        triangles = (
            (0.0, st[0]['v_mer'], tip),
            (st[1]['v_tan'], st[1]['v_mer'], st[1]['u']),
            (st[3]['v_tan'], st[3]['v_mer'], 0.0),
        )
        for view, (v_tan, v_mer, speed) in zip(self.views, triangles):
            view.set_velocities(v_tan, v_mer, speed)
        VelocityTriangleView.fit_group(self.views)

    def showEvent(self, event):
        super().showEvent(event)
        VelocityTriangleView.fit_group(self.views)


class MeridionalCanvas(MplCanvas):
    """Meridional channel of the impeller and the vaneless diffuser."""

    COLOR_IMPELLER = '#4c9be8'
    COLOR_DIFFUSER = '#f0a04b'

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, figsize=(5.0, 4.0))

    def draw_snapshot(self, snap: CompressorSnapshot):
        self.clear_axes()
        ax = self.ax
        g = snap.geometry
        impeller = RowGeometry(
            g['r_in'],
            g['r_out'],
            g['height_in'],
            g['height_out'],
            g['mer_angle_in'],
            g['mer_angle_out'],
            g['axial_length'],
        )
        diffuser = RowGeometry(
            g['r_out'],
            g['r_diffuser'],
            g['height_out'],
            g['height_diffuser'],
            g['mer_angle_out'],
            g['mer_angle_out'],
            0.0,
            axial_offset=g['axial_length'],
            force_straight=True,
        )
        impeller.plot_meridional_profile(ax=ax, color=self.COLOR_IMPELLER)
        diffuser.plot_meridional_profile(ax=ax, color=self.COLOR_DIFFUSER)
        lax = g['axial_length']
        ax.text(
            0.5 * lax,
            g['r_out'] + 0.5 * g['height_out'] * 1.05,
            'impeller',
            color=self.COLOR_IMPELLER,
            ha='center',
            va='bottom',
            fontsize=9,
        )
        ax.text(
            lax,
            0.5 * (g['r_out'] + g['r_diffuser']),
            ' diffuser',
            color=self.COLOR_DIFFUSER,
            ha='left',
            va='center',
            fontsize=9,
            rotation=90,
        )
        ax.axhline(0, color=COLORS['dim'], lw=0.8, ls='-.')
        ax.set_aspect('equal', adjustable='datalim')
        ax.set_xlabel('axial [m]')
        ax.set_ylabel('radius [m]')
        ax.set_title('Meridional channel')
        ax.set_ylim(-0.05 * g['r_diffuser'], 1.1 * g['r_diffuser'])
        self.redraw()


# === Window
class CompressorWindow(DesignWindow):
    """Single-stage centrifugal compressor design window."""

    def __init__(
        self, backend: CompressorBackend, default_config: CompressorConfig | None = None
    ):
        config = default_config or backend.config
        super().__init__(
            'ADeT - centrifugal compressor stage (Casey and Rusch)',
            build_param_specs(config),
            fluid=config.fluid,
            inlet=(backend.params['pt_in'], backend.params['tt_in']),
            results=results_specs(),
            result_columns=3,
            size=(1600, 1000),
        )
        self.backend = backend
        self._last_snapshot: CompressorSnapshot | None = None
        # The panel shows the values of the backend
        self.params.set_values(
            {n: v for n, v in backend.params.items() if n in self.params.specs}
        )

        self.chart = CaseyChart()
        self.chart.setMinimumWidth(480)
        self.triangles = TriangleRow()
        self.meridional = MeridionalCanvas()
        self.loss_chart = LossBarChart(xlabel='Share of the work', figsize=(4.0, 2.6))

        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.triangles, 1)
        column.addWidget(self.meridional, 1)
        page = self.add_page('Design', [self.chart, right], stretch=(5, 6))
        page.setSizes([560, 900])
        self.add_page('Losses', [self.loss_chart], stretch=(1,))

        # The tip of V of the impeller outlet can be dragged to change alpha2
        self._alpha2_dragging = False
        view = self.triangles.views[1]
        view.set_absolute(True)
        view.on_angle_dragged = self._on_alpha2_dragged
        # The view has no release signal: watch the mouse release of its viewport
        viewport = view._view.viewport()
        assert viewport is not None
        viewport.installEventFilter(self)
        self.chart.point_moved.connect(self._on_point_moved)
        self.chart.released.connect(self.request_solve)  # full redraw at the end
        self._update_visibility()
        self.request_solve()

    # --- parameters
    def _options(self, values: dict[str, float] | None = None) -> dict[str, str]:
        """Build options chosen in the panel."""
        values = values or self.params.values()
        return {
            name: choices[int(round(values[name]))]
            for name, (_label, choices, _tip) in MODEL_CHOICES.items()
        }

    def _update_visibility(self):
        """Show the parameters that act with the chosen build options."""
        config = replace(self.backend.config, **self._options())  # type: ignore[arg-type]
        active = set(active_params(config))
        for name in PARAMS:
            if name in self.params.specs:
                self.params.set_visible(name, name in active)

    def on_param_changed(self, name: str, value: float):
        if name in MODEL_CHOICES:
            self._update_visibility()

    def _on_alpha2_dragged(self, angle: float):
        alpha2 = min(max(math.degrees(angle), 50.0), 80.0)
        self._alpha2_dragging = True
        snap = self._last_snapshot
        if snap is not None:  # immediate feedback: V keeps its meridional and U
            st = snap.stations[1]
            v_mer = st['v_mer']
            self.triangles.views[1].set_velocities(
                v_mer * math.tan(math.radians(alpha2)), v_mer, st['u']
            )
        self.set_params({'alpha2': alpha2})

    def _on_point_moved(self, phi: float, beta: float):
        self.chart.set_design(phi, beta)  # immediate feedback; the solve follows
        self.set_params({'phi_t1': phi, 'beta_tt': beta})

    def eventFilter(self, obj, event):
        """End of an alpha2 drag: one full solve and redraw."""
        if self._alpha2_dragging and event.type() == QEvent.Type.MouseButtonRelease:
            self._alpha2_dragging = False
            self.request_solve()
        return super().eventFilter(obj, event)

    # --- solving (worker thread)
    def _config_for(self, state: dict[str, Any]) -> CompressorConfig:
        options = self._options(state['params'])
        fluid: FluidChoice = state['fluid']
        return CompressorConfig(
            fluid=fluid,
            loss_model=cast(LossModelName, options['loss_model']),
            slip_model=cast(SlipName, options['slip_model']),
        )

    def solve(self, state: dict[str, Any]) -> CompressorSnapshot:
        backend = self.backend
        config = self._config_for(state)
        pt_in, tt_in = state['inlet']
        values = {
            name: value for name, value in state['params'].items() if name in PARAMS
        }
        values.update({'pt_in': pt_in, 'tt_in': tt_in})
        try:
            if config != backend.config:
                backend.rebuild(config, values)
            backend.set_params(values)
            if not backend.solve():
                raise SolveFailed(
                    'No converged solution for these parameters (the last one is shown)'
                )
        except (RuntimeError, ValueError, ArithmeticError) as error:
            raise SolveFailed(f'The stage could not be designed: {error}') from error
        # Read when the job starts: a release during a light job is followed by a full
        dragging = self.chart._dragging or self._alpha2_dragging
        return backend.snapshot(light=dragging)

    # --- results (GUI thread)
    def on_result(self, result: CompressorSnapshot):
        snap = result
        if not snap.light:
            self._last_snapshot = snap
        res = snap.results
        self.results_table.set_values(
            {k: v for k, v in res.items() if k in self.results_table.specs}
        )
        if snap.light:  # cheap feedback; losses and map follow on release
            self.chart.set_design(self.chart.phi, self.chart.beta, res['eta_p'])
            self.triangles.update_stations(snap)
            self.meridional.draw_snapshot(snap)
            return snap.warnings
        self.chart.set_map(res['psi'], snap.params['k_shape'], res['gamma'])
        self.chart.set_design(snap.params['phi_t1'], res['beta_tt'], res['eta_p'])
        self.triangles.update_stations(snap)
        self.meridional.draw_snapshot(snap)
        loss = snap.loss_breakdown
        self.loss_chart.set_data(
            ['Stage'],
            {name: [frac] for name, frac in loss['fractions'].items()},
            title=f'Lost work / work = {loss["total"] / loss["work"]:.3f}'
            f'  (η tt = {res["eta_tt"]:.3f})',
            xlabel='Share of the work',
            value_format='{:.3f}',
        )
        return snap.warnings


# === Entry points of the launcher
def make_backend() -> CompressorBackend:
    """Build and solve the default stage (slow, run under the splash)."""
    pt_in, tt_in = DEFAULT_INLET
    return CompressorBackend(
        CompressorConfig(fluid=GUI_FLUID),
        params={**GUI_DEFAULTS, 'pt_in': pt_in, 'tt_in': tt_in},
    )


def make_window(backend: CompressorBackend) -> CompressorWindow:
    return CompressorWindow(backend)


def main() -> int:
    return run_app(make_backend, make_window)


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
