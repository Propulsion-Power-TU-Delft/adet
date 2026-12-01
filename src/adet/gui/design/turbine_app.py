"""Design-loop GUI of a single axial turbine stage (lecture 5).

The user sets the duty coefficients (flow coefficient ``phi``, work coefficient ``psi``
and reaction ``R``), the inlet total conditions, the fluid and a few geometric
parameters; the stage (stator + rotor, mean line) is re-solved after every change and
shown as velocity triangles, a Smith chart with a draggable design point, the meridional
channel with the camber lines, the loss breakdown and a table of results and warnings.

Run with ``uv run run_design_gui.py turbine`` or ``python -m adet.gui.design.turbine_app``.
"""

import hashlib
import logging
import math
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from adet.components.blade_row import RowGeometry
from adet.gui.design.common import (
    COLORS,
    SERIES_COLORS,
    DesignWindow,
    FluidChoice,
    LossBarChart,
    MplCanvas,
    ParamSpec,
    ResultSpec,
    SolveFailed,
    run_app,
    style_axes,
)
from adet.gui.design.turbine_backend import (
    LossModelName,
    PitchMode,
    SpeedMode,
    SwirlMode,
    PARAMS,
    RPM,
    TurbineBackend,
    TurbineConfig,
    TurbineSnapshot,
    active_params,
    psi_opt,
    rolls_royce,
    smith_lewis,
)
from adet.gui.views import VelocityTriangleView
from adet.tools.plotting import plot_camberline

logger = logging.getLogger(__name__)

DEFAULT_INLET = (4e5, 900.0)  # total pressure [Pa] and temperature [K]
# The inlet conditions come from the inlet panel, not from the parameter panel
INLET_PARAMS = ('pt0', 'tt0')
# Build options of the network shown as choices: name, label, choices, tooltip
MODEL_CHOICES: dict[str, tuple[str, tuple[str, ...], str]] = {
    'loss_model': (
        'Loss model',
        ('simple', 'traupel'),
        'Constant kinetic-energy loss coefficients or the Traupel loss model',
    ),
    'pitch_mode': (
        'Pitch',
        ('zweifel', 'fixed', 'traupel'),
        'Blade count from the Zweifel criterion, imposed, or the Traupel optimum '
        'solidity',
    ),
    'speed_mode': (
        'Speed',
        ('radius', 'rpm'),
        'Impose the mean radius (the speed follows) or the speed (the radius follows)',
    ),
    'swirl_mode': (
        'Stage',
        ('repeated', 'fixed'),
        'Repeated stage (exit swirl = inlet swirl) or a given inlet swirl',
    ),
}
# Smith chart range, the one of the chart of lecture 5
SMITH_PHI = (0.2, 1.4)
SMITH_PSI = (0.4, 3.4)
# The efficiency map spans the whole Smith chart so that it fills the initial view
MAP_PHI = np.linspace(*SMITH_PHI, 13)
MAP_PSI = np.linspace(*SMITH_PSI, 13)
MAP_IDLE_MS = 1500  # idle time before the efficiency map is recomputed
STATION_TITLES = (
    'Stage inlet (0), rotor-frame U',
    'Rotor inlet (2)',
    'Rotor exit (3)',
)
ROW_COLORS = {'stator': SERIES_COLORS[0], 'rotor': SERIES_COLORS[1]}


def build_param_specs(default_config: TurbineConfig | None = None) -> list[ParamSpec]:
    """Parameter specs of the panel: backend parameters plus the build options."""
    config = default_config or TurbineConfig()
    specs: list[ParamSpec] = []
    options = {
        'loss_model': config.loss_model,
        'pitch_mode': config.pitch_mode,
        'speed_mode': config.speed_mode,
        'swirl_mode': config.swirl_mode,
    }
    order = ['Duty', 'Model', 'Annulus', 'Cascade', 'Losses']
    by_group: dict[str, list[ParamSpec]] = {g: [] for g in order}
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
                default=par.default,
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
    for group in order:
        specs.extend(by_group[group])
    return specs


def results_specs() -> list[ResultSpec]:
    """Rows of the results table (read column by column)."""
    k = 1e-3
    return [
        # Stage
        ResultSpec(
            'eta_tt', 'η tt', '-', '.4f', lo=0.8, tooltip='Total-total efficiency'
        ),
        ResultSpec('eta_ts', 'η ts', '-', '.4f', tooltip='Total-static efficiency'),
        ResultSpec('pr_tt', 'PR tt', '-', '.3f', tooltip='Total-total expansion ratio'),
        ResultSpec(
            'pr_ts', 'PR ts', '-', '.3f', tooltip='Total-static expansion ratio'
        ),
        ResultSpec('power', 'Power', 'kW', '.4g', scale=k),
        ResultSpec('work', 'Work', 'kJ/kg', '.4g', scale=k),
        ResultSpec('rpm', 'Speed', 'rpm', '.0f'),
        ResultSpec('u_mid', 'U mean', 'm/s', '.1f'),
        ResultSpec('r_mid', 'R mean', 'm', '.4f'),
        ResultSpec('hub_tip_in', 'Hub/tip in', '-', '.3f', lo=0.4),
        ResultSpec('hub_tip_out', 'Hub/tip out', '-', '.3f', lo=0.4),
        # Stator
        ResultSpec('alpha1_deg', 'S exit angle α1', 'deg', '.1f'),
        ResultSpec('mach_1', 'S exit Mach', '-', '.3f', hi=1.4),
        ResultSpec('zeta_s', 'S loss ζ', '-', '.4f'),
        ResultSpec('nblades_s', 'S blades', '-', '.1f'),
        ResultSpec('solidity_s', 'S solidity c/s', '-', '.3f'),
        ResultSpec('zweifel_s', 'S Zweifel', '-', '.3f', lo=0.6, hi=1.1),
        ResultSpec('h_by_c_s', 'S h/c', '-', '.2f'),
        ResultSpec('re_s', 'S Re', '-', '.3g'),
        ResultSpec('flare_s_deg', 'S flare', 'deg', '.1f', lo=-30.0, hi=30.0),
        ResultSpec('alpha3_deg', 'Exit swirl α3', 'deg', '.1f'),
        # Rotor
        ResultSpec('beta3_deg', 'R exit angle β3', 'deg', '.1f'),
        ResultSpec('mach_rel_3', 'R exit Mach rel.', '-', '.3f', hi=1.4),
        ResultSpec('zeta_r', 'R loss ζ', '-', '.4f'),
        ResultSpec('nblades_r', 'R blades', '-', '.1f'),
        ResultSpec('solidity_r', 'R solidity c/s', '-', '.3f'),
        ResultSpec('zweifel_r', 'R Zweifel', '-', '.3f', lo=0.6, hi=1.1),
        ResultSpec('h_by_c_r', 'R h/c', '-', '.2f'),
        ResultSpec('re_r', 'R Re', '-', '.3g'),
        ResultSpec('flare_r_deg', 'R flare', 'deg', '.1f', lo=-30.0, hi=30.0),
        ResultSpec('mach_3', 'Exit Mach (abs.)', '-', '.3f'),
    ]


# === Views
def _map_cache_file(key: tuple) -> Path:
    """Disk-cache file of the efficiency map of a design (everything but phi, psi)."""
    base = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache'))
    digest = hashlib.sha1(
        repr((key, MAP_PHI.tolist(), MAP_PSI.tolist())).encode()
    ).hexdigest()[:16]
    return base / 'adet' / f'turbine_map_{digest}.npz'


def load_cached_map(key: tuple):
    try:
        with np.load(_map_cache_file(key)) as data:
            return data['phi'], data['psi'], data['eta']
    except (OSError, ValueError, KeyError):
        return None


def save_cached_map(key: tuple, phis, psis, eta) -> None:
    file = _map_cache_file(key)
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(file, phi=phis, psi=psis, eta=eta)
    except OSError:
        pass


class SmithChart(MplCanvas):
    """Work coefficient against flow coefficient with the design point.

    Shows the Smith-Lewis and Rolls-Royce optimum lines (lecture 5, slides 13-14), the
    optimum for the current reaction and, when available, the total-total efficiency of
    the solved model on a grid. The design point can be dragged (or the chart clicked);
    ``point_moved(phi, psi)`` fires while it moves.
    """

    point_moved = pyqtSignal(float, float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, figsize=(5.5, 4.5))
        self.phi, self.psi, self.reaction = 0.5, 1.5, 0.5
        self.eta: float | None = None
        self._dragging = False
        self._map: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._map_stale = False
        self._contour = None
        self._mappable = ScalarMappable(Normalize(0.0, 1.0), cmap='viridis')
        self._colorbar = self.figure.colorbar(
            self._mappable, ax=self.ax, label='η tt (model)', pad=0.02
        )
        self._colorbar.ax.tick_params(colors=COLORS['text'])
        self._colorbar.ax.set_visible(False)
        self.ax.set_xlim(*SMITH_PHI)
        self.ax.set_ylim(*SMITH_PSI)
        self.ax.set_xlabel('Flow coefficient φ = Vm / U')
        self.ax.set_ylabel('Work coefficient ψ = Δh0 / U²')
        phi = np.linspace(*SMITH_PHI, 100)
        self._static_lines = [
            self.ax.plot(phi, smith_lewis(phi), color='#e8625f', lw=1.6)[0],
            self.ax.plot(phi, rolls_royce(phi), color='#4c9be8', lw=1.6)[0],
        ]
        self._opt_line = self.ax.plot(
            phi, psi_opt(phi, 0.5), color=COLORS['text'], lw=1.2, ls='--'
        )[0]
        self.ax.legend(
            [*self._static_lines, self._opt_line],
            ['Smith-Lewis', 'Rolls-Royce', 'ψopt (R)'],
            loc='upper left',
            fontsize=8,
        )
        (self._point,) = self.ax.plot(
            [self.phi],
            [self.psi],
            'o',
            ms=11,
            mfc='white',
            mec=COLORS['accent'],
            mew=2.5,
            zorder=10,
        )
        self._label = self.ax.annotate(
            '',
            (self.phi, self.psi),
            xytext=(12, 12),
            textcoords='offset points',
            color=COLORS['text'],
            fontsize=9,
            zorder=11,
        )
        self._label.set_in_layout(False)
        self._status = self.ax.text(
            0.99,
            0.01,
            '',
            transform=self.ax.transAxes,
            ha='right',
            va='bottom',
            fontsize=8,
            color=COLORS['dim'],
        )
        self._status.set_in_layout(False)
        self._point.set_in_layout(False)
        self.ax.set_autoscale_on(False)
        self.mpl_connect('button_press_event', self._on_press)
        self.mpl_connect('motion_notify_event', self._on_motion)
        self.mpl_connect('button_release_event', self._on_release)

    # --- state
    def set_design(
        self, phi: float, psi: float, reaction: float, eta: float | None = None
    ):
        """Place the design point and update the optimum line for ``reaction``."""
        self.phi, self.psi, self.reaction, self.eta = phi, psi, reaction, eta
        phis = np.linspace(*SMITH_PHI, 100)
        self._opt_line.set_ydata(psi_opt(phis, reaction))
        self._point.set_data([phi], [psi])
        self._label.xy = (phi, psi)
        text = f'η tt = {eta:.3f}' if eta is not None else ''
        self._label.set_text(text)
        self.redraw()

    def set_map(
        self,
        phis: np.ndarray | None,
        psis: np.ndarray | None,
        eta: np.ndarray | None,
        stale: bool = False,
    ):
        """Show the efficiency map (``None`` removes it); ``stale`` dims and labels it."""
        if self._contour is not None:
            try:
                self._contour.remove()
            except (ValueError, AttributeError):
                pass
            self._contour = None
        self._map_stale = stale
        if phis is None or psis is None or eta is None or not np.isfinite(eta).any():
            self._map = None
            self._colorbar.ax.set_visible(False)
            self._status.set_text('' if phis is None else 'no converged points')
            self.redraw()
            return
        self._map = (phis, psis, eta)
        finite = eta[np.isfinite(eta)]
        top = float(finite.max())
        low = max(float(finite.min()), top - 0.12)
        # Filled contours of the converged points, unsolved ones are left blank
        levels = np.linspace(low, top, 9)
        masked = np.ma.masked_invalid(eta)
        self._contour = self.ax.contourf(
            phis,
            psis,
            masked,
            levels=levels,
            extend='min',
            cmap='viridis',
            norm=Normalize(low, top),
            alpha=0.45 if stale else 0.9,
            zorder=0,
        )
        # One colorbar for all maps: only its limits change
        self._mappable.set_clim(low, top)
        self._colorbar.update_normal(self._mappable)
        self._colorbar.ax.set_visible(True)
        self._status.set_text('map outdated' if stale else '')
        self.redraw()

    def set_status(self, text: str):
        self._status.set_text(text)
        self.redraw()

    # --- interaction
    def _move_to(self, event):
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        phi = min(max(float(event.xdata), SMITH_PHI[0]), SMITH_PHI[1])
        psi = min(max(float(event.ydata), SMITH_PSI[0]), SMITH_PSI[1])
        self._point.set_data([phi], [psi])
        self._label.xy = (phi, psi)
        self.redraw()
        self.point_moved.emit(phi, psi)

    def _on_press(self, event):
        # A toolbar-free canvas: any left click picks the point and starts a drag
        if event.button == 1 and event.inaxes is self.ax:
            self._dragging = True
            self._move_to(event)

    def _on_motion(self, event):
        if self._dragging:
            self._move_to(event)

    def _on_release(self, _event):
        self._dragging = False


class TriangleRow(QWidget):
    """The velocity triangles of the stage side by side with a common scale."""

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
        for view, color in zip(self.views, (COLORS['text'],) * 3):
            view.title_label.setStyleSheet(f'font-weight: bold; color: {color};')

    def update_stations(self, stations: list[dict[str, float]]):
        """Draw stations 0, 2 (= stator exit) and 3.

        The stator inlet is drawn with the blade speed of the rotor, which gives the
        flow seen by a rotor placed there (the one a repeated stage has).
        """
        speed = stations[3]['U']
        for view, k in zip(self.views, (0, 2, 3)):
            s = stations[k]
            view.set_velocities(s['V_tan'], s['V_mer'], speed if k == 0 else s['U'])
        VelocityTriangleView.fit_group(self.views)

    def showEvent(self, event):
        super().showEvent(event)
        VelocityTriangleView.fit_group(self.views)


class GeometryCanvas(MplCanvas):
    """Meridional channel (left) and mean-line camber lines of the two rows (right)."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, figsize=(7.0, 3.2), nrows=1, ncols=2)

    def draw_snapshot(self, snap: TurbineSnapshot):
        self.clear_axes()
        ax_mer, ax_cas = self.axes
        rows = snap.geometry['rows']
        names = ('stator', 'rotor')

        r_low, r_high = math.inf, 0.0
        for row, name in zip(rows, names):
            color = ROW_COLORS[name]
            geom = RowGeometry(
                row['r_in'],
                row['r_out'],
                row['height_in'],
                row['height_out'],
                row['mer_angle_in'],
                row['mer_angle_out'],
                row['axial_length'],
                axial_offset=row['axial_offset'],
                force_straight=True,
            )
            geom.plot_meridional_profile(ax=ax_mer, color=color)
            mid_x = row['axial_offset'] + 0.5 * row['axial_length']
            top = row['r_out'] + 0.5 * row['height_out']
            ax_mer.text(
                mid_x, top, name[0].upper(), color=color, ha='center', va='bottom'
            )
            r_low = min(
                r_low,
                row['r_in'] - 0.5 * row['height_in'],
                row['r_out'] - 0.5 * row['height_out'],
            )
            r_high = max(r_high, top, row['r_in'] + 0.5 * row['height_in'])
        margin = 0.08 * (r_high - r_low)
        ax_mer.set_ylim(r_low - margin, r_high + 2.5 * margin)
        ax_mer.set_aspect('equal', adjustable='datalim')
        ax_mer.set_xlabel('axial [m]')
        ax_mer.set_ylabel('radius [m]')
        ax_mer.set_title('Meridional channel')
        ax_mer.axhline(0, visible=False)

        # Camber lines: three blades per row, the rotor starts at the stator exit
        y_exit = 0.0
        for row, name in zip(rows, names):
            color = ROW_COLORS[name]
            pitch = row['pitch']
            length = row['axial_length']
            for k in range(-1, 2):
                plot_camberline(
                    row['metal_in'],
                    row['metal_out'],
                    length,
                    ax_cas,
                    color,
                    axial_offset=row['axial_offset'],
                    tangential_offset=y_exit + k * pitch,
                    lw=2.0 if k == 0 else 1.2,
                    alpha=1.0 if k == 0 else 0.6,
                )
            ax_cas.annotate(
                '',
                xy=(row['axial_offset'] + 0.5 * length, y_exit + pitch),
                xytext=(row['axial_offset'] + 0.5 * length, y_exit),
                arrowprops={'arrowstyle': '<->', 'color': COLORS['dim'], 'lw': 0.8},
            )
            ax_cas.text(
                row['axial_offset'] + 0.5 * length,
                y_exit + 0.5 * pitch,
                f' s = {pitch * 1e3:.1f} mm',
                color=COLORS['dim'],
                fontsize=8,
                va='center',
            )
            tan_in, tan_out = np.tan(row['metal_in']), np.tan(row['metal_out'])
            a = (tan_out - tan_in) / (2 * length)
            y_exit += a * length**2 + tan_in * length
        ax_cas.set_aspect('equal', adjustable='datalim')
        ax_cas.set_xlabel('axial [m]')
        ax_cas.set_ylabel('tangential [m]')
        ax_cas.set_title('Camber lines (mean radius)')
        ax_cas.legend(
            [Line2D([], [], color=ROW_COLORS[n]) for n in names],
            ['stator', 'rotor'],
            loc='best',
            fontsize=8,
        )
        self.redraw()


class MapControls(QWidget):
    """Button, automatic switch and progress of the efficiency map."""

    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        self.button = QPushButton('Update efficiency map')
        self.button.setToolTip(
            'Solve the stage on a φ-ψ grid around the design (other parameters '
            'fixed) and colour the Smith chart with η tt'
        )
        self.auto = QCheckBox('auto')
        self.auto.setChecked(True)
        self.auto.setToolTip('Recompute the map after the design has been idle')
        self.progress = QLabel('')
        layout.addWidget(self.button)
        layout.addWidget(self.auto)
        layout.addWidget(self.progress, 1)


class _Signals(QObject):
    map_progress = pyqtSignal(float)


# === Window
class TurbineWindow(DesignWindow):
    """Single-stage axial turbine design window."""

    def __init__(
        self,
        backend: TurbineBackend,
        auto_map: bool = True,
        default_config: TurbineConfig | None = None,
    ):
        config = default_config or backend.config
        super().__init__(
            'ADeT - axial turbine stage (Traupel / Smith)',
            build_param_specs(config),
            fluid=config.fluid,
            inlet=(backend.params['pt0'], backend.params['tt0']),
            results=results_specs(),
            result_columns=3,
            size=(1600, 1000),
        )
        self.backend = backend
        self._signals = _Signals()
        self._cancel_map = threading.Event()
        self._want_map = False
        self._map_key: tuple | None = None
        self._last_key: tuple | None = None
        self._last_snapshot: TurbineSnapshot | None = None
        self._map_timer = QTimer(self)
        self._map_timer.setSingleShot(True)
        self._map_timer.setInterval(MAP_IDLE_MS)
        self._map_timer.timeout.connect(self._start_map)

        # --- views
        self.smith = SmithChart()
        self.map_controls = MapControls()
        self.map_controls.auto.setChecked(auto_map)
        smith_box = QWidget()
        box = QVBoxLayout(smith_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.smith, 1)
        box.addWidget(self.map_controls)
        self.triangles = TriangleRow()
        self.geometry_canvas = GeometryCanvas()
        self.loss_chart = LossBarChart(xlabel='Share of 1 - η tt', figsize=(4.0, 2.6))
        self.loss_detail = LossBarChart(
            xlabel='Entropy rise [J/(kg K)]', figsize=(4.0, 2.6)
        )

        top = self.add_page(
            'Stage',
            [smith_box, self._column(self.triangles, self.geometry_canvas)],
            stretch=(5, 6),
        )
        self.stage_page = top
        self.add_page('Losses', [self.loss_chart, self.loss_detail], stretch=(1, 1))

        self.stage_page.setSizes([480, 900])
        # The tips of the triangles can be dragged: V at the rotor inlet changes the
        # reaction, W at the rotor exit the work coefficient (flow coefficient fixed)
        self.triangles.views[1].set_absolute(True)
        self.triangles.views[1].on_angle_dragged = self._on_alpha1_dragged
        self.triangles.views[2].on_angle_dragged = self._on_beta3_dragged

        # --- wiring
        self.smith.point_moved.connect(self._on_point_moved)
        self.map_controls.button.clicked.connect(self._start_map)
        self.map_controls.auto.toggled.connect(self._on_auto_toggled)
        self._signals.map_progress.connect(self._on_map_progress)
        self._update_visibility()
        self.request_solve()

    @staticmethod
    def _column(*widgets: QWidget) -> QWidget:
        column = QWidget()
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        for k, widget in enumerate(widgets):
            layout.addWidget(widget, 1)
        return column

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
        options = self._options()
        config = replace(self.backend.config, **options)
        active = set(active_params(config))
        for name in PARAMS:
            if name in self.params.specs:
                self.params.set_visible(name, name in active)

    def on_param_changed(self, name: str, value: float):
        if name in MODEL_CHOICES:
            self._update_visibility()

    def state(self) -> dict[str, Any]:
        state = super().state()
        state['map'] = self._want_map
        return state

    def request_solve(self):
        self._cancel_map.set()  # a running map stops: the design changed
        self._map_timer.stop()
        super().request_solve()

    def _rotation(self) -> float:
        """-1 when the solution has the rotor turning the negative way (mirror)."""
        snap = self._last_snapshot
        return snap.results.get('rotation', 1.0) if snap is not None else 1.0

    def _on_alpha1_dragged(self, angle: float):
        """Stator exit angle ``alpha1`` -> reaction, ``R = psi/2 - phi tan(a1) + 1``."""
        phi, psi = self.params.value('phi'), self.params.value('psi')
        angle *= self._rotation()
        self.set_params({'reaction': psi / 2 - phi * math.tan(angle) + 1})

    def _on_beta3_dragged(self, angle: float):
        """Rotor exit angle ``beta3`` -> work, ``psi = -2 (R + phi tan(b3))``."""
        phi, reaction = self.params.value('phi'), self.params.value('reaction')
        angle *= self._rotation()
        self.set_params({'psi': -2 * (reaction + phi * math.tan(angle))})

    def _on_point_moved(self, phi: float, psi: float):
        self.set_params({'phi': phi, 'psi': psi})

    # --- solving (worker thread)
    def _config_for(self, state: dict[str, Any]) -> TurbineConfig:
        options = self._options(state['params'])
        fluid: FluidChoice = state['fluid']
        return TurbineConfig(
            fluid=fluid,
            loss_model=cast(LossModelName, options['loss_model']),
            pitch_mode=cast(PitchMode, options['pitch_mode']),
            speed_mode=cast(SpeedMode, options['speed_mode']),
            swirl_mode=cast(SwirlMode, options['swirl_mode']),
        )

    def solve(self, state: dict[str, Any]) -> dict[str, Any]:
        backend = self.backend
        config = self._config_for(state)
        pt0, tt0 = state['inlet']
        values = {
            name: value for name, value in state['params'].items() if name in PARAMS
        }
        values.update({'pt0': pt0, 'tt0': tt0})
        if config != backend.config:
            backend.rebuild(config, values)  # raises (and keeps the old one) on failure
        backend.set_params(values)
        if not backend.solve():
            raise SolveFailed(
                'No converged solution for these parameters (the last one is shown)'
            )
        snap = backend.snapshot()
        result: dict[str, Any] = {'snapshot': snap, 'key': self._design_key(snap)}
        if state.get('map'):
            self._cancel_map.clear()
            eta = backend.efficiency_map(
                MAP_PHI,
                MAP_PSI,
                progress=lambda f: (
                    self._signals.map_progress.emit(f) or self._cancel_map.is_set()
                ),
            )
            if not self._cancel_map.is_set():
                result['map'] = (MAP_PHI, MAP_PSI, eta)
                save_cached_map(result['key'], MAP_PHI, MAP_PSI, eta)
            # The sweep leaves the design point as it was
            snap = backend.snapshot()
            result['snapshot'] = snap
        return result

    @staticmethod
    def _design_key(snap: TurbineSnapshot) -> tuple:
        """What the efficiency map depends on: everything but the duty point."""
        params = tuple(
            sorted(
                (k, round(v, 9))
                for k, v in snap.params.items()
                if k not in ('phi', 'psi')
            )
        )
        return (snap.config, params)

    # --- results (GUI thread)
    def on_result(self, result: dict[str, Any]):
        snap: TurbineSnapshot = result['snapshot']
        self._last_snapshot = snap
        self._last_key = result['key']
        res = snap.results

        self.results_table.set_values(
            {k: v for k, v in res.items() if k in self.results_table.specs}
        )
        self.triangles.update_stations(snap.stations)
        self.geometry_canvas.draw_snapshot(snap)
        self._show_losses(snap)

        self.smith.set_design(res['phi'], res['psi'], res['reaction'], res['eta_tt'])
        if result.get('map') is None and self._map_key != self._last_key:
            cached = load_cached_map(self._last_key)
            if cached is not None:
                result = {**result, 'map': cached}
        if result.get('map') is not None:
            phis, psis, eta = result['map']
            self._map_key = result['key']
            self._want_map = False
            self.map_controls.progress.setText('')
            self.smith.set_map(phis, psis, eta)
        else:
            self.map_controls.progress.setText('')
            if self.smith._map is not None:
                self.smith.set_map(
                    *self.smith._map, stale=self._map_key != self._last_key
                )
        self._schedule_map()
        return snap.warnings

    def _show_losses(self, snap: TurbineSnapshot):
        loss = snap.loss_breakdown
        rows = ('stator', 'rotor')
        mechanisms: list[str] = []
        for row in rows:
            for name in loss[row]['mechanisms']:
                if name not in mechanisms:
                    mechanisms.append(name)
        if mechanisms:
            series = {
                m: [
                    loss[r]['eta_loss']
                    * loss[r]['mechanisms'].get(m, 0.0)
                    / (loss[r]['ds'] or 1e-30)
                    for r in rows
                ]
                for m in mechanisms
            }
            detail = {
                m: [loss[r]['mechanisms'].get(m, 0.0) for r in rows] for m in mechanisms
            }
        else:
            series = {'kinetic-energy loss': [loss[r]['eta_loss'] for r in rows]}
            detail = {'total': [loss[r]['ds'] for r in rows]}
        title = f'1 - η tt = {loss["eta_loss"]:.4f}'
        self.loss_chart.set_data(
            ['Stator', 'Rotor'],
            series,
            title=title,
            xlabel='Contribution to 1 - η tt',
            value_format='{:.4f}',
        )
        self.loss_detail.set_data(
            ['Stator', 'Rotor'],
            detail,
            mode='grouped',
            title='Entropy generation',
            xlabel='Δs [J/(kg K)]',
            value_format='{:.3g}',
        )

    def on_failure(self, message: str):
        self.map_controls.progress.setText('')

    # --- efficiency map
    def _schedule_map(self):
        if (
            self.map_controls.auto.isChecked()
            and self._last_key is not None
            and self._last_key != self._map_key
        ):
            self._map_timer.start()

    def _on_auto_toggled(self, checked: bool):
        if checked:
            self._schedule_map()
        else:
            self._map_timer.stop()

    def _start_map(self):
        """Request a solve that also computes the efficiency map."""
        self._want_map = True
        self.map_controls.progress.setText('computing map...')
        self.request_solve()

    def _on_map_progress(self, fraction: float):
        self.map_controls.progress.setText(f'computing map... {100 * fraction:.0f} %')

    def wait_map(self, timeout_ms: int = 180000) -> bool:
        """Compute the map now and wait for it (scripts and tests)."""
        self._start_map()
        return self.worker.wait_idle(timeout_ms)


# === Entry points of the launcher
def make_backend() -> TurbineBackend:
    """Build and solve the default stage (slow, run under the splash)."""
    pt0, tt0 = DEFAULT_INLET
    return TurbineBackend(params={'pt0': pt0, 'tt0': tt0})


def make_window(backend: TurbineBackend) -> TurbineWindow:
    return TurbineWindow(backend)


def main() -> int:
    return run_app(make_backend, make_window)


if __name__ == '__main__':
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
