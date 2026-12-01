"""Shared widgets and window base class for the design-loop GUIs.

A design-loop app lets the user change a few design parameters, re-solves the model in a
background thread and updates plots and a results table. This module is generic: it holds
no turbomachinery knowledge. The turbine and compressor apps subclass ``DesignWindow``.

Units and scaling
-----------------
``ParamSpec.min/max/step/default`` and every value that crosses the API are in the model
(SI) unit. ``ParamSpec.scale`` (and ``offset``) only change what the user sees:
``display = value * scale + offset`` and ``unit`` is the display unit, e.g. radians shown
as degrees: ``ParamSpec('alpha', 'Flow angle', unit='deg', scale=180/pi, ...)``.

Quick tour
----------
::

    specs = [
        ParamSpec(
            'phi', 'Flow coeff.', min=0.2, max=1.2, step=0.01, default=0.5, group='Duty'
        ),
        ParamSpec.angle(
            'beta', 'Blade angle', min=0, max=1.4, default=0.5, group='Geometry'
        ),
        ParamSpec(
            'kind', 'Model', default=0, choices=('simple', 'full'), group='Model'
        ),
    ]


    class MyWindow(DesignWindow):
        def __init__(self):
            super().__init__(
                'My design', specs, fluid=FluidChoice(), inlet=(2e5, 300.0)
            )
            self.define_results(
                [ResultSpec('eta', 'Efficiency', '-', '.4f', lo=0.7, hi=1.0)]
            )
            self.canvas = MplCanvas()
            self.add_view('Plot', self.canvas)
            self.request_solve()

        def solve(self, state):  # runs in a worker thread: never touch widgets here
            # state = {'params': {...}, 'fluid': FluidChoice | None, 'inlet': (Pt, Tt) | None}
            if state['params']['phi'] > 1.1:
                raise SolveFailed('phi too large')
            return {'eta': 0.9}

        def on_result(self, result):  # GUI thread
            self.results_table.set_values(result)
            return []  # list of warning strings; empty -> green banner

``python -m adet.gui.design.common`` runs a toy demo.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QObject, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QPalette
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from adet.gui.row_backend import FluidChoice
from adet.gui.run_gui import FONTS_DIR, animate_splash, load_app_font, make_splash
from adet.gui.views import FluidPanel, InletPanel, SlideSwitch

__all__ = [
    'COLORS',
    'DesignWindow',
    'FluidChoice',
    'LossBarChart',
    'MplCanvas',
    'ParamPanel',
    'ParamSpec',
    'ResultSpec',
    'ResultsTable',
    'SERIES_COLORS',
    'SolveFailed',
    'SolveWorker',
    'StatusBanner',
    'apply_dark_theme',
    'apply_mpl_style',
    'create_app',
    'run_app',
    'style_axes',
]

# *** Look and feel
COLORS = {
    'window': '#282828',  # same grey as the splash and the scene background
    'panel': '#1c1c1c',
    'plot': '#0f0f0f',  # background of the existing views
    'border': '#505050',
    'text': '#dcdcdc',
    'dim': '#8c8c8c',
    'accent': '#3a86ff',  # knob color of the slide switch
    'ok': '#3fb950',
    'warn': '#e3a008',
    'error': '#f05252',
    'grid': '#3a3a3a',
}
# Categorical colors for series (loss bars, curves), readable on the dark background
SERIES_COLORS = (
    '#4c9be8',
    '#f0a04b',
    '#5cc48a',
    '#e8625f',
    '#b48be0',
    '#e6d36a',
    '#58c7d4',
    '#d98ab5',
)
SLIDER_STEPS = 1000  # resolution of the parameter sliders
SPIN_WIDTH = 96  # pixels
PANEL_WIDTH = 300  # minimum width of the left column, pixels
SOLVE_DEBOUNCE_MS = 30  # changes within this window share one solve
PANEL_RADIUS = 12  # corner rounding of the panels, pixels
STATE_COLORS = {'ok': COLORS['text'], 'warn': COLORS['warn'], 'error': COLORS['error']}


def apply_dark_theme(app: QApplication):
    """Fusion style with a dark palette matching the existing GUI."""
    app.setStyle('Fusion')
    palette = QPalette()
    window = QColor(COLORS['window'])
    text = QColor(COLORS['text'])
    roles = {
        QPalette.ColorRole.Window: window,
        QPalette.ColorRole.WindowText: text,
        QPalette.ColorRole.Base: QColor(COLORS['panel']),
        QPalette.ColorRole.AlternateBase: window,
        QPalette.ColorRole.Text: text,
        QPalette.ColorRole.Button: QColor('#383838'),
        QPalette.ColorRole.ButtonText: text,
        QPalette.ColorRole.ToolTipBase: QColor('#303030'),
        QPalette.ColorRole.ToolTipText: text,
        QPalette.ColorRole.Highlight: QColor(COLORS['accent']),
        QPalette.ColorRole.HighlightedText: QColor('white'),
        QPalette.ColorRole.PlaceholderText: QColor(COLORS['dim']),
        QPalette.ColorRole.Link: QColor(COLORS['accent']),
    }
    for role, color in roles.items():
        palette.setColor(role, color)
    for role in (
        QPalette.ColorRole.Text,
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor('#666666'))
    app.setPalette(palette)
    app.setStyleSheet(
        f'QToolTip {{ color: {COLORS["text"]}; background: #303030;'
        f' border: 1px solid {COLORS["border"]}; padding: 3px; }}'
        f'QSplitter::handle {{ background: transparent; }}'
        f'QTabWidget::pane {{ border: 1px solid {COLORS["border"]};'
        f' border-radius: {PANEL_RADIUS // 2}px; }}'
        f'QTabBar::tab {{ padding: 6px 14px; margin-right: 2px;'
        f' border-top-left-radius: 6px; border-top-right-radius: 6px;'
        f' background: #333333; }}'
        f'QTabBar::tab:selected {{ background: {COLORS["accent"]}; color: white; }}'
        f'QHeaderView::section {{ background: #333333; border: none; padding: 3px; }}'
    )


def create_app(argv: Sequence[str] | None = None) -> QApplication:
    """The ``QApplication`` (a new one when none exists) with font and dark theme."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(list(argv) if argv is not None else [])
    assert isinstance(app, QApplication)
    load_app_font(app)
    apply_dark_theme(app)
    apply_mpl_style()
    return app


_MPL_STYLED = False


def apply_mpl_style():
    """Dark matplotlib style (idempotent); JetBrains Mono when it is available."""
    global _MPL_STYLED
    if _MPL_STYLED:
        return
    _MPL_STYLED = True
    from matplotlib import font_manager

    families = ['DejaVu Sans']
    for font_file in FONTS_DIR.glob('JetBrainsMono*.ttf'):
        try:
            font_manager.fontManager.addfont(str(font_file))
            families.insert(0, 'JetBrains Mono')
        except Exception:  # noqa: BLE001 - a missing font must never stop the GUI
            pass
    mpl.rcParams.update(
        {
            'font.family': families,
            'font.size': 9,
            'figure.facecolor': COLORS['plot'],
            'figure.edgecolor': COLORS['plot'],
            'axes.facecolor': COLORS['plot'],
            'axes.edgecolor': COLORS['border'],
            'axes.labelcolor': COLORS['text'],
            'axes.titlecolor': COLORS['text'],
            'axes.titlesize': 10,
            'axes.grid': True,
            'axes.prop_cycle': cycler(color=SERIES_COLORS),
            'grid.color': COLORS['grid'],
            'grid.linewidth': 0.6,
            'xtick.color': COLORS['text'],
            'ytick.color': COLORS['text'],
            'text.color': COLORS['text'],
            'legend.facecolor': COLORS['panel'],
            'legend.edgecolor': COLORS['border'],
            'legend.labelcolor': COLORS['text'],
            'savefig.facecolor': COLORS['plot'],
            'image.cmap': 'viridis',
            'lines.linewidth': 1.6,
        }
    )


def style_axes(ax: Axes):
    """Dark styling for ``ax``; call again after ``ax.clear()`` if a custom look is needed."""
    ax.set_facecolor(COLORS['plot'])
    for spine in ax.spines.values():
        spine.set_color(COLORS['border'])
    ax.tick_params(colors=COLORS['text'])
    ax.xaxis.label.set_color(COLORS['text'])
    ax.yaxis.label.set_color(COLORS['text'])
    ax.title.set_color(COLORS['text'])
    ax.grid(True, color=COLORS['grid'], linewidth=0.6)


def _enclose(widget: QWidget, name: str):
    """Rounded border around ``widget`` only (not its children)."""
    widget.setObjectName(name)
    widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    widget.setStyleSheet(
        f'#{name} {{ border: 1px solid {COLORS["border"]}; border-radius: {PANEL_RADIUS}px; }}'
    )


# *** Parameters
@dataclass(frozen=True)
class ParamSpec:
    """One user-editable parameter.

    ``min``, ``max``, ``step`` and ``default`` are in the model unit. The widgets show
    ``value * scale + offset`` in ``unit``; ``step`` and ``decimals`` refer to the
    displayed number (``step`` is in the model unit and is multiplied by ``scale``).
    ``choices`` turns the parameter into a switch (two choices) or a combo box (more);
    its value is the index of the choice. ``group`` is the collapsible section.
    """

    name: str
    label: str
    unit: str = ''
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01
    default: float = 0.0
    tooltip: str = ''
    decimals: int = 3
    scale: float = 1.0
    offset: float = 0.0
    group: str = 'Parameters'
    choices: tuple[str, ...] | None = None

    def to_display(self, value: float) -> float:
        return value * self.scale + self.offset

    def from_display(self, shown: float) -> float:
        return (shown - self.offset) / self.scale

    @classmethod
    def angle(
        cls,
        name: str,
        label: str,
        min: float = -math.pi / 2,
        max: float = math.pi / 2,
        **kw,
    ) -> ParamSpec:
        """An angle in radians shown in degrees."""
        kw.setdefault('step', math.radians(0.5))
        kw.setdefault('decimals', 2)
        kw.setdefault('unit', 'deg')
        return cls(name, label, min=min, max=max, scale=180.0 / math.pi, **kw)

    @classmethod
    def rpm(cls, name: str, label: str, **kw) -> ParamSpec:
        """A speed in rad/s shown in rpm."""
        kw.setdefault('unit', 'rpm')
        kw.setdefault('decimals', 0)
        return cls(name, label, scale=60.0 / (2 * math.pi), **kw)


class _CollapsibleSection(QWidget):
    """A header button that folds its content away."""

    def __init__(self, title: str, expanded: bool = True):
        super().__init__()
        self.header = QToolButton()
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setChecked(expanded)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.header.setStyleSheet(
            'QToolButton { border: none; font-weight: bold; font-size: 14px;'
            ' text-align: left; padding: 4px; }'
        )
        self.header.toggled.connect(self._toggle)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(6, 0, 6, 6)
        self.body_layout.setSpacing(6)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.body)
        self._toggle(expanded)

    def _toggle(self, expanded: bool):
        self.header.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.body.setVisible(expanded)


class _ParamRow(QWidget):
    """Label, spin box (and slider) of one parameter."""

    edited = pyqtSignal(str, float)  # name, model value

    def __init__(self, spec: ParamSpec):
        super().__init__()
        self.spec = spec
        self._updating = False
        self._exact = spec.default  # model value, free of the rounding of the display
        self.spin: QDoubleSpinBox | None = None
        self.slider: QSlider | None = None
        self.combo: QComboBox | None = None
        self.switch: SlideSwitch | None = None

        text = spec.label + (f' [{spec.unit}]' if spec.unit else '')
        self.label = QLabel(text)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        top = QHBoxLayout()
        top.addWidget(self.label, 1)
        layout.addLayout(top)

        if spec.choices is not None and len(spec.choices) == 2:
            self.switch = SlideSwitch(spec.choices[0], spec.choices[1])
            self.switch.toggled.connect(lambda on: self._emit(float(on)))
            top.addWidget(self.switch)
        elif spec.choices is not None:
            self.combo = QComboBox()
            self.combo.addItems(spec.choices)
            self.combo.currentIndexChanged.connect(lambda i: self._emit(float(i)))
            top.addWidget(self.combo)
        else:
            self.spin = QDoubleSpinBox()
            low, high = sorted((spec.to_display(spec.min), spec.to_display(spec.max)))
            self.spin.setRange(low, high)
            self.spin.setDecimals(spec.decimals)
            self.spin.setSingleStep(abs(spec.step * spec.scale))
            self.spin.setKeyboardTracking(False)  # apply on Enter or focus loss
            self.spin.setFixedWidth(SPIN_WIDTH)
            self.spin.setAlignment(Qt.AlignmentFlag.AlignRight)
            top.addWidget(self.spin)
            self.slider = QSlider(Qt.Orientation.Horizontal)
            self.slider.setRange(0, SLIDER_STEPS)
            layout.addWidget(self.slider)
            self.spin.valueChanged.connect(self._on_spin)
            self.slider.valueChanged.connect(self._on_slider)
        if spec.tooltip:
            self.setToolTip(spec.tooltip)
        self.set_value(spec.default)

    # display <-> slider
    def _slider_to_display(self, position: int) -> float:
        assert self.spin is not None
        low, high = self.spin.minimum(), self.spin.maximum()
        return low + position / SLIDER_STEPS * (high - low)

    def _display_to_slider(self, shown: float) -> int:
        assert self.spin is not None
        low, high = self.spin.minimum(), self.spin.maximum()
        if high <= low:
            return 0
        return int(round((shown - low) / (high - low) * SLIDER_STEPS))

    def _on_spin(self, shown: float):
        if self._updating:
            return
        assert self.slider is not None
        self._updating = True
        self.slider.setValue(self._display_to_slider(shown))
        self._updating = False
        self._exact = self.spec.from_display(shown)
        self._emit(self._exact)

    def _on_slider(self, position: int):
        if self._updating:
            return
        assert self.spin is not None
        self._updating = True
        shown = round(self._slider_to_display(position), self.spec.decimals)
        self.spin.setValue(shown)
        self._updating = False
        self._exact = self.spec.from_display(self.spin.value())
        self._emit(self._exact)

    def _emit(self, value: float):
        if not self._updating:
            self.edited.emit(self.spec.name, value)

    @property
    def value(self) -> float:
        if self.spin is not None:
            return self._exact
        if self.switch is not None:
            return float(self.switch.isChecked())
        assert self.combo is not None
        return float(self.combo.currentIndex())

    def set_value(self, value: float):
        """Show ``value`` (model unit, clamped to the range) without notifying."""
        self._updating = True
        try:
            if self.spin is not None and self.slider is not None:
                shown = self.spec.to_display(value)
                self.spin.setValue(shown)  # clamps
                low, high = self.spin.minimum(), self.spin.maximum()
                self._exact = self.spec.from_display(min(max(shown, low), high))
                self.slider.setValue(self._display_to_slider(self.spin.value()))
            elif self.switch is not None:
                self.switch.setChecked(bool(round(value)))
            elif self.combo is not None:
                self.combo.setCurrentIndex(int(round(value)))
        finally:
            self._updating = False

    def set_range(self, low: float, high: float):
        """New model-unit range; the current value is kept when it fits."""
        if self.spin is None:
            return
        current = self.value
        shown = sorted((self.spec.to_display(low), self.spec.to_display(high)))
        self._updating = True
        self.spin.setRange(*shown)
        self._updating = False
        self.set_value(current)

    def set_warning(self, message: str | None):
        widget = self.spin or self.combo or self.switch
        if widget is None:
            return
        if message:
            self.label.setStyleSheet(f'color: {COLORS["warn"]};')
            self.setToolTip(message)
        else:
            self.label.setStyleSheet('')
            self.setToolTip(self.spec.tooltip)


class ParamPanel(QWidget):
    """Grouped, collapsible sections of spin + slider rows.

    ``changed(name, value)`` fires on every user edit (value in the model unit; during a
    slider drag it fires per step, so connect it to a debounced solver). Programmatic
    ``set_value`` never emits.
    """

    changed = pyqtSignal(str, float)

    def __init__(self, specs: Sequence[ParamSpec], parent: QWidget | None = None):
        super().__init__(parent)
        self.specs: dict[str, ParamSpec] = {}
        self._rows: dict[str, _ParamRow] = {}
        self._sections: dict[str, _CollapsibleSection] = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self._layout = layout
        self._stretch_added = False
        self.add_specs(specs)

    def add_specs(self, specs: Sequence[ParamSpec]):
        """Append parameters (new groups after the existing ones)."""
        if self._stretch_added:
            self._layout.takeAt(self._layout.count() - 1)
        for spec in specs:
            if spec.name in self.specs:
                raise ValueError(f'duplicate parameter {spec.name!r}')
            self.specs[spec.name] = spec
            section = self._sections.get(spec.group)
            if section is None:
                section = _CollapsibleSection(spec.group)
                self._sections[spec.group] = section
                self._layout.addWidget(section)
            row = _ParamRow(spec)
            row.edited.connect(self.changed)
            self._rows[spec.name] = row
            section.body_layout.addWidget(row)
        self._layout.addStretch(1)
        self._stretch_added = True

    # --- access
    def values(self) -> dict[str, float]:
        """Current model-unit values by name."""
        return {name: row.value for name, row in self._rows.items()}

    def value(self, name: str) -> float:
        return self._rows[name].value

    def set_value(self, name: str, value: float):
        """Show ``value`` (clamped to the range) without emitting ``changed``."""
        self._rows[name].set_value(value)

    def set_values(self, values: Mapping[str, float]):
        for name, value in values.items():
            if name in self._rows:
                self.set_value(name, value)

    def reset(self):
        """Back to the defaults, silently."""
        self.set_values({name: spec.default for name, spec in self.specs.items()})

    def set_range(self, name: str, low: float, high: float):
        self._rows[name].set_range(low, high)

    def set_enabled(self, name: str, enabled: bool):
        self._rows[name].setEnabled(enabled)

    def set_visible(self, name: str, visible: bool):
        self._rows[name].setVisible(visible)

    def set_warning(self, name: str, message: str | None):
        """Tint the label of ``name`` (``None`` clears) and show ``message`` as tooltip."""
        self._rows[name].set_warning(message)

    def clear_warnings(self):
        for row in self._rows.values():
            row.set_warning(None)

    def section(self, group: str) -> _CollapsibleSection:
        return self._sections[group]


# *** Plots
class MplCanvas(FigureCanvasQTAgg):
    """Matplotlib canvas in the dark style of the app.

    ``ax`` is the first of ``axes`` (``nrows * ncols`` of them). ``redraw()`` schedules a
    repaint (coalesced); ``redraw(now=True)`` paints immediately (screenshots, tests).
    Use ``mpl_connect`` for mouse interaction (e.g. a draggable design point).
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        figsize: tuple[float, float] = (5.0, 4.0),
        nrows: int = 1,
        ncols: int = 1,
        **subplot_kw: Any,
    ):
        apply_mpl_style()
        figure = Figure(figsize=figsize, layout='constrained')
        super().__init__(figure)
        self.setParent(parent)
        self.figure = figure
        grid = figure.subplots(
            nrows, ncols, squeeze=False, subplot_kw=subplot_kw or None
        )
        self.axes: list[Axes] = [ax for ax in np.ravel(grid)]
        self.ax: Axes = self.axes[0]
        for ax in self.axes:
            style_axes(ax)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumSize(QSize(200, 160))

    def sizeHint(self) -> QSize:
        return QSize(400, 300)  # independent of the figure size

    def minimumSizeHint(self) -> QSize:
        return QSize(200, 160)

    def clear_axes(self):
        """Clear every axes and restyle them (call before replotting from scratch)."""
        for ax in self.axes:
            ax.clear()
            style_axes(ax)

    def redraw(self, now: bool = False):
        if now:
            self.draw()
        else:
            self.draw_idle()

    def save(self, path: str | Path):
        self.draw()
        self.figure.savefig(str(path), dpi=150)


class LossBarChart(MplCanvas):
    """Horizontal bars of loss contributions: one bar (or group) per category.

    ``set_data(categories, series)``: ``series`` maps a loss name to one value per
    category, e.g. ``set_data(['Stator', 'Rotor'], {'profile': [0.02, 0.03], 'secondary':
    [0.01, 0.02]})``. ``mode='stacked'`` stacks the series in one bar per category,
    ``'grouped'`` puts them side by side.
    """

    def __init__(self, parent: QWidget | None = None, xlabel: str = 'Loss', **kw):
        super().__init__(parent, figsize=kw.pop('figsize', (4.0, 2.5)), **kw)
        self.xlabel = xlabel

    def set_data(
        self,
        categories: Sequence[str],
        series: Mapping[str, Sequence[float]],
        mode: str = 'stacked',
        xlabel: str | None = None,
        title: str = '',
        value_format: str = '{:.3f}',
    ):
        if mode not in ('stacked', 'grouped'):
            raise ValueError("mode must be 'stacked' or 'grouped'")
        self.clear_axes()
        ax = self.ax
        n_cat, n_ser = len(categories), len(series)
        positions = np.arange(n_cat, dtype=float)
        left = np.zeros(n_cat)
        height = 0.7 if mode == 'stacked' else 0.8 / max(n_ser, 1)
        for k, (name, values) in enumerate(series.items()):
            data = np.nan_to_num(np.asarray(values, dtype=float))
            color = SERIES_COLORS[k % len(SERIES_COLORS)]
            if mode == 'stacked':
                bars = ax.barh(
                    positions, data, height, left=left, color=color, label=name
                )
                left = left + data
            else:
                offset = (k - (n_ser - 1) / 2) * height
                bars = ax.barh(
                    positions + offset, data, height, color=color, label=name
                )
            if mode == 'grouped':
                for bar, value in zip(bars, data):
                    ax.text(
                        value,
                        bar.get_y() + bar.get_height() / 2,
                        ' ' + value_format.format(value),
                        va='center',
                        fontsize=8,
                    )
        if mode == 'stacked':
            for pos, total in zip(positions, left):
                ax.text(
                    total,
                    pos,
                    ' ' + value_format.format(total),
                    va='center',
                    fontsize=8,
                )
        ax.set_yticks(positions, labels=list(categories))
        ax.invert_yaxis()
        ax.set_xlabel(xlabel if xlabel is not None else self.xlabel)
        ax.set_title(title)
        ax.set_axisbelow(True)
        ax.grid(True, axis='x')
        ax.grid(False, axis='y')
        ax.margins(x=0.15)
        if n_ser:
            ax.legend(loc='lower right', fontsize=8, ncols=1 if n_ser < 5 else 2)
        self.redraw()


# *** Results
@dataclass(frozen=True)
class ResultSpec:
    """How one result is shown: display ``scale``, format and acceptable range.

    ``fmt`` is a format-spec such as ``'.4g'``. A value below ``lo`` or above ``hi`` is
    highlighted as a warning (``hard=True`` makes it an error).
    """

    name: str
    label: str = ''
    unit: str = ''
    fmt: str = '.4g'
    scale: float = 1.0
    lo: float | None = None
    hi: float | None = None
    hard: bool = False
    tooltip: str = ''


class ResultsTable(QTableWidget):
    """Name / value / unit rows, laid out in ``columns`` side-by-side blocks.

    Define the rows with ``define`` (order = reading order), then ``set_values`` with
    ``{name: value}`` (floats are scaled/formatted per spec, strings shown as is, ``None``
    or NaN as a dash). Values outside the spec range are tinted; ``set_state`` overrides
    the tint (``'ok'``, ``'warn'``, ``'error'``). Unknown names are appended on the fly.
    """

    def __init__(self, specs: Sequence[ResultSpec] = (), columns: int = 3, parent=None):
        super().__init__(parent)
        self.columns = max(1, columns)
        self.specs: dict[str, ResultSpec] = {}
        self._values: dict[str, Any] = {}
        self._states: dict[str, tuple[str, str]] = {}
        self._cells: dict[str, tuple[QTableWidgetItem, QTableWidgetItem]] = {}
        self._stale = False
        if (hheader := self.horizontalHeader()) is not None:
            hheader.setVisible(False)
        if (vheader := self.verticalHeader()) is not None:
            vheader.setVisible(False)
        self.setShowGrid(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.define(specs)

    def define(self, specs: Sequence[ResultSpec]):
        """Replace the rows."""
        self.specs = {spec.name: spec for spec in specs}
        self._rebuild()

    def _rebuild(self):
        names = list(self.specs)
        n_rows = math.ceil(len(names) / self.columns) if names else 0
        self.clear()
        self._cells.clear()
        self.setRowCount(n_rows)
        self.setColumnCount(3 * self.columns)
        header = self.horizontalHeader()
        assert header is not None
        for block in range(self.columns):
            header.setSectionResizeMode(3 * block, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(
                3 * block + 1, QHeaderView.ResizeMode.ResizeToContents
            )
            header.setSectionResizeMode(
                3 * block + 2, QHeaderView.ResizeMode.ResizeToContents
            )
        row_height = self.fontMetrics().height() + 8
        for i in range(n_rows):
            self.setRowHeight(i, row_height)
        for k, name in enumerate(names):
            spec = self.specs[name]
            row, block = k % n_rows, k // n_rows
            label = QTableWidgetItem(spec.label or spec.name)
            value = QTableWidgetItem('-')
            value.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            unit = QTableWidgetItem(spec.unit)
            unit.setForeground(QColor(COLORS['dim']))
            for item in (label, value, unit):
                item.setToolTip(spec.tooltip)
            self.setItem(row, 3 * block, label)
            self.setItem(row, 3 * block + 1, value)
            self.setItem(row, 3 * block + 2, unit)
            self._cells[name] = (label, value)
        for name in names:
            self._refresh(name)

    def minimumSizeHint(self) -> QSize:
        return QSize(100, 40)  # never force the window or splitters larger

    def sizeHint(self) -> QSize:
        rows = self.rowCount()
        height = sum(self.rowHeight(i) for i in range(rows)) + 4
        return QSize(600, height)

    def format(self, name: str, value: Any) -> str:
        spec = self.specs[name]
        if value is None:
            return '-'
        if isinstance(value, str):
            return value
        try:
            value = float(value)
        except (TypeError, ValueError):
            return str(value)
        if not math.isfinite(value):
            return '-' if math.isnan(value) else ('inf' if value > 0 else '-inf')
        shown = value * spec.scale
        try:
            return format(shown, spec.fmt)
        except ValueError:  # integer formats such as 'd'
            return format(int(round(shown)), spec.fmt)

    def _auto_state(self, name: str) -> str:
        spec = self.specs[name]
        value = self._values.get(name)
        if value is None or isinstance(value, str):
            return 'ok'
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 'ok'
        if not math.isfinite(value):
            return 'ok'
        if (spec.lo is not None and value < spec.lo) or (
            spec.hi is not None and value > spec.hi
        ):
            return 'error' if spec.hard else 'warn'
        return 'ok'

    def _refresh(self, name: str):
        label, value = self._cells[name]
        value.setText(self.format(name, self._values.get(name)))
        state, message = self._states.get(name, (self._auto_state(name), ''))
        color = QColor(COLORS['dim'] if self._stale else STATE_COLORS[state])
        value.setForeground(color)
        label.setForeground(
            QColor(STATE_COLORS[state]) if state != 'ok' else QColor(COLORS['text'])
        )
        spec = self.specs[name]
        tip = message or spec.tooltip
        if state != 'ok' and not message:
            bounds = ', '.join(
                text
                for text in (
                    f'min {spec.lo:g}' if spec.lo is not None else '',
                    f'max {spec.hi:g}' if spec.hi is not None else '',
                )
                if text
            )
            tip = f'Outside the recommended range ({bounds})'
        for item in (label, value):
            item.setToolTip(tip)
        font = value.font()
        font.setBold(True)
        value.setFont(font)

    def set_values(
        self, values: Mapping[str, Any], states: Mapping[str, str] | None = None
    ):
        """Show ``values``; names not in the table are appended with default formatting."""
        new = [name for name in values if name not in self.specs]
        if new:
            self.specs.update({name: ResultSpec(name) for name in new})
            self._rebuild()
        self._values.update(values)
        self._stale = False
        for name in values:
            self._states.pop(name, None)
        for name, state in (states or {}).items():
            self._states[name] = (state, '')
        for name in self.specs:
            self._refresh(name)

    def set_state(self, name: str, state: str, message: str = ''):
        """Force the state (``'ok'``, ``'warn'``, ``'error'``) and tooltip of a row."""
        if name not in self.specs:
            return
        self._states[name] = (state, message)
        self._refresh(name)

    def set_stale(self, stale: bool = True):
        """Dim the numbers (while a new solution is being computed)."""
        if stale != self._stale:
            self._stale = stale
            for name in self.specs:
                self._refresh(name)

    def values(self) -> dict[str, Any]:
        return dict(self._values)

    def text(self, name: str) -> str:
        """Displayed text of the value of ``name``."""
        return self._cells[name][1].text()


# *** Status
class StatusBanner(QLabel):
    """One-line status: idle, solving, converged, warning or failed."""

    STYLES = {
        'idle': COLORS['dim'],
        'solving': COLORS['accent'],
        'converged': COLORS['ok'],
        'warning': COLORS['warn'],
        'failed': COLORS['error'],
    }

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = 'idle'
        # Fixed one-line box: wrapping text would change the height (and so the layout)
        # every time the message changes.
        self.setWordWrap(False)
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._dots = 0
        self._base = ''
        self._timer = QTimer(self)
        self._timer.setInterval(350)
        self._timer.timeout.connect(self._animate)
        self.set_state('idle', 'Ready')

    def minimumSizeHint(self) -> QSize:
        return QSize(100, 32)  # long messages are clipped, never widen the window

    def set_state(self, state: str, text: str = ''):
        if state not in self.STYLES:
            raise ValueError(f'unknown state {state!r}')
        self.state = state
        color = self.STYLES[state]
        self.setStyleSheet(
            f'color: {color}; font-weight: bold; padding: 4px 10px;'
            f' border: 1px solid {color}; border-radius: 8px;'
        )
        self._base = text
        self._dots = 0
        self.setToolTip(text)
        super().setText(text)
        if state == 'solving':
            self._timer.start()
        else:
            self._timer.stop()

    def _animate(self):
        self._dots = (self._dots + 1) % 4
        super().setText(self._base + '.' * self._dots)

    def solving(self, text: str = 'Solving'):
        self.set_state('solving', text)

    def converged(self, text: str = 'Converged'):
        self.set_state('converged', text)

    def warning(self, text: str):
        self.set_state('warning', text)

    def failed(self, text: str = 'Solve failed'):
        self.set_state('failed', text)


# *** Background solving
class SolveFailed(Exception):
    """Raise from a solve callable to report a (non-crash) failure with a message."""


class _Job(QThread):
    done = pyqtSignal(int, object, str, str)  # ticket, result, message, traceback

    def __init__(self, ticket: int, fn: Callable, args: tuple, kwargs: dict, parent):
        super().__init__(parent)
        self.ticket = ticket
        self._call = (fn, args, kwargs)

    def run(self):
        fn, args, kwargs = self._call
        try:
            result = fn(*args, **kwargs)
        except SolveFailed as error:
            self.done.emit(self.ticket, None, str(error) or 'Solve failed', '')
        except BaseException as error:  # noqa: BLE001 - reported to the GUI
            self.done.emit(
                self.ticket,
                None,
                f'{type(error).__name__}: {error}',
                traceback.format_exc(),
            )
        else:
            self.done.emit(self.ticket, result, '', '')


class SolveWorker(QObject):
    """Runs ``fn(*args, **kwargs)`` in a ``QThread``, newest request wins.

    ``request(*args, **kwargs)`` is debounced (``debounce_ms``). Only one job runs at a
    time; requests that arrive meanwhile are merged into the latest one, which starts
    when the running job ends. A result is delivered only if no newer request exists
    (stale results are dropped). Signals (GUI thread): ``started()``,
    ``result_ready(object)``, ``failed(message, traceback)`` and ``busy_changed(bool)``.
    ``fn`` runs in another thread: it must not touch widgets, and the objects it uses
    (casadi, CoolProp) must not be used elsewhere meanwhile.
    """

    deliver_stale = False  # True: show intermediate results of superseded requests
    started = pyqtSignal()
    result_ready = pyqtSignal(object)
    failed = pyqtSignal(str, str)
    busy_changed = pyqtSignal(bool)

    def __init__(self, fn: Callable, debounce_ms: int = SOLVE_DEBOUNCE_MS, parent=None):
        super().__init__(parent)
        self.fn = fn
        self._pending: tuple[tuple, dict] | None = None
        self._ticket = 0  # of the newest request
        self._job: _Job | None = None
        self._busy = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(debounce_ms)
        self._timer.timeout.connect(self._start_pending)

    @property
    def busy(self) -> bool:
        """True while a job runs or a request waits."""
        return self._busy

    def _set_busy(self, busy: bool):
        if busy != self._busy:
            self._busy = busy
            self.busy_changed.emit(busy)

    def request(self, *args, **kwargs):
        """Ask for a solve with these arguments (replaces any waiting request)."""
        self._ticket += 1
        self._pending = (args, kwargs)
        self._set_busy(True)
        if not self._timer.isActive():  # throttle: a steady stream must not starve it
            self._timer.start()

    def flush(self):
        """Skip the debounce wait."""
        if self._timer.isActive():
            self._timer.stop()
            self._start_pending()

    def _start_pending(self):
        if self._job is not None or self._pending is None:
            return  # started when the running job ends
        args, kwargs = self._pending
        self._pending = None
        job = _Job(self._ticket, self.fn, args, kwargs, self)
        job.done.connect(self._on_done)
        job.finished.connect(job.deleteLater)
        self._job = job
        self.started.emit()
        job.start()

    def _on_done(self, ticket: int, result: object, message: str, trace: str):
        job, self._job = self._job, None
        if job is not None:
            job.wait()
        stale = ticket != self._ticket  # a newer request exists
        if stale and self.deliver_stale and not message:
            self.result_ready.emit(result)  # progressive update while dragging
        if stale:
            self._start_pending()  # newest one now (debounce already elapsed or running)
            if self._pending is None and self._job is None:
                self._set_busy(False)
            return
        if message:
            self.failed.emit(message, trace)
        else:
            self.result_ready.emit(result)
        if self._pending is None and self._job is None:
            self._set_busy(False)

    def wait_idle(self, timeout_ms: int = 60000) -> bool:
        """Process events until idle (tests, scripts). ``False`` on timeout."""
        import time

        app = QApplication.instance()
        end = time.monotonic() + timeout_ms / 1000
        self.flush()
        while self._busy and time.monotonic() < end:
            if app is not None:
                app.processEvents()
            self.flush()
            time.sleep(0.005)
        if app is not None:
            app.processEvents()
        return not self._busy

    def shutdown(self):
        """Cancel waiting requests and wait for the running job (call on close)."""
        self._timer.stop()
        self._pending = None
        job, self._job = self._job, None
        if job is not None:
            try:
                job.done.disconnect(self._on_done)
            except TypeError:
                pass
            job.wait()
        self._busy = False


# *** Window
class DesignWindow(QMainWindow):
    """Base window of a design-loop app.

    Layout: a left column (optional ``FluidPanel`` and ``InletPanel``, then the
    ``ParamPanel``), a tabbed centre filled with ``add_view`` / ``add_page`` and, below,
    the ``StatusBanner`` and the ``ResultsTable``.

    Override in a subclass:

    * ``solve(state)`` - worker thread, returns the result. ``state`` is
      ``{'params': {name: value}, 'fluid': FluidChoice | None, 'inlet': (Pt, Tt) | None}``.
      Raise ``SolveFailed(message)`` (or any exception) to report failure.
    * ``on_result(result)`` - GUI thread: update views and tables; return a list of
      warning strings (or ``None``) which turn the banner amber.
    * ``on_failure(message)``, ``on_param_changed(name, value)`` (to couple parameters),
      ``extra_setup()`` / ``apply_extra_setup(data)`` (additional JSON setup content).

    ``request_solve()`` re-solves with the current state; ``set_params({...})`` changes
    parameters programmatically (and solves unless ``solve=False``).
    """

    def __init__(
        self,
        title: str,
        params: Sequence[ParamSpec],
        fluid: FluidChoice | None = None,
        inlet: tuple[float, float] | None = None,
        results: Sequence[ResultSpec] = (),
        result_columns: int = 3,
        size: tuple[int, int] = (1500, 950),
        auto_solve: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(*size)
        self.auto_solve = auto_solve
        self.title = title

        self.params = ParamPanel(params)
        self.fluid_panel: FluidPanel | None = None
        self.inlet_panel: InletPanel | None = None
        self.banner = StatusBanner()
        self.results_table = ResultsTable(results, columns=result_columns)
        self.worker = SolveWorker(self._run_solve, parent=self)
        self.worker.deliver_stale = True  # smooth feedback while dragging
        self._defaults_fluid = fluid
        self._defaults_inlet = inlet

        # Left column
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(4, 4, 4, 4)
        self._left_layout = left_layout
        if fluid is not None:
            self.fluid_panel = FluidPanel(fluid)
            self.fluid_panel.changed.connect(self._on_panel_changed)
            left_layout.addWidget(self.fluid_panel)
        if inlet is not None:
            self.inlet_panel = InletPanel(*inlet)
            self.inlet_panel.changed.connect(self._on_panel_changed)
            left_layout.addWidget(self.inlet_panel)
        param_box = QWidget()
        box_layout = QVBoxLayout(param_box)
        box_layout.setContentsMargins(8, 8, 8, 8)
        box_layout.addWidget(self.params)
        _enclose(param_box, 'paramBox')
        left_layout.addWidget(param_box, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Wider content (large fonts) scrolls instead of being clipped.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setMinimumWidth(PANEL_WIDTH + 20)

        # Centre and bottom
        self.tabs = QTabWidget()
        bottom = QWidget()
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.addWidget(self.banner)
        bottom_layout.addWidget(self.results_table, 1)
        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.tabs)
        right.addWidget(bottom)
        right.setStretchFactor(0, 4)
        right.setStretchFactor(1, 1)
        right.setChildrenCollapsible(False)
        self._right = right
        self._sized = False

        root = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(scroll)
        root.addWidget(right)
        root.setStretchFactor(1, 4)
        root.setSizes([PANEL_WIDTH + 40, size[0] - PANEL_WIDTH - 40])
        root.setChildrenCollapsible(False)
        root.setHandleWidth(8)
        self.setCentralWidget(root)

        self.params.changed.connect(self._on_param_edited)
        self.worker.started.connect(self._on_started)
        self.worker.result_ready.connect(self._on_result_ready)
        self.worker.failed.connect(self._on_failed)
        self._build_menu()

    # --- building blocks for subclasses
    def add_view(self, title: str, widget: QWidget) -> QWidget:
        """Add ``widget`` as a tab."""
        self.tabs.addTab(widget, title)
        return widget

    def add_page(
        self,
        title: str,
        widgets: Sequence[QWidget],
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        stretch: Sequence[int] | None = None,
    ) -> QSplitter:
        """Add a tab whose ``widgets`` share the page in a splitter."""
        splitter = QSplitter(orientation)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        for k, widget in enumerate(widgets):
            splitter.addWidget(widget)
            splitter.setStretchFactor(k, stretch[k] if stretch else 1)
        self.tabs.addTab(splitter, title)
        return splitter

    def add_left_panel(self, widget: QWidget, index: int | None = None):
        """Insert an extra panel in the left column (default: above the parameters)."""
        count = self._left_layout.count()
        self._left_layout.insertWidget(count - 1 if index is None else index, widget)

    def define_results(self, specs: Sequence[ResultSpec]):
        self.results_table.define(specs)

    # --- state
    def fluid(self) -> FluidChoice | None:
        return self.fluid_panel.fluid if self.fluid_panel is not None else None

    def inlet(self) -> tuple[float, float] | None:
        panel = self.inlet_panel
        return (panel.pressure, panel.temperature) if panel is not None else None

    def state(self) -> dict[str, Any]:
        """Snapshot handed to ``solve``."""
        return {
            'params': self.params.values(),
            'fluid': self.fluid(),
            'inlet': self.inlet(),
        }

    def set_params(self, values: Mapping[str, float], solve: bool = True):
        """Change parameters from code (e.g. a dragged point); re-solves by default."""
        self.params.set_values(values)
        if solve:
            self.request_solve()

    # --- solving
    def request_solve(self):
        """Solve with the current state (debounced, in the background)."""
        self.worker.request(self.state())

    def _run_solve(self, state: dict[str, Any]):
        return self.solve(state)

    def solve(self, state: dict[str, Any]) -> Any:
        """Worker thread: compute the result for ``state``. Override."""
        raise NotImplementedError

    def on_result(self, result: Any) -> Sequence[str] | None:
        """GUI thread: show ``result``; return warning messages. Override."""
        return None

    def on_failure(self, message: str):
        """GUI thread: a solve failed. The banner is already red. Override if needed."""

    def on_param_changed(self, name: str, value: float):
        """GUI thread: the user changed a parameter (before the solve). Override."""

    def _on_param_edited(self, name: str, value: float):
        self.on_param_changed(name, value)
        if self.auto_solve:
            self.request_solve()

    def _on_panel_changed(self, *_args):
        if self.auto_solve:
            self.request_solve()

    def _on_started(self):
        self.banner.solving()
        self.results_table.set_stale(True)

    def _on_result_ready(self, result: object):
        try:
            warnings = self.on_result(result)
        except Exception as error:  # noqa: BLE001 - a plotting bug must not kill the app
            traceback.print_exc()
            self.banner.failed(f'Display error: {error}')
            return
        self.results_table.set_stale(False)
        if warnings:
            self.banner.warning('; '.join(warnings))
        else:
            self.banner.converged()

    def _on_failed(self, message: str, trace: str):
        if trace:
            print(trace, file=sys.stderr)
        self.results_table.set_stale(True)
        self.banner.failed(message)
        self.on_failure(message)

    # --- setup files, screenshot, menu
    def extra_setup(self) -> dict[str, Any]:
        """Extra JSON-serializable content stored in exported setups. Override."""
        return {}

    def apply_extra_setup(self, data: Mapping[str, Any]):
        """Restore what ``extra_setup`` returned. Override."""

    def setup_dict(self) -> dict[str, Any]:
        fluid, inlet = self.fluid(), self.inlet()
        return {
            'app': self.title,
            'params': self.params.values(),
            'fluid': asdict(fluid) if fluid is not None else None,
            'inlet': {'pressure': inlet[0], 'temperature': inlet[1]} if inlet else None,
            'extra': self.extra_setup(),
        }

    def apply_setup(self, data: Mapping[str, Any], solve: bool = True):
        self.params.set_values(data.get('params', {}))
        if data.get('fluid') and self.fluid_panel is not None:
            self.fluid_panel.set_fluid(FluidChoice(**data['fluid']))
        if data.get('inlet') and self.inlet_panel is not None:
            self.inlet_panel.set_conditions(
                data['inlet']['pressure'], data['inlet']['temperature']
            )
        self.apply_extra_setup(data.get('extra', {}))
        if solve:
            self.request_solve()

    def export_setup(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            name, _ = QFileDialog.getSaveFileName(
                self, 'Export setup', f'{self.title}.json', 'Setup (*.json)'
            )
            if not name:
                return None
            path = name
        Path(path).write_text(json.dumps(self.setup_dict(), indent=2))
        return Path(path)

    def import_setup(self, path: str | Path | None = None) -> bool:
        if path is None:
            name, _ = QFileDialog.getOpenFileName(
                self, 'Import setup', '', 'Setup (*.json)'
            )
            if not name:
                return False
            path = name
        try:
            data = json.loads(Path(path).read_text())
            self.apply_setup(data)
        except Exception as error:  # noqa: BLE001
            QMessageBox.warning(self, 'Import failed', str(error))
            return False
        return True

    def save_screenshot(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            name, _ = QFileDialog.getSaveFileName(
                self, 'Save screenshot', f'{self.title}.png', 'Image (*.png)'
            )
            if not name:
                return None
            path = name
        QApplication.processEvents()
        self.grab().save(str(path))
        return Path(path)

    def reset(self, solve: bool = True):
        """Restore parameters, fluid and inlet to the values at construction."""
        self.params.reset()
        if self._defaults_fluid is not None and self.fluid_panel is not None:
            self.fluid_panel.set_fluid(self._defaults_fluid)
        if self._defaults_inlet is not None and self.inlet_panel is not None:
            self.inlet_panel.set_conditions(*self._defaults_inlet)
        if solve:
            self.request_solve()

    def _build_menu(self):
        menu_bar = self.menuBar()
        assert menu_bar is not None
        menu = menu_bar.addMenu('&File')
        assert menu is not None
        entries: list[tuple[str, Callable, str]] = [
            ('Export setup...', self.export_setup, 'Ctrl+E'),
            ('Import setup...', self.import_setup, 'Ctrl+I'),
            ('Save screenshot...', self.save_screenshot, 'Ctrl+P'),
            ('Reset to defaults', self.reset, 'Ctrl+R'),
        ]
        for text, handler, shortcut in entries:
            action = QAction(text, self)
            action.setShortcut(shortcut)
            action.triggered.connect(lambda _checked=False, h=handler: h())
            menu.addAction(action)
        menu.addSeparator()
        quit_action = QAction('Quit', self)
        quit_action.setShortcut('Ctrl+Q')
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._sized:  # room for every result row at first show
            self._sized = True
            total = sum(self._right.sizes())
            need = (
                self.banner.sizeHint().height() + self.results_table.sizeHint().height()
            )
            need = min(max(need + 16, 90), total // 2)
            self._right.setSizes([total - need, need])

    def closeEvent(self, event):
        self.worker.shutdown()
        super().closeEvent(event)


# *** Application runner
def run_app(
    make_backend: Callable[[], Any],
    make_window: Callable[[Any], QWidget],
    splash: bool = True,
    argv: Sequence[str] | None = None,
) -> int:
    """Start the Qt app: build the backend in a thread under the splash, then the window.

    ``make_backend()`` runs in a worker thread (slow first solve); ``make_window(backend)``
    runs in the GUI thread and returns the window to show. Blocks in the event loop and
    returns its exit code.
    """
    app = create_app(argv)
    result: list[Any] = []
    errors: list[BaseException] = []

    def build():
        try:
            result.append(make_backend())
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    thread = threading.Thread(target=build, daemon=True)
    thread.start()
    screen = make_splash() if splash else None
    if screen is not None:
        screen.show()
        animate_splash(app, screen, thread)
    else:
        thread.join()
    if errors:
        raise errors[0]
    window = make_window(result[0])
    window.show()
    if screen is not None:
        screen.finish(window)
    return app.exec()


# *** Demo
def _demo_window() -> DesignWindow:
    """Toy backend: damped sinusoid with a three-term loss budget."""
    specs = [
        ParamSpec(
            'amp', 'Amplitude', 'V', 0.1, 5.0, 0.1, 1.0, 'Peak value', 2, group='Signal'
        ),
        ParamSpec.angle(
            'phase', 'Phase', -math.pi, math.pi, default=0.5, group='Signal'
        ),
        ParamSpec.rpm(
            'speed',
            'Speed',
            min=10.0,
            max=1000.0,
            step=5.0,
            default=300.0,
            group='Machine',
        ),
        ParamSpec('damp', 'Damping', '1/s', 0.0, 2.0, 0.05, 0.3, group='Machine'),
        ParamSpec('kind', 'Envelope', default=0, choices=('exp', 'lin'), group='Model'),
        ParamSpec(
            'order', 'Variant', default=1, choices=('a', 'b', 'c'), group='Model'
        ),
    ]

    class Demo(DesignWindow):
        def __init__(self):
            super().__init__(
                'Design demo',
                specs,
                fluid=FluidChoice(),
                inlet=(2e5, 300.0),
                results=[
                    ResultSpec('peak', 'Peak', 'V', '.3f', hi=4.0),
                    ResultSpec('energy', 'Energy', 'J', '.3g'),
                    ResultSpec('eta', 'Efficiency', '%', '.1f', scale=100, lo=0.8),
                    ResultSpec('freq', 'Frequency', 'Hz', '.2f'),
                    ResultSpec('note', 'Note'),
                ],
            )
            self.canvas = MplCanvas()
            self.losses = LossBarChart(xlabel='Loss [-]')
            self.add_page('Plots', [self.canvas, self.losses], stretch=(3, 2))
            self.add_view('Second tab', MplCanvas())
            self.request_solve()

        def solve(self, state):
            p = state['params']
            if p['damp'] > 1.9:
                raise SolveFailed('Damping too large for the toy model')
            t = np.linspace(0, 10, 600)
            env = (
                np.exp(-p['damp'] * t)
                if p['kind'] < 0.5
                else np.clip(1 - p['damp'] * t / 5, 0, 1)
            )
            y = p['amp'] * env * np.sin(p['speed'] * 0.05 * t + p['phase'])
            eta = float(1 - 0.1 * p['damp'] - 0.05 * p['amp'] / 5)
            return {
                't': t,
                'y': y,
                'peak': float(np.max(np.abs(y))),
                'energy': float(np.trapezoid(y**2, t)),
                'eta': eta,
                'freq': p['speed'] / (2 * np.pi),
                'loss': {
                    'friction': [0.02 * p['damp'], 0.03 * p['damp']],
                    'leak': [0.01 * p['amp'], 0.015 * p['amp']],
                    'mix': [0.005, 0.007],
                },
            }

        def on_result(self, r):
            self.canvas.clear_axes()
            self.canvas.ax.plot(r['t'], r['y'])
            self.canvas.ax.set_xlabel('t [s]')
            self.canvas.ax.set_ylabel('y [V]')
            self.canvas.redraw()
            self.losses.set_data(['Stator', 'Rotor'], r['loss'], title='Losses')
            self.results_table.set_values(
                {k: r[k] for k in ('peak', 'energy', 'eta', 'freq')} | {'note': 'toy'}
            )
            return ['Efficiency below 80 %'] if r['eta'] < 0.8 else None

    return Demo()


def main():
    """Run the toy demo."""
    app = create_app(sys.argv)
    window = _demo_window()
    window.show()
    app.exec()


if __name__ == '__main__':
    main()
