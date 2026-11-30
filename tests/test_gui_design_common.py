"""Offscreen tests of the shared design-loop GUI widgets."""

import math
import os
import threading
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest

pytest.importorskip('PyQt6')

from adet.gui.design import common as c  # noqa: E402
from adet.gui.design.launch import APPS  # noqa: E402
from adet.gui.design.launch import main as launch_main  # noqa: E402


@pytest.fixture(scope='module')
def app():
    return c.create_app([])


def test_param_spec_scaling():
    spec = c.ParamSpec.angle('a', 'Angle', min=0.0, max=math.pi, default=1.0)
    assert spec.to_display(math.pi) == pytest.approx(180.0)
    assert spec.from_display(90.0) == pytest.approx(math.pi / 2)
    rpm = c.ParamSpec.rpm('n', 'Speed', min=0.0, max=1000.0)
    assert rpm.to_display(2 * math.pi) == pytest.approx(60.0)
    offset = c.ParamSpec('t', 'T', scale=1.0, offset=-273.15)
    assert offset.from_display(offset.to_display(300.0)) == pytest.approx(300.0)


def test_param_panel_signals(app):
    specs = [
        c.ParamSpec('x', 'X', 'm', 0.0, 10.0, 0.5, 2.0, decimals=2, group='A'),
        c.ParamSpec.angle('beta', 'Beta', 0.0, math.pi, default=1.0, group='B'),
        c.ParamSpec('mode', 'Mode', default=1, choices=('a', 'b'), group='B'),
        c.ParamSpec('kind', 'Kind', default=2, choices=('a', 'b', 'c'), group='B'),
    ]
    panel = c.ParamPanel(specs)
    seen: list[tuple[str, float]] = []
    panel.changed.connect(lambda n, v: seen.append((n, v)))
    # programmatic changes are silent
    panel.set_value('x', 5.0)
    panel.set_value('beta', math.pi / 2)
    assert seen == []
    assert panel.value('x') == pytest.approx(5.0)
    assert panel.value('beta') == pytest.approx(math.pi / 2)
    assert panel.values()['mode'] == 1.0 and panel.values()['kind'] == 2.0
    # user edit through the spin box (displayed unit) and the slider
    row = panel._rows['beta']
    assert row.spin is not None and row.slider is not None
    row.spin.setValue(45.0)
    assert seen[-1] == ('beta', pytest.approx(math.pi / 4))
    row.slider.setValue(c.SLIDER_STEPS)
    assert seen[-1][0] == 'beta' and seen[-1][1] == pytest.approx(math.pi)
    assert row.spin.value() == pytest.approx(180.0)
    n_seen = len(seen)
    combo = panel._rows['kind'].combo
    assert combo is not None
    combo.setCurrentIndex(0)
    assert seen[n_seen:] == [('kind', 0.0)]
    switch = panel._rows['mode'].switch
    assert switch is not None
    switch.setChecked(False)
    assert seen[-1] == ('mode', 0.0)
    # clamping, reset, warnings, range
    panel.set_value('x', 99.0)
    assert panel.value('x') == pytest.approx(10.0)
    panel.reset()
    assert panel.value('x') == pytest.approx(2.0)
    panel.set_range('x', 0.0, 4.0)
    panel.set_value('x', 9.0)
    assert panel.value('x') == pytest.approx(4.0)
    panel.set_warning('x', 'too large')
    panel.clear_warnings()
    with pytest.raises(ValueError):
        panel.add_specs([specs[0]])


def test_results_table(app):
    table = c.ResultsTable(
        [
            c.ResultSpec('eta', 'Efficiency', '%', '.1f', scale=100, lo=0.8),
            c.ResultSpec('mach', 'Mach', '-', '.2f', hi=1.4, hard=True),
            c.ResultSpec('n', 'Blades', '', 'd'),
        ],
        columns=2,
    )
    table.set_values(
        {'eta': 0.9, 'mach': 1.5, 'n': 23, 'text': 'hello', 'nan': float('nan')}
    )
    assert table.text('eta') == '90.0'
    assert table.text('mach') == '1.50'
    assert table.text('n') == '23'
    assert table.text('text') == 'hello'
    assert table.text('nan') == '-'
    assert table._auto_state('eta') == 'ok'
    assert table._auto_state('mach') == 'error'
    table.set_values({'eta': 0.5})
    assert table._auto_state('eta') == 'warn'
    table.set_state('eta', 'ok', 'accepted')
    assert table._states['eta'] == ('ok', 'accepted')
    table.set_stale(True)
    table.set_stale(False)


def test_status_banner(app):
    banner = c.StatusBanner()
    banner.solving()
    assert banner.state == 'solving'
    banner.converged()
    assert banner.state == 'converged' and not banner._timer.isActive()
    banner.warning('careful')
    banner.failed('boom')
    assert banner.text() == 'boom'
    with pytest.raises(ValueError):
        banner.set_state('nope')


def test_loss_bar_chart(app):
    chart = c.LossBarChart()
    series = {'profile': [0.02, 0.03], 'secondary': [0.01, float('nan')]}
    chart.set_data(['Stator', 'Rotor'], series)
    chart.set_data(['Stator', 'Rotor'], series, mode='grouped', title='t')
    chart.redraw(now=True)
    with pytest.raises(ValueError):
        chart.set_data(['a'], {'b': [1.0]}, mode='nope')


def test_solve_worker_drops_stale_results(app):
    calls: list[int] = []
    results: list[int] = []
    failures: list[str] = []

    def work(n: int) -> int:
        calls.append(n)
        time.sleep(0.05)
        if n < 0:
            raise c.SolveFailed('negative')
        if n == 99:
            raise RuntimeError('bug')
        return n * 2

    worker = c.SolveWorker(work, debounce_ms=10)
    worker.result_ready.connect(results.append)
    worker.failed.connect(lambda m, t: failures.append(m))
    worker.request(1)
    worker.request(2)
    worker.request(3)  # merged by the debounce: only 3 runs
    assert worker.wait_idle(5000)
    assert results == [6] and calls == [3]
    # a request made while a job runs: the running one is stale, the newest wins
    worker.request(10)
    worker.flush()
    time.sleep(0.01)
    worker.request(11)
    assert worker.wait_idle(5000)
    assert results[-1] == 22 and 20 not in results
    worker.request(-1)
    assert worker.wait_idle(5000)
    assert failures == ['negative']
    worker.request(99)
    assert worker.wait_idle(5000)
    assert failures[-1].startswith('RuntimeError: bug')
    worker.shutdown()


def test_solve_worker_runs_off_the_gui_thread(app):
    threads: list[int] = []
    worker = c.SolveWorker(lambda: threads.append(threading.get_ident()), debounce_ms=1)
    worker.request()
    assert worker.wait_idle(5000)
    assert threads and threads[0] != threading.get_ident()
    worker.shutdown()


def test_design_window_flow_and_setup(app, tmp_path):
    window = c._demo_window()
    window.show()
    assert window.worker.wait_idle(20000)
    assert window.banner.state == 'converged'
    assert window.results_table.text('peak') != '-'
    # a change triggers a solve with the new value
    window.set_params({'amp': 2.0})
    assert window.worker.wait_idle(20000)
    assert float(window.results_table.text('peak')) > 1.5
    # a failing solve turns the banner red, a later good one recovers
    window.set_params({'damp': 1.95})
    assert window.worker.wait_idle(20000)
    assert window.banner.state == 'failed'
    window.set_params({'damp': 0.3})
    assert window.worker.wait_idle(20000)
    assert window.banner.state == 'converged'
    # export / import round trip
    window.set_params({'amp': 3.0, 'phase': 1.0}, solve=False)
    path = window.export_setup(tmp_path / 'setup.json')
    assert path is not None and path.exists()
    window.reset(solve=False)
    assert window.params.value('amp') == pytest.approx(1.0)
    assert window.import_setup(path)
    assert window.params.value('amp') == pytest.approx(3.0)
    assert window.params.value('phase') == pytest.approx(1.0)
    assert window.worker.wait_idle(20000)
    shot = window.save_screenshot(tmp_path / 'shot.png')
    assert shot is not None and shot.stat().st_size > 1000
    assert window.state()['inlet'] == (pytest.approx(2e5), pytest.approx(300.0))
    window.close()


def test_launcher_names(app):
    assert set(APPS) == {'turbine', 'compressor', 'demo'}
    with pytest.raises(SystemExit):
        launch_main(['nonexistent'])
