"""Tests of the headless turbine stage backend and of its offscreen window."""

import math
import os
from dataclasses import replace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest

from adet.gui.design.turbine_backend import (
    PARAMS,
    FluidChoice,
    TurbineBackend,
    TurbineConfig,
    active_params,
    psi_opt,
    rolls_royce,
    smith_lewis,
    stage_angles,
)


SIMPLE = TurbineConfig(
    fluid=FluidChoice(), loss_model='simple', pitch_mode='zweifel'
)  # constant loss coefficients on an ideal gas: fast and exactly checkable


@pytest.fixture(scope='module')
def backend() -> TurbineBackend:
    """A solved stage with the default parameters; tests must restore what they set."""
    return TurbineBackend(SIMPLE)


@pytest.fixture
def fresh() -> TurbineBackend:
    return TurbineBackend(SIMPLE)


# === Lecture relations
def test_smith_lines():
    assert smith_lewis(0.0) == pytest.approx(1.0)
    assert smith_lewis(0.5) == pytest.approx(math.sqrt(2.0))
    assert rolls_royce(0.5) == pytest.approx(0.65 * math.sqrt(2.0))
    # For R = 0.5 the general expression is the Smith-Lewis one
    phi = np.linspace(0.2, 1.2, 7)
    assert psi_opt(phi, 0.5) == pytest.approx(smith_lewis(phi))
    # The expression as printed on slide 13 is symmetric about R = 0.5
    assert psi_opt(0.6, 0.3) == pytest.approx(psi_opt(0.6, 0.7))
    assert psi_opt(0.6, 0.3) > psi_opt(0.6, 0.5)


def test_stage_angles_match_solution(backend):
    res = backend.results()
    angles = stage_angles(res['phi'], res['psi'], res['reaction'])
    # A rotor turning the other way (mirror root) has all the angles reversed
    sign = res['rotation']
    assert math.degrees(angles['alpha_stator_exit']) == pytest.approx(
        sign * res['alpha1_deg'], abs=1e-4
    )
    assert math.degrees(angles['beta_rotor_exit']) == pytest.approx(
        sign * res['beta3_deg'], abs=1e-4
    )
    assert math.degrees(angles['beta_rotor_inlet']) == pytest.approx(
        sign * res['beta2_in_deg'], abs=1e-4
    )


# === Solution
def test_default_solution(backend):
    res = backend.results()
    assert backend.converged
    assert res['phi'] == pytest.approx(PARAMS['phi'].default)
    assert res['psi'] == pytest.approx(PARAMS['psi'].default)
    assert res['reaction'] == pytest.approx(PARAMS['reaction'].default)
    assert 0.85 < res['eta_tt'] < 0.95
    assert res['eta_ts'] < res['eta_tt']
    assert res['pr_tt'] > 1.0
    assert res['rpm'] > 0
    # The placeholder losses are the imposed coefficients, and they are the ones
    # that the post-processing finds again from the thermodynamic states
    assert res['zeta_s'] == pytest.approx(PARAMS['zeta_s'].default, rel=1e-5)
    assert res['zeta_r'] == pytest.approx(PARAMS['zeta_r'].default, rel=1e-5)
    # Pitch from the Zweifel criterion
    assert res['zweifel_s'] == pytest.approx(PARAMS['zweifel_s'].default, rel=1e-4)
    assert res['zweifel_r'] == pytest.approx(PARAMS['zweifel_r'].default, rel=1e-4)
    # Mean line velocity triangles: Vm constant, W = V - U
    s = backend.snapshot().stations
    assert s[1]['V_mer'] == pytest.approx(s[0]['V_mer'])
    assert s[3]['V_mer'] == pytest.approx(s[2]['V_mer'])
    assert s[3]['W_tan'] == pytest.approx(s[3]['V_tan'] - s[3]['U'])
    # Repeated stage: the exit swirl is the inlet swirl
    assert res['alpha3_deg'] == pytest.approx(res['alpha0_deg'], abs=1e-6)
    assert backend.warnings() == []


def test_work_matches_euler(backend):
    """psi = w / U^2 with w from the tangential velocities (slide 10)."""
    s = backend.snapshot().stations
    res = backend.results()
    work = s[2]['U'] * (s[2]['V_tan'] - s[3]['V_tan'])
    assert work == pytest.approx(res['work'], rel=1e-6)
    assert res['work'] / s[3]['U'] ** 2 == pytest.approx(res['psi'], rel=1e-6)


def test_set_param_and_newton(fresh):
    base = fresh.results()
    fresh.set_param('zeta_s', 0.12)
    assert fresh.solve()
    worse = fresh.results()
    assert worse['eta_tt'] < base['eta_tt']
    assert worse['zeta_s'] == pytest.approx(0.12, rel=1e-5)
    # The loss moved to the stator share of the breakdown
    assert fresh.loss_breakdown()['stator']['share'] > 0.5
    # A jump in the duty coefficients (continuation if Newton alone fails)
    fresh.set_params({'phi': 0.8, 'psi': 2.2})
    assert fresh.solve()
    res = fresh.results()
    assert res['phi'] == pytest.approx(0.8)
    assert res['psi'] == pytest.approx(2.2)
    angles = stage_angles(0.8, 2.2, 0.5)
    assert res['rotation'] * res['alpha1_deg'] == pytest.approx(
        math.degrees(angles['alpha_stator_exit'])
    )
    # Lecture: efficiency drops as flow and loading coefficients rise
    assert res['eta_tt'] < base['eta_tt']


def test_unknown_param_raises(fresh):
    with pytest.raises(KeyError):
        fresh.set_param('nonsense', 1.0)


def test_failed_solve_keeps_last_solution(fresh):
    before = fresh.results()['eta_tt']
    fresh.set_param('hub_tip', 0.95)
    fresh.set_param('mass_flow', 1000.0)
    fresh.set_param('rmid', 0.01)  # absurd annulus
    fresh.solve()
    fresh.set_params(
        {'hub_tip': PARAMS['hub_tip'].default, 'rmid': PARAMS['rmid'].default}
    )
    fresh.set_param('mass_flow', PARAMS['mass_flow'].default)
    assert fresh.solve()
    assert fresh.results()['eta_tt'] == pytest.approx(before, rel=1e-6)


def test_loss_breakdown_is_consistent(backend):
    loss = backend.loss_breakdown()
    assert loss['stator']['share'] + loss['rotor']['share'] == pytest.approx(1.0)
    total = loss['stator']['eta_loss'] + loss['rotor']['eta_loss']
    assert total == pytest.approx(loss['eta_loss'])
    assert loss['eta_loss'] == pytest.approx(1 - backend.results()['eta_tt'])
    # Slide 54: the rotor entropy rise is the larger one for these coefficients
    assert loss['rotor']['ds'] > loss['stator']['ds'] > 0


# === Build options
def test_active_params_by_mode():
    base = SIMPLE
    assert 'rmid' in active_params(base)
    assert 'rpm' not in active_params(base)
    assert 'zweifel_s' in active_params(base)
    assert 'nblades_s' not in active_params(base)
    assert 'alpha0' not in active_params(base)
    assert 'zeta_s' in active_params(base)
    other = TurbineConfig(
        speed_mode='rpm', pitch_mode='fixed', swirl_mode='fixed', loss_model='traupel'
    )
    assert 'rmid' not in active_params(other)
    assert 'rpm' in active_params(other)
    assert 'nblades_s' in active_params(other)
    assert 'alpha0' in active_params(other)
    assert 'zeta_s' not in active_params(other)


def test_rpm_mode():
    b = TurbineBackend(replace(SIMPLE, speed_mode='rpm'), {'rpm': 15000.0})
    res = b.results()
    assert res['rpm'] == pytest.approx(15000.0, rel=1e-6)
    # The radius is now a result
    assert res['r_mid'] != pytest.approx(PARAMS['rmid'].default, rel=1e-3)
    b.set_param('rpm', 12000.0)
    assert b.solve()
    assert b.results()['rpm'] == pytest.approx(12000.0, rel=1e-6)


def test_fixed_pitch_and_swirl():
    cfg = replace(SIMPLE, pitch_mode='fixed', swirl_mode='fixed')
    b = TurbineBackend(cfg, {'nblades_s': 28.0, 'nblades_r': 44.0, 'alpha0': 10.0})
    res = b.results()
    assert res['nblades_s'] == pytest.approx(28.0)
    assert res['nblades_r'] == pytest.approx(44.0)
    assert res['alpha0_deg'] == pytest.approx(10.0, abs=1e-6)
    # Not a repeated stage any more
    assert res['alpha3_deg'] != pytest.approx(res['alpha0_deg'], abs=0.5)
    b.set_param('nblades_s', 40.0)
    assert b.solve()
    assert b.results()['nblades_s'] == pytest.approx(40.0)
    assert b.results()['zweifel_s'] < res['zweifel_s']


def test_rebuild_keeps_parameters(fresh):
    fresh.set_param('zeta_r', 0.1)
    fresh.solve()
    fresh.rebuild(replace(SIMPLE, pitch_mode='fixed'))
    assert fresh.config.pitch_mode == 'fixed'
    assert fresh.params['zeta_r'] == 0.1
    assert fresh.results()['zeta_r'] == pytest.approx(0.1, rel=1e-5)


def test_real_gas():
    b = TurbineBackend(
        TurbineConfig(
            fluid=FluidChoice(ideal=False, name='Air', backend='HEOS'),
            loss_model='simple',
            pitch_mode='zweifel',
        )
    )
    res = b.results()
    assert 0.85 < res['eta_tt'] < 0.95
    assert res['re_s'] > 1e4  # the viscosity comes from CoolProp


def test_efficiency_map_restores_design(fresh):
    before = fresh.results()['eta_tt']
    phis, psis = np.array([0.4, 0.6]), np.array([1.5, 2.0])
    eta = fresh.efficiency_map(phis, psis)
    assert eta.shape == (2, 2)
    assert np.isfinite(eta).all()
    # Lecture 5: efficiency decreases with the loading coefficient
    assert (eta[1] < eta[0]).all()
    assert fresh.params['phi'] == PARAMS['phi'].default
    assert fresh.results()['eta_tt'] == pytest.approx(before, rel=1e-9)
    # ... and the backend still solves from the restored state
    fresh.set_param('phi', 0.55)
    assert fresh.solve()


def test_snapshot_is_plain(backend):
    snap = backend.snapshot()
    assert snap.converged
    assert len(snap.stations) == 4
    assert len(snap.geometry['rows']) == 2
    row = snap.geometry['rows'][0]
    assert row['pitch'] > 0 and row['axial_length'] > 0


# === Window
@pytest.fixture(scope='module')
def window(backend):
    pytest.importorskip('PyQt6')
    from adet.gui.design import turbine_app as ta
    from adet.gui.design.common import create_app

    app = create_app([])
    win = ta.TurbineWindow(backend, auto_map=False)
    win.show()
    assert win.worker.wait_idle(60000)
    yield win
    win.close()
    app.processEvents()


def test_window_shows_solution(window):
    assert window.banner.state == 'converged'
    assert window.results_table.text('eta_tt') != '-'
    assert 0.85 < float(window.results_table.text('eta_tt')) < 0.95
    assert window.smith.eta == pytest.approx(window.backend.results()['eta_tt'])


def test_window_param_change_and_point_drag(window):
    window.smith.point_moved.emit(0.7, 2.0)
    assert window.worker.wait_idle(60000)
    assert window.params.value('phi') == pytest.approx(0.7, abs=1e-3)
    assert window.params.value('psi') == pytest.approx(2.0, abs=1e-3)
    assert window.backend.results()['psi'] == pytest.approx(2.0, abs=1e-3)
    window.params.set_values({'phi': 0.5, 'psi': 1.5})
    window.request_solve()
    assert window.worker.wait_idle(60000)


def test_window_triangle_drag_changes_duty(window):
    reaction = window.params.value('reaction')
    # Making the stator exit flow less turned lowers alpha1 and raises the reaction
    window._on_alpha1_dragged(math.radians(60.0) * window._rotation())
    assert window.params.value('reaction') > reaction
    assert window.worker.wait_idle(60000)
    window.params.set_values({'reaction': 0.5})
    window.request_solve()
    assert window.worker.wait_idle(60000)
    # Dragging the rotor exit flow angle to the value it has leaves psi unchanged
    beta = math.radians(window.backend.results()['beta3_deg'])
    psi = window.params.value('psi')
    window._on_beta3_dragged(beta)
    assert window.params.value('psi') == pytest.approx(psi, abs=2e-3)
    assert window.worker.wait_idle(60000)


def test_window_model_choice_hides_params(window):
    assert window.params._rows['nblades_s'].isHidden()
    window.params.set_value('pitch_mode', 1)
    window.on_param_changed('pitch_mode', 1)
    assert not window.params._rows['nblades_s'].isHidden()
    assert window.params._rows['zweifel_s'].isHidden()
    window.params.set_value('pitch_mode', 0)
    window.on_param_changed('pitch_mode', 0)
    assert window.params._rows['zweifel_s'].isHidden() is False


def test_window_setup_roundtrip_and_screenshot(window, tmp_path):
    path = window.export_setup(tmp_path / 'setup.json')
    assert path is not None and path.exists()
    window.params.set_values({'phi': 0.9})
    assert window.import_setup(path)
    assert window.worker.wait_idle(60000)
    assert window.params.value('phi') == pytest.approx(0.5, abs=1e-3)
    shot = window.save_screenshot(tmp_path / 'turbine.png')
    assert shot is not None and shot.stat().st_size > 10_000


def test_window_efficiency_map(window):
    assert window.wait_map()
    assert window.smith._map is not None
    phis, psis, eta = window.smith._map
    assert np.isfinite(eta).sum() > 0.5 * eta.size
    # Changing a non-duty parameter makes the map outdated
    window.params.set_values({'aspect_s': 2.5})
    window.request_solve()
    assert window.worker.wait_idle(60000)
    assert window.smith._map_stale
    window.params.set_values({'aspect_s': PARAMS['aspect_s'].default})
    window.request_solve()
    assert window.worker.wait_idle(60000)


# === Traupel losses
@pytest.fixture(scope='module')
def traupel() -> TurbineBackend:
    return (
        TurbineBackend()
    )  # the default: Traupel losses, optimal solidity, CoolProp Air


def test_traupel_default_solution(traupel):
    res = traupel.results()
    assert traupel.config.loss_model == 'traupel'
    assert 0.80 < res['eta_tt'] < 0.95
    assert res['zeta_s'] > 0.02 and res['zeta_r'] > 0.02
    loss = traupel.loss_breakdown()
    for row in ('stator', 'rotor'):
        mech = loss[row]['mechanisms']
        assert {'profile', 'secondary'} <= set(mech)
        assert sum(mech.values()) == pytest.approx(loss[row]['ds'], rel=1e-6)


def test_traupel_trend_and_newton(traupel):
    base = traupel.results()['eta_tt']
    traupel.set_params({'phi': 0.8, 'psi': 2.2})
    assert traupel.solve()
    # Lecture 5: efficiency falls with flow and loading coefficient
    assert traupel.results()['eta_tt'] < base
    traupel.set_params({'phi': 0.5, 'psi': 1.5})
    assert traupel.solve()
    assert traupel.results()['eta_tt'] == pytest.approx(base, rel=1e-4)


def test_traupel_needs_real_gas():
    with pytest.raises(ValueError):
        TurbineBackend(TurbineConfig(fluid=FluidChoice(), loss_model='traupel'))
