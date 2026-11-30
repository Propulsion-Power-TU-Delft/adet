"""Tests of the centrifugal compressor design backend and window.

The reference is the test case of lecture 8, slides 53 and 63: R134a, 0.1 kg/s,
beta_tt = 3.65, Pt1 = 244 kPa, Tt1 = 273.15 K, phi_t1 = 0.064, psi = 0.64, with the
final design M_u2 = 1.56, M_w1,tip = 1.02 and a diffuser outlet radius of 18 mm.
"""

import logging
import os

import pytest

from adet.gui.design.compressor_backend import (
    CompressorBackend,
    CompressorConfig,
)

logging.disable(logging.WARNING)


@pytest.fixture(scope='module')
def backend() -> CompressorBackend:
    return CompressorBackend(CompressorConfig(loss_model='casey'))


def test_slide_63_numbers(backend):
    res = backend.results()
    assert backend.converged
    assert res['residual'] < 1e-6
    # Imposed duty
    assert res['beta_tt'] == pytest.approx(3.65, rel=1e-6)
    assert res['psi'] == pytest.approx(0.64, rel=1e-6)
    # Slide 63
    assert res['mach_u2'] == pytest.approx(1.56, abs=0.06)
    assert res['mach_w1_tip'] == pytest.approx(1.02, abs=0.04)
    assert res['r3'] == pytest.approx(0.018, abs=0.001)
    assert 170e3 < res['rpm'] < 200e3  # speed lines of 148 to 204 krpm
    assert 0.75 < res['eta_tt'] < 0.88


def test_casey_efficiency_closure(backend):
    res = backend.results()
    # The network polytropic efficiency is the one of the correlation
    assert res['eta_p'] == pytest.approx(res['eta_p_casey'], abs=0.01)
    # Slide 59, phi < 0.08: eta_max [1 - k1 d^2 - k2 d^4] + loading correction
    phi, mach = 0.064, res['mach_u2']
    d = 0.08 - phi
    load = phi * (mach - 0.8)
    eta = 0.86 * (1 - 27 * d**2 - 5000 * d**4) - 0.05 * load - 3 * load**2
    assert res['eta_p_casey'] == pytest.approx(eta, abs=1e-3)


def test_parameter_update_matches_fresh_design():
    updated = CompressorBackend(CompressorConfig(loss_model='casey'))
    updated.set_params({'psi': 0.7, 'pt_in': 200e3, 'beta_tt': 4.0})
    assert updated.solve()
    fresh = CompressorBackend(
        CompressorConfig(loss_model='casey'),
        {'psi': 0.7, 'pt_in': 200e3, 'beta_tt': 4.0},
    )
    a, b = updated.results(), fresh.results()
    for key in ('eta_tt', 'mach_u2', 'mach_w1_tip', 'rpm', 'd2', 'dht'):
        assert a[key] == pytest.approx(b[key], rel=1e-4), key


def test_simple_loss_model():
    back = CompressorBackend(CompressorConfig(loss_model='simple'))
    res = back.results()
    assert res['eta_impeller'] == pytest.approx(0.82, abs=1e-4)
    back.set_param('diff_loss', 0.2)
    assert back.solve()
    assert back.results()['eta_tt'] < res['eta_tt']


def test_large_jumps_converge(backend):
    for name, value, back in (
        ('phi_t1', 0.2, 0.064),
        ('beta_tt', 6.5, 3.65),
        ('alpha2', 52.0, 68.0),
    ):
        backend.set_param(name, value)
        assert backend.solve(), name
        backend.set_param(name, back)
        assert backend.solve(), name
    assert backend.results()['mach_u2'] == pytest.approx(1.53, abs=0.05)


def test_loss_breakdown_and_snapshot(backend):
    snap = backend.snapshot()
    loss = snap.loss_breakdown
    assert sum(loss['values'].values()) == pytest.approx(loss['total'], rel=1e-9)
    assert loss['total'] == pytest.approx(
        snap.results['dht'] * (1 - snap.results['eta_tt']), rel=1e-9
    )
    assert len(snap.stations) == 4
    assert snap.geometry['r_diffuser'] > snap.geometry['r_out']


def test_ideal_gas_air():
    from adet.gui.row_backend import FluidChoice

    back = CompressorBackend(
        CompressorConfig(fluid=FluidChoice(ideal=True), loss_model='casey'),
        {
            'mass_flow': 1.5,
            'pt_in': 45e3,
            'tt_in': 250.65,
            'beta_tt': 4.5,
            'phi_t1': 0.05,
            'psi': 0.5,
        },
    )
    res = back.results()
    assert back.converged
    assert res['beta_tt'] == pytest.approx(4.5, rel=1e-6)
    assert 0.6 < res['eta_tt'] < 0.9


def test_window_offscreen(backend):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from adet.gui.design.common import create_app
    from adet.gui.design.compressor_app import CompressorWindow

    app = create_app([])
    window = CompressorWindow(backend)
    window.show()
    assert window.worker.wait_idle(120000)
    app.processEvents()
    assert window.results_table.text('eta_tt')
    # Dragging the design point changes phi_t1 and beta_tt and re-solves
    window.chart.point_moved.emit(0.09, 4.2)
    assert window.worker.wait_idle(120000)
    app.processEvents()
    snap = window._last_snapshot
    assert snap is not None
    assert snap.params['phi_t1'] == pytest.approx(0.09)
    assert snap.results['beta_tt'] == pytest.approx(4.2, rel=1e-6)
    window.close()


def test_backstrom_slip_converges():
    """Backstrom slip must replace the default ZeroDeviation at the rotor outlet."""
    be = CompressorBackend(CompressorConfig(loss_model='casey', slip_model='backstrom'))
    res = be.results()
    assert be.converged
    assert res['residual'] < 1e-6
    assert res['psi'] == pytest.approx(0.64, rel=1e-6)
