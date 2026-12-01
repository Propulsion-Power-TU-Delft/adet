"""Cold start of the default turbine case: Traupel losses on CoolProp air.

The default case must converge from the built-in initial guess, with no help from
the caller, and its solution must be a genuine root of the network equations.
"""

import logging

import numpy as np
import pytest

from adet.gui.design.turbine_backend import TurbineBackend, TurbineConfig

logging.disable(logging.WARNING)


@pytest.fixture(scope='module')
def default() -> TurbineBackend:
    return TurbineBackend(TurbineConfig())


def test_default_turbine_converges(default):
    assert default.config.loss_model == 'traupel'
    assert default.config.fluid.name == 'Air'
    assert default.converged
    # The stored solution is a root of the network, not only a converged flag
    assert default._small_residual(default._sol, 1e-6)
    assert np.all(np.isfinite(default._sol))


@pytest.mark.parametrize(
    'params',
    [{'psi': 2.0}, {'phi': 0.7, 'psi': 2.2}],
    ids=['high_psi', 'high_phi_psi'],
)
def test_nearby_cold_starts_converge(params):
    """Cold starts close to the default must not depend on a lucky initial guess."""
    turbine = TurbineBackend(TurbineConfig(), params=params)
    assert turbine.converged
    assert turbine._small_residual(turbine._sol, 1e-6)


def test_default_turbine_physical_results(default):
    res = default.results()
    assert 0.85 < res['eta_tt'] < 0.95
    assert res['pr_tt'] > 1.0
    assert res['rpm'] > 0
    snap = default.snapshot()
    assert snap.converged
    assert all(station['height'] > 0 for station in snap.stations)


def test_hot_inlet_converges_from_isentropic_start():
    """1100 K inlet: the direct warm start fails, the isentropic fallback converges."""
    be = TurbineBackend(TurbineConfig(), {'tt0': 1100.0})
    assert be.converged
    assert 0.85 < be.results()['eta_tt'] < 0.95


def test_loss_mechanisms_sum_to_row_entropy_rise(default):
    """The plotted entropy generations account for the whole row entropy rise."""
    breakdown = default.loss_breakdown()
    for row in ('stator', 'rotor'):
        mech = breakdown[row]['mechanisms']
        assert mech
        assert 'other' not in mech
        assert sum(mech.values()) == pytest.approx(breakdown[row]['ds'], rel=1e-6)
