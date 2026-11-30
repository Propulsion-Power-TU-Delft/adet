"""Tests of the Casey compressor helpers and equations."""

import numpy as np
import pytest

from adet.losses.compressors import casey as c


def test_eta_p_slide59():
    assert c.casey_eta_p(0.08, 0.5) == pytest.approx(0.86)
    assert c.casey_eta_p(0.064, 1.56) == pytest.approx(0.84424, abs=1e-4)


@pytest.mark.parametrize('gamma', [1.1, 1.4])
def test_optimal_angle_maximises_flow(gamma):
    beta = np.linspace(0.3, 1.5, 20001)
    best = beta[np.argmax(c.inlet_flow_function(1.2, beta, gamma))]
    assert best == pytest.approx(c.optimal_beta_tip_for_mach(1.2, gamma), abs=1e-3)


def test_optimal_inlet_roundtrip():
    inl = c.optimal_inlet(0.064, 1.56, 0.9, 1.16)
    assert inl.valid
    phi_p = c.inlet_flow_function(inl.mach_w1, inl.beta_tip, 1.16)
    assert phi_p == pytest.approx(inl.phi_prime, rel=1e-3)


def test_map_shapes_and_preliminary_design():
    m = c.casey_rusch_map(np.linspace(0.03, 0.2, 5), np.linspace(2, 6, 7))
    assert m.eta_p.shape == (7, 5)
    d = c.casey_preliminary_design(
        0.1, 244e3, 273.15, 3.65, 0.064, 0.64, 0.7, np.radians(65), 17.5, 1.1646, 81.5
    )
    assert d.mach_u2 == pytest.approx(1.515, abs=0.02)
    assert d.valid


def test_equations_have_arguments():
    for eq in (c.CaseyEfficiencyLoss(), c.WiesnerSlip(), c.ImpellerLossSum()):
        assert eq.arg_specs
    assert len(c.casey_row_equations('detailed')) > len(c.casey_row_equations())
