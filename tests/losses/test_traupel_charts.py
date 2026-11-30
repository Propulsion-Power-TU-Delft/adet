import casadi as cs
import numpy as np
import pytest

from adet.losses.turbines import traupel_charts as tc


def test_all_charts_build_and_doc():
    assert set(tc.CHART_NAMES) == set(tc.CHART_DOC)
    for name in tc.CHART_NAMES:
        f = tc.chart(name)
        assert f.n_out() == 1


@pytest.mark.parametrize(
    'name,args,expected,tol',
    [
        (
            'zeta_p0',
            (90.0, 20.0),
            0.0255,
            0.002,
        ),  # slide 88: ~0.025 at alpha0=90, alpha1=20
        ('zeta_p0', (50.0, 10.0), 0.050, 0.003),  # 10 deg curve starts at (50, 0.05)
        ('eps_te', (20.0, 15.0), 0.0170, 0.0006),
        ('chi_re', (1e7, 0.0), 0.62, 0.03),
        ('chi_re', (1e5, 5.0), 2.93, 0.05),
        ('chi_re', (1e6, 0.5), 1.55, 0.05),
        ('chi_m', (1.0, 0.0), 0.93, 0.03),
        ('chi_m', (1.4, 0.0), 2.2, 0.15),
        ('chi_m', (1.4, 1.0), 1.65, 0.15),
        ('f_sec', (140.0, 1.0), 0.233, 0.006),
        ('f_sec', (100.0, 0.2), 0.039, 0.004),
        ('f_z', (30.0,), 0.18, 0.05),
        ('f_z', (45.0,), 1.4, 0.15),
        ('c_by_t_opt', (80.0, 10.0), 1.41, 0.05),
        ('c_by_t_opt', (100.0, 45.0), 0.98, 0.12),
    ],
)
def test_reference_values(name, args, expected, tol):
    assert tc.evaluate(name, *args) == pytest.approx(expected, abs=tol)


def test_casadi_matches_numpy_and_is_differentiable():
    f = tc.chart('zeta_p0')
    x = cs.MX.sym('x', 2)
    g = cs.Function('g', [x], [f(x[0], x[1]), cs.jacobian(f(x[0], x[1]), x)])
    val, jac = g(cs.DM([90.0, 22.0]))
    assert float(val) == pytest.approx(tc.evaluate('zeta_p0', 90.0, 22.0))
    assert float(jac[0]) < 0.0  # loss decreases with inlet angle
    assert np.all(np.isfinite(np.array(jac)))


def test_clamping_and_broadcast():
    assert tc.evaluate('f_z', 90.0) == pytest.approx(tc.evaluate('f_z', 50.0))
    assert tc.evaluate('chi_re', 1e9, 1.0) == pytest.approx(
        tc.evaluate('chi_re', 1e7, 1.0)
    )
    v = tc.evaluate('zeta_p0', np.array([60.0, 90.0, 120.0]), 20.0)
    assert v.shape == (3,) and np.all(np.diff(v) < 0)


def test_monotonic_trends():
    # loss grows with deflection, F_z grows with flare, chi_Re falls with Re
    a = np.linspace(40, 140, 20)
    assert np.all(np.diff(tc.evaluate('zeta_p0', a, 25.0)) < 1e-6)
    e = np.linspace(0, 48, 30)
    assert np.all(np.diff(tc.evaluate('f_z', e)) > -1e-6)
    re = np.logspace(4, 7, 30)
    assert np.all(np.diff(tc.evaluate('chi_re', re, 0.0)) < 1e-4)
    vr = np.linspace(0.2, 1.0, 9)
    assert np.all(np.diff(tc.evaluate('f_sec', 80.0, vr)) > 0)


def test_in_domain():
    assert tc.in_domain('zeta_p0', 90.0, 20.0)
    assert not tc.in_domain('zeta_p0', 25.0, 45.0)
    assert not tc.in_domain('f_z', 60.0)
    assert tc.chart_series('zeta_p0')[10.0][0][0] == pytest.approx(50.0, abs=1.0)


def test_unknown_chart():
    with pytest.raises(KeyError):
        tc.chart('nope')
