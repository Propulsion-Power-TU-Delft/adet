"""
Tests of the Traupel loss model (adet.losses.turbines.traupel)
"""

from typing import Any, cast

import casadi as cs
import numpy as np
import pytest

pytest.importorskip('adet.losses.turbines.traupel_charts')

from adet.losses.turbines import traupel_charts  # noqa: E402
from adet.losses.turbines.traupel import (  # noqa: E402
    DEG,
    TraupelEntropyLoss,
    TraupelOptimalSolidity,
    TraupelProfileLoss,
    TraupelThreeDLoss,
    chart_eval,
    traupel_angles,
    traupel_bound_cond,
    traupel_equations,
)
from adet.variables import NodeVariables  # noqa: E402

n1 = NodeVariables(1)


def _res(model, *args, **kwargs):
    """Evaluate a residual on plain numbers (the hints are symbolic types)."""
    return cast(Any, model).residual(*args, **kwargs)


def _val(x) -> float:
    return float(cs.DM(x))


# === Angles
class TestTraupelAngles:
    def test_stator_axial_inlet(self):
        a_in, a_out, delta = traupel_angles(0.0, np.radians(70))
        assert _val(a_in) == pytest.approx(90.0)
        assert _val(a_out) == pytest.approx(20.0)
        assert _val(delta) == pytest.approx(70.0)

    def test_sign_of_the_flow_angles_is_irrelevant(self):
        # A rotor with a negative turning: same angles as the mirrored row
        pos = traupel_angles(np.radians(20), np.radians(-60))
        neg = traupel_angles(np.radians(-20), np.radians(60))
        for a, b in zip(pos, neg):
            assert _val(a) == pytest.approx(_val(b))
        assert _val(pos[0]) == pytest.approx(70.0)
        assert _val(pos[1]) == pytest.approx(30.0)
        assert _val(pos[2]) == pytest.approx(80.0)

    def test_impulse_rotor_deflection(self):
        # beta1 = 30 deg from the circumferential direction on both sides
        a_in, a_out, delta = traupel_angles(np.radians(60), np.radians(-60))
        assert _val(a_in) == pytest.approx(30.0)
        assert _val(a_out) == pytest.approx(30.0)
        assert _val(delta) == pytest.approx(120.0)


# === Charts
class TestChartEval:
    def test_scalar_matches_numpy_evaluation(self):
        value = chart_eval('zeta_p0', 90.0, 20.0)
        assert value.shape == (1, 1)
        assert _val(value) == pytest.approx(
            float(traupel_charts.evaluate('zeta_p0', 90.0, 20.0)), rel=1e-6
        )

    def test_vectors_and_broadcast(self):
        a_in = cs.DM([60.0, 90.0, 120.0])
        out = chart_eval('zeta_p0', a_in, 20.0)
        assert out.shape == (3, 1)
        for k, ain in enumerate([60.0, 90.0, 120.0]):
            expected = float(traupel_charts.evaluate('zeta_p0', ain, 20.0))
            assert float(out[k]) == pytest.approx(expected, rel=1e-6)

    def test_one_dimensional_chart(self):
        out = chart_eval('f_z', cs.DM([0.0, 30.0]))
        assert out.shape == (2, 1)
        assert float(out[1]) > float(out[0])

    def test_symbolic_and_differentiable(self):
        x = cs.MX.sym('x', 2)
        out = chart_eval('zeta_p0', x[0], x[1])
        jac = cs.Function('j', [x], [cs.jacobian(out, x)])(cs.DM([90.0, 20.0]))
        # Profile loss falls with a larger outlet angle (Traupel chart)
        assert float(jac[1]) < 0.0


# === Equation structure and consistency
def _profile_inputs(**overrides):
    inputs = dict(
        beta0=0.0,
        beta1=np.radians(68.0),
        w1=300.0,
        a1=480.0,
        rho1=4.0,
        mu1=3e-5,
        gamma1=1.4,
        chord1=0.04,
        pitch1=0.035,
        te_thick1=0.0007,
        rough1=1e-5,
    )
    inputs.update(overrides)
    return inputs


def _expected_profile(inp, variant=0):
    a_in, a_out, _ = traupel_angles(inp['beta0'], inp['beta1'])
    a_in, a_out = _val(a_in), _val(a_out)
    mach = inp['w1'] / inp['a1']
    reynolds = inp['rho1'] * inp['w1'] * inp['chord1'] / inp['mu1']
    zeta_p0 = float(traupel_charts.evaluate('zeta_p0', a_in, a_out))
    chi_re = float(
        traupel_charts.evaluate('chi_re', reynolds, 1e3 * inp['rough1'] / inp['chord1'])
    )
    chi_m = float(traupel_charts.evaluate('chi_m', mach, variant))
    # Book eqs. 8.4(7)-(9): base pressure (nomogram) + Carnot loss (Re > 1.5e5)
    sin_out = np.sin(np.radians(a_out))
    delta_a = inp['te_thick1'] / (inp['pitch1'] * sin_out)
    y_nomo = float(
        traupel_charts.evaluate('zeta_h', delta_a / (chi_re * chi_m * zeta_p0))
    )
    zeta_te = 0.28 * delta_a * y_nomo + (delta_a * sin_out / (1 - delta_a)) ** 2
    return zeta_p0, chi_re, chi_m, zeta_te


class TestProfileLoss:
    def test_residuals_vanish_for_the_chart_values(self):
        inp = _profile_inputs()
        zp0, chi_re, chi_m, zeta_te = _expected_profile(inp)
        zeta_prof = zp0 * chi_re * chi_m
        zeta_2d = zeta_prof + zeta_te
        res = _res(
            TraupelProfileLoss(),
            **inp,
            zeta_p0=zp0,
            chi_re=chi_re,
            chi_mach=chi_m,
            zeta_prof=zeta_prof,
            zeta_te=zeta_te,
            zeta_sw=0.0,
            zeta_2d=zeta_2d,
        )
        assert len(res) == len(TraupelProfileLoss.config.manual_units)
        np.testing.assert_allclose([_val(r) for r in res], 0.0, atol=1e-9)

    def test_trailing_edge_loss_grows_with_thickness(self):
        model = TraupelProfileLoss()
        kwargs = dict(zeta_p0=0.0, chi_re=0.0, chi_mach=0.0, zeta_prof=0.0, zeta_sw=0.0)

        def te_loss(thick):
            inp = _profile_inputs(te_thick1=thick)
            # The residual of zeta_te is -(model) for a zero ``zeta_te``
            res = _res(model, **inp, zeta_te=0.0, zeta_2d=0.0, **kwargs)
            return -_val(res[4])

        assert te_loss(0.0) == pytest.approx(0.0)
        thin, thick = te_loss(0.0007), te_loss(0.0014)
        assert 0.0 < thin < thick < 0.05

    def test_shock_loss_only_for_supersonic_exit(self):
        model = TraupelProfileLoss()
        assert _val(model.shock_zeta(0.9, 1.4)) == pytest.approx(0.0)
        assert _val(model.shock_zeta(1.0, 1.4)) == pytest.approx(0.0)
        low, high = _val(model.shock_zeta(1.2, 1.4)), _val(model.shock_zeta(1.5, 1.4))
        assert 0.0 < low < high < 0.1

    def test_shock_can_be_disabled(self):
        inp = _profile_inputs(w1=600.0)  # Mach 1.25
        zeros = dict(zeta_p0=0.0, chi_re=0.0, chi_mach=0.0, zeta_prof=0.0, zeta_te=0.0)
        on = _res(
            TraupelProfileLoss(include_shock=True),
            **inp,
            zeta_sw=0.0,
            zeta_2d=0.0,
            **zeros,
        )
        off = _res(
            TraupelProfileLoss(include_shock=False),
            **inp,
            zeta_sw=0.0,
            zeta_2d=0.0,
            **zeros,
        )
        assert _val(on[5]) < 0.0  # model value > 0
        assert _val(off[5]) == pytest.approx(0.0)


class TestThreeDLoss:
    def _residual(self, **overrides):
        args = dict(
            beta0=0.0,
            beta1=np.radians(68.0),
            w0=100.0,
            w1=300.0,
            pitch1=0.035,
            mer_chord1=0.03,
            h0=0.08,
            h1=0.08,
            flare1=0.0,
            cd1=0.002,
            zeta_p0=0.025,
            zeta_2d=0.05,
            zeta_sec=0.0,
            zeta_ans=0.0,
            zeta_3d=0.0,
            zeta_eps=0.0,
        )
        args.update(overrides)
        return [_val(r) for r in _res(TraupelThreeDLoss(), **args)]

    def test_secondary_loss_scales_with_pitch_to_height(self):
        sec = lambda **kw: -self._residual(**kw)[0]
        assert sec() > 0.0
        assert sec(pitch1=0.07) == pytest.approx(2 * sec(), rel=1e-9)
        assert sec(h0=0.16, h1=0.16) == pytest.approx(0.5 * sec(), rel=1e-9)

    def test_secondary_loss_scales_with_the_profile_loss_ratio(self):
        sec = lambda **kw: -self._residual(**kw)[0]
        assert sec(zeta_2d=0.1) == pytest.approx(2 * sec(), rel=1e-9)

    def test_no_flare_loss_for_a_constant_height_annulus(self):
        assert self._residual()[3] == pytest.approx(0.0)

    def test_flare_loss_grows_with_the_flare_angle(self):
        def flare(angle_deg):
            h1 = 0.08 + 2 * 0.03 * np.tan(np.radians(angle_deg))
            return -self._residual(h1=h1, flare1=np.radians(angle_deg), zeta_3d=0.03)[3]

        assert flare(0.0) == pytest.approx(0.0)
        assert 0.0 < flare(15.0) < flare(30.0) < flare(40.0)


class _IdealGasStub:
    """Perfect-gas entropy s(h, p) to feed the embedded EoS"""

    cp, gas_const = 1005.0, 287.0
    t_ref, p_ref = 300.0, 1e5

    def make(self) -> cs.Function:
        h, p = cs.MX.sym('h'), cs.MX.sym('p')
        s = self.cp * cs.log(h / self.cp / self.t_ref) - self.gas_const * cs.log(
            p / self.p_ref
        )
        return cs.Function('s', [h, p], [s])


class TestEntropyLoss:
    def _evaluate(self, zetas: dict[str, float]):
        gas = _IdealGasStub()
        model = TraupelEntropyLoss()
        model.eos = gas.make()

        p1 = 5e5
        h_rlt0 = gas.cp * 500.0
        h1_is = gas.cp * 420.0
        s0 = float(gas.make()(h1_is, p1))  # h1_is = h(p1, s0)
        zeta_net = sum(zetas.values())
        # Residual set for the variables solved by hand
        w_is2 = 2 * (h_rlt0 - h1_is)
        s1 = float(gas.make()(h1_is + zeta_net * w_is2 / 2, p1))
        ds = s1 - s0
        shares = {k: ds * v / zeta_net for k, v in zetas.items()}
        res = _res(
            model,
            s0,
            s1,
            p1,
            h_rlt0,
            0.0,
            0.0,
            h1_is,
            zetas['prof'],
            zetas['te'],
            zetas['sw'],
            zetas['prof'] + zetas['te'] + zetas['sw'],
            zetas['sec'],
            zetas['ans'],
            zetas['sec'] + zetas['ans'],
            zetas['eps'],
            zeta_net,
            shares['prof'],
            shares['te'],
            shares['sw'],
            shares['sec'],
            shares['ans'],
            shares['eps'],
            ds,
        )
        return res, ds, w_is2

    def test_consistent_state_has_zero_residuals(self):
        zetas = dict(prof=0.03, te=0.01, sw=0.0, sec=0.04, ans=0.005, eps=0.002)
        res, ds, _ = self._evaluate(zetas)
        assert len(res) == len(TraupelEntropyLoss.config.manual_units)
        np.testing.assert_allclose([_val(r) for r in res], 0.0, atol=1e-9)

    def test_entropy_rise_matches_the_kinetic_energy_loss(self):
        zetas = dict(prof=0.03, te=0.01, sw=0.0, sec=0.04, ans=0.005, eps=0.002)
        _, ds, w_is2 = self._evaluate(zetas)
        zeta = sum(zetas.values())
        # Isobaric heating: T ds ~ dh = zeta * w_is^2 / 2 (T at the isentropic exit)
        t_exit = 420.0
        assert ds == pytest.approx(zeta * w_is2 / 2 / t_exit, rel=0.05)

    def test_zero_loss_is_isentropic(self):
        zetas = dict(prof=1e-9, te=0.0, sw=0.0, sec=0.0, ans=0.0, eps=0.0)
        _, ds, _ = self._evaluate(zetas)
        assert abs(ds) < 1e-3


class TestOptimalSolidity:
    def test_blade_number_from_chart(self):
        model = TraupelOptimalSolidity()
        beta0, beta1 = np.zeros(1), np.radians([68.0])
        chord, r_mid = 0.05, 0.3
        a_in, a_out, _ = traupel_angles(0.0, beta1[0])
        solidity_opt = float(
            traupel_charts.evaluate('c_by_t_opt', _val(a_in), _val(a_out))
        )
        n_opt = 2 * np.pi * r_mid * solidity_opt / chord
        res = _res(model, cs.DM(beta0), cs.DM(beta1), cs.DM([chord]), r_mid, n_opt)
        assert _val(res) == pytest.approx(0.0, abs=1e-6)


class TestFactory:
    def test_default_set(self):
        eqs = traupel_equations('stator')
        kinds = {type(eq).__name__ for eq in eqs}
        assert {
            'TraupelProfileLoss',
            'TraupelThreeDLoss',
            'TraupelEntropyLoss',
            'IsentropicProperties',
            'GammaPV',
        } == kinds

    def test_loading_criterion_options(self):
        kinds = lambda **kw: {type(e).__name__ for e in traupel_equations(**kw)}
        assert 'TraupelOptimalSolidity' in kinds(optimal_solidity=True)
        assert 'OptNumBlades' not in kinds(optimal_solidity=True)
        assert {'TraupelOptimalSolidity', 'OptNumBlades'} <= kinds(
            impose_blade_count=True
        )

    def test_unknown_row_kind(self):
        with pytest.raises(ValueError):
            traupel_equations(cast(Any, 'diffuser'))

    def test_bound_cond(self):
        bc = traupel_bound_cond(2e-5, te_thickness=1e-3)
        assert bc[n1.geo.AbsRoughness] == 2e-5
        assert bc[n1.geo.BldThick] == 1e-3
        assert n1.oth.CdProfile not in bc


# === Network level
@pytest.fixture(scope='module')
def stage():
    from adet.examples.traupel_stage import TraupelStage

    return TraupelStage(flow_coeff=0.5, work_coeff=1.5, reaction=0.5)


class TestStage:
    def test_efficiency_is_plausible(self, stage):
        eta_tt, eta_ts = stage.efficiencies()
        assert 0.80 < eta_tt < 0.95
        assert eta_ts < eta_tt

    def test_duty_coefficients_are_met(self, stage):
        from adet.examples.traupel_stage import n3

        assert stage.value(n3.ndim.FlowCoeffMid) == pytest.approx(0.5)
        assert stage.value(n3.ndim.WorkCoeffMid) == pytest.approx(-1.5)

    @pytest.mark.parametrize('node_idx', [1, 3])
    def test_loss_coefficient_matches_its_definition(self, stage, node_idx):
        """zeta = (w_is^2 - w^2) / w_is^2 from the solved thermodynamic state"""
        node = NodeVariables(node_idx)
        prev = NodeVariables(node_idx - 1)
        val = stage.value
        h_rlt0 = val(prev.rlt.Enthalpy)
        u0, u1 = val(prev.kin.BladeSpeed), val(node.kin.BladeSpeed)
        w_is2 = 2 * (h_rlt0 + (u1**2 - u0**2) / 2 - val(node.oth.Enthalpy_Is))
        zeta = 1 - val(node.kin.W_mag) ** 2 / w_is2
        assert zeta == pytest.approx(val(node.oth.ZetaTraupel), rel=1e-4)

    @pytest.mark.parametrize('node_idx', [1, 3])
    def test_contributions_add_up(self, stage, node_idx):
        node = NodeVariables(node_idx)
        val = stage.value
        parts = [
            'ZetaProfile',
            'ZetaTE',
            'ZetaShock',
            'ZetaSecondary',
            'ZetaAnnulus',
            'ZetaFlare',
        ]
        assert sum(val(getattr(node.oth, p)) for p in parts) == pytest.approx(
            val(node.oth.ZetaTraupel)
        )
        ds_parts = [
            node.loss.Ds_profile,
            node.loss.Ds_mixing,
            node.loss.Ds_shock,
            node.loss.Ds_secondary,
            node.loss.Ds_endwall,
            node.loss.Ds_flare,
        ]
        ds_total = val(node.stc.Entropy) - val(NodeVariables(node_idx - 1).stc.Entropy)
        assert sum(val(s) for s in ds_parts) == pytest.approx(ds_total, rel=1e-6)
        assert val(node.loss.Ds_total) == pytest.approx(ds_total, rel=1e-6)

    def test_blade_count_follows_the_optimal_solidity(self, stage):
        for node in (NodeVariables(1), NodeVariables(3)):
            n_bl = stage.value(node.geo.NumBlades)
            assert n_bl == pytest.approx(stage.value(node.geo.NumBladesOpt))
            assert 10 < n_bl < 200

    def test_re_solve_after_changing_the_duty(self, stage):
        from adet.examples.traupel_stage import move_to

        eta_ref = stage.efficiencies()[0]
        assert move_to(stage, 0.5, 1.3)
        eta_light = stage.efficiencies()[0]
        assert move_to(stage, 0.5, 1.5)
        assert stage.efficiencies()[0] == pytest.approx(eta_ref, abs=1e-6)
        assert 0.7 < eta_light < 1.0


def test_degree_conversion_constant():
    assert np.pi * DEG == pytest.approx(180.0)


class TestBookTerms:
    """Terms taken from Traupel's book (trailing edge Re onset, tip clearance)"""

    def test_trailing_edge_base_pressure_vanishes_at_low_reynolds(self):
        te = TraupelProfileLoss.trailing_edge_zeta
        args = (0.0007, 0.035, 20.0, 0.03, 1.0, 1.0)
        low, high = _val(te(*args, 5e4)), _val(te(*args, 3e5))
        delta_a = 0.0007 / (0.035 * np.sin(np.radians(20.0)))
        carnot = (delta_a * np.sin(np.radians(20.0)) / (1 - delta_a)) ** 2
        assert low == pytest.approx(carnot, rel=1e-3)
        assert high > low

    def test_k_delta_chart_reproduces_the_book_points(self):
        assert float(
            traupel_charts.evaluate('k_delta', 0.35, 0.02, 3.5)
        ) == pytest.approx(6.2, abs=0.05)
        assert float(
            traupel_charts.evaluate('k_delta', 0.5, 0.06, 1.0)
        ) == pytest.approx(1.5, abs=0.05)

    def test_traupel_equations_options(self):
        kinds = lambda **kw: {type(e).__name__ for e in traupel_equations(**kw)}
        assert 'TraupelThreeDLossAxialGap' in kinds(annulus_model='axial_gap')
        tip = kinds(row_kind='rotor', tip_clearance=True)
        assert {'TraupelTipClearanceLoss', 'TraupelEntropyLossTip'} <= tip
        assert 'TraupelEntropyLoss' not in tip
