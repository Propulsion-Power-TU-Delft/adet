"""
General loss models applicable to any component
"""

from adet.equations.base_equation import LossApplier
from adet.losses.base_loss import LossModel
from adet.variables import NodeVariables

n0 = NodeVariables(0)
n1 = NodeVariables(1)


class PercTotalPressureLoss(LossApplier):
    """
    .. math::

        p_{t1,r} = p_{t0,r} (1 - \\mathrm{C})

    Parameters
    ----------
    loss_coefficient: float
        Loss coefficient as defined above
    """

    def __init__(self, loss_coefficient: float = 0.0):
        super().__init__()
        self.loss_coeff = loss_coefficient

    def residual(
        self,
        rlt_p0: n0.rlt.Pressure.Hint,
        rlt_p1: n1.rlt.Pressure.Hint,
    ):
        return rlt_p1 - rlt_p0 * (1 - self.loss_coeff)


class TotalPressureLoss(LossApplier):
    """
    .. math::

        \\mathrm{Y} = \\frac{p_{t1}^{r}- p_{t0}^{r}}{p_{t0}^{r} - p_0}
    """

    def __init__(self, loss_coefficient: float = 0.0):
        super().__init__()
        self.loss_coeff = loss_coefficient

    def residual(
        self,
        rlt_p0: n0.rlt.Pressure.Hint,
        stc_p0: n0.stc.Pressure.Hint,
        rlt_p1: n1.rlt.Pressure.Hint,
    ):
        return (rlt_p0 - rlt_p1) - (rlt_p0 - stc_p0) * self.loss_coeff


class IsentropicLink(LossApplier):
    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        s1: n1.stc.Entropy.Hint,
    ):
        return s1 - s0


class PercentageEntropyLoss(LossApplier):
    """
    Percentage increase of entropy w.r.t. the inlet conditions

    .. math::
        s_{1} = s_{0} \\cdot (1 + \\mathrm{C})

    Parameters
    ----------
    entropy_generation: float = 0.05
        Relative increase of entropy (e.g. 0.05 -> 5% entropy increase)

    """

    def __init__(self, entropy_generation: float = 0.0, scaling_factor=None):
        super().__init__(scaling_factor)
        self.entropy_gen = entropy_generation

    def residual(
        self,
        s0: n0.stc.Entropy.Hint,
        s1: n1.stc.Entropy.Hint,
    ):
        return s1 - s0 * (1 + self.entropy_gen)


class BaumannWetnessLoss(LossModel):
    """
    Wetness (condensation) loss from Baumann's rule [Baumann 1921]: every 1%
    of *mean* wetness costs about 1% of efficiency,

    .. math::
        \\eta_{wet} = \\eta_{dry} \\left(1 - \\alpha \\bar{y}\\right),
        \\qquad \\bar{y} = \\frac{y_0 + y_1}{2}

    with :math:`y` the liquid mass fraction of the *total* flow and
    :math:`\\alpha` the Baumann factor (1 in the original rule; values from
    about 0.4 to 2 are reported in the literature, see e.g. Moore & Sieverding
    1976, "Two-Phase Steam Flow in Turbines and Separators").

    Applied row by row as a lost enthalpy :math:`\\alpha \\bar{y}\\,
    \\Delta h_{is}`, with :math:`\\Delta h_{is} = h_0 - h_{1,is}` the row's
    static-to-static isentropic drop, converted into an entropy rise at the
    outlet static temperature:

    .. math::
        \\Delta s_{wet} = \\frac{\\alpha \\bar{y} (h_0 - h_{1,is})}{T_1}

    For a compositional fluid (humid air, see
    :mod:`adet.fluid.humid_mixture`) with humidity ratio
    :math:`\\omega = m_v/m_a` and wetness :math:`\\beta = m_l/(m_l + m_v)`,
    the liquid mass fraction is

    .. math::
        y = \\frac{m_l}{m_a + m_v + m_l} = \\frac{\\omega \\beta}{1 - \\beta + \\omega}

    Needs ``IsentropicProperties`` on the same node pair (for
    :math:`h_{1,is}`) and the row's loss applier must add ``Ds_wetness``.

    Parameters
    ----------
    baumann_factor: float = 1.0
        Efficiency penalty per unit of mean liquid mass fraction
    """

    def __init__(self, baumann_factor: float = 1.0, scaling_factor=None):
        super().__init__(scaling_factor)
        self.alpha = baumann_factor

    @staticmethod
    def liquid_fraction(omega, beta):
        """Liquid mass fraction of the total flow"""
        return omega * beta / (1 - beta + omega)

    def residual(
        self,
        omega0: n0.mix.HumidityRatio.Hint,
        beta0: n0.mix.Wetness.Hint,
        omega1: n1.mix.HumidityRatio.Hint,
        beta1: n1.mix.Wetness.Hint,
        h0: n0.stc.Enthalpy.Hint,
        h1_is: n1.oth.Enthalpy_Is.Hint,
        T1: n1.stc.Temperature.Hint,
        ds_wet1: n1.loss.Ds_wetness.Hint,
    ):
        y_mean = 0.5 * (
            self.liquid_fraction(omega0, beta0) + self.liquid_fraction(omega1, beta1)
        )
        return ds_wet1 * T1 - self.alpha * y_mean * (h0 - h1_is)
