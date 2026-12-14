"""
Loss breakdown of a solved machine, computed after the run (post-processing,
not part of the system): per-mechanism loss coefficients, efficiency deficits
and the efficiencies they sum up to.

Every loss model contributes an entropy rise ``Ds_i`` at its component's
outlet. Each is converted into lost work at the isentropic static
temperature of *that component's* outlet, :math:`T_{is}\\,\\Delta s_i`, from
the ``IsentropicProperties`` of the component, which must therefore be in
the system for every component in the breakdown. Then:

- loss coefficient (Denton), over the component's ideal exit kinetic energy
  in the relative frame (rothalpy-based, :math:`W_{is}^2/2 = I_0 - h_{is,1}
  + U_1^2/2`; :math:`V_{is}^2/2 = h_{t,0} - h_{is,1}` for a stator):

  .. math:: \\zeta_i = \\frac{T_{is}\\,\\Delta s_i}{W_{is}^2 / 2}

- efficiency deficit, over the machine's isentropic drop:

  .. math:: \\Delta\\eta_i = \\frac{T_{is}\\,\\Delta s_i}{\\Delta h_{is}}

- efficiencies from the summed deficits, the total-static one also charged
  with the exit kinetic energy:

  .. math::
      \\eta_{tt} = 1 - \\sum_i \\Delta\\eta_{tt,i}
      \\qquad
      \\eta_{ts} = 1 - \\sum_i \\Delta\\eta_{ts,i}
      - \\frac{V_{out}^2 / 2}{\\Delta h_{ts,is}}

These need no isentropic reference across the whole machine for the losses
themselves, which matters when it is not well defined, e.g. with a
composition that changes along the machine (equilibrium condensation): node
entropies at different compositions are not measured from a common
reference, so :math:`h(p_{out}, s_{in})` at the inlet composition is not the
isentropic exit state of the actual process. With a frozen composition the
deficit efficiencies are close to the enthalpy-based ones; they differ by
the reheat effect, since upstream losses are weighed at their (higher)
local temperature.

By default the machine's isentropic drops are :math:`h_{t,in} - h_{t,is}`
and :math:`h_{t,in} - h_{is}` at the machine outlet (``IsentropicProperties``
of the last component); pass ``dh_is_tt``/``dh_is_ts`` to
:meth:`LossBreakdown.evaluate` to use another reference.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from adet.assemblers import SystemAssembler
from adet.losses.base_loss import collect_loss_mechanisms
from adet.variables import NodeVariables, VarSpec


def _mechanism_name(spec: VarSpec) -> str:
    return spec.symbol.removeprefix('ds_')


@dataclass
class ComponentLosses:
    """Per-mechanism results of one component, keyed by mechanism name
    (the ``Ds_*`` symbol without ``ds_``, e.g. ``'profile'``)."""

    ds: dict[str, NDArray] = field(default_factory=dict)
    """Entropy rise [J/kg/K]"""
    zeta: dict[str, NDArray] = field(default_factory=dict)
    """Loss coefficient [-]"""
    deta_tt: dict[str, NDArray] = field(default_factory=dict)
    """Total-total efficiency deficit [-]"""
    deta_ts: dict[str, NDArray] = field(default_factory=dict)
    """Total-static efficiency deficit [-] (without the exit kinetic energy)"""

    @property
    def zeta_total(self) -> NDArray:
        return sum(self.zeta.values(), np.array(0.0))

    @property
    def deta_tt_total(self) -> NDArray:
        return sum(self.deta_tt.values(), np.array(0.0))


@dataclass
class LossBreakdownResult:
    components: dict[str, ComponentLosses]
    dh_is_tt: NDArray
    """Machine total-total isentropic drop [J/kg]"""
    dh_is_ts: NDArray
    """Machine total-static isentropic drop [J/kg]"""
    exit_ke: NDArray
    """Exit kinetic energy V_out^2 / 2 [J/kg]"""

    @property
    def deta_tt_total(self) -> NDArray:
        return sum((c.deta_tt_total for c in self.components.values()), np.array(0.0))

    @property
    def deta_exit_ke(self) -> NDArray:
        """Total-static efficiency deficit of the exit kinetic energy"""
        return self.exit_ke / self.dh_is_ts

    @property
    def eta_tt(self) -> NDArray:
        return 1 - self.deta_tt_total

    @property
    def eta_ts(self) -> NDArray:
        deta = sum(
            (d for c in self.components.values() for d in c.deta_ts.values()),
            np.array(0.0),
        )
        return 1 - deta - self.deta_exit_ke

    def rows(self, span_idx: int = 0) -> list[list[str]]:
        """Table rows (component, mechanism, Ds [J/kg/K], zeta [-],
        Delta eta_tt [%]) at one spanwise index, with component subtotals
        and the deficit efficiencies, e.g. for ``tabulate``."""
        rows = []
        for name, comp in self.components.items():
            for mech, ds in comp.ds.items():
                rows.append(
                    [
                        name,
                        mech,
                        f'{ds[span_idx]:.3f}',
                        f'{comp.zeta[mech][span_idx]:.4f}',
                        f'{100 * comp.deta_tt[mech][span_idx]:.2f}',
                    ]
                )
            rows.append(
                [
                    name,
                    'Subtotal',
                    f'{sum(comp.ds.values(), np.array(0.0))[span_idx]:.3f}',
                    f'{comp.zeta_total[span_idx]:.4f}',
                    f'{100 * comp.deta_tt_total[span_idx]:.2f}',
                ]
            )
        rows.append(
            ['Machine', 'Total', '', '', f'{100 * self.deta_tt_total[span_idx]:.2f}']
        )
        rows.append(
            ['Machine', 'eta_tt = 1 - total', '', '', f'{self.eta_tt[span_idx]:.4f}']
        )
        rows.append(
            [
                'Machine',
                'eta_ts (incl. exit KE)',
                '',
                '',
                f'{self.eta_ts[span_idx]:.4f}',
            ]
        )
        return rows

    HEADERS = ('Component', 'Mechanism', 'Ds\n[J/kg/K]', 'zeta\n[-]', 'D_eta_tt\n[%]')


class LossBreakdown:
    """
    Loss breakdown of a machine made of chained components.

    Parameters
    ----------
    system:
        The (lossy) system the solutions come from. The loss mechanisms of
        each component are the ``Losses.Ds_*`` outputs of the ``LossModel``
        equations landing on its outlet node
        (:func:`adet.losses.base_loss.collect_loss_mechanisms`).
    components:
        Component name -> (inlet node, outlet node), in flow order. Every
        component needs ``IsentropicProperties`` on (inlet, outlet).
    inlet, outlet:
        Machine inlet/outlet nodes; default: inlet of the first and outlet
        of the last component.
    """

    def __init__(
        self,
        system: SystemAssembler,
        components: Mapping[str, tuple[int, int]],
        inlet: int | None = None,
        outlet: int | None = None,
    ):
        self.components = dict(components)
        if not self.components:
            raise ValueError('LossBreakdown needs at least one component')
        nodes = list(self.components.values())
        self.inlet = nodes[0][0] if inlet is None else inlet
        self.outlet = nodes[-1][1] if outlet is None else outlet
        self.mechanisms: dict[str, list[VarSpec]] = {
            name: list(dict.fromkeys(collect_loss_mechanisms(system, node_out)))
            for name, (_, node_out) in self.components.items()
        }

    def evaluate(
        self,
        data: Mapping[VarSpec, NDArray],
        dh_is_tt: NDArray | float | None = None,
        dh_is_ts: NDArray | float | None = None,
    ) -> LossBreakdownResult:
        """Breakdown of one solution (``system.sol_to_dict``)."""

        def get(spec: VarSpec) -> NDArray:
            try:
                return np.asarray(data[spec], dtype=float)
            except KeyError:
                raise KeyError(
                    f'{spec} is not in the solution: does the component have '
                    'IsentropicProperties on its inlet/outlet nodes?'
                ) from None

        n_in, n_out = NodeVariables(self.inlet), NodeVariables(self.outlet)
        h_t_in = get(n_in.tot.Enthalpy)
        dh_tt = (
            h_t_in - get(n_out.oth.Enthalpy_totIs)
            if dh_is_tt is None
            else np.asarray(dh_is_tt, dtype=float)
        )
        dh_ts = (
            h_t_in - get(n_out.oth.Enthalpy_Is)
            if dh_is_ts is None
            else np.asarray(dh_is_ts, dtype=float)
        )

        results = {}
        for name, (node_in, node_out) in self.components.items():
            a, b = NodeVariables(node_in), NodeVariables(node_out)
            t_is = get(b.oth.Tis_stc)
            rothalpy_in = (
                get(a.stc.Enthalpy)
                + get(a.kin.W_mag) ** 2 / 2
                - get(a.kin.BladeSpeed) ** 2 / 2
            )
            ke_is = (
                rothalpy_in - get(b.oth.Enthalpy_Is) + get(b.kin.BladeSpeed) ** 2 / 2
            )

            comp = ComponentLosses()
            for spec in self.mechanisms[name]:
                mech = _mechanism_name(spec)
                ds = get(spec.at_node(node_out))
                lost_work = t_is * ds
                comp.ds[mech] = ds
                comp.zeta[mech] = lost_work / ke_is
                comp.deta_tt[mech] = lost_work / dh_tt
                comp.deta_ts[mech] = lost_work / dh_ts
            results[name] = comp

        return LossBreakdownResult(
            components=results,
            dh_is_tt=dh_tt,
            dh_is_ts=dh_ts,
            exit_ke=get(n_out.kin.V_mag) ** 2 / 2,
        )
