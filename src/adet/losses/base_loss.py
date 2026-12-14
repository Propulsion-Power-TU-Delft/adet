"""
Base class for loss models.
"""

from typing import TYPE_CHECKING

from adet.equations import EquationBase
from adet.variables import Losses, VarSpec

if TYPE_CHECKING:
    from adet.assemblers import SystemAssembler


class LossModel(EquationBase):
    pass


# The canonical per-mechanism entropy-rise specs a `LossModel` can declare
# as its output -- `Ds_total`/`Ds_main` are aggregates, not mechanisms, and
# excluded. Matched against each equation's args by `.Glob` (symbol only),
# since a `LossModel` may also declare unrelated ad-hoc ``ds_*``-named
# intermediates of its own (e.g. `EndwallLoss`'s per-station entropy march)
# that are not members of `Losses` and must not be mistaken for its output.
_MECHANISM_DS_SPECS = {
    spec.Glob
    for name, spec in vars(Losses).items()
    if name.startswith('Ds_') and name not in ('Ds_total', 'Ds_main')
}


def _ds_mechanism_spec(equation: LossModel) -> VarSpec | None:
    """The ``Losses.Ds_*`` argument a `LossModel` equation declares as its
    output -- its "footprint" -- or ``None`` for models without an entropy
    output (e.g. the enthalpy-based compressor losses, ``IdealInterspace``)."""
    ds_specs = [spec for spec in equation.arg_specs if spec.Glob in _MECHANISM_DS_SPECS]

    if len(ds_specs) > 1:
        raise ValueError(
            f'{equation.__class__.__name__} declares more than one Ds_* '
            f'argument ({ds_specs}); cannot use it as a loss mechanism footprint'
        )

    return ds_specs[0] if ds_specs else None


def collect_loss_mechanisms(system: 'SystemAssembler', node: int) -> list[VarSpec]:
    """Every per-mechanism ``Losses.Ds_*`` spec produced by a `LossModel`
    equation already added to `system` and landing on `node`, found by
    their `LossModel` "footprint" rather than listed by hand. Used by
    `losses.breakdown.LossBreakdown`."""
    specs = []
    for equation, position in system.data.equations.items():
        if not isinstance(equation, LossModel):
            continue

        ds_spec = _ds_mechanism_spec(equation)
        if ds_spec is None:
            continue

        local_to_abs = dict(zip(equation.arg_nodes, position, strict=True))
        if local_to_abs[ds_spec.node] == node:
            specs.append(ds_spec.Glob)

    return specs
