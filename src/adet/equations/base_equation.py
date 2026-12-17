import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from inspect import getfullargspec
from typing import Any, Callable, ClassVar, Sequence, cast

import casadi as cs
import numpy as np
from pint import Unit
from pint.facets.plain import PlainQuantity
from pint.registry import Quantity

from adet.fluid.casadi_eos import CasadiEos
from adet.tools.loggers import setup_logger
from adet.variables import NodeVariables, VarSpec

logger = logging.getLogger(__name__)


class EmbeddedEos:
    def __init__(self, parent: 'EquationBase'):
        self.parent = parent
        self.out_pties = [pty.Glob for pty in parent.config.out_properties]
        self.callable: cs.Function | None = None

    def __getstate__(self):
        # Runtime EoS (CasADi objects) is rebuilt by the assembler on build()
        state = self.__dict__.copy()
        state['_callable'] = None
        return state

    @property
    def callable(self) -> cs.Function | None:
        return self._callable

    @callable.setter
    def callable(self, eos_func: cs.Function | None):
        if eos_func is None:
            self._callable = None
            return

        n_out = eos_func.n_out()

        if n_out != len(self.out_pties):
            raise ValueError(
                f'EoS for {self.parent} returns {n_out} outputs, '
                f'but config declares {len(self.out_pties)}'
            )

        self._callable = eos_func

    def _pass_units(self, *args) -> PlainQuantity | list[PlainQuantity]:
        lengths = {len(a) for a in args}
        if len(lengths) > 1:
            raise ValueError('Incompatible thermodynamic lengths, strange...')

        num_span = lengths.pop()

        if not self.out_pties:
            raise AttributeError(
                f'{self.parent} is calling an EoS without output properties'
            )

        all_outputs = [
            Quantity(num_span * [np.nan], spec.unit) for spec in self.out_pties
        ]

        if len(all_outputs) == 1:
            return all_outputs[0]
        else:
            return all_outputs

    def __call__(self, *args) -> Any | Sequence[Any]:
        is_quantity = [isinstance(q, PlainQuantity) for q in args]

        if any(is_quantity):
            return self._pass_units(*args)
        elif self.callable is None:
            raise AttributeError(
                f'Equation of state callable for {self.parent} '
                'was not assignned at runtime'
            )
        else:
            return self.callable(*args)


@dataclass(frozen=True)
class EquationConfig:
    """Configuration for equation class properties"""

    input_pair: int = 0
    manual_units: tuple[str, ...] = ()
    scaling_factor: tuple[float | None, ...] | None = None
    out_properties: tuple[VarSpec, ...] = ()


class EquationBase(ABC):
    """
    Base Class for defining equations, including argument validation and organization,
    node variable creation and simple storage of the last arguments.

    Supports argument aliasing: allowing the residual function signature to use
    different names than the system-level variable names.
    """

    config: ClassVar[EquationConfig] = EquationConfig()
    single_node: ClassVar[bool] = False
    """The equation, written between two nodes, may also be placed on a single
    node, e.g. ``(0,)``: all its local nodes then map to that node."""

    def __init__(self, custom_scaling_factor: list[float] | None = None):
        """
        Parameters
        ----------
        custom_scaling_factor : list[float] | None
            Custom scaling factors for equations
        """

        self._arguments: tuple[str, ...] = ()

        # NOTE: The specification of both input and output
        # properties is enforced in init subclass
        if self.config.input_pair:
            self._emb_eos = EmbeddedEos(self)

        if custom_scaling_factor:
            self._scaling_factor = custom_scaling_factor
        else:
            self._scaling_factor = self.config.scaling_factor

    @abstractmethod
    def residual(self, *args) -> Any | tuple[Any, ...]: ...

    @property
    def arg_symbols(self):
        if not self._arguments:
            arguments = []
            var_specs = self._get_args_specs()
            for var_spec in var_specs:
                if var_spec.state is not None:
                    state = str(var_spec.state.value)
                else:
                    state = ''

                arguments.append(state + var_spec.symbol + str(var_spec.node))
            self._arguments = tuple(arguments)

        return self._arguments

    @property
    def arg_units(self):
        vars_specs = self._get_args_specs()
        return [Unit(s.unit) for s in vars_specs]

    @property
    def num_args(self):
        return len(self._arguments)

    @property
    def arg_names(self) -> list[str]:
        return getfullargspec(self.residual).args[1:]

    @property
    def arg_specs(self) -> list[VarSpec]:
        return self._get_args_specs()

    @property
    def arg_nodes(self) -> list[int]:
        vars_specs = self._get_args_specs()
        return sorted({s.node for s in vars_specs})

    def node_map(self, position: Sequence[int]) -> dict[int, int]:
        """Absolute node of each local node, for the equation placed at
        ``position``"""
        nodes = self.arg_nodes
        if self.single_node and len(position) == 1:
            return dict.fromkeys(nodes, position[0])

        if len(nodes) != len(position):
            raise ValueError(
                f'Detected indices in the definition of '
                f'`{self.__class__.__name__}` {nodes} '
                f'is not equal to the length of the prescribed '
                f'nodal position {tuple(position)}'
            )
        return dict(zip(nodes, position, strict=True))

    def _get_args_specs(self) -> list[VarSpec]:
        residual_specs = getfullargspec(self.residual)
        all_args = residual_specs.args[1:]
        args_hints = residual_specs.annotations

        vars_specs = []
        for arg in all_args:
            # NOTE: Only use the first annotation is used by convention!
            hint = args_hints[arg]
            spec = cast(VarSpec, hint.__metadata__[0])
            logger.debug(f'Variable is {spec}')

            vars_specs.append(spec)

        self._check_duplicates(vars_specs)

        return vars_specs

    def _check_duplicates(self, variables_specs: list[VarSpec]):
        # Check for duplicate arguments
        seen = set()
        duplicates = set()
        for sp in variables_specs:
            if sp in seen:
                duplicates.add(sp)
            else:
                seen.add(sp)

        if duplicates:
            raise ValueError(
                f'Duplicate argument(s) in {self.__class__.__name__}, {duplicates}'
            )

    def __init_subclass__(cls) -> None:
        if not hasattr(cls, 'config'):
            cls.config = EquationConfig()

        config = cls.config
        # This checks if both exist
        if bool(config.out_properties) != bool(config.input_pair):
            raise ValueError(
                f'Please specify both input_pair and out_properties in {cls}'
            )

        if config.manual_units:
            logger.debug(f'{cls.__name__} defines its units manually')

        return super().__init_subclass__()

    @property
    def eos(self) -> Callable:
        return cast(
            Callable[
                [Any, Any],
                tuple[Any, ...],
            ],
            self._emb_eos,
        )

    @eos.setter
    def eos(self, eos_func: cs.Function | CasadiEos | Callable):
        logger.debug(f'Assigning EoS for {self.__class__} instance')
        self._emb_eos.callable = eos_func


class UniqueEquation(EquationBase):
    """
    Inherit this for all equations families which can be defined only
    once per component, either on one or two of the component nodes
    """

    def __init__(self, scaling_factor: list[float] | None = None):
        if self.__class__.__base__ == UniqueEquation:
            raise TypeError(f'Do not inherit directly from {self}')
        super().__init__(scaling_factor)


# fmt: off
class LossApplier(UniqueEquation): ...
class VelocityTriangles(UniqueEquation): ...
class DeviationModel(UniqueEquation): ...
class IncidenceModel(UniqueEquation): ...
class CamberLineGeom(UniqueEquation): ...
class MeridionalGeom(UniqueEquation): ...
class MeridAreaBlockage(UniqueEquation): ...
class CompositionModel(UniqueEquation): ...
# fmt: on


if __name__ == '__main__':
    setup_logger(logger, logging.INFO, logging.INFO)
    n0 = NodeVariables(0)
    n1 = NodeVariables(1)

    dht_test0 = VarSpec('delta_hmass_test', 'J / kg', node=0)
    dht_test1 = VarSpec('delta_hmass_test', 'J / kg', node=1)

    class DummyEq(EquationBase):
        def residual(
            self,
            v0: n0.kin.V_mag.Hint,
            h0: n0.tot.Enthalpy.Hint,
            h1: n1.tot.Enthalpy.Hint,
            dht0: dht_test0.Hint,
            dht1: dht_test1.Hint,
        ):
            return h0 + h1 + v0 + dht0 + dht1

    eq = DummyEq()
    print(eq.arg_symbols)
