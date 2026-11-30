"""Command line launcher of the design-loop apps.

``uv run run_design_gui.py turbine|compressor|demo``. The app modules are imported lazily,
so a missing or slow app never affects the others. An app module must provide either

* ``main()``: build and run the app (typically with ``common.run_app``), or
* ``make_backend()`` and ``make_window(backend)``: the launcher runs them with
  ``common.run_app`` (splash while the backend is built).
"""

import argparse
import importlib
import sys
from collections.abc import Sequence

APPS = {
    'turbine': 'adet.gui.design.turbine_app',
    'compressor': 'adet.gui.design.compressor_app',
    'demo': 'adet.gui.design.common',
}


def load_app(name: str):
    """Import the module of app ``name`` (``KeyError`` for unknown names)."""
    return importlib.import_module(APPS[name])


def run(name: str, splash: bool = True) -> int:
    """Run app ``name`` and return the exit code."""
    module = load_app(name)
    if hasattr(module, 'make_backend') and hasattr(module, 'make_window'):
        from adet.gui.design.common import run_app

        return run_app(module.make_backend, module.make_window, splash=splash)
    if hasattr(module, 'main'):
        result = module.main()
        return result if isinstance(result, int) else 0
    raise SystemExit(
        f'{APPS[name]} has neither main() nor make_backend()/make_window()'
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='ADeT design-loop GUIs')
    parser.add_argument('app', choices=sorted(APPS), help='application to start')
    parser.add_argument('--no-splash', action='store_true', help='skip the splash')
    args = parser.parse_args(argv)
    try:
        load_app(args.app)
    except ModuleNotFoundError as error:
        if error.name == APPS[args.app]:
            print(
                f'The {args.app} app is not available yet ({error}).', file=sys.stderr
            )
            return 1
        raise
    return run(args.app, splash=not args.no_splash)


if __name__ == '__main__':
    sys.exit(main())
