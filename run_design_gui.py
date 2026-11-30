#!/usr/bin/env python3
"""Launcher of the design-loop GUIs: ``uv run run_design_gui.py turbine|compressor|demo``."""

import sys

from adet.gui.design.launch import main

if __name__ == '__main__':
    sys.exit(main())
