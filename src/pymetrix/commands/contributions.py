"""Moved to the pymetrix-macro plugin (``pip install "pymetrix[macro]"``): ``pymetrix_macro.commands.contributions``.

This module forwards to it, so code written for the core keeps working. Without the plugin, each name says how to
install it (docs/design/plugin-split.md, "`pymetrix-macro`: a staged plan", stage 2).
"""

from .._macro import forward

__getattr__ = forward(__name__)
