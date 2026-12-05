"""Override a state machine module's constants from the command line (``--sm_const NAME=VALUE``)."""

from __future__ import annotations

import ast
from types import ModuleType


def apply_constant_overrides(module: ModuleType, overrides: list[str]) -> dict:
    """Set each ``NAME=VALUE`` (a Python literal) on ``module``; return the applied values.

    Call it before constructing the state machine: some classes read their constants in ``__init__``.
    """
    applied = {}
    for item in overrides:
        name, _, value = item.partition("=")
        name = name.strip()
        if not hasattr(module, name):
            raise ValueError(f"Unknown constant {name!r} in {module.__name__}")
        setattr(module, name, ast.literal_eval(value.strip()))
        applied[name] = getattr(module, name)
    return applied
