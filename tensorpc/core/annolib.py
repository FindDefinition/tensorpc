"""Compatibility imports for the shared annotation types and caches."""

from pflang import annolib as _annolib
from pflang.annolib import *  # noqa: F403


def __getattr__(name: str):
    # Keep legacy access to private caches without importing them by name.
    return getattr(_annolib, name)
