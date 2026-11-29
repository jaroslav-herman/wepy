"""Electrochemical data-processing utilities.

The package currently exposes the established ``basics`` and ``iv_curve``
APIs. Older analysis scripts commonly import these modules explicitly.
"""

__version__ = "0.2.0"

from . import basics, iv_curve
from .basics import *
from .iv_curve import *

__all__ = [
    "basics",
    "get_sample_name",
    "iv_curve",
    "read_mpr",
    "read_mpt_dataframe",
]
