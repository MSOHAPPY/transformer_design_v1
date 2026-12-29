"""Numerical helpers isolating VBA Single-precision and truncation semantics."""
from __future__ import annotations

import math
import struct


def vba_int(x: float) -> int:
    """Equivalent to VBA Int(x): floor towards -infinity."""
    return math.floor(x)


def vba_round_half_up(x: float) -> int:
    """Equivalent to VBA Int(x + 0.5)."""
    return math.floor(x + 0.5)


def vba_cint(x: float) -> int:
    """Equivalent to VBA CInt(x): round half to even (banker's rounding)."""
    return int(round(x))


def to_single(x: float) -> float:
    """Round float64 to IEEE-754 float32 (VBA Single '!' suffix emulation)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def eval_poly_desc(coeffs: list[float] | tuple[float, ...], x: float) -> float:
    """Evaluate polynomial with coefficients in descending powers via Horner's method."""
    acc = 0.0
    for c in coeffs:
        acc = acc * x + c
    return acc
