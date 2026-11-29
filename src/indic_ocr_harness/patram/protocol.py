"""Shared by the worker and the client; imports nothing heavy."""

from __future__ import annotations

KEY_ENV = "INDIC_OCR_WORKER_KEY"
"""Environment variable that hands the worker its connection key (hex). The worker removes it from its environment."""


class Cancelled(Exception):
    """A read was cancelled by the client."""
