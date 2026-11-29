"""Exceptions raised by the harness."""


class HarnessError(Exception):
    """Base class for harness errors."""


class ModelUnavailableError(HarnessError):
    """The Bodhan snapshot cannot be found or downloaded, or it does not have the expected layout."""


class IncompatibleEnvironmentError(HarnessError):
    """An installed dependency would make the recognizer produce wrong output (e.g. a tokenizer swap)."""


class CacheMissError(HarnessError):
    """A read was not in the cache and the recognizer is disabled (``allow_compute=False``)."""


class ReadCancelled(HarnessError):
    """A read was cancelled (``OCR.cancel()``)."""


class EngineError(HarnessError):
    """An engine failed to load or run (for Patram: its worker could not start, reported an error, or died)."""
