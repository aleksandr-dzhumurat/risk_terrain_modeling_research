"""Shared exceptions: keep identity stable for `python -m` entry points."""


class LLMError(RuntimeError):
    """Safe error without credentials, request URLs or source news text."""

    def __init__(self, message, *, status_code=None, provider_code=None):
        super().__init__(message)
        self.status_code = status_code
        self.provider_code = provider_code
