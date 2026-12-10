"""Framework-specific error hierarchy.

Concrete error types enable callers to distinguish between LLM failures,
context assembly failures, evaluation failures, and input validation
failures without parsing exception messages.
"""

from __future__ import annotations

from typing import Any


class CharterError(Exception):
    """Base exception for all framework errors."""


class LLMError(CharterError):
    """An LLM invocation failed (network, auth, throttle, parse)."""

    def __init__(self, message: str, *, retryable: bool = False, raw: Exception | None = None) -> None:
        """Create the error.

        Args:
            message: What failed.
            retryable: Whether retrying the call could succeed.
            raw: The underlying exception, when there is one.
        """
        super().__init__(message)
        self.retryable = retryable
        self.raw = raw


class LLMParseError(LLMError):
    """The LLM answered, but its answer could not be parsed.

    Carries the response so a caller that retries still accounts for the
    tokens the failed attempt spent.
    """

    def __init__(self, message: str, *, response: Any = None, raw: Exception | None = None) -> None:
        """Create the error.

        Args:
            message: What failed to parse.
            response: The response that could not be parsed.
            raw: The underlying exception, when there is one.
        """
        super().__init__(message, retryable=True, raw=raw)
        self.response = response


class LLMValidationError(LLMError):
    """LLM returned output that failed schema validation."""

    def __init__(self, message: str, *, validation_errors: list[str] | None = None) -> None:
        """Create the error.

        Args:
            message: What failed validation.
            validation_errors: One description per validation error.
        """
        super().__init__(message, retryable=True)
        self.validation_errors = validation_errors or []


class ContextError(CharterError):
    """Context assembly or provider failure."""

    def __init__(self, message: str, *, provider: str = "", raw: Exception | None = None) -> None:
        """Create the error.

        Args:
            message: What failed.
            provider: Which context tier failed.
            raw: The underlying exception, when there is one.
        """
        super().__init__(message)
        self.provider = provider
        self.raw = raw


class EvaluationError(CharterError):
    """Evaluation engine failure (distinct from a check *failing*)."""


class BoundaryViolationError(CharterError):
    """A boundary check detected a violation that cannot be ignored."""

    def __init__(self, message: str, *, violations: list[str] | None = None) -> None:
        """Create the error.

        Args:
            message: What was violated.
            violations: One description per violated rule.
        """
        super().__init__(message)
        self.violations = violations or []


class NonRetryableToolError(CharterError):
    """A tool answered, and its answer is an error.

    ``ToolRegistry`` retries a failing tool up to its ``retry_limit``, which is
    right for a transient fault and wrong for this: the tool already did the
    work and reported a definite failure, so a retry repeats the same call --
    and repeats any side effect it had.  Raise this from a handler to fail the
    call without retrying it.
    """


class InputGuardrailError(CharterError):
    """Input failed a guardrail check (prompt injection, PII, length)."""

    def __init__(self, message: str, *, guardrail: str = "") -> None:
        """Create the error.

        Args:
            message: Why the input was rejected.
            guardrail: Which guardrail rejected it.
        """
        super().__init__(message)
        self.guardrail = guardrail
