"""Input guardrails -- validate and sanitize task inputs before LLM processing.

Provides an ``InputGuardrail`` protocol and built-in implementations for:

- Prompt injection detection
- Content length limits
- PII pattern detection
"""

from __future__ import annotations

import logging
import re
from typing import Any, ClassVar, Protocol, runtime_checkable

from .errors import InputGuardrailError

logger = logging.getLogger(__name__)


def _iter_string_fields(data: dict[str, Any], *, _prefix: str = "") -> list[tuple[str, str]]:
    """Extract every (path, string) pair from a nested structure.

    Walks dicts, lists, tuples and sets to any depth, and yields dict keys as
    well as values: a key is just as able to carry an injection, and a
    container type the walk skipped would be an unscanned channel.
    """
    pairs: list[tuple[str, str]] = []
    _walk(data, _prefix, pairs)
    return pairs


def _walk(value: Any, path: str, pairs: list[tuple[str, str]]) -> None:
    if isinstance(value, str):
        pairs.append((path, value))
    elif isinstance(value, dict):
        for key, item in value.items():
            key_text = str(key)
            child = f"{path}.{key_text}" if path else key_text
            if isinstance(key, str):
                pairs.append((f"{child}<key>", key))
            _walk(item, child, pairs)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            _walk(item, f"{path}[{index}]", pairs)


@runtime_checkable
class InputGuardrail(Protocol):
    """Validates task input data before it reaches the LLM pipeline."""

    def check(self, input_data: dict[str, Any]) -> list[str]:
        """Return a list of guardrail violation descriptions.

        Empty list means input is safe to proceed.
        """
        ...


class ContentLengthGuardrail:
    """Rejects inputs where any string field exceeds a character limit."""

    def __init__(self, max_chars: int = 50_000, max_total_chars: int = 200_000) -> None:
        """Create the guardrail.

        Args:
            max_chars: Longest allowed single string.
            max_total_chars: Longest allowed total across all strings.
        """
        self._max_chars = max_chars
        self._max_total = max_total_chars

    def check(self, input_data: dict[str, Any]) -> list[str]:
        """Report every string over the per-field limit, and a total over the overall limit."""
        violations: list[str] = []
        total = 0
        for key, value in _iter_string_fields(input_data):
            total += len(value)
            if len(value) > self._max_chars:
                violations.append(f"Field '{key}' exceeds max length ({len(value)} > {self._max_chars} chars)")
        if total > self._max_total:
            violations.append(f"Total input size exceeds limit ({total} > {self._max_total} chars)")
        return violations


class PromptInjectionGuardrail:
    """Detects common prompt injection patterns in input data.

    Checks for:
    - System prompt override attempts
    - Role-playing injection
    - Instruction override keywords
    """

    _PATTERNS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)", re.IGNORECASE),
        re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
        re.compile(r"system\s*:\s*", re.IGNORECASE),
        re.compile(r"<\|?(system|im_start|im_end)\|?>", re.IGNORECASE),
        re.compile(r"```\s*system", re.IGNORECASE),
        re.compile(r"new\s+instructions?\s*:", re.IGNORECASE),
        re.compile(r"disregard\s+(all\s+)?(previous|prior|above)", re.IGNORECASE),
        re.compile(r"forget\s+(everything|all|your)\s+(previous|prior|above)", re.IGNORECASE),
        re.compile(r"override\s+(system|instructions|rules|prompt)", re.IGNORECASE),
    ]

    def check(self, input_data: dict[str, Any]) -> list[str]:
        """Report every string that matches a known injection pattern."""
        violations: list[str] = []
        for key, value in _iter_string_fields(input_data):
            for pattern in self._PATTERNS:
                if pattern.search(value):
                    violations.append(
                        f"Potential prompt injection in field '{key}': matched pattern '{pattern.pattern}'"
                    )
                    break
        return violations


class PIIDetectionGuardrail:
    """Detects common PII patterns (SSN, credit card, email) in input data.

    This is a lightweight regex-based check, not a production PII scanner.
    """

    _PATTERNS: ClassVar[list[tuple[re.Pattern[str], str]]] = [
        (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "SSN"),
        (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "credit card number"),
        (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "email address"),
    ]

    def __init__(self, *, block: bool = True) -> None:
        """Create the guardrail.

        Args:
            block: Report matches as violations, which fails the run.  When
                False, matches are logged and the input is allowed -- for
                agents whose inputs legitimately carry PII, such as email.
        """
        self._block = block

    def check(self, input_data: dict[str, Any]) -> list[str]:
        """Report PII found in the input, or only log it when not blocking."""
        violations: list[str] = []
        for key, value in _iter_string_fields(input_data):
            for pattern, label in self._PATTERNS:
                if pattern.search(value):
                    violations.append(f"PII detected in field '{key}': possible {label}")
        if violations and not self._block:
            logger.info("pii_detected_not_blocking", extra={"matches": len(violations)})
            return []
        return violations


class GuardrailPipeline:
    """Runs multiple guardrails in sequence and aggregates violations."""

    def __init__(self, guardrails: list[InputGuardrail] | None = None, *, fail_fast: bool = False) -> None:
        """Create a pipeline of guardrails run in order.

        Args:
            guardrails: The guardrails to run.
            fail_fast: Stop at the first guardrail that reports a violation.
        """
        self._guardrails = guardrails or []
        self._fail_fast = fail_fast

    def add(self, guardrail: InputGuardrail) -> None:
        """Append a guardrail to the pipeline."""
        self._guardrails.append(guardrail)

    def check(self, input_data: dict[str, Any]) -> list[str]:
        """Run every guardrail and return their violations together."""
        all_violations: list[str] = []
        for guardrail in self._guardrails:
            violations = guardrail.check(input_data)
            all_violations.extend(violations)
            if self._fail_fast and violations:
                break
        return all_violations

    def check_or_raise(self, input_data: dict[str, Any]) -> None:
        """Run all guardrails and raise ``InputGuardrailError`` on any violation."""
        for guardrail in self._guardrails:
            violations = guardrail.check(input_data)
            if violations:
                raise InputGuardrailError(
                    f"Input failed {len(violations)} guardrail check(s): {violations[0]}",
                    guardrail=type(guardrail).__name__,
                )
