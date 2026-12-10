"""Tests for charter.errors -- framework error hierarchy."""

from __future__ import annotations

from charter.errors import (
    BoundaryViolationError,
    CharterError,
    ContextError,
    EvaluationError,
    InputGuardrailError,
    LLMError,
    LLMValidationError,
)


def test_charter_error_is_exception():
    assert issubclass(CharterError, Exception)


def test_llm_error_inheritance():
    err = LLMError("boom", retryable=True, raw=ValueError("inner"))
    assert isinstance(err, CharterError)
    assert err.retryable is True
    assert isinstance(err.raw, ValueError)


def test_llm_validation_error():
    err = LLMValidationError("bad output", validation_errors=["field x missing"])
    assert isinstance(err, LLMError)
    assert err.retryable is True
    assert err.validation_errors == ["field x missing"]


def test_context_error():
    raw = RuntimeError("network")
    err = ContextError("failed", provider="static", raw=raw)
    assert isinstance(err, CharterError)
    assert err.provider == "static"
    assert err.raw is raw


def test_evaluation_error():
    assert issubclass(EvaluationError, CharterError)


def test_boundary_violation_error():
    err = BoundaryViolationError("rules broken", violations=["v1", "v2"])
    assert err.violations == ["v1", "v2"]


def test_input_guardrail_error():
    err = InputGuardrailError("injection detected", guardrail="PromptInjectionGuardrail")
    assert isinstance(err, CharterError)
    assert err.guardrail == "PromptInjectionGuardrail"
