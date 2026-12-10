"""A small, self-contained Sigma rule evaluator for the rule-review example.

It is not a full Sigma implementation. It supports the subset the vendored
rules use, which is enough to backtest a real rule against the example
telemetry and get the right hits and misses:

- **Conditions**: a selection name, ``and`` / ``or`` / ``not``, ``1 of prefix_*``,
  ``all of prefix_*``, ``1 of them`` / ``all of them``, and parentheses.
  Precedence is ``not`` > ``and`` > ``or``.
- **Selections**: a map of field conditions (AND), or a list of such maps (OR).
- **Field modifiers**: ``contains``, ``startswith``, ``endswith``, ``re``, and
  ``windash`` (a dash in the pattern also matches ``/`` and the unicode dashes).
  A list of values is an OR. Matching is case-insensitive.

Unsupported syntax raises ``SigmaError`` rather than silently mismatching, which
is the honest answer for a reviewer: the rule could not be evaluated here.
"""

from __future__ import annotations

import fnmatch
import re
from typing import Any

#: Characters Sigma's ``windash`` modifier treats as interchangeable with ``-``.
_DASHES = ("-", "/", "–", "—", "―")  # noqa: RUF001 - windash matches these unicode dashes


class SigmaError(ValueError):
    """The rule used Sigma syntax this evaluator does not implement."""


def matches(detection: dict[str, Any], event_fields: dict[str, Any]) -> bool:
    """True when a Sigma ``detection`` block matches one event's fields."""
    condition = detection.get("condition")
    if not isinstance(condition, str) or not condition.strip():
        raise SigmaError("detection has no condition")
    selections = {k: v for k, v in detection.items() if k != "condition"}
    if not selections:
        raise SigmaError("detection has no selections")
    tokens = _tokenize(condition)
    parser = _Parser(tokens, selections, event_fields)
    result = parser.parse()
    if not parser.at_end():
        raise SigmaError(f"unparsed tokens in condition: {condition!r}")
    return result


def _tokenize(condition: str) -> list[str]:
    return re.findall(r"\(|\)|[\w*]+", condition.lower())


class _Parser:
    """Recursive-descent over the tiny condition grammar. Evaluates as it parses."""

    def __init__(self, tokens: list[str], selections: dict[str, Any], event: dict[str, Any]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._selections = selections
        self._event = event

    def at_end(self) -> bool:
        return self._pos >= len(self._tokens)

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _next(self) -> str:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> bool:
        return self._or()

    def _or(self) -> bool:
        value = self._and()
        while self._peek() == "or":
            self._next()
            value = self._and() or value
        return value

    def _and(self) -> bool:
        value = self._not()
        while self._peek() == "and":
            self._next()
            value = self._not() and value
        return value

    def _not(self) -> bool:
        if self._peek() == "not":
            self._next()
            return not self._not()
        return self._primary()

    def _primary(self) -> bool:
        tok = self._peek()
        if tok is None:
            raise SigmaError("condition ended unexpectedly")
        if tok == "(":
            self._next()
            value = self._or()
            if self._peek() != ")":
                raise SigmaError("unbalanced parentheses in condition")
            self._next()
            return value
        if tok in ("1", "all"):
            return self._quantifier()
        return self._selection(self._next())

    def _quantifier(self) -> bool:
        quant = self._next()  # "1" or "all"
        if self._peek() != "of":
            raise SigmaError(f"expected 'of' after {quant!r}")
        self._next()
        target = self._next()  # "them" or a "prefix_*" glob
        names = list(self._selections) if target == "them" else fnmatch.filter(self._selections, target)
        if not names:
            raise SigmaError(f"'{quant} of {target}' matched no selection")
        results = (self._selection(name) for name in names)
        return all(results) if quant == "all" else any(results)

    def _selection(self, name: str) -> bool:
        if name not in self._selections:
            raise SigmaError(f"unknown selection {name!r}")
        return _match_selection(self._selections[name], self._event)


def _match_selection(selection: Any, event: dict[str, Any]) -> bool:
    if isinstance(selection, list):
        return any(_match_map(item, event) for item in selection)
    if isinstance(selection, dict):
        return _match_map(selection, event)
    raise SigmaError(f"unsupported selection shape: {type(selection).__name__}")


def _match_map(mapping: dict[str, Any], event: dict[str, Any]) -> bool:
    if not isinstance(mapping, dict) or not mapping:
        raise SigmaError("a selection map must be a non-empty object")
    return all(_match_field(key, expected, event) for key, expected in mapping.items())


def _match_field(key: str, expected: Any, event: dict[str, Any]) -> bool:
    field, *modifiers = key.split("|")
    if "re" in modifiers:
        actual = event.get(field)
        patterns = expected if isinstance(expected, list) else [expected]
        return any(actual is not None and re.search(str(p), str(actual)) for p in patterns)
    actual = event.get(field)
    if actual is None:
        return False
    actual_s = str(actual).lower()
    wanted = [str(v).lower() for v in (expected if isinstance(expected, list) else [expected])]
    return any(_match_scalar(actual_s, w, modifiers) for w in wanted)


def _match_scalar(actual: str, wanted: str, modifiers: list[str]) -> bool:
    candidates = _windash_variants(wanted) if "windash" in modifiers else [wanted]
    for cand in candidates:
        if "contains" in modifiers:
            if cand in actual:
                return True
        elif "startswith" in modifiers:
            if actual.startswith(cand):
                return True
        elif "endswith" in modifiers:
            if actual.endswith(cand):
                return True
        elif actual == cand:
            return True
    return False


def _windash_variants(pattern: str) -> list[str]:
    if "-" not in pattern:
        return [pattern]
    return [pattern.replace("-", dash) for dash in _DASHES]
