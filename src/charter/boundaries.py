"""Boundary evaluation -- validates agent outputs against contract rules.

Provides a ``BoundaryEvaluator`` protocol with two implementations:

- ``RuleBasedBoundaryEvaluator``: programmatic checks for field presence,
  numeric thresholds, and keyword matching.
- ``LLMBoundaryEvaluator``: sends output + rules to an LLM for structured
  yes/no evaluation of semantic constraints.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol, runtime_checkable

from .contracts import Boundaries, BoundaryRule

logger = logging.getLogger(__name__)


@runtime_checkable
class BoundaryEvaluator(Protocol):
    """Evaluates agent output against a set of boundary rules."""

    def evaluate(self, boundaries: Boundaries, output: dict[str, Any]) -> list[str]:
        """Return a list of violation descriptions (empty == all pass)."""
        ...


_UNVERIFIED = re.compile(r"^(MUST|MUST_NOT) unverified: ")


def unverified(kind: str, rule: BoundaryRule) -> str:
    """The finding reported for a rule no evaluator could check."""
    return f"{kind} unverified: {rule.rule}"


def is_unverified(finding: str) -> bool:
    """True when a finding marks a rule as unchecked rather than violated."""
    return _UNVERIFIED.match(finding) is not None


def split_findings(findings: list[str]) -> tuple[list[str], list[str]]:
    """Separate an evaluator's findings into ``(violations, unverified)``.

    A violation is a rule that was checked and failed.  An unverified rule
    could not be checked at all -- a semantic rule under the rule-based
    evaluator, or any rule during an LLM outage -- and needs a human.
    """
    violations = [f for f in findings if not is_unverified(f)]
    unchecked = [f for f in findings if is_unverified(f)]
    return violations, unchecked


class RuleBasedBoundaryEvaluator:
    """Programmatic boundary evaluator.

    Parses structured hints from rule text to perform real checks:

    - ``field:<name>`` -- output must contain the named key
    - ``min_count:<n>`` -- output list/dict must have >= n items
    - ``threshold:<field>:<op>:<value>`` -- numeric comparison on a field
    - ``keyword:<word>`` -- output string representation must contain the word
    - ``type:<field>:<expected>`` -- field must be of the expected type

    In a ``must_not`` rule each hint describes the forbidden state: the field
    is present, the comparison holds, the keyword appears, or the field has
    the named type.

    A rule without a structured hint is semantic -- "never take a blocking
    action" -- and this evaluator cannot judge it.  Such a rule is reported as
    *unverified* rather than passed, so a contract whose boundaries nobody can
    check never looks compliant.  Use ``LLMBoundaryEvaluator`` to judge semantic
    rules; see ``split_findings`` to separate violations from unverified rules.
    """

    _FIELD_PATTERN = re.compile(r"field:(\w+)")
    _MIN_COUNT_PATTERN = re.compile(r"min_count:(\d+)")
    _THRESHOLD_PATTERN = re.compile(r"threshold:(\w+):(>=?|<=?|==|!=):([\d.]+)")
    _KEYWORD_PATTERN = re.compile(r"keyword:(\w+)")
    _TYPE_PATTERN = re.compile(r"type:(\w+):(\w+)")

    def evaluate(self, boundaries: Boundaries, output: dict[str, Any]) -> list[str]:
        """Check output against every ``must`` and ``must_not`` rule.

        Args:
            boundaries: The rules to check.
            output: The agent output to check them against.

        Returns:
            One description per violated rule; empty when all pass.
        """
        findings: list[str] = []
        for rule in boundaries.must:
            if not self.has_hint(rule):
                findings.append(unverified("MUST", rule))
            elif not self._check_must(rule, output):
                findings.append(f"MUST violation: {rule.rule}")
        for rule in boundaries.must_not:
            if not self.has_hint(rule):
                findings.append(unverified("MUST_NOT", rule))
            elif self._check_must_not_violated(rule, output):
                findings.append(f"MUST NOT violation: {rule.rule}")
        return findings

    def _check_must(self, rule: BoundaryRule, output: dict[str, Any]) -> bool:
        """Returns True if the MUST rule is satisfied."""
        text = rule.rule

        field_match = self._FIELD_PATTERN.search(text)
        if field_match:
            return field_match.group(1) in output

        min_match = self._MIN_COUNT_PATTERN.search(text)
        if min_match:
            required = int(min_match.group(1))
            return len(output) >= required

        thresh = self._THRESHOLD_PATTERN.search(text)
        if thresh:
            field_name, op, val_str = thresh.group(1), thresh.group(2), thresh.group(3)
            if field_name not in output:
                return False
            return self._compare(output[field_name], op, float(val_str))

        kw = self._KEYWORD_PATTERN.search(text)
        if kw:
            return kw.group(1).lower() in str(output).lower()

        type_match = self._TYPE_PATTERN.search(text)
        if type_match:
            field_name, expected = type_match.group(1), type_match.group(2)
            return self._type_check(output.get(field_name), expected)

        # No hint: nothing here can establish compliance.
        return False

    def _check_must_not_violated(self, rule: BoundaryRule, output: dict[str, Any]) -> bool:
        """Returns True if the MUST NOT rule IS violated (bad thing is present)."""
        text = rule.rule

        field_match = self._FIELD_PATTERN.search(text)
        if field_match:
            return field_match.group(1) in output

        thresh = self._THRESHOLD_PATTERN.search(text)
        if thresh:
            field_name, op, val_str = thresh.group(1), thresh.group(2), thresh.group(3)
            return field_name in output and self._compare(output[field_name], op, float(val_str))

        kw = self._KEYWORD_PATTERN.search(text)
        if kw:
            return kw.group(1).lower() in str(output).lower()

        type_match = self._TYPE_PATTERN.search(text)
        if type_match:
            field_name, expected = type_match.group(1), type_match.group(2)
            return field_name in output and self._type_check(output[field_name], expected)

        return False

    @classmethod
    def has_hint(cls, rule: BoundaryRule) -> bool:
        """True when the rule carries a structured hint this evaluator can check."""
        patterns = (
            cls._FIELD_PATTERN,
            cls._MIN_COUNT_PATTERN,
            cls._THRESHOLD_PATTERN,
            cls._KEYWORD_PATTERN,
            cls._TYPE_PATTERN,
        )
        return any(pattern.search(rule.rule) for pattern in patterns)

    @staticmethod
    def _compare(value: Any, op: str, target: float) -> bool:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return False
        ops = {
            ">": v > target,
            ">=": v >= target,
            "<": v < target,
            "<=": v <= target,
            "==": v == target,
            "!=": v != target,
        }
        return ops.get(op, False)

    @staticmethod
    def _type_check(value: Any, expected: str) -> bool:
        if value is None:
            return False
        type_map = {"str": str, "int": int, "float": float, "bool": bool, "list": list, "dict": dict}
        expected_type = type_map.get(expected)
        if expected_type is None:
            return True
        return isinstance(value, expected_type)


class LLMBoundaryEvaluator:
    """LLM-backed boundary evaluator for semantic constraints.

    Sends the output + boundary rules to the LLM and parses structured
    yes/no responses.  Requires an ``LLMProvider`` instance.
    """

    def __init__(self, llm_provider: Any) -> None:
        """Wrap an LLM provider for semantic boundary checks.

        Args:
            llm_provider: Any object with an async ``invoke_json(system, user)``
                returning ``(parsed, response)``.
        """
        self._llm = llm_provider

    def evaluate(self, boundaries: Boundaries, output: dict[str, Any]) -> list[str]:
        """Synchronous wrapper, for use outside an event loop.

        Raises:
            RuntimeError: When called from inside a running event loop.  Waiting
                on the LLM there would block the loop, and with it every phase
                timeout; use ``evaluate_async`` instead.
        """
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.evaluate_async(boundaries, output))
        raise RuntimeError(
            "LLMBoundaryEvaluator.evaluate() would block the running event loop; "
            "await evaluate_async() (or BaseAgent.check_boundaries_async()) instead"
        )

    async def evaluate_async(self, boundaries: Boundaries, output: dict[str, Any]) -> list[str]:
        """Evaluate boundaries using the LLM.

        Fails closed.  If the LLM call fails, rules the rule-based evaluator
        can check are checked, and every rule it cannot is reported as a
        violation.  An answer that cannot be read, or that leaves rules
        unanswered, is reported as a violation too.
        """
        import json

        all_rules: list[tuple[str, BoundaryRule]] = []
        for rule in boundaries.must:
            all_rules.append(("MUST", rule))
        for rule in boundaries.must_not:
            all_rules.append(("MUST_NOT", rule))

        if not all_rules:
            return []

        rules_text = "\n".join(
            f"- [{kind}] {rule.rule}" + (f" (rationale: {rule.rationale})" if rule.rationale else "")
            for kind, rule in all_rules
        )

        system = (
            "You are a boundary compliance checker. Given an agent's output and a set of "
            "boundary rules, determine which rules are violated.\n"
            "Respond with ONLY a JSON array of objects, each with:\n"
            '  {"rule": "<rule text>", "kind": "MUST"|"MUST_NOT", "violated": true|false, '
            '"reason": "<brief explanation>"}\n'
            "Include ALL rules in your response."
        )
        user = f"## Output\n```json\n{json.dumps(output, indent=2, default=str)}\n```\n\n## Rules\n{rules_text}"

        try:
            parsed, _resp = await self._llm.invoke_json(system, user)
        except Exception as exc:
            logger.warning("llm_boundary_evaluation_failed", extra={"error": str(exc)})
            return self._fallback(boundaries, output, all_rules)

        items = self._answer_items(parsed)
        if items is None:
            logger.warning("llm_boundary_answer_unreadable", extra={"type": type(parsed).__name__})
            return ["Boundary evaluation failed: the LLM answer was not a list of rule verdicts"]

        violations: list[str] = []
        for item in items:
            verdict = item.get("violated") if isinstance(item, dict) else None
            if not isinstance(verdict, bool):
                violations.append(f"Boundary evaluation failed: unreadable verdict {item!r}"[:300])
                continue
            if verdict:
                kind = item.get("kind", "MUST")
                rule_text = item.get("rule", "unknown")
                reason = item.get("reason", "")
                violations.append(f"{kind} violation: {rule_text}" + (f" ({reason})" if reason else ""))

        unanswered = len(all_rules) - len(items)
        if unanswered > 0:
            violations.append(f"Boundary evaluation incomplete: {unanswered} rule(s) received no verdict")
        return violations

    @staticmethod
    def _answer_items(parsed: Any) -> list[Any] | None:
        """The verdict list from an answer, or None when there isn't one.

        Accepts the requested bare array, and a dict wrapping exactly one list
        (``{"results": [...]}``), which models commonly produce instead.
        """
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            lists = [value for value in parsed.values() if isinstance(value, list)]
            if len(lists) == 1:
                return lists[0]
        return None

    @staticmethod
    def _fallback(
        boundaries: Boundaries,
        output: dict[str, Any],
        all_rules: list[tuple[str, BoundaryRule]],
    ) -> list[str]:
        """Check what can be checked without the LLM; flag the rest."""
        return [
            f"{finding} (LLM boundary evaluation unavailable)" if is_unverified(finding) else finding
            for finding in RuleBasedBoundaryEvaluator().evaluate(boundaries, output)
        ]
