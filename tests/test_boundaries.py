"""Tests for charter.boundaries -- boundary evaluation."""

from __future__ import annotations

from typing import Any

import pytest

from charter.boundaries import LLMBoundaryEvaluator, RuleBasedBoundaryEvaluator, is_unverified, split_findings
from charter.contracts import Boundaries, BoundaryRule


@pytest.fixture
def evaluator():
    return RuleBasedBoundaryEvaluator()


class TestRuleBasedEvaluator:
    def test_field_must_present(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="field:rationale")])
        assert evaluator.evaluate(boundaries, {"rationale": "yes"}) == []

    def test_field_must_missing(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="field:rationale")])
        violations = evaluator.evaluate(boundaries, {"verdict": "ok"})
        assert len(violations) == 1
        assert "MUST violation" in violations[0]

    def test_field_must_not_present(self, evaluator):
        boundaries = Boundaries(must_not=[BoundaryRule(rule="field:secret")])
        violations = evaluator.evaluate(boundaries, {"secret": "x"})
        assert len(violations) == 1
        assert "MUST NOT" in violations[0]

    def test_field_must_not_absent(self, evaluator):
        boundaries = Boundaries(must_not=[BoundaryRule(rule="field:secret")])
        assert evaluator.evaluate(boundaries, {"safe": "x"}) == []

    def test_min_count_satisfied(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="min_count:2")])
        assert evaluator.evaluate(boundaries, {"a": 1, "b": 2}) == []

    def test_min_count_not_satisfied(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="min_count:3")])
        violations = evaluator.evaluate(boundaries, {"a": 1})
        assert len(violations) == 1

    def test_threshold_ge(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="threshold:confidence:>=:0.7")])
        assert evaluator.evaluate(boundaries, {"confidence": 0.8}) == []
        violations = evaluator.evaluate(boundaries, {"confidence": 0.5})
        assert len(violations) == 1

    def test_threshold_missing_field(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="threshold:score:>=:0.5")])
        violations = evaluator.evaluate(boundaries, {"other": 1})
        assert len(violations) == 1

    def test_keyword_present(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="keyword:malicious")])
        assert evaluator.evaluate(boundaries, {"verdict": "malicious"}) == []

    def test_keyword_absent(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="keyword:malicious")])
        violations = evaluator.evaluate(boundaries, {"verdict": "benign"})
        assert len(violations) == 1

    def test_keyword_must_not(self, evaluator):
        boundaries = Boundaries(must_not=[BoundaryRule(rule="keyword:password")])
        violations = evaluator.evaluate(boundaries, {"data": "password=secret"})
        assert len(violations) == 1

    def test_type_check_passes(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="type:count:int")])
        assert evaluator.evaluate(boundaries, {"count": 5}) == []

    def test_type_check_fails(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="type:count:int")])
        violations = evaluator.evaluate(boundaries, {"count": "five"})
        assert len(violations) == 1

    def test_a_semantic_must_rule_is_unverified_not_passed(self, evaluator):
        """A rule with no hint cannot be checked here; it must not look compliant.

        It used to pass on any non-empty output, so "Provide rationale" was
        satisfied by ``{"verdict": "ok"}``.
        """
        boundaries = Boundaries(must=[BoundaryRule(rule="Provide rationale")])
        findings = evaluator.evaluate(boundaries, {"verdict": "ok"})
        assert findings == ["MUST unverified: Provide rationale"]
        assert all(is_unverified(f) for f in findings)
        assert evaluator.evaluate(boundaries, {}) == findings

    def test_a_semantic_must_not_rule_is_unverified_not_passed(self, evaluator):
        boundaries = Boundaries(must_not=[BoundaryRule(rule="Access external URLs")])
        findings = evaluator.evaluate(boundaries, {"verdict": "ok"})
        assert findings == ["MUST_NOT unverified: Access external URLs"]

    def test_split_findings_separates_violations_from_unverified(self, evaluator):
        boundaries = Boundaries(
            must=[BoundaryRule(rule="field:verdict"), BoundaryRule(rule="Cite the evidence")],
            must_not=[BoundaryRule(rule="keyword:quarantine")],
        )
        findings = evaluator.evaluate(boundaries, {"note": "quarantine the host"})
        violations, unverified = split_findings(findings)
        assert violations == ["MUST violation: field:verdict", "MUST NOT violation: keyword:quarantine"]
        assert unverified == ["MUST unverified: Cite the evidence"]

    def test_empty_boundaries(self, evaluator):
        assert evaluator.evaluate(Boundaries(), {}) == []


class TestRuleBasedEvaluatorMalformedHints:
    """Malformed boundary rule hints should degrade gracefully."""

    def test_threshold_bad_operator_is_unverified(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="threshold:score:NOPE:0.5")])
        # Bad operator -- the regex won't match, so the rule has no usable hint
        # and is reported as unverified rather than quietly passed.
        findings = evaluator.evaluate(boundaries, {"score": 0.9})
        assert findings == ["MUST unverified: threshold:score:NOPE:0.5"]

    def test_threshold_non_numeric_value_is_unverified(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="threshold:score:>=:abc")])
        findings = evaluator.evaluate(boundaries, {"score": 0.9})
        assert findings == ["MUST unverified: threshold:score:>=:abc"]

    def test_threshold_non_numeric_field_value(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="threshold:score:>=:0.5")])
        violations = evaluator.evaluate(boundaries, {"score": "not_a_number"})
        assert len(violations) == 1

    def test_type_check_unknown_type(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="type:count:widget")])
        # Unknown type always passes
        assert evaluator.evaluate(boundaries, {"count": "anything"}) == []

    def test_type_check_none_value(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="type:field:str")])
        violations = evaluator.evaluate(boundaries, {"field": None})
        assert len(violations) == 1

    def test_multiple_hints_first_wins(self, evaluator):
        # A rule with both field: and keyword: -- field: takes precedence
        boundaries = Boundaries(must=[BoundaryRule(rule="field:verdict keyword:malicious")])
        assert evaluator.evaluate(boundaries, {"verdict": "benign"}) == []
        violations = evaluator.evaluate(boundaries, {"other": "malicious"})
        assert len(violations) == 1

    def test_empty_output_with_must_rule(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="Some plain rule")])
        violations = evaluator.evaluate(boundaries, {})
        assert len(violations) == 1

    def test_comparison_operators(self, evaluator):
        """All comparison operators should work correctly."""
        for op, val, expect_pass in [
            (">", 0.6, True),
            (">", 0.4, False),
            ("<", 0.4, True),
            ("<", 0.6, False),
            ("<=", 0.5, True),
            ("<=", 0.4, True),
            ("<=", 0.6, False),
            ("==", 0.5, True),
            ("==", 0.6, False),
            ("!=", 0.6, True),
            ("!=", 0.5, False),
        ]:
            boundaries = Boundaries(must=[BoundaryRule(rule=f"threshold:score:{op}:0.5")])
            violations = evaluator.evaluate(boundaries, {"score": val})
            if expect_pass:
                assert violations == [], f"Expected pass for {val} {op} 0.5"
            else:
                assert len(violations) == 1, f"Expected fail for {val} {op} 0.5"


class TestLLMBoundaryEvaluator:
    @pytest.mark.asyncio
    async def test_fallback_on_error(self):
        class FailingLLM:
            async def invoke_json(self, *args, **kwargs):
                raise RuntimeError("LLM down")

        evaluator = LLMBoundaryEvaluator(FailingLLM())
        boundaries = Boundaries(must=[BoundaryRule(rule="field:rationale")])
        violations = await evaluator.evaluate_async(boundaries, {"rationale": "yes"})
        assert violations == []

    @pytest.mark.asyncio
    async def test_parses_llm_response(self):
        class MockLLM:
            async def invoke_json(self, *args, **kwargs):
                return [
                    {"rule": "must have rationale", "kind": "MUST", "violated": True, "reason": "missing"},
                    {"rule": "no secrets", "kind": "MUST_NOT", "violated": False, "reason": "ok"},
                ], None

        evaluator = LLMBoundaryEvaluator(MockLLM())
        boundaries = Boundaries(
            must=[BoundaryRule(rule="must have rationale")],
            must_not=[BoundaryRule(rule="no secrets")],
        )
        violations = await evaluator.evaluate_async(boundaries, {})
        assert len(violations) == 1
        assert "must have rationale" in violations[0]

    @pytest.mark.asyncio
    async def test_empty_boundaries(self):
        class MockLLM:
            async def invoke_json(self, *args, **kwargs):
                raise AssertionError("Should not be called")

        evaluator = LLMBoundaryEvaluator(MockLLM())
        violations = await evaluator.evaluate_async(Boundaries(), {"data": "ok"})
        assert violations == []

    @pytest.mark.asyncio
    async def test_must_not_violation(self):
        class MockLLM:
            async def invoke_json(self, *args, **kwargs):
                return [
                    {"rule": "no passwords", "kind": "MUST_NOT", "violated": True, "reason": "found password"},
                ], None

        evaluator = LLMBoundaryEvaluator(MockLLM())
        boundaries = Boundaries(must_not=[BoundaryRule(rule="no passwords")])
        violations = await evaluator.evaluate_async(boundaries, {"data": "password=secret"})
        assert len(violations) == 1
        assert "MUST_NOT" in violations[0]
        assert "found password" in violations[0]

    @pytest.mark.asyncio
    async def test_unreadable_response_fails_closed(self):
        """An answer with no verdict list is a failed check, not a clean pass."""

        class MockLLM:
            async def invoke_json(self, *args, **kwargs):
                return {"unexpected": "format"}, None

        evaluator = LLMBoundaryEvaluator(MockLLM())
        boundaries = Boundaries(must=[BoundaryRule(rule="field:x")])
        violations = await evaluator.evaluate_async(boundaries, {"x": 1})
        assert len(violations) == 1
        assert "not a list of rule verdicts" in violations[0]

    @pytest.mark.asyncio
    async def test_violation_without_reason(self):
        class MockLLM:
            async def invoke_json(self, *args, **kwargs):
                return [
                    {"rule": "some rule", "kind": "MUST", "violated": True},
                ], None

        evaluator = LLMBoundaryEvaluator(MockLLM())
        boundaries = Boundaries(must=[BoundaryRule(rule="some rule")])
        violations = await evaluator.evaluate_async(boundaries, {})
        assert len(violations) == 1
        assert "some rule" in violations[0]

    def test_sync_evaluate_fallback(self):
        """The synchronous evaluate() method should work outside an event loop."""

        class MockLLM:
            async def invoke_json(self, *args, **kwargs):
                return [
                    {"rule": "field:x", "kind": "MUST", "violated": True, "reason": "missing"},
                ], None

        evaluator = LLMBoundaryEvaluator(MockLLM())
        boundaries = Boundaries(must=[BoundaryRule(rule="field:x")])
        violations = evaluator.evaluate(boundaries, {})
        assert len(violations) == 1


# ---------------------------------------------------------------------------
# Fail-closed behaviour
# ---------------------------------------------------------------------------


class _AnswerLLM:
    def __init__(self, answer: Any) -> None:
        self._answer = answer

    async def invoke_json(self, *args: Any, **kwargs: Any) -> tuple[Any, None]:
        return self._answer, None


class TestMustNotHints:
    def test_threshold_in_must_not_fires(self) -> None:
        evaluator = RuleBasedBoundaryEvaluator()
        boundaries = Boundaries(must_not=[BoundaryRule(rule="threshold:risk:>:0.9")])

        assert evaluator.evaluate(boundaries, {"risk": 1.0}) == ["MUST NOT violation: threshold:risk:>:0.9"]
        assert evaluator.evaluate(boundaries, {"risk": 0.5}) == []
        assert evaluator.evaluate(boundaries, {}) == []

    def test_type_in_must_not_fires(self) -> None:
        evaluator = RuleBasedBoundaryEvaluator()
        boundaries = Boundaries(must_not=[BoundaryRule(rule="type:secret:str")])

        assert len(evaluator.evaluate(boundaries, {"secret": "hunter2"})) == 1
        assert evaluator.evaluate(boundaries, {"secret": None}) == []
        assert evaluator.evaluate(boundaries, {}) == []


class TestLLMFailsClosed:
    async def test_outage_flags_rules_the_fallback_cannot_check(self) -> None:
        """Semantic rules always pass the rule-based fallback, so an outage must flag them."""

        class DownLLM:
            async def invoke_json(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("LLM down")

        boundaries = Boundaries(
            must=[BoundaryRule(rule="field:rationale")],
            must_not=[BoundaryRule(rule="Never recommend blocking a shared CDN")],
        )
        violations = await LLMBoundaryEvaluator(DownLLM()).evaluate_async(boundaries, {"rationale": "ok"})

        assert violations == [
            "MUST_NOT unverified: Never recommend blocking a shared CDN (LLM boundary evaluation unavailable)"
        ]

    async def test_dict_wrapped_answer_is_read(self) -> None:
        answer = {"results": [{"rule": "no secrets", "kind": "MUST_NOT", "violated": True, "reason": "found"}]}
        boundaries = Boundaries(must_not=[BoundaryRule(rule="no secrets")])

        violations = await LLMBoundaryEvaluator(_AnswerLLM(answer)).evaluate_async(boundaries, {})

        assert violations == ["MUST_NOT violation: no secrets (found)"]

    async def test_non_dict_items_fail_closed_without_raising(self) -> None:
        boundaries = Boundaries(must=[BoundaryRule(rule="a")])

        violations = await LLMBoundaryEvaluator(_AnswerLLM(["yes"])).evaluate_async(boundaries, {})

        assert len(violations) == 1
        assert "unreadable verdict" in violations[0]

    async def test_string_verdict_is_not_read_as_a_pass(self) -> None:
        answer = [{"rule": "a", "kind": "MUST", "violated": "false"}]
        boundaries = Boundaries(must=[BoundaryRule(rule="a")])

        violations = await LLMBoundaryEvaluator(_AnswerLLM(answer)).evaluate_async(boundaries, {})

        assert len(violations) == 1
        assert "unreadable verdict" in violations[0]

    async def test_unanswered_rules_are_reported(self) -> None:
        answer = [{"rule": "a", "kind": "MUST", "violated": False}]
        boundaries = Boundaries(must=[BoundaryRule(rule="a"), BoundaryRule(rule="b")])

        violations = await LLMBoundaryEvaluator(_AnswerLLM(answer)).evaluate_async(boundaries, {})

        assert violations == ["Boundary evaluation incomplete: 1 rule(s) received no verdict"]

    async def test_sync_evaluate_refuses_to_block_a_running_loop(self) -> None:
        evaluator = LLMBoundaryEvaluator(_AnswerLLM([]))
        boundaries = Boundaries(must=[BoundaryRule(rule="a")])

        with pytest.raises(RuntimeError, match="evaluate_async"):
            evaluator.evaluate(boundaries, {})

    async def test_agent_check_boundaries_async_awaits_the_llm(self) -> None:
        from charter.base import BaseAgent
        from charter.contracts import AgentContract, Identity, ProblemFraming

        class Agent(BaseAgent):
            async def execute(self, task: Any) -> Any:
                raise NotImplementedError

        contract = AgentContract(
            identity=Identity(name="b", role="test"),
            problem=ProblemFraming(statement="check"),
            boundaries=Boundaries(must_not=[BoundaryRule(rule="no secrets")]),
        )
        answer = [{"rule": "no secrets", "kind": "MUST_NOT", "violated": True}]
        agent = Agent(contract, boundary_evaluator=LLMBoundaryEvaluator(_AnswerLLM(answer)))

        assert await agent.check_boundaries_async({}) == ["MUST_NOT violation: no secrets"]


class TestHintEdgeCases:
    def test_type_hint_in_must_not_does_not_fire_when_the_type_differs(self, evaluator):
        boundaries = Boundaries(must_not=[BoundaryRule(rule="type:score:str")])
        assert evaluator.evaluate(boundaries, {"score": 0.9}) == []
        assert evaluator.evaluate(boundaries, {"score": "high"}) == ["MUST NOT violation: type:score:str"]

    def test_type_hint_in_must_requires_the_named_type(self, evaluator):
        boundaries = Boundaries(must=[BoundaryRule(rule="type:score:float")])
        assert evaluator.evaluate(boundaries, {"score": 0.9}) == []
        assert evaluator.evaluate(boundaries, {"score": "0.9"}) == ["MUST violation: type:score:float"]
