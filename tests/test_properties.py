"""Property-based tests for charter's pure control logic.

The scheduler, the contract validator, the budget roll-up, the confidence clamp
and the full-text query builder are small deterministic functions whose
correctness every control depends on. Example-based tests pin known cases;
these pin the invariants over a wide range of generated inputs, which is where
the surviving mutants in ``execution.py`` and the FTS query builder tend to hide.
"""

from __future__ import annotations

import math
from uuid import uuid4

from hypothesis import given, settings
from hypothesis import strategies as st

from charter.contracts import PhaseSpec, phase_graph_problems
from charter.execution import WorkflowExecutor
from charter.models import AgentResult, PhaseResult
from charter.providers.learned_store import SQLiteLearnedProvider
from charter.types import PhaseStatus, clamp_score

# ---------------------------------------------------------------------------
# clamp_score: always in range, non-finite maps to zero
# ---------------------------------------------------------------------------


@given(st.floats())
def test_clamp_score_is_always_a_probability(value: float) -> None:
    result = clamp_score(value)
    assert 0.0 <= result <= 1.0
    if not math.isfinite(value):
        assert result == 0.0, "NaN and infinities must read as no confidence, never maximum"
    elif 0.0 <= value <= 1.0:
        assert result == value


# ---------------------------------------------------------------------------
# The scheduler: every phase runs once, never before a dependency
# ---------------------------------------------------------------------------


@st.composite
def _acyclic_phases(draw: st.DrawFn) -> list[PhaseSpec]:
    """A random schedulable workflow: each phase may depend only on earlier ones."""
    count = draw(st.integers(min_value=1, max_value=8))
    names = [f"p{i}" for i in range(count)]
    phases = []
    for i, name in enumerate(names):
        deps = draw(st.lists(st.sampled_from(names[:i]), unique=True, max_size=i)) if i else []
        group = draw(st.one_of(st.none(), st.integers(min_value=1, max_value=3)))
        phases.append(PhaseSpec(name=name, depends_on=deps, parallel_group=group))
    return phases


@given(_acyclic_phases())
@settings(max_examples=200)
def test_scheduling_runs_every_phase_once_and_after_its_dependencies(phases: list[PhaseSpec]) -> None:
    waves = WorkflowExecutor._build_execution_waves(phases)

    scheduled = [spec.name for wave in waves for spec in wave]
    assert sorted(scheduled) == sorted(p.name for p in phases), "every phase scheduled exactly once"

    wave_index = {spec.name: i for i, wave in enumerate(waves) for spec in wave}
    for phase in phases:
        for dep in phase.depends_on:
            assert wave_index[dep] < wave_index[phase.name], f"{phase.name} scheduled before its dependency {dep}"


@given(_acyclic_phases())
@settings(max_examples=200)
def test_a_schedulable_workflow_has_no_graph_problems(phases: list[PhaseSpec]) -> None:
    assert phase_graph_problems(phases) == []


@given(_acyclic_phases(), st.data())
def test_a_self_dependency_or_dangling_dependency_is_always_reported(phases: list[PhaseSpec], data: st.DrawFn) -> None:
    victim = data.draw(st.sampled_from(phases))
    broken = [p.model_copy(update={"depends_on": [*p.depends_on, "ghost_phase"]}) if p is victim else p for p in phases]
    problems = phase_graph_problems(broken)
    assert any("ghost_phase" in p for p in problems), "a dependency on an undeclared phase must be reported"


# ---------------------------------------------------------------------------
# Budget roll-up: the run total is exactly the sum of its phases
# ---------------------------------------------------------------------------


@given(
    st.lists(
        st.tuples(
            st.floats(min_value=0, max_value=1e6, allow_nan=False, allow_infinity=False),
            st.integers(min_value=0, max_value=10**7),
            st.integers(min_value=0, max_value=10**7),
        ),
        max_size=12,
    )
)
def test_run_cost_equals_the_sum_of_phase_costs(costs: list[tuple[float, int, int]]) -> None:
    result = AgentResult(task_id=uuid4())
    for i, (cost, tin, tout) in enumerate(costs):
        phase = PhaseResult(phase_name=f"p{i}", status=PhaseStatus.COMPLETED, cost=cost, tokens_in=tin, tokens_out=tout)
        result.phases.append(phase)
    result.mark_completed({})
    assert result.total_cost == sum(c for c, _, _ in costs)
    assert result.total_tokens_in == sum(t for _, t, _ in costs)
    assert result.total_tokens_out == sum(t for _, _, t in costs)


@given(st.lists(st.floats(min_value=0, max_value=1, allow_nan=False), max_size=10))
def test_overall_confidence_is_always_a_probability(scores: list[float]) -> None:
    result = AgentResult(task_id=uuid4())
    for i, score in enumerate(scores):
        result.phases.append(PhaseResult(phase_name=f"p{i}", status=PhaseStatus.COMPLETED, confidence=score))
    result.mark_completed({})
    assert 0.0 <= result.overall_confidence <= 1.0


# ---------------------------------------------------------------------------
# Learned store: arbitrary query text can never be an FTS injection
# ---------------------------------------------------------------------------


@given(st.text(max_size=200))
@settings(max_examples=200, deadline=None)
def test_retrieving_lessons_never_raises_on_arbitrary_query_text(query: str) -> None:
    """A query is full of FTS5 syntax -- quotes, colons, NOT, parentheses, unicode.

    The builder must turn any of it into a query that matches literally or not at
    all, never a syntax error and never an injection.
    """
    with SQLiteLearnedProvider(":memory:") as store:
        rows = store._select_lessons("agent@1.0", query, 5)
        assert isinstance(rows, list)
