"""Unit tests for the example model-output JSON extractor.

A model asked for JSON adds prose, fences, or a trailing sentence. The extractor
must find the object anyway and never raise, because the model-path handlers
fall back to a safe verdict only when it returns None.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("model_json", ROOT / "examples" / "_model_json.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mj = _load()


def test_plain_object():
    assert mj.extract_json('{"verdict": "Benign"}') == {"verdict": "Benign"}


def test_object_wrapped_in_a_json_fence():
    assert mj.extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_object_with_leading_and_trailing_prose():
    text = 'Here is my answer:\n{"verdict": "True Positive", "confidence_score": 0.8}\nHope that helps!'
    assert mj.extract_json(text) == {"verdict": "True Positive", "confidence_score": 0.8}


def test_nested_objects_are_balanced():
    assert mj.extract_json('{"a": {"b": {"c": 1}}, "d": 2}') == {"a": {"b": {"c": 1}}, "d": 2}


def test_a_brace_inside_a_string_does_not_end_the_object():
    assert mj.extract_json('{"reasoning": "use } carefully {", "ok": true}') == {
        "reasoning": "use } carefully {",
        "ok": True,
    }


def test_an_escaped_quote_inside_a_string_is_respected():
    assert mj.extract_json('{"q": "she said \\"hi\\"", "n": 1}') == {"q": 'she said "hi"', "n": 1}


def test_only_the_first_object_is_returned():
    assert mj.extract_json('{"first": 1} {"second": 2}') == {"first": 1}


def test_invalid_or_absent_json_returns_none():
    assert mj.extract_json("no json here") is None
    assert mj.extract_json("") is None
    assert mj.extract_json(None) is None
    assert mj.extract_json("{not valid json}") is None
    assert mj.extract_json("{unterminated") is None


def test_a_top_level_array_is_not_an_object():
    assert mj.extract_json("[1, 2, 3]") is None
