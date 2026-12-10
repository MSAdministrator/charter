"""Extract a JSON object from a model's reply, tolerantly and without raising.

A model asked for "ONLY a JSON object" will often add a sentence of prose, wrap
the object in a ```json fence, or emit it after a tool-use turn. A bare
``json.loads`` on that text raises, which in a phase handler fails the whole
run. ``extract_json`` finds the first balanced ``{...}`` object, parses it, and
returns ``None`` on failure, so the caller can fall back to a safe default
instead of crashing.
"""

from __future__ import annotations

import json
from typing import Any


def extract_json(text: str | None) -> dict[str, Any] | None:
    """The first balanced JSON object in ``text`` as a dict, or ``None``.

    Tolerates surrounding prose and ```/```json fences. String literals inside
    the object (including escaped quotes and braces) are respected, so a brace
    in a value does not end the scan early.
    """
    if not text:
        return None
    candidate = _first_json_object(text)
    if candidate is None:
        return None
    try:
        parsed = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _first_json_object(text: str) -> str | None:
    """The substring of the first balanced ``{...}``, respecting string literals."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None
