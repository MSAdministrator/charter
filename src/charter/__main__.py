"""Command-line interface: contract validation and introspection.

Examples:
    Validate a contract::

        $ charter validate contracts/ioc_triage.json

    List the public API::

        $ charter exports
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from . import __version__
from .contracts import AgentContract

#: Validation errors shown before the rest are summarised as a count.
_MAX_ERRORS_SHOWN = 5


def validate_contract(path: str) -> int:
    """Load a contract JSON file, validate it, and print a summary.

    Args:
        path: Path to the contract JSON file.

    Returns:
        The process exit code: 0 when the contract is valid, 1 otherwise.
    """
    contract_path = Path(path)
    if not contract_path.is_file():
        print(f"Error: {path} not found", file=sys.stderr)
        return 1

    try:
        raw = json.loads(contract_path.read_text())
    except (OSError, UnicodeDecodeError) as exc:
        print(f"Error: cannot read {path}: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"Error: {path} is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}", file=sys.stderr)
        return 1

    try:
        contract = AgentContract.model_validate(raw)
    except ValidationError as exc:
        print(f"Contract validation failed: {exc.error_count()} error(s) in {path}", file=sys.stderr)
        for error in exc.errors()[:_MAX_ERRORS_SHOWN]:
            location = ".".join(str(part) for part in error["loc"]) or "(root)"
            print(f"  {location}: {error['msg']}", file=sys.stderr)
        if exc.error_count() > _MAX_ERRORS_SHOWN:
            print(f"  ... and {exc.error_count() - _MAX_ERRORS_SHOWN} more", file=sys.stderr)
        return 1

    print(f"Contract '{contract.agent_id}' is valid.")
    print(f"  Identity:   {contract.identity.name} ({contract.identity.role})")
    print(f"  Tools:      {', '.join(contract.tool_names()) or '(none)'}")
    print(f"  Phases:     {', '.join(contract.phase_names()) or '(none)'}")
    print(f"  Workflow:   {contract.workflow.mode.value}")
    print(f"  Evaluation: {contract.evaluation_level.value}")
    return 0


def show_exports() -> int:
    """Print every public export of the charter package.

    Returns:
        The process exit code, always 0.
    """
    from . import __all__ as exports

    print(f"charter exports ({len(exports)}):")
    for name in sorted(exports):
        print(f"  {name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``charter`` command."""
    parser = argparse.ArgumentParser(prog="charter", description="Validate and inspect charter agent contracts.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    validate = commands.add_parser("validate", help="validate an agent contract JSON file")
    validate.add_argument("path", help="path to the contract JSON file")

    commands.add_parser("exports", help="list the public API")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Arguments to parse; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        return validate_contract(args.path)
    if args.command == "exports":
        return show_exports()
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
