"""Tests for charter.__main__ -- CLI entry points."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from charter import __version__
from charter.__main__ import main
from charter.contracts import (
    AgentContract,
    Identity,
    OutputField,
    OutputSpec,
    PhaseSpec,
    ProblemFraming,
    WorkflowSpec,
)


@pytest.fixture
def valid_contract_file(tmp_path: Path) -> Path:
    contract = AgentContract(
        identity=Identity(name="cli-test", role="test", version="1.0.0"),
        problem=ProblemFraming(statement="Test CLI"),
        workflow=WorkflowSpec(phases=[PhaseSpec(name="step1")]),
        output=OutputSpec(fields=[OutputField(name="result", type="str")]),
    )
    path = tmp_path / "contract.json"
    path.write_text(contract.model_dump_json(indent=2))
    return path


@pytest.fixture
def invalid_contract_file(tmp_path: Path) -> Path:
    path = tmp_path / "bad.json"
    path.write_text('{"not": "a contract"}')
    return path


def test_validate_valid_contract(valid_contract_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", str(valid_contract_file)]) == 0
    out = capsys.readouterr().out
    assert "cli-test@1.0.0" in out
    assert "valid" in out.lower()


def test_validate_invalid_contract_lists_the_errors(
    invalid_contract_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["validate", str(invalid_contract_file)]) == 1
    err = capsys.readouterr().err
    assert "Contract validation failed" in err
    assert "identity: Field required" in err


def test_validate_malformed_json_is_a_clean_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Malformed JSON used to escape as a raw JSONDecodeError traceback."""
    path = tmp_path / "broken.json"
    path.write_text("{bad")

    assert main(["validate", str(path)]) == 1
    err = capsys.readouterr().err
    assert "is not valid JSON" in err
    assert "Traceback" not in err


def test_validate_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", "/nonexistent/file.json"]) == 1
    assert "not found" in capsys.readouterr().err.lower()


def test_validate_without_a_path_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    """``charter validate`` with no path used to report "Unknown command: validate"."""
    with pytest.raises(SystemExit) as exited:
        main(["validate"])

    assert exited.value.code == 2
    assert "required: path" in capsys.readouterr().err


def test_exports_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["exports"]) == 0
    out = capsys.readouterr().out
    assert "BaseAgent" in out
    assert "AgentContract" in out


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: charter" in capsys.readouterr().out


def test_unknown_command_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["foobar"])

    assert exited.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--version"])

    assert exited.value.code == 0
    assert capsys.readouterr().out.strip() == f"charter {__version__}"


def test_module_entry_point_runs() -> None:
    """``python -m charter`` must still work end to end."""
    result = subprocess.run([sys.executable, "-m", "charter", "--version"], capture_output=True, text=True)

    assert result.returncode == 0
    assert result.stdout.startswith("charter ")
