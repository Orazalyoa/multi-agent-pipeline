"""The command line. Every command in the README's quickstart is exercised here."""

from __future__ import annotations

import pytest

from agentpipe.cli import build_parser, main


def test_migrate_succeeds_without_faults(capsys):
    assert main(["--no-colour", "migrate", "job-01"]) == 0
    out = capsys.readouterr().out
    assert "success" in out
    assert "matches expected" in out


def test_migrate_shows_the_retry_in_the_trace(capsys):
    main(["--no-colour", "migrate", "job-01", "--fault-rate", "1.0", "--seed", "1"])
    out = capsys.readouterr().out
    assert "attempt 0" in out
    assert "attempt 1" in out
    assert "FAIL" in out
    assert "faults injected" in out


def test_migrate_returns_one_when_the_job_fails(capsys):
    code = main(
        [
            "--no-colour",
            "migrate",
            "job-01",
            "--fault-rate",
            "1.0",
            "--seed",
            "1",
            "--max-retries",
            "0",
        ]
    )
    assert code == 1
    assert "failed" in capsys.readouterr().out


def test_migrate_reports_a_false_accept(capsys):
    main(
        [
            "--no-colour",
            "migrate",
            "job-01",
            "--config",
            "no-judge",
            "--fault-rate",
            "1.0",
            "--seed",
            "1",
        ]
    )
    out = capsys.readouterr().out
    assert "does NOT match expected" in out
    assert "claimed success" in out


def test_migrate_can_print_a_migrated_config(capsys, dataset):
    service = dataset.split("test")[0].services[0]
    main(["--no-colour", "migrate", "job-01", "--show-config", service])
    out = capsys.readouterr().out
    assert '"apiVersion": "v2"' in out


def test_migrate_rejects_an_unknown_job(capsys):
    assert main(["--no-colour", "migrate", "job-999"]) == 2
    assert "no such job" in capsys.readouterr().err


@pytest.mark.parametrize("config_name", ["full", "no-judge", "no-retry", "sequential"])
def test_every_configuration_is_reachable_from_the_cli(config_name, capsys):
    assert main(["--no-colour", "migrate", "job-01", "--config", config_name]) == 0
    capsys.readouterr()


def test_faults_shows_every_mode_and_the_blocked_commands(capsys):
    assert main(["--no-colour", "faults"]) == 0
    out = capsys.readouterr().out
    for fault in ("timeout", "invalid_output", "tool_exception", "forbidden_op", "non_converging"):
        assert fault in out
    assert "5 fault modes" in out
    assert "rm -rf /" in out
    assert "BLOCKED" in out


def test_gate_passes_at_a_reachable_threshold(capsys):
    code = main(
        [
            "gate",
            "--split",
            "dev",
            "--seeds",
            "2",
            "--fault-rate",
            "0.0",
            "--min-success",
            "1.0",
        ]
    )
    assert code == 0
    assert "PASS" in capsys.readouterr().out


def test_gate_fails_and_says_so_on_stderr(capsys):
    code = main(
        [
            "gate",
            "--split",
            "dev",
            "--seeds",
            "2",
            "--fault-rate",
            "0.4",
            "--min-success",
            "0.99",
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert "FAIL" in captured.out
    assert "quality gate failed" in captured.err


def test_gate_checks_several_thresholds_at_once(capsys):
    code = main(
        [
            "gate",
            "--split",
            "dev",
            "--seeds",
            "2",
            "--fault-rate",
            "0.0",
            "0.1",
            "--min-success",
            "1.0",
            "0.5",
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.count("PASS") == 2


def test_bench_writes_results(tmp_path, capsys):
    code = main(["bench", "--split", "dev", "--seeds", "1", "--out", str(tmp_path), "--no-timing"])
    assert code == 0
    assert (tmp_path / "benchmark.md").exists()
    assert "runs over" in capsys.readouterr().out


def test_graph_prints_the_mermaid_diagram(capsys):
    assert main(["graph"]) == 0
    out = capsys.readouterr().out
    assert "mermaid" in out
    assert "Planner" in out
    assert "Judge" in out
    assert "guardrails:" in out


def test_the_parser_requires_a_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_colour_is_on_by_default_and_can_be_disabled(capsys):
    main(["migrate", "job-01"])
    coloured = capsys.readouterr().out
    main(["--no-colour", "migrate", "job-01"])
    plain = capsys.readouterr().out
    assert "\033[" in coloured
    assert "\033[" not in plain
