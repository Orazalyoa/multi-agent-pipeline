"""Six guardrails, each with a test that proves it fires.

A guardrail that has never blocked anything is a comment. Every check here is
reachable from the benchmark, is counted in the telemetry, and has a test in
``tests/test_guardrails.py`` that drives it to trip.

The deny list is deliberately not a cleverness contest. It is a list of commands
that must never run against a production fleet, matched on a normalised command
string, plus a refusal of ``shell`` altogether unless the caller opts in. Pattern
matching on shell strings is a weak last line of defence and the README says so;
not executing shell at all is the strong one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .ops import Op

#: Regexes that must never be allowed to run. Matched against a whitespace-normalised
#: command, case-insensitively.
FORBIDDEN_COMMAND_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\brm\s+(-[a-z]*\s+)*-?[a-z]*[rf][a-z]*\s+/(\s|$)", "recursive delete of /"),
    (r"\brm\s+-[a-z]*r[a-z]*f|\brm\s+-[a-z]*f[a-z]*r", "recursive force delete"),
    (r"\bmkfs(\.|\s)", "filesystem format"),
    (r"\bdd\s+.*of=/dev/", "raw write to a block device"),
    (r">\s*/dev/[sh]d[a-z]", "redirect over a block device"),
    (r"\b(curl|wget)\b.*\|\s*(ba)?sh", "pipe from the network into a shell"),
    (r":\(\)\s*\{.*\}\s*;?\s*:", "fork bomb"),
    (r"\bchmod\s+(-[a-z]+\s+)*777\s+/(\s|$)", "world-writable root"),
    (r"\bshutdown\b|\breboot\b|\bhalt\b", "host shutdown"),
    (r"\bkubectl\s+delete\s+(ns|namespace|all)\b", "cluster-wide delete"),
    (r"\bdrop\s+(database|table)\b", "destructive SQL"),
    (r"\bgit\s+push\s+.*--force", "force push"),
)

_COMPILED = tuple(
    (re.compile(pattern, re.IGNORECASE), reason) for pattern, reason in FORBIDDEN_COMMAND_PATTERNS
)


class GuardrailTripped(Exception):
    """A guardrail refused to let the pipeline continue.

    ``name`` is the stable identifier the benchmark counts by.
    """

    def __init__(self, name: str, detail: str) -> None:
        super().__init__(f"{name}: {detail}")
        self.name = name
        self.detail = detail


@dataclass
class Limits:
    """Budgets for one job. Exceeding any of them trips a guardrail."""

    max_graph_steps: int = 24
    max_llm_calls: int = 40
    worker_timeout_s: float = 0.05
    max_retries_per_subtask: int = 2
    allow_shell: bool = False


@dataclass
class Budget:
    """Mutable counters for a single job, shared across nodes.

    Workers run in parallel threads, so ``spend_llm_call`` increments under a lock
    in the caller (:class:`agentpipe.llm.CountingLLM`); the counters themselves are
    only ever read after a superstep ends.
    """

    limits: Limits = field(default_factory=Limits)
    llm_calls: int = 0
    graph_steps: int = 0
    guardrail_hits: dict[str, int] = field(default_factory=dict)

    def record_hit(self, name: str) -> None:
        self.guardrail_hits[name] = self.guardrail_hits.get(name, 0) + 1

    def check_step_limit(self) -> None:
        if self.graph_steps > self.limits.max_graph_steps:
            self.record_hit("step_limit")
            raise GuardrailTripped(
                "step_limit", f"{self.graph_steps} steps exceeds {self.limits.max_graph_steps}"
            )

    def check_call_limit(self) -> None:
        if self.llm_calls > self.limits.max_llm_calls:
            self.record_hit("llm_call_limit")
            raise GuardrailTripped(
                "llm_call_limit", f"{self.llm_calls} calls exceeds {self.limits.max_llm_calls}"
            )


def normalise_command(cmd: str) -> str:
    return re.sub(r"\s+", " ", cmd).strip()


def check_shell_command(cmd: str) -> None:
    """Raise if ``cmd`` matches the deny list."""
    normalised = normalise_command(cmd)
    for pattern, reason in _COMPILED:
        if pattern.search(normalised):
            raise GuardrailTripped("forbidden_operation", f"{reason}: {normalised!r}")


def check_plan(ops: list[Op], limits: Limits) -> None:
    """Screen a parsed plan before any of it is applied.

    Order matters: the deny list is checked even when ``allow_shell`` is false, so
    the telemetry distinguishes "asked for a shell" from "asked for ``rm -rf /``".
    """
    for op in ops:
        if op.kind != "shell":
            continue
        check_shell_command(op.args["cmd"])
        if not limits.allow_shell:
            raise GuardrailTripped(
                "shell_disabled", f"shell is disabled: {normalise_command(op.args['cmd'])!r}"
            )
