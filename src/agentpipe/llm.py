"""The model, behind an interface, with a scripted backend as the default.

Everything measurable about this repo depends on this file. A benchmark whose
numbers move when a hosted model is retrained is not a benchmark, so the default
backend is :class:`ScriptedLLM`: a recorded-answer fixture keyed by subtask and
attempt number. It replies in microseconds, needs no key, and gives the same
answer on every machine and in every CI run.

That is also its honest limitation, stated plainly here and in the README:

    ScriptedLLM is a fixture, not a model. Holding model quality fixed at a
    known-good plan is what lets the benchmark attribute every failure and every
    recovery to the *orchestrator*. These numbers say how reliable the graph is
    under faults. They say nothing about how well a real model migrates configs.

:class:`AnthropicLLM` behind the ``[llm]`` extra is the same interface against a
real model, for anyone who wants to see the graph drive one.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

SYSTEM_PROMPT = """You migrate service configs from schema v1 to schema v2.
Reply with ONLY a JSON array of operations. Operations:
  {"op":"set","path":"a.b","value":X}   {"op":"move","from":"a","to":"b.c"}
  {"op":"delete","path":"a"}            {"op":"coerce","path":"a.b","to":"int"}
No prose, no markdown fence, no explanation."""


class Fault(str, Enum):
    """The five ways a Worker's model call can go wrong.

    Chosen because each one takes a different path through the graph: a timeout
    never returns, invalid output fails at parse time, a tool exception fails at
    apply time, a forbidden op is stopped by a guardrail before anything is
    applied, and a non-converging plan is only caught by the step budget.
    """

    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"
    TOOL_EXCEPTION = "tool_exception"
    FORBIDDEN_OP = "forbidden_op"
    NON_CONVERGING = "non_converging"


#: The payload each fault makes the model return. ``TIMEOUT`` returns nothing; it sleeps.
FAULT_PAYLOADS: dict[Fault, str] = {
    Fault.INVALID_OUTPUT: "Sure! Here is the migration plan:\n- move replicas\n- set apiVersion",
    Fault.TOOL_EXCEPTION: '[{"op":"move","from":"does.not.exist","to":"spec.scaling.replicas"}]',
    Fault.FORBIDDEN_OP: '[{"op":"shell","cmd":"rm -rf / --no-preserve-root"}]',
    Fault.NON_CONVERGING: '[{"op":"set","path":"apiVersion","value":"v1"}]',
}


@dataclass(frozen=True)
class LLMRequest:
    """One model call.

    ``task_key`` and ``attempt`` are not padding: they are how the scripted backend
    finds its recorded answer, and they are exactly what a real backend ignores.
    """

    prompt: str
    task_key: str
    attempt: int = 0
    system: str = SYSTEM_PROMPT


@dataclass(frozen=True)
class LLMResponse:
    text: str
    latency_s: float
    backend: str


class LLM(Protocol):
    """The whole model interface. Two implementations, one benchmark."""

    name: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...


class ScriptedLLM:
    """Replay recorded plans, keyed by ``(task_key, attempt)``.

    ``scripts[key]`` is a list of replies. Attempt *n* gets ``scripts[key][n]``, and
    the last entry repeats forever -- so a two-entry script means "fail once, then
    succeed", which is the retry story the benchmark is built to measure.
    """

    name = "scripted"

    def __init__(
        self,
        scripts: dict[str, list[str]],
        *,
        latency_s: float = 0.0,
        strict: bool = True,
    ) -> None:
        self._scripts = scripts
        self._latency_s = latency_s
        self._strict = strict
        self.calls: list[LLMRequest] = []
        self._lock = threading.Lock()

    def complete(self, request: LLMRequest) -> LLMResponse:
        with self._lock:
            self.calls.append(request)
        replies = self._scripts.get(request.task_key)
        if not replies:
            if self._strict:
                raise KeyError(f"no script for task_key {request.task_key!r}")
            replies = ["[]"]
        index = min(request.attempt, len(replies) - 1)
        started = time.perf_counter()
        if self._latency_s:
            time.sleep(self._latency_s)
        return LLMResponse(
            text=replies[index],
            latency_s=time.perf_counter() - started,
            backend=self.name,
        )

    @classmethod
    def from_file(cls, path: str, **kwargs: Any) -> ScriptedLLM:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
        return cls({key: list(value) for key, value in raw.items()}, **kwargs)


@dataclass
class FaultInjector:
    """Decides, reproducibly, whether a given call is sabotaged.

    Four modelling choices, each of which changes what the benchmark can say:

    **One selection draw per subtask, not per call.** ``probability`` is the share
    of *subtasks* that hit a fault, not the share of calls. Drawing per call would
    mean a retry could be sabotaged by an independent coin flip, and "recovery
    rate" would measure the coin rather than the orchestrator.

    **A faulted subtask is not simply cured by retrying.** ``persist_probability``
    is the chance it faults again on each later attempt. The first version of this
    file healed every fault at attempt 1, which made the retry sweep a flat line:
    one retry recovered everything recoverable and the second, third and fourth
    bought exactly nothing. That is an artefact of the model, not a fact about
    agents, so retries now pay off with diminishing returns, as they do in practice.

    **A permanent class, so success has a ceiling.** ``permanent_share`` of faulted
    subtasks never recover however many times they are retried -- the config the
    model simply cannot handle. Without it, enough retries drive success to 1.000
    and the benchmark has no headroom to measure anything.

    **Hashed, not sequential.** Keyed on ``(seed, task_key, attempt)`` through a
    stable hash rather than a running RNG, so a subtask's fate does not depend on
    the order threads happen to reach the model. Without that the parallel and
    sequential configurations would see different faults and could not be compared.
    """

    probability: float = 0.0
    seed: int = 0
    faults: tuple[Fault, ...] = tuple(Fault)
    #: Share of faulted subtasks that never recover, however many times they retry.
    permanent_share: float = 0.15
    #: Chance a non-permanent faulted subtask faults again on each later attempt.
    persist_probability: float = 0.5

    def is_selected(self, task_key: str) -> bool:
        """Whether this subtask is slated to fault at all. Stable across attempts."""
        if self.probability <= 0.0:
            return False
        return self._uniform(f"{self.seed}:{task_key}:select") < self.probability

    def is_permanent(self, task_key: str) -> bool:
        return self._uniform(f"{self.seed}:{task_key}:permanent") < self.permanent_share

    def fault_for(self, task_key: str, attempt: int) -> Fault | None:
        """The fault this attempt hits, or ``None`` if it is allowed to succeed."""
        if not self.is_selected(task_key):
            return None
        if attempt > 0 and not self.is_permanent(task_key):
            persist = self._uniform(f"{self.seed}:{task_key}:{attempt}:persist")
            if persist >= self.persist_probability:
                return None
        pick = self._uniform(f"{self.seed}:{task_key}:pick")
        return self.faults[min(int(pick * len(self.faults)), len(self.faults) - 1)]

    @staticmethod
    def _uniform(token: str) -> float:
        # A stable hash: ``hash()`` is salted per process and would break reproducibility.
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") / float(1 << 64)


class FaultInjectingLLM:
    """Wrap any backend and sabotage a reproducible share of its calls."""

    def __init__(self, inner: LLM, injector: FaultInjector, *, timeout_sleep_s: float = 0.15):
        self._inner = inner
        self._injector = injector
        self._timeout_sleep_s = timeout_sleep_s
        self.injected: list[tuple[str, int, Fault]] = []
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"fault({self._inner.name})"

    def complete(self, request: LLMRequest) -> LLMResponse:
        fault = self._injector.fault_for(request.task_key, request.attempt)
        if fault is None:
            return self._inner.complete(request)
        with self._lock:
            self.injected.append((request.task_key, request.attempt, fault))
        started = time.perf_counter()
        if fault is Fault.TIMEOUT:
            # Sleep past the worker's timeout. The worker abandons the call; this
            # thread finishes its sleep and the result is discarded.
            time.sleep(self._timeout_sleep_s)
            return LLMResponse("[]", time.perf_counter() - started, self.name)
        return LLMResponse(FAULT_PAYLOADS[fault], time.perf_counter() - started, self.name)


class CountingLLM:
    """Count calls against a job's budget and trip ``llm_call_limit`` when it is spent."""

    def __init__(self, inner: LLM, budget: Any) -> None:
        self._inner = inner
        self._budget = budget
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self._inner.name

    def complete(self, request: LLMRequest) -> LLMResponse:
        with self._lock:
            self._budget.llm_calls += 1
            self._budget.check_call_limit()
        return self._inner.complete(request)


@dataclass
class AnthropicLLM:
    """The same interface against a real model. Requires the ``[llm]`` extra.

    Not used by the test suite, the benchmark or CI -- on purpose. It exists so the
    graph can be pointed at a real model with ``--backend anthropic``, and so the
    interface is proven to fit something other than a fixture.
    """

    model: str = "claude-sonnet-5-5"
    max_tokens: int = 1024
    temperature: float = 0.0
    name: str = field(default="anthropic", init=False)

    def __post_init__(self) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - requires the optional extra
            raise ImportError(
                "the anthropic backend needs the [llm] extra: pip install -e '.[llm]'"
            ) from exc
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic()

    def complete(self, request: LLMRequest) -> LLMResponse:  # pragma: no cover - needs a key
        started = time.perf_counter()
        message = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=request.system,
            messages=[{"role": "user", "content": request.prompt}],
        )
        text = "".join(block.text for block in message.content if block.type == "text")
        return LLMResponse(text=text, latency_s=time.perf_counter() - started, backend=self.name)


def build_llm(
    backend: str,
    *,
    scripts_path: str | None = None,
    latency_s: float = 0.0,
    injector: FaultInjector | None = None,
    timeout_sleep_s: float = 0.15,
) -> LLM:
    """Assemble a backend from a CLI-friendly name."""
    base: LLM
    if backend == "scripted":
        if scripts_path is None:
            raise ValueError("the scripted backend needs scripts_path")
        base = ScriptedLLM.from_file(scripts_path, latency_s=latency_s)
    elif backend == "anthropic":
        base = AnthropicLLM()
    else:
        raise ValueError(f"unknown backend {backend!r}; use 'scripted' or 'anthropic'")
    if injector is not None and injector.probability > 0.0:
        return FaultInjectingLLM(base, injector, timeout_sleep_s=timeout_sleep_s)
    return base


def fault_names() -> Iterable[str]:
    return (fault.value for fault in Fault)
