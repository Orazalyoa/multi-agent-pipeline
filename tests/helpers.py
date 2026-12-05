"""Test doubles. No network, no key, no model anywhere in the suite."""

from __future__ import annotations

import time

from agentpipe.llm import LLMRequest, LLMResponse


class FixedLLM:
    """Answers the same text for every request, and counts the calls."""

    name = "fixed"

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=self.text, latency_s=0.0, backend=self.name)


class SlowLLM:
    """Takes longer than the worker timeout, so the timeout guardrail can be driven."""

    name = "slow"

    def __init__(self, delay: float) -> None:
        self.delay = delay

    def complete(self, request: LLMRequest) -> LLMResponse:
        time.sleep(self.delay)
        return LLMResponse(text="[]", latency_s=self.delay, backend=self.name)


class SequenceLLM:
    """Answers ``texts[attempt]``, so a retry can be given a different answer."""

    name = "sequence"

    def __init__(self, *texts: str) -> None:
        self.texts = texts
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        index = min(request.attempt, len(self.texts) - 1)
        return LLMResponse(text=self.texts[index], latency_s=0.0, backend=self.name)


class ExplodingLLM:
    """Raises, to prove an unexpected backend error is not silently swallowed."""

    name = "exploding"

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise RuntimeError("backend exploded")
