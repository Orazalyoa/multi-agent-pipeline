"""Shared fixtures. Everything here is scripted: no network, no key, no model."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agentpipe.dataset import load_dataset
from agentpipe.guardrails import Budget, Limits
from agentpipe.llm import ScriptedLLM
from agentpipe.nodes import PipelineConfig, Runtime
from agentpipe.runner import build_subtasks


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def scripts(dataset):
    with open(dataset.scripts_path, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def pool():
    with ThreadPoolExecutor(max_workers=6) as executor:
        yield executor


@pytest.fixture
def first_job(dataset):
    return dataset.split("test")[0]


@pytest.fixture
def subtask(dataset, first_job):
    return build_subtasks(first_job, dataset)[0]


@pytest.fixture
def make_runtime(dataset, pool):
    """Build a Runtime around any LLM, for driving a single Worker attempt."""

    def factory(llm, *, limits: Limits | None = None, config: PipelineConfig | None = None):
        return Runtime(
            llm=llm,
            budget=Budget(limits=limits or Limits()),
            config=config or PipelineConfig(),
            executor=pool,
            expected=dataset.expected,
        )

    return factory


@pytest.fixture
def good_llm(dataset):
    return ScriptedLLM.from_file(str(dataset.scripts_path))
