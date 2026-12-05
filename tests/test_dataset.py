"""The data. If the fixture and the ground truth disagree, nothing else matters."""

from __future__ import annotations

import json

import pytest

from agentpipe.dataset import load_dataset
from agentpipe.ops import apply_plan, parse_plan
from agentpipe.schema import validate


def test_the_dataset_loads(dataset):
    assert len(dataset.legacy) == 20
    assert len(dataset.expected) == 20
    assert len(dataset.jobs) == 24


def test_dev_and_test_partition_the_jobs(dataset):
    dev = dataset.split("dev")
    test = dataset.split("test")
    assert len(dev) + len(test) == len(dataset.jobs)
    assert not {job.id for job in dev} & {job.id for job in test}
    assert len(dev) == 8
    assert len(test) == 16


def test_split_all_returns_everything(dataset):
    assert dataset.split("all") == dataset.jobs


def test_an_unknown_split_is_refused(dataset):
    with pytest.raises(ValueError, match="unknown split"):
        dataset.split("train")


def test_a_missing_data_directory_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_dataset"):
        load_dataset(tmp_path / "nope")


def test_every_job_references_known_services(dataset):
    for job in dataset.jobs:
        for service in job.services:
            assert service in dataset.legacy, f"{job.id} -> {service}"


def test_jobs_have_between_three_and_five_services(dataset):
    for job in dataset.jobs:
        assert 3 <= len(job.services) <= 5


def test_job_ids_are_unique(dataset):
    assert len({job.id for job in dataset.jobs}) == len(dataset.jobs)


def test_every_recorded_plan_reproduces_the_expected_config(dataset):
    """The fixture is correct. Every failure the benchmark sees is injected."""
    with open(dataset.scripts_path, encoding="utf-8") as handle:
        scripts = json.load(handle)
    for service, replies in scripts.items():
        migrated = apply_plan(dataset.legacy[service], parse_plan(replies[0]))
        assert migrated == dataset.expected[service], service


def test_every_recorded_plan_passes_the_schema(dataset):
    with open(dataset.scripts_path, encoding="utf-8") as handle:
        scripts = json.load(handle)
    for service, replies in scripts.items():
        validate(apply_plan(dataset.legacy[service], parse_plan(replies[0])))


def test_the_fleet_is_heterogeneous(dataset):
    """A single hard-coded op list must not be able to migrate every service.

    If every legacy config had the same shape the Planner would have nothing to
    split and the benchmark would be measuring one case 20 times.
    """
    shapes = {tuple(sorted(config)) for config in dataset.legacy.values()}
    assert len(shapes) >= 8


def test_plans_differ_between_services(dataset):
    with open(dataset.scripts_path, encoding="utf-8") as handle:
        scripts = json.load(handle)
    assert len({replies[0] for replies in scripts.values()}) == len(scripts)


def test_legacy_and_expected_cover_the_same_services(dataset):
    assert set(dataset.legacy) == set(dataset.expected)


def test_every_service_appears_in_at_least_one_job(dataset):
    used = {service for job in dataset.jobs for service in job.services}
    assert used == set(dataset.legacy)
