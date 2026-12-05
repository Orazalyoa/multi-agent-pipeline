"""The v2 schema. The Judge's only source of truth, so it has to be strict."""

from __future__ import annotations

import copy

import pytest

from agentpipe.schema import (
    LEGACY_KEYS,
    REQUIRED_FIELDS,
    SchemaError,
    get_path,
    has_path,
    validate,
)

VALID = {
    "apiVersion": "v2",
    "metadata": {"name": "checkout-api"},
    "spec": {
        "scaling": {"replicas": 3},
        "resources": {"cpu": "500m", "memory": "512Mi"},
        "network": {"port": 8080, "health_path": "/healthz"},
        "resilience": {"max_retries": 3, "timeout_seconds": 30},
    },
}


def test_a_valid_config_passes():
    validate(VALID)


def test_optional_fields_may_be_absent():
    config = copy.deepcopy(VALID)
    del config["spec"]["network"]["health_path"]
    validate(config)


@pytest.mark.parametrize("path", sorted(REQUIRED_FIELDS))
def test_every_required_field_is_actually_required(path):
    config = copy.deepcopy(VALID)
    segments = path.split(".")
    node = config
    for segment in segments[:-1]:
        node = node[segment]
    del node[segments[-1]]
    with pytest.raises(SchemaError, match="missing required field"):
        validate(config)


@pytest.mark.parametrize("key", LEGACY_KEYS)
def test_any_surviving_legacy_key_is_a_failure(key):
    config = copy.deepcopy(VALID)
    config[key] = "left behind"
    with pytest.raises(SchemaError, match="legacy top-level key"):
        validate(config)


def test_wrong_api_version_is_rejected():
    config = copy.deepcopy(VALID)
    config["apiVersion"] = "v1"
    with pytest.raises(SchemaError, match="apiVersion"):
        validate(config)


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("replicas", 0, "replicas must be"),
        ("replicas", "3", "must be int"),
        ("replicas", True, "must be int"),
    ],
)
def test_replicas_is_validated(path, value, match):
    config = copy.deepcopy(VALID)
    config["spec"]["scaling"]["replicas"] = value
    with pytest.raises(SchemaError, match=match):
        validate(config)


@pytest.mark.parametrize("port", [0, 70000, -1])
def test_port_range_is_validated(port):
    config = copy.deepcopy(VALID)
    config["spec"]["network"]["port"] = port
    with pytest.raises(SchemaError, match="out of range"):
        validate(config)


def test_timeout_must_be_positive():
    config = copy.deepcopy(VALID)
    config["spec"]["resilience"]["timeout_seconds"] = 0
    with pytest.raises(SchemaError, match="timeout_seconds"):
        validate(config)


def test_retries_must_not_be_negative():
    config = copy.deepcopy(VALID)
    config["spec"]["resilience"]["max_retries"] = -1
    with pytest.raises(SchemaError, match="max_retries"):
        validate(config)


def test_cpu_must_be_a_string():
    config = copy.deepcopy(VALID)
    config["spec"]["resources"]["cpu"] = 500
    with pytest.raises(SchemaError, match="must be str"):
        validate(config)


@pytest.mark.parametrize("value", ["a string", 42, None, [1, 2]])
def test_top_level_must_be_a_mapping(value):
    with pytest.raises(SchemaError, match="top level"):
        validate(value)


def test_get_path_reads_nested_values():
    assert get_path(VALID, "spec.resources.cpu") == "500m"


def test_get_path_raises_on_a_missing_segment():
    with pytest.raises(KeyError):
        get_path(VALID, "spec.nope.cpu")


def test_get_path_raises_when_descending_into_a_scalar():
    with pytest.raises(KeyError):
        get_path(VALID, "apiVersion.major")


def test_has_path():
    assert has_path(VALID, "metadata.name")
    assert not has_path(VALID, "metadata.owner")


def test_every_expected_config_in_the_dataset_is_valid(dataset):
    """The ground truth must satisfy the schema the Judge enforces."""
    for service, config in dataset.expected.items():
        validate(config), service


def test_no_legacy_config_in_the_dataset_is_already_valid(dataset):
    """If a legacy config passed, that service would need no migration."""
    for config in dataset.legacy.values():
        with pytest.raises(SchemaError):
            validate(config)
