"""The target config schema, and a validator strict enough to fail a bad migration.

A subtask is "done" only when the migrated config satisfies this schema *and*
matches the expected output byte for byte. The schema check is the cheap gate the
Judge runs first; the equality check is the ground truth the benchmark scores on.
"""

from __future__ import annotations

from typing import Any

TARGET_API_VERSION = "v2"

#: ``path -> accepted python types``. Every one of these must be present.
REQUIRED_FIELDS: dict[str, tuple[type, ...]] = {
    "apiVersion": (str,),
    "metadata.name": (str,),
    "spec.scaling.replicas": (int,),
    "spec.resources.cpu": (str,),
    "spec.resources.memory": (str,),
    "spec.network.port": (int,),
    "spec.resilience.max_retries": (int,),
    "spec.resilience.timeout_seconds": (int,),
}

#: Keys that only existed in the v1 schema. Leaving one behind is a failed migration.
LEGACY_KEYS = (
    "version",
    "replicas",
    "cpu",
    "mem",
    "memory",
    "port",
    "healthcheck",
    "health_check",
    "env",
    "retries",
    "retry_count",
    "timeout",
    "timeout_s",
    "owner_email",
    "deprecated_flag",
)


class SchemaError(Exception):
    """The migrated config does not satisfy the v2 schema."""


def get_path(config: Any, path: str) -> Any:
    """Read a dotted path, raising :class:`KeyError` when any segment is missing."""
    node = config
    for segment in path.split("."):
        if not isinstance(node, dict) or segment not in node:
            raise KeyError(path)
        node = node[segment]
    return node


def has_path(config: Any, path: str) -> bool:
    try:
        get_path(config, path)
    except KeyError:
        return False
    return True


def validate(config: Any) -> None:
    """Raise :class:`SchemaError` unless ``config`` is a valid v2 service config."""
    if not isinstance(config, dict):
        raise SchemaError(f"top level must be a mapping, got {type(config).__name__}")

    for path, types in REQUIRED_FIELDS.items():
        try:
            value = get_path(config, path)
        except KeyError:
            raise SchemaError(f"missing required field {path!r}") from None
        # bool is a subclass of int; an int field must not be True/False.
        if isinstance(value, bool) and bool not in types:
            raise SchemaError(f"{path!r} must be {types[0].__name__}, got bool")
        if not isinstance(value, types):
            names = " or ".join(t.__name__ for t in types)
            raise SchemaError(f"{path!r} must be {names}, got {type(value).__name__}")

    if config["apiVersion"] != TARGET_API_VERSION:
        raise SchemaError(
            f"apiVersion must be {TARGET_API_VERSION!r}, got {config['apiVersion']!r}"
        )

    for key in LEGACY_KEYS:
        if key in config:
            raise SchemaError(f"legacy top-level key {key!r} was not migrated")

    if get_path(config, "spec.scaling.replicas") < 1:
        raise SchemaError("spec.scaling.replicas must be >= 1")
    port = get_path(config, "spec.network.port")
    if not (1 <= port <= 65535):
        raise SchemaError(f"spec.network.port out of range: {port}")
    if get_path(config, "spec.resilience.timeout_seconds") <= 0:
        raise SchemaError("spec.resilience.timeout_seconds must be positive")
    if get_path(config, "spec.resilience.max_retries") < 0:
        raise SchemaError("spec.resilience.max_retries must be >= 0")
