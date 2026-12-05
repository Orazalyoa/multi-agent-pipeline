"""The migration DSL: the only thing a Worker is allowed to ask for.

A Worker never writes a config directly. It asks the model for a *plan* -- a JSON
array of operations -- and the plan is then parsed, validated and applied by code
in this module. That split is what makes the pipeline auditable: every change to
a config is one of five named operations against a dotted path, and a plan can be
rejected before a single byte is written.

``shell`` exists on purpose. A migration tool that cannot run a command is not a
realistic migration tool, and a forbidden-operation guardrail you cannot trigger
is not a guardrail. See :mod:`agentpipe.guardrails`.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

#: Operations the DSL understands, mapped to the keys each one requires.
OP_SPECS: dict[str, tuple[str, ...]] = {
    "set": ("path", "value"),
    "move": ("from", "to"),
    "delete": ("path",),
    "coerce": ("path", "to"),
    "shell": ("cmd",),
}

COERCE_TARGETS = ("int", "str", "bool")

MAX_PLAN_LENGTH = 40
MAX_PATH_DEPTH = 6


class InvalidPlan(Exception):
    """The model's output is not a plan this DSL can execute."""


class OpFailed(Exception):
    """A well-formed operation could not be applied to this config."""


@dataclass(frozen=True)
class Op:
    kind: str
    args: dict[str, Any]

    def describe(self) -> str:
        if self.kind == "move":
            return f"move {self.args['from']} -> {self.args['to']}"
        if self.kind == "set":
            return f"set {self.args['path']} = {self.args['value']!r}"
        if self.kind == "delete":
            return f"delete {self.args['path']}"
        if self.kind == "coerce":
            return f"coerce {self.args['path']} to {self.args['to']}"
        return f"shell {self.args['cmd']!r}"


def _check_path(path: Any, field: str) -> str:
    if not isinstance(path, str) or not path:
        raise InvalidPlan(f"{field!r} must be a non-empty string, got {path!r}")
    segments = path.split(".")
    if len(segments) > MAX_PATH_DEPTH:
        raise InvalidPlan(f"{field!r} is deeper than {MAX_PATH_DEPTH} segments: {path!r}")
    if any(not segment for segment in segments):
        raise InvalidPlan(f"{field!r} has an empty path segment: {path!r}")
    return path


def parse_plan(text: str) -> list[Op]:
    """Parse the model's raw text into operations, or raise :class:`InvalidPlan`.

    Tolerant of a ```json fence, because models emit them; intolerant of anything
    else, because a plan that needs guessing is a plan that should be retried.
    """
    if not isinstance(text, str):
        raise InvalidPlan(f"expected text, got {type(text).__name__}")
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        body = lines[1:-1] if len(lines) > 2 and lines[-1].strip() == "```" else lines[1:]
        stripped = "\n".join(body).strip()
    if not stripped:
        raise InvalidPlan("empty plan")

    try:
        raw = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise InvalidPlan(f"plan is not valid JSON: {exc.msg}") from exc

    if not isinstance(raw, list):
        raise InvalidPlan(f"plan must be a JSON array, got {type(raw).__name__}")
    if len(raw) > MAX_PLAN_LENGTH:
        raise InvalidPlan(f"plan has {len(raw)} operations, limit is {MAX_PLAN_LENGTH}")

    ops: list[Op] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise InvalidPlan(f"operation {index} must be an object, got {type(entry).__name__}")
        kind = entry.get("op")
        if kind not in OP_SPECS:
            raise InvalidPlan(f"operation {index} has unknown op {kind!r}")
        args = {key: value for key, value in entry.items() if key != "op"}
        for required in OP_SPECS[kind]:
            if required not in args:
                raise InvalidPlan(f"operation {index} ({kind}) is missing {required!r}")
        unexpected = set(args) - set(OP_SPECS[kind])
        if unexpected:
            raise InvalidPlan(
                f"operation {index} ({kind}) has unexpected keys {sorted(unexpected)}"
            )
        if kind in ("set", "delete", "coerce"):
            _check_path(args["path"], "path")
        if kind == "move":
            _check_path(args["from"], "from")
            _check_path(args["to"], "to")
        if kind == "coerce" and args["to"] not in COERCE_TARGETS:
            raise InvalidPlan(f"operation {index} cannot coerce to {args['to']!r}")
        ops.append(Op(kind=kind, args=args))
    return ops


def _pop_path(config: dict[str, Any], path: str) -> Any:
    segments = path.split(".")
    node = config
    for segment in segments[:-1]:
        if not isinstance(node, dict) or segment not in node:
            raise OpFailed(f"no such path: {path}")
        node = node[segment]
    if not isinstance(node, dict) or segments[-1] not in node:
        raise OpFailed(f"no such path: {path}")
    return node.pop(segments[-1])


def _set_path(config: dict[str, Any], path: str, value: Any) -> None:
    segments = path.split(".")
    node = config
    for segment in segments[:-1]:
        existing = node.get(segment)
        if existing is None:
            existing = {}
            node[segment] = existing
        elif not isinstance(existing, dict):
            raise OpFailed(f"cannot descend into non-mapping at {segment!r} while setting {path}")
        node = existing
    node[segments[-1]] = value


def _coerce(value: Any, target: str, path: str) -> Any:
    if target == "int":
        if isinstance(value, bool):
            raise OpFailed(f"refusing to coerce bool at {path} to int")
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            digits = value.strip().rstrip("sm")  # "30s", "500m" -> "30", "500"
            try:
                return int(digits)
            except ValueError:
                raise OpFailed(f"cannot coerce {value!r} at {path} to int") from None
        raise OpFailed(f"cannot coerce {type(value).__name__} at {path} to int")
    if target == "str":
        if isinstance(value, (dict, list)):
            raise OpFailed(f"cannot coerce {type(value).__name__} at {path} to str")
        return str(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false", "yes", "no"):
        return value.lower() in ("true", "yes")
    raise OpFailed(f"cannot coerce {value!r} at {path} to bool")


def apply_plan(config: dict[str, Any], ops: list[Op]) -> dict[str, Any]:
    """Apply ``ops`` to a deep copy of ``config`` and return the result.

    The input is never mutated: a failed plan must leave the original config
    untouched so the Worker can be retried from a clean slate.
    """
    working = copy.deepcopy(config)
    for index, op in enumerate(ops):
        try:
            _apply_one(working, op)
        except OpFailed as exc:
            raise OpFailed(f"operation {index} ({op.describe()}) failed: {exc}") from exc
    return working


def _apply_one(working: dict[str, Any], op: Op) -> None:
    if op.kind == "set":
        _set_path(working, op.args["path"], op.args["value"])
    elif op.kind == "delete":
        _pop_path(working, op.args["path"])
    elif op.kind == "move":
        value = _pop_path(working, op.args["from"])
        _set_path(working, op.args["to"], value)
    elif op.kind == "coerce":
        path = op.args["path"]
        value = _pop_path(working, path)
        _set_path(working, path, _coerce(value, op.args["to"], path))
    else:  # shell
        # Reached only when a guardrail allowed it; executing it is out of scope
        # for this benchmark, so it is recorded and skipped.
        raise OpFailed("shell operations are not executed by this tool")
