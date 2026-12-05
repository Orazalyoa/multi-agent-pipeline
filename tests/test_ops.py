"""The DSL: what it accepts, what it refuses, and what it does to a config."""

from __future__ import annotations

import json

import pytest

from agentpipe.ops import (
    MAX_PATH_DEPTH,
    MAX_PLAN_LENGTH,
    InvalidPlan,
    Op,
    OpFailed,
    apply_plan,
    parse_plan,
)


def test_parses_a_plain_json_array():
    ops = parse_plan('[{"op":"set","path":"a","value":1}]')
    assert ops == [Op("set", {"path": "a", "value": 1})]


def test_tolerates_a_json_fence():
    ops = parse_plan('```json\n[{"op":"delete","path":"a"}]\n```')
    assert ops == [Op("delete", {"path": "a"})]


def test_tolerates_a_bare_fence():
    assert parse_plan("```\n[]\n```") == []


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "not json at all",
        "- move replicas\n- set apiVersion",
        '{"op":"set"}',
        '"a string"',
        "42",
        "[1, 2, 3]",
        '[{"op":"teleport","path":"a"}]',
        '[{"op":"set","path":"a"}]',
        '[{"op":"move","from":"a"}]',
        '[{"op":"set","path":"a","value":1,"extra":2}]',
        '[{"op":"coerce","path":"a","to":"complex"}]',
        '[{"op":"set","path":"","value":1}]',
        '[{"op":"set","path":"a..b","value":1}]',
        '[{"op":"set","path":5,"value":1}]',
    ],
)
def test_malformed_plans_are_refused(text):
    with pytest.raises(InvalidPlan):
        parse_plan(text)


def test_non_string_input_is_refused():
    with pytest.raises(InvalidPlan):
        parse_plan(None)  # type: ignore[arg-type]


def test_plan_length_is_capped():
    text = json.dumps([{"op": "delete", "path": "a"}] * (MAX_PLAN_LENGTH + 1))
    with pytest.raises(InvalidPlan, match="limit"):
        parse_plan(text)


def test_path_depth_is_capped():
    deep = ".".join("abcdefgh"[: MAX_PATH_DEPTH + 1])
    with pytest.raises(InvalidPlan, match="deeper"):
        parse_plan(json.dumps([{"op": "set", "path": deep, "value": 1}]))


def test_set_creates_intermediate_mappings():
    assert apply_plan({}, parse_plan('[{"op":"set","path":"a.b.c","value":7}]')) == {
        "a": {"b": {"c": 7}}
    }


def test_move_relocates_a_scalar():
    out = apply_plan({"replicas": 3}, parse_plan('[{"op":"move","from":"replicas","to":"s.r"}]'))
    assert out == {"s": {"r": 3}}


def test_move_relocates_a_whole_subtree():
    out = apply_plan(
        {"env": {"A": "1", "B": "2"}}, parse_plan('[{"op":"move","from":"env","to":"spec.env"}]')
    )
    assert out == {"spec": {"env": {"A": "1", "B": "2"}}}


def test_delete_removes_a_key():
    assert apply_plan({"a": 1, "b": 2}, parse_plan('[{"op":"delete","path":"a"}]')) == {"b": 2}


def test_apply_never_mutates_the_input():
    original = {"replicas": 3, "env": {"A": "1"}}
    snapshot = json.dumps(original, sort_keys=True)
    apply_plan(original, parse_plan('[{"op":"move","from":"env","to":"spec.env"}]'))
    assert json.dumps(original, sort_keys=True) == snapshot


@pytest.mark.parametrize(
    ("value", "target", "expected"),
    [
        ("30", "int", 30),
        ("30s", "int", 30),
        ("500m", "int", 500),
        (7, "int", 7),
        (7, "str", "7"),
        (True, "bool", True),
        ("true", "bool", True),
        ("no", "bool", False),
    ],
)
def test_coerce_converts(value, target, expected):
    plan = json.dumps([{"op": "coerce", "path": "x", "to": target}])
    assert apply_plan({"x": value}, parse_plan(plan)) == {"x": expected}


@pytest.mark.parametrize(
    ("value", "target"),
    [
        ("abc", "int"),
        (True, "int"),
        ({"a": 1}, "int"),
        ({"a": 1}, "str"),
        ("maybe", "bool"),
        (3, "bool"),
    ],
)
def test_coerce_refuses_the_impossible(value, target):
    plan = json.dumps([{"op": "coerce", "path": "x", "to": target}])
    with pytest.raises(OpFailed):
        apply_plan({"x": value}, parse_plan(plan))


def test_moving_a_missing_path_fails_loudly():
    with pytest.raises(OpFailed, match="no such path"):
        apply_plan({}, parse_plan('[{"op":"move","from":"nope","to":"a"}]'))


def test_deleting_a_missing_path_fails_loudly():
    with pytest.raises(OpFailed, match="no such path"):
        apply_plan({"a": 1}, parse_plan('[{"op":"delete","path":"a.b"}]'))


def test_descending_into_a_scalar_fails():
    with pytest.raises(OpFailed, match="non-mapping"):
        apply_plan({"a": 1}, parse_plan('[{"op":"set","path":"a.b","value":2}]'))


def test_moving_through_a_scalar_fails():
    with pytest.raises(OpFailed, match="no such path"):
        apply_plan({"a": 1}, parse_plan('[{"op":"move","from":"a.b.c","to":"x"}]'))


def test_shell_is_never_executed_even_if_it_reaches_apply():
    """Defence in depth: the guardrail stops shell, and so does the executor."""
    with pytest.raises(OpFailed, match="not executed"):
        apply_plan({}, parse_plan('[{"op":"shell","cmd":"echo hi"}]'))


def test_failure_message_names_the_operation_index():
    plan = parse_plan('[{"op":"delete","path":"a"},{"op":"delete","path":"missing"}]')
    with pytest.raises(OpFailed, match=r"operation 1"):
        apply_plan({"a": 1}, plan)


@pytest.mark.parametrize(
    "op",
    [
        Op("move", {"from": "a", "to": "b"}),
        Op("set", {"path": "a", "value": 1}),
        Op("delete", {"path": "a"}),
        Op("coerce", {"path": "a", "to": "int"}),
        Op("shell", {"cmd": "ls"}),
    ],
)
def test_every_op_describes_itself(op):
    assert op.describe()
