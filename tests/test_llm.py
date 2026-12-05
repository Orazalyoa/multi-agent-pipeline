"""The backend layer: determinism, scripting, and reproducible sabotage."""

from __future__ import annotations

import pytest

from agentpipe.llm import (
    FAULT_PAYLOADS,
    Fault,
    FaultInjectingLLM,
    FaultInjector,
    LLMRequest,
    ScriptedLLM,
    build_llm,
    fault_names,
)


def request(key: str = "svc", attempt: int = 0) -> LLMRequest:
    return LLMRequest(prompt="migrate", task_key=key, attempt=attempt)


# --------------------------------------------------------------------------- #
# ScriptedLLM
# --------------------------------------------------------------------------- #


def test_scripted_backend_replays_by_attempt():
    llm = ScriptedLLM({"svc": ["first", "second", "third"]})
    assert llm.complete(request(attempt=0)).text == "first"
    assert llm.complete(request(attempt=1)).text == "second"
    assert llm.complete(request(attempt=2)).text == "third"


def test_the_last_scripted_reply_repeats_forever():
    llm = ScriptedLLM({"svc": ["bad", "good"]})
    assert llm.complete(request(attempt=5)).text == "good"


def test_scripted_backend_records_its_calls():
    llm = ScriptedLLM({"svc": ["x"]})
    llm.complete(request())
    llm.complete(request(attempt=1))
    assert [call.attempt for call in llm.calls] == [0, 1]


def test_unknown_task_key_is_an_error_in_strict_mode():
    with pytest.raises(KeyError):
        ScriptedLLM({"svc": ["x"]}).complete(request(key="other"))


def test_unknown_task_key_is_an_empty_plan_when_not_strict():
    assert ScriptedLLM({}, strict=False).complete(request()).text == "[]"


def test_scripted_backend_is_identical_across_instances(dataset):
    first = ScriptedLLM.from_file(str(dataset.scripts_path))
    second = ScriptedLLM.from_file(str(dataset.scripts_path))
    for service in sorted(dataset.legacy):
        assert first.complete(request(service)).text == second.complete(request(service)).text


def test_every_service_has_a_script(dataset):
    llm = ScriptedLLM.from_file(str(dataset.scripts_path))
    for service in dataset.legacy:
        assert llm.complete(request(service)).text


# --------------------------------------------------------------------------- #
# FaultInjector
# --------------------------------------------------------------------------- #


def test_zero_probability_never_faults():
    injector = FaultInjector(probability=0.0, seed=1)
    assert all(injector.fault_for(f"s{i}", 0) is None for i in range(200))


def test_probability_one_always_faults():
    injector = FaultInjector(probability=1.0, seed=1)
    assert all(injector.fault_for(f"s{i}", 0) is not None for i in range(200))


def test_selection_rate_tracks_the_probability():
    injector = FaultInjector(probability=0.25, seed=3)
    selected = sum(injector.is_selected(f"s{i}") for i in range(4000))
    assert 0.23 < selected / 4000 < 0.27


def test_selection_is_stable_across_attempts():
    injector = FaultInjector(probability=0.3, seed=5)
    for index in range(200):
        key = f"s{index}"
        assert injector.is_selected(key) == injector.is_selected(key)


def test_the_same_seed_gives_the_same_faults():
    first = FaultInjector(probability=0.4, seed=11)
    second = FaultInjector(probability=0.4, seed=11)
    keys = [f"s{i}" for i in range(100)]
    assert [first.fault_for(k, 0) for k in keys] == [second.fault_for(k, 0) for k in keys]


def test_different_seeds_give_different_faults():
    first = FaultInjector(probability=0.4, seed=1)
    second = FaultInjector(probability=0.4, seed=2)
    keys = [f"s{i}" for i in range(200)]
    assert [first.fault_for(k, 0) for k in keys] != [second.fault_for(k, 0) for k in keys]


def test_a_permanent_fault_never_heals():
    injector = FaultInjector(probability=1.0, seed=1, permanent_share=1.0)
    assert all(injector.fault_for("svc", attempt) is not None for attempt in range(6))


def test_a_transient_fault_can_heal():
    injector = FaultInjector(probability=1.0, seed=1, permanent_share=0.0, persist_probability=0.0)
    assert injector.fault_for("svc", 0) is not None
    assert injector.fault_for("svc", 1) is None


def test_persist_probability_controls_how_often_a_retry_fails_again():
    injector = FaultInjector(probability=1.0, seed=9, permanent_share=0.0, persist_probability=0.5)
    again = sum(injector.fault_for(f"s{i}", 1) is not None for i in range(2000))
    assert 0.46 < again / 2000 < 0.54


def test_permanent_share_controls_the_permanent_population():
    injector = FaultInjector(probability=1.0, seed=4, permanent_share=0.2)
    permanent = sum(injector.is_permanent(f"s{i}") for i in range(4000))
    assert 0.18 < permanent / 4000 < 0.22


def test_a_restricted_fault_set_only_produces_those_faults():
    injector = FaultInjector(probability=1.0, seed=1, faults=(Fault.TIMEOUT,))
    assert {injector.fault_for(f"s{i}", 0) for i in range(50)} == {Fault.TIMEOUT}


def test_all_five_fault_modes_appear_across_a_population():
    injector = FaultInjector(probability=1.0, seed=2)
    seen = {injector.fault_for(f"s{i}", 0) for i in range(500)}
    assert seen == set(Fault)


# --------------------------------------------------------------------------- #
# FaultInjectingLLM
# --------------------------------------------------------------------------- #


def test_injecting_wrapper_passes_healthy_calls_through():
    inner = ScriptedLLM({"svc": ["[]"]})
    llm = FaultInjectingLLM(inner, FaultInjector(probability=0.0))
    assert llm.complete(request()).text == "[]"
    assert llm.injected == []


@pytest.mark.parametrize("fault", [f for f in Fault if f is not Fault.TIMEOUT])
def test_each_non_timeout_fault_returns_its_payload(fault):
    inner = ScriptedLLM({"svc": ["[]"]})
    injector = FaultInjector(probability=1.0, seed=1, faults=(fault,))
    llm = FaultInjectingLLM(inner, injector)
    assert llm.complete(request()).text == FAULT_PAYLOADS[fault]
    assert llm.injected == [("svc", 0, fault)]


def test_a_timeout_fault_sleeps_past_the_budget():
    inner = ScriptedLLM({"svc": ["[]"]})
    injector = FaultInjector(probability=1.0, seed=1, faults=(Fault.TIMEOUT,))
    llm = FaultInjectingLLM(inner, injector, timeout_sleep_s=0.05)
    response = llm.complete(request())
    assert response.latency_s >= 0.04


def test_the_wrapper_names_the_backend_it_wraps():
    llm = FaultInjectingLLM(ScriptedLLM({}), FaultInjector())
    assert "scripted" in llm.name


# --------------------------------------------------------------------------- #
# build_llm
# --------------------------------------------------------------------------- #


def test_build_llm_returns_a_bare_backend_without_faults(dataset):
    llm = build_llm("scripted", scripts_path=str(dataset.scripts_path))
    assert isinstance(llm, ScriptedLLM)


def test_build_llm_wraps_when_a_fault_rate_is_given(dataset):
    llm = build_llm(
        "scripted",
        scripts_path=str(dataset.scripts_path),
        injector=FaultInjector(probability=0.5, seed=1),
    )
    assert isinstance(llm, FaultInjectingLLM)


def test_build_llm_rejects_an_unknown_backend():
    with pytest.raises(ValueError, match="unknown backend"):
        build_llm("gpt-9")


def test_scripted_backend_needs_a_path():
    with pytest.raises(ValueError, match="scripts_path"):
        build_llm("scripted")


def test_fault_names_lists_every_mode():
    assert set(fault_names()) == {f.value for f in Fault}


def test_the_anthropic_backend_needs_a_key(monkeypatch):
    """The real backend must refuse to be constructed without a key.

    Importantly this test does not need the ``[llm]`` extra installed: either
    ImportError or RuntimeError is the correct refusal.
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    from agentpipe.llm import AnthropicLLM

    with pytest.raises((ImportError, RuntimeError)):
        AnthropicLLM()


def test_scripted_latency_is_respected():
    llm = ScriptedLLM({"svc": ["[]"]}, latency_s=0.02)
    assert llm.complete(request()).latency_s >= 0.015
