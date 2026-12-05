"""Assemble the LangGraph: Planner -> Workers -> Judge, with a retry edge back.

```
          +-----------+
START --> |  Planner  |
          +-----------+
                | Send(one per subtask)
                v
        +-------------------+
        | Worker 1 .. N     |   (parallel supersteps, or one node in sequence)
        +-------------------+
                |
                v
          +-----------+   accepted / out of budget
          |   Judge   |-------------------------------> END
          +-----------+
                | Send(only the rejected subtasks)
                +--> back to Worker
```

The retry edge is a real cycle in the graph, not a ``for`` loop inside the Judge.
That matters: the retried Worker is a fresh node invocation that sees the previous
failure as feedback, and the cycle is what the ``max_graph_steps`` guardrail is
there to bound.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .guardrails import Budget
from .llm import LLM, CountingLLM
from .nodes import (
    PipelineConfig,
    Runtime,
    make_judge,
    make_planner,
    make_sequential_worker,
    make_worker,
)
from .state import PipelineState, Subtask, latest_results

#: LangGraph counts every superstep. A job with 5 subtasks and 2 retry rounds uses
#: well under this; it is a backstop so a graph bug cannot hang CI.
RECURSION_LIMIT = 60


def build_graph(
    *,
    llm: LLM,
    budget: Budget,
    config: PipelineConfig,
    subtasks: list[Subtask],
    executor: ThreadPoolExecutor,
    expected: dict[str, dict[str, Any]] | None = None,
):
    """Compile the graph for one ablation configuration.

    Returns ``(compiled_graph, runtime)``. The runtime holds the budget, so the
    caller can read the counters and guardrail hits after the run.
    """
    runtime = Runtime(
        llm=CountingLLM(llm, budget),
        budget=budget,
        config=config,
        executor=executor,
        expected=expected or {},
    )

    builder = StateGraph(PipelineState)
    builder.add_node("planner", make_planner(runtime, subtasks))
    builder.add_node("judge", make_judge(runtime))

    if config.parallel:
        builder.add_node("worker", make_worker(runtime))

        def fan_out(state: PipelineState) -> list[Send]:
            attempts = state.get("attempts", {})
            return [
                Send("worker", {"subtask": subtask, "attempt": attempts.get(subtask.id, 0)})
                for subtask in state["subtasks"]
            ]

        def fan_retry(state: PipelineState) -> list[Send] | str:
            retry_ids = state.get("retry_ids") or []
            if not retry_ids:
                return END
            attempts = state.get("attempts", {})
            newest = latest_results(state.get("results", []))
            by_id = {subtask.id: subtask for subtask in state["subtasks"]}
            return [
                Send(
                    "worker",
                    {
                        "subtask": by_id[subtask_id],
                        "attempt": attempts.get(subtask_id, 0),
                        "previous": newest.get(subtask_id),
                    },
                )
                for subtask_id in retry_ids
            ]

        builder.add_conditional_edges("planner", fan_out, ["worker"])
        builder.add_edge("worker", "judge")
        builder.add_conditional_edges("judge", fan_retry, ["worker", END])
    else:
        builder.add_node("worker", make_sequential_worker(runtime))

        def route_retry(state: PipelineState) -> str:
            return "worker" if state.get("retry_ids") else END

        builder.add_edge("planner", "worker")
        builder.add_edge("worker", "judge")
        builder.add_conditional_edges("judge", route_retry, ["worker", END])

    builder.add_edge(START, "planner")
    return builder.compile(), runtime


#: The ablation grid. Each entry answers one question in the README.
CONFIGS: dict[str, PipelineConfig] = {
    # Everything on: the system as it is meant to run.
    "full": PipelineConfig("full", judge_enabled=True, retry_enabled=True, parallel=True),
    # Does the Judge earn its keep, or would accepting the first answer do?
    "no-judge": PipelineConfig("no-judge", judge_enabled=False, retry_enabled=False, parallel=True),
    # The Judge detects failures but nobody is sent back.
    "no-retry": PipelineConfig("no-retry", judge_enabled=True, retry_enabled=False, parallel=True),
    # Identical logic, one Worker at a time: the control for wall-clock.
    "sequential": PipelineConfig(
        "sequential", judge_enabled=True, retry_enabled=True, parallel=False
    ),
}
