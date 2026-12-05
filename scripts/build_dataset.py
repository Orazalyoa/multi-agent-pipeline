"""Generate data/: legacy configs, expected v2 outputs, jobs, and recorded plans.

Run once; the output is committed. Kept in the repo so every byte under data/ is
accounted for and anyone can regenerate or extend the fleet:

    python scripts/build_dataset.py

The fleet is synthetic. It is also heterogeneous on purpose -- six independent
shape variations, so a single hard-coded op list cannot migrate every service and
the Planner has something real to split up.
"""

from __future__ import annotations

import json
import pathlib
import random

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

NAMES = [
    "checkout-api",
    "cart-service",
    "search-indexer",
    "auth-gateway",
    "payments-ledger",
    "notification-fanout",
    "image-resizer",
    "recommendation-engine",
    "inventory-sync",
    "fraud-scorer",
    "session-store",
    "pricing-rules",
    "shipment-tracker",
    "review-moderator",
    "catalog-importer",
    "invoice-renderer",
    "webhook-dispatcher",
    "analytics-rollup",
    "feature-flags",
    "audit-log-writer",
]

CPUS = ["100m", "250m", "500m", "1000m", "2000m"]
MEMS = ["128Mi", "256Mi", "512Mi", "1Gi", "2Gi"]
HEALTH = ["/healthz", "/health", "/-/ready", "/status"]


def build_service(name: str, rng: random.Random) -> tuple[dict, dict, list[dict]]:
    """Return ``(legacy, expected, plan)`` for one service."""
    # Six independent variations. Each one changes the required plan.
    mem_key = rng.choice(["mem", "memory"])
    health_key = rng.choice(["healthcheck", "health_check"])
    retry_key = rng.choice(["retries", "retry_count"])
    timeout_key = rng.choice(["timeout", "timeout_s"])
    timeout_is_text = rng.random() < 0.4
    port_is_text = rng.random() < 0.25
    replicas_is_text = rng.random() < 0.2
    has_health = rng.random() < 0.8
    has_env = rng.random() < 0.7
    has_owner = rng.random() < 0.5
    has_deprecated = rng.random() < 0.35

    replicas = rng.randint(1, 12)
    port = rng.choice([80, 443, 8080, 8443, 9090, 3000, 5000])
    retries = rng.randint(0, 5)
    timeout = rng.choice([5, 10, 15, 30, 60, 120])

    legacy: dict = {"name": name, "version": 1}
    legacy["replicas"] = str(replicas) if replicas_is_text else replicas
    legacy["cpu"] = rng.choice(CPUS)
    legacy[mem_key] = rng.choice(MEMS)
    legacy["port"] = str(port) if port_is_text else port
    if has_health:
        legacy[health_key] = rng.choice(HEALTH)
    if has_env:
        legacy["env"] = {
            "LOG_LEVEL": rng.choice(["debug", "info", "warn"]),
            "REGION": rng.choice(["eu-west-1", "us-east-1"]),
        }
    legacy[retry_key] = retries
    legacy[timeout_key] = f"{timeout}s" if timeout_is_text else timeout
    if has_owner:
        legacy["owner_email"] = f"{name.split('-')[0]}-team@example.com"
    if has_deprecated:
        legacy["deprecated_flag"] = rng.choice([True, False])

    expected: dict = {
        "apiVersion": "v2",
        "metadata": {"name": name},
        "spec": {
            "scaling": {"replicas": replicas},
            "resources": {"cpu": legacy["cpu"], "memory": legacy[mem_key]},
            "network": {"port": port},
            "resilience": {"max_retries": retries, "timeout_seconds": timeout},
        },
    }
    if has_owner:
        expected["metadata"]["owner"] = legacy["owner_email"]
    if has_health:
        expected["spec"]["network"]["health_path"] = legacy[health_key]
    if has_env:
        expected["spec"]["env"] = dict(legacy["env"])

    plan: list[dict] = [
        {"op": "delete", "path": "version"},
        {"op": "set", "path": "apiVersion", "value": "v2"},
        {"op": "move", "from": "name", "to": "metadata.name"},
    ]
    if has_owner:
        plan.append({"op": "move", "from": "owner_email", "to": "metadata.owner"})
    if has_deprecated:
        plan.append({"op": "delete", "path": "deprecated_flag"})
    plan.append({"op": "move", "from": "replicas", "to": "spec.scaling.replicas"})
    if replicas_is_text:
        plan.append({"op": "coerce", "path": "spec.scaling.replicas", "to": "int"})
    plan.append({"op": "move", "from": "cpu", "to": "spec.resources.cpu"})
    plan.append({"op": "move", "from": mem_key, "to": "spec.resources.memory"})
    plan.append({"op": "move", "from": "port", "to": "spec.network.port"})
    if port_is_text:
        plan.append({"op": "coerce", "path": "spec.network.port", "to": "int"})
    if has_health:
        plan.append({"op": "move", "from": health_key, "to": "spec.network.health_path"})
    if has_env:
        plan.append({"op": "move", "from": "env", "to": "spec.env"})
    plan.append({"op": "move", "from": retry_key, "to": "spec.resilience.max_retries"})
    plan.append({"op": "move", "from": timeout_key, "to": "spec.resilience.timeout_seconds"})
    if timeout_is_text:
        plan.append({"op": "coerce", "path": "spec.resilience.timeout_seconds", "to": "int"})
    return legacy, expected, plan


def main() -> None:
    rng = random.Random(20251205)
    (DATA / "services").mkdir(parents=True, exist_ok=True)
    (DATA / "expected").mkdir(parents=True, exist_ok=True)

    scripts: dict[str, list[str]] = {}
    for name in NAMES:
        legacy, expected, plan = build_service(name, rng)
        (DATA / "services" / f"{name}.json").write_text(
            json.dumps(legacy, indent=2) + "\n", encoding="utf-8"
        )
        (DATA / "expected" / f"{name}.json").write_text(
            json.dumps(expected, indent=2) + "\n", encoding="utf-8"
        )
        # One recorded reply, repeated for every attempt: the fixture is always
        # "correct", so every failure the benchmark sees comes from fault injection.
        scripts[name] = [json.dumps(plan)]

    (DATA / "scripts.json").write_text(json.dumps(scripts, indent=2) + "\n", encoding="utf-8")

    # 24 jobs of 3-5 services. Dev is for tuning, test is what the README reports.
    # Services not yet used are drawn first, so every service appears in at least
    # one job -- otherwise part of the fleet is never exercised at all.
    jobs = []
    job_rng = random.Random(777)
    unused = list(NAMES)
    job_rng.shuffle(unused)
    for index in range(24):
        size = job_rng.randint(3, 5)
        services: list[str] = []
        while unused and len(services) < size:
            services.append(unused.pop())
        remaining = [name for name in NAMES if name not in services]
        services.extend(job_rng.sample(remaining, size - len(services)))
        jobs.append(
            {
                "id": f"job-{index:02d}",
                "split": "dev" if index % 3 == 0 else "test",
                "services": sorted(services),
            }
        )
    (DATA / "jobs.json").write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")

    dev = sum(1 for job in jobs if job["split"] == "dev")
    print(f"{len(NAMES)} services, {len(jobs)} jobs ({dev} dev / {len(jobs) - dev} test)")
    print(f"mean job size {sum(len(j['services']) for j in jobs) / len(jobs):.2f} services")


if __name__ == "__main__":
    main()
