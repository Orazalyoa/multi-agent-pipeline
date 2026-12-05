"""Load the fleet, the jobs and the recorded plans from ``data/``."""

from __future__ import annotations

import json
import os
import pathlib
from dataclasses import dataclass
from typing import Any

#: ``src/agentpipe/dataset.py`` -> repo root -> ``data``. Works for an editable
#: install and inside the container; ``--data-dir`` or ``$AGENTPIPE_DATA`` override it.
DEFAULT_DATA_DIR = pathlib.Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class Job:
    id: str
    split: str
    services: tuple[str, ...]


@dataclass(frozen=True)
class Dataset:
    jobs: tuple[Job, ...]
    legacy: dict[str, dict[str, Any]]
    expected: dict[str, dict[str, Any]]
    scripts_path: pathlib.Path

    def split(self, name: str) -> tuple[Job, ...]:
        if name == "all":
            return self.jobs
        if name not in ("dev", "test"):
            raise ValueError(f"unknown split {name!r}; use dev, test or all")
        return tuple(job for job in self.jobs if job.split == name)


def _read_json(path: pathlib.Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_dataset(data_dir: str | pathlib.Path | None = None) -> Dataset:
    if data_dir:
        root = pathlib.Path(data_dir)
    elif os.environ.get("AGENTPIPE_DATA"):
        root = pathlib.Path(os.environ["AGENTPIPE_DATA"])
    elif DEFAULT_DATA_DIR.exists():
        root = DEFAULT_DATA_DIR
    else:
        root = pathlib.Path.cwd() / "data"
    if not root.exists():
        raise FileNotFoundError(f"no data directory at {root}; run python scripts/build_dataset.py")
    jobs = tuple(
        Job(id=entry["id"], split=entry["split"], services=tuple(entry["services"]))
        for entry in _read_json(root / "jobs.json")
    )
    legacy = {path.stem: _read_json(path) for path in sorted((root / "services").glob("*.json"))}
    expected = {path.stem: _read_json(path) for path in sorted((root / "expected").glob("*.json"))}
    missing = set(legacy) - set(expected)
    if missing:
        raise ValueError(f"services without an expected output: {sorted(missing)}")
    return Dataset(jobs=jobs, legacy=legacy, expected=expected, scripts_path=root / "scripts.json")
