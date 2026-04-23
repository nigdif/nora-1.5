#!/usr/bin/env python3
"""Generate LeRobot JSONL metadata files from parquet metadata.

This script converts:
- meta/tasks.parquet -> meta/tasks.jsonl
- meta/episodes/chunk-000/file-000.parquet -> meta/episodes.jsonl
- meta/episodes/chunk-000/file-000.parquet -> meta/episodes_stats.jsonl

It is useful when a local dataset has parquet-based metadata but the current
LeRobot loader expects JSONL metadata files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def to_builtin(value: Any) -> Any:
    """Convert pandas/numpy values into JSON-serializable Python objects."""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_builtin(v) for v in value.tolist()]
    if isinstance(value, (np.generic,)):
        return value.item()
    if pd.isna(value):
        return None
    return value


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_tasks_jsonl(tasks_parquet: Path) -> list[dict[str, Any]]:
    df = pd.read_parquet(tasks_parquet)

    rows: list[dict[str, Any]] = []
    if "task" in df.columns and "task_index" in df.columns:
        for _, row in df.iterrows():
            rows.append(
                {
                    "task_index": int(row["task_index"]),
                    "task": str(row["task"]),
                }
            )
        return rows

    # Some datasets store task text in the DataFrame index and task_index as a column.
    for task_text, row in df.iterrows():
        if "task_index" not in row:
            raise ValueError("tasks.parquet must contain a 'task_index' column.")
        rows.append(
            {
                "task_index": int(row["task_index"]),
                "task": str(task_text),
            }
        )

    rows.sort(key=lambda x: x["task_index"])
    return rows


def generate_episodes_and_stats(
    episodes_parquet: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    df = pd.read_parquet(episodes_parquet)
    df = df.sort_values("episode_index")

    episode_rows: list[dict[str, Any]] = []
    stats_rows: list[dict[str, Any]] = []

    passthrough_cols = [
        "episode_index",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
        "tasks",
        "length",
        "rating",
        "meta/episodes/chunk_index",
        "meta/episodes/file_index",
        "episode_success",
    ]

    stat_prefix = "stats/"

    for _, row in df.iterrows():
        episode: dict[str, Any] = {}
        stats: dict[str, dict[str, Any]] = {}

        for col in passthrough_cols:
            if col in row.index:
                episode[col] = to_builtin(row[col])

        episode["episode_index"] = int(episode["episode_index"])
        if "length" in episode and episode["length"] is not None:
            episode["length"] = int(episode["length"])

        for col in row.index:
            if not col.startswith(stat_prefix):
                continue
            _, feature_name, metric = col.split("/", 2)
            stats.setdefault(feature_name, {})
            stats[feature_name][metric] = to_builtin(row[col])

        episode_rows.append(episode)
        stats_rows.append(
            {
                "episode_index": int(row["episode_index"]),
                "stats": stats,
            }
        )

    return episode_rows, stats_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LeRobot JSONL metadata from parquet metadata.")
    parser.add_argument(
        "--dataset_path",
        type=Path,
        required=True,
        help="Path to the local dataset root, e.g. /path/to/dataset",
    )
    args = parser.parse_args()

    dataset_path = args.dataset_path
    meta_dir = dataset_path / "meta"
    tasks_parquet = meta_dir / "tasks.parquet"
    episodes_parquet = meta_dir / "episodes" / "chunk-000" / "file-000.parquet"

    if not tasks_parquet.exists():
        raise FileNotFoundError(f"Missing file: {tasks_parquet}")
    if not episodes_parquet.exists():
        raise FileNotFoundError(f"Missing file: {episodes_parquet}")

    tasks_rows = generate_tasks_jsonl(tasks_parquet)
    episodes_rows, stats_rows = generate_episodes_and_stats(episodes_parquet)

    tasks_jsonl = meta_dir / "tasks.jsonl"
    episodes_jsonl = meta_dir / "episodes.jsonl"
    episodes_stats_jsonl = meta_dir / "episodes_stats.jsonl"

    write_jsonl(tasks_jsonl, tasks_rows)
    write_jsonl(episodes_jsonl, episodes_rows)
    write_jsonl(episodes_stats_jsonl, stats_rows)

    print(f"Wrote {len(tasks_rows)} rows to {tasks_jsonl}")
    print(f"Wrote {len(episodes_rows)} rows to {episodes_jsonl}")
    print(f"Wrote {len(stats_rows)} rows to {episodes_stats_jsonl}")


if __name__ == "__main__":
    main()
