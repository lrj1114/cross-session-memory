"""I/O shared by the single-session event builders."""
from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
LEGACY = EXPERIMENT.parent
PROJECT = LEGACY.parents[1]
VLM_URL = "http://127.0.0.1:8799/v1/chat/completions"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "reused_modules"))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def workspace_path(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(PROJECT)) if path.is_relative_to(PROJECT) else str(path)


def rgb_path(dataset: Path, frame: int) -> Path:
    return dataset / "rgb" / f"{frame:06d}.png"


def db_read(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def read_transform(session_id: str, align_json: Path | None, ledger: Path) -> np.ndarray:
    if align_json is not None:
        data = read_json(align_json)
        if data.get("source_session", session_id) != session_id:
            raise ValueError(f"Alignment source does not match {session_id}")
        values = data.get("T_master_from_session", data.get("T_target_from_source"))
    else:
        with closing(db_read(ledger)) as connection:
            row = connection.execute(
                "SELECT T_master_from_session FROM sessions WHERE session_id=? AND map_version='map_v1'", (session_id,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Session {session_id} has no map_v1 transform in {ledger}")
        values = json.loads(row[0])
    transform = np.asarray(values, dtype=float)
    rotation = transform[:3, :3] if transform.shape == (4, 4) else None
    if (rotation is None or not np.all(np.isfinite(transform))
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5)
            or not np.allclose(transform[3], [0, 0, 0, 1])):
        raise ValueError("Expected a finite rigid T_master_from_session matrix")
    return transform


def read_dataset(dataset: Path, transform: np.ndarray):
    timestamps = read_json(dataset / "timestamps.json")
    raw_poses = np.loadtxt(dataset / "pose/poses.txt").reshape(-1, 4, 4)
    camera = read_json(dataset / "camera_info.json")
    if len(timestamps) != len(raw_poses):
        raise ValueError(f"Mismatched pose and timestamp counts in {dataset}")
    return timestamps, transform @ raw_poses, np.asarray(camera["intrinsics"], dtype=float), int(camera["width"]), int(camera["height"])


def normalized_event(session_id: str, event_id: str, event_type: str, position: list[float], summary: str,
                     evidence_paths: list[str], confidence: float | None, metadata: dict,
                     related_entity_ids: list[str] | None = None) -> dict:
    return {
        "event_id": f"event:{session_id}:{event_id}",
        "event_type": event_type,
        "session_id": session_id,
        "position_m": position,
        "summary_zh": summary,
        "evidence_paths": evidence_paths,
        "confidence": confidence,
        "human_review": "pending",
        "related_entity_ids": related_entity_ids or [],
        "event_time_s": metadata["timestamp"],
        "metadata": metadata,
    }
