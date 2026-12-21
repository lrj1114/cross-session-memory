"""Fuse immutable track snapshots after the camera leaves a local window."""
from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable
from itertools import count
from pathlib import Path

import cv2
import numpy as np

from ground_fusion import fuse_ground_parts
from instance_fusion import fuse_instances
from perception_tracker import OnlineTrack, consolidate_tracks
from structure_fusion import fuse_structures
from physical_instances import ready_members, validate_window


def _box_overlap_metrics(ba, bb):
    ix = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
    iy = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
    inter = ix * iy
    aa = max(1.0, (ba[2] - ba[0]) * (ba[3] - ba[1]))
    ab = max(1.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
    return inter / max(1.0, aa + ab - inter), inter / min(aa, ab)


def _foliage_ratio(dataset, frame_idx: int, box) -> float:
    if dataset is None or not box or len(box) < 4:
        return 0.0
    rgb_p = Path(dataset) / "rgb" / f"{int(frame_idx):06d}.png"
    if not rgb_p.is_file():
        return 0.0
    im = cv2.imread(str(rgb_p))
    if im is None:
        return 0.0
    h, w = im.shape[:2]
    x1, y1, x2, y2 = [round(v) for v in box[:4]]
    x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
    x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
    patch = im[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 20) & (hsv[:, :, 2] <= 200)
    return float(mask.mean())


def refine_vehicle_and_foliage_tracks(tracks: list[dict], *, dataset=None) -> tuple[list[dict], dict]:
    """Generic refinement rules:
    1. Multi-view parked vehicle merge: merge same-class car/bus tracks within 3.2m (5.5m bus)
       when common frames show strong containment (>=0.60 in >=3 frames) or high IoU (>=0.50).
    2. Foliage over-boxed sign suppression: drop/absorb an oversized sign box whose area is >=4x
       a nearby compact sign (<=3.0m) containing it in >=3 common frames with foliage ratio >=0.55.
    """
    if len(tracks) <= 1:
        return list(tracks), {"vehicle_merges": 0, "foliage_sign_merges": 0}
    obs_by_idx = []
    for t in tracks:
        m = {}
        for o in t.get("observations") or []:
            fi = o.get("frame_idx", o.get("frame"))
            bx = o.get("box", o.get("bbox"))
            if fi is not None and bx:
                m[int(fi)] = bx
        obs_by_idx.append(m)

    absorbed = set()
    v_merges = s_merges = 0
    order = sorted(range(len(tracks)), key=lambda i: (-tracks[i].get("num_obs", 0), -tracks[i].get("max_conf", 0.0)))
    out = [dict(t) for t in tracks]

    for idx_a in order:
        if idx_a in absorbed:
            continue
        ta = out[idx_a]
        ca = ta.get("class_name")
        pa = ta.get("position_m")
        if not pa:
            continue
        oa = obs_by_idx[idx_a]
        for idx_b in order:
            if idx_b == idx_a or idx_b in absorbed:
                continue
            tb = out[idx_b]
            cb = tb.get("class_name")
            pb = tb.get("position_m")
            if not pb or ca != cb:
                continue
            dist = math.hypot(float(pa[0]) - float(pb[0]), float(pa[1]) - float(pb[1]))
            ob = obs_by_idx[idx_b]
            common = set(oa) & set(ob)
            if not common:
                continue

            # Rule 1: Multi-view parked vehicle containment merge (side view + rear/front view)
            if ca in ("car", "bus"):
                gate = 5.5 if ca == "bus" else 3.2
                if dist > gate:
                    continue
                strong_contain = 0
                high_iou = 0
                for f in common:
                    iou, contain = _box_overlap_metrics(oa[f], ob[f])
                    if contain >= 0.60:
                        strong_contain += 1
                    if iou >= 0.50:
                        high_iou += 1
                if strong_contain >= 3 or high_iou >= 1:
                    absorbed.add(idx_b)
                    ta["part_track_ids"] = sorted(set(ta.get("part_track_ids", [])) | {tb["track_id"]})
                    ta["parts"] = [*ta.get("parts", []), tb]
                    v_merges += 1
                    continue

            # Rule 2: Foliage over-boxed sign suppression (e.g. bush box enveloping small sign)
            if ca in ("sign", "temporary_sign") and dist <= 3.0:
                ba, bb = ta.get("best_box") or [0, 0, 1, 1], tb.get("best_box") or [0, 0, 1, 1]
                aa = max(1.0, (ba[2] - ba[0]) * (ba[3] - ba[1]))
                ab = max(1.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
                if ab >= 4.0 * aa:
                    contain_cnt = sum(1 for f in common if _box_overlap_metrics(oa[f], ob[f])[1] >= 0.50)
                    if contain_cnt >= 3 and _foliage_ratio(dataset, tb.get("best_frame", 0), bb) >= 0.55:
                        absorbed.add(idx_b)
                        ta["part_track_ids"] = sorted(set((ta.get("part_track_ids") or []) + [tb["track_id"]]))
                        ta["parts"] = [*ta.get("parts", []), tb]
                        s_merges += 1

    kept = [out[i] for i in range(len(out)) if i not in absorbed]
    return kept, {"vehicle_merges": v_merges, "foliage_sign_merges": s_merges}


def track_to_dict(tr: OnlineTrack) -> dict:
    """Convert an OnlineTrack to the standard dict format expected by fusion modules."""
    c = tr.center
    dims = tr.dimensions
    return {
        "track_id": tr.track_id,
        "class_name": tr.cls,
        "detector_class": getattr(tr, "detector_class", tr.cls),
        "mobility": tr.mobility,
        "position_m": [round(float(c[0]), 3), round(float(c[1]), 3), round(float(c[2]), 3)],
        "dimensions_m": [round(float(dims[0]), 3), round(float(dims[1]), 3), round(float(dims[2]), 3)],
        "num_obs": len(tr.frames),
        "frames": [int(f) for f in tr.frames],
        "first_frame": int(tr.frames[0]),
        "last_frame": int(tr.frames[-1]),
        "best_frame": int(tr.best_frame),
        "best_truncated": bool(tr.best_truncated),
        "max_conf": round(float(tr.max_conf), 4),
        "mean_conf": round(float(tr.sum_conf) / len(tr.frames), 5),
        "best_score": round(float(tr.best_score), 5),
        "motion_state": tr.motion_state,
        "class_votes": dict(tr.class_votes),
        "instance_type": tr.instance_type,
        "original_class_name": getattr(tr, "detector_class", tr.cls),
        "best_box": [round(float(v), 1) for v in tr.best_box],
        "sources": sorted(tr.sources),
        "observations": list(tr.observations),
    }


def fuse_local_batch(
    raw_batch: list[dict],
    *,
    dataset=None,
    poses: dict[int, np.ndarray] | None = None,
    camera_k: np.ndarray | None = None,
    track_ids=None,
) -> tuple[list[dict], dict]:
    """Run local geometric consolidation + structure fusion + ground fusion on a settled window."""
    t0 = time.perf_counter()
    before = len(raw_batch)
    if before <= 1:
        return list(raw_batch), {
            "before": before,
            "after": before,
            "merged_away": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 1. Consolidate nearby same-class duplicate tracks
    if track_ids is not None and any(t.get("observations") for t in raw_batch):
        merged, _ = fuse_instances(raw_batch, poses=poses, camera_k=camera_k, track_ids=track_ids)
    else:
        merged = consolidate_tracks(raw_batch)
    after_cons = len(merged)

    # 2. Local structure fusion (facades, railings, lamp posts, bins)
    if dataset is not None and poses is not None and camera_k is not None:
        merged, _audit = fuse_structures(
            merged, raw_tracks=raw_batch, dataset=dataset, poses=poses, camera_k=camera_k
        )
    after_struct = len(merged)

    # 3. Local ground-part fusion (drain grates & manholes)
    if dataset is not None and poses is not None and camera_k is not None:
        merged, _g_audit = fuse_ground_parts(
            merged, dataset=dataset, poses=poses, camera_k=camera_k
        )
    # 4. Refine multi-view parked vehicles & foliage over-boxed signs
    merged, refine_stats = refine_vehicle_and_foliage_tracks(merged, dataset=dataset)
    after_ground = len(merged)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return merged, {
        "before": before,
        "after_consolidate": after_cons,
        "after_structure": after_struct,
        **refine_stats,
        "after": after_ground,
        "merged_away": max(0, before - after_ground),
        "elapsed_ms": elapsed_ms,
    }


class LocalWindowSettler:
    """Asynchronous 2-4s track-settle worker for realtime clean object emission."""

    def __init__(
        self,
        *,
        dataset=None,
        poses: dict[int, np.ndarray] | None = None,
        camera_k: np.ndarray | None = None,
        settle_frames: int = 25,
        settle_dist_m: float = 8.0,
        min_obs: int = 2,
        on_settled: Callable[[list[dict], int, dict], None] | None = None,
        async_worker: bool = True,
        committed_only: bool = False,
        anchors=None,
        visual_gate=None,
    ):
        self.dataset = dataset
        self.poses = poses if poses is not None else {}
        self.camera_k = camera_k
        self.settle_frames = settle_frames
        self.settle_dist_m = settle_dist_m
        self.min_obs = min_obs
        self.on_settled = on_settled
        self.async_worker = async_worker
        self.committed_only = committed_only
        self.anchors = anchors
        self.visual_gate = visual_gate
        # Splits from different batches must not reuse a detector's track ID.
        self._split_ids = count(1_000_000_000) if committed_only else None
        self._failure = None

        self._submitted_ids: set[int] = set()
        self.settled_tracks: list[dict] = []
        self.batch_stats: list[dict] = []
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._stop = object()
        self._thread: threading.Thread | None = None
        if self.async_worker:
            self._thread = threading.Thread(target=self._worker_loop, name="local-window-settler", daemon=True)
            self._thread.start()

    def _worker_loop(self):
        while True:
            item = self._queue.get()
            try:
                if item is self._stop:
                    return
                batch, frame_idx = item
                self._process_batch(batch, frame_idx)
            except Exception as exc:  # noqa: BLE001 - reported on the frame loop or flush
                self._failure = exc
            finally:
                self._queue.task_done()

    def _process_batch(self, batch: list[dict], frame_idx: int):
        started = time.perf_counter()
        # Cone proposals may switch between neighbours. Keep their native
        # boxes separate until the RGB-D row solver assigns each view.
        ordinary, cones = [], []
        for row in batch:
            (cones if self.anchors is not None and row["class_name"] == "traffic_cone" else ordinary).append(row)
        clean, stats = fuse_local_batch(
            ordinary, dataset=self.dataset, poses=self.poses, camera_k=self.camera_k, track_ids=self._split_ids
        )
        if self.anchors is not None:
            clean, decisions = validate_window(
                clean + cones, dataset=self.dataset, poses=self.poses, camera_k=self.camera_k,
                track_ids=self._split_ids, current_frame=frame_idx, anchors=self.anchors, gate=self.visual_gate,
            )
            stats.update(decisions, before=len(batch), after=len(clean),
                         merged_away=max(0, len(batch)-len(clean)),
                         elapsed_ms=round((time.perf_counter()-started)*1000, 2))
        stats["trigger_frame"] = frame_idx
        stats["input_ids"] = [t["track_id"] for t in batch]
        with self._lock:
            self.settled_tracks.extend(clean)
            self.batch_stats.append(stats)
        if self.on_settled is not None:
            self.on_settled(clean, frame_idx, stats)

    def poll(self, tracks: dict[int, OnlineTrack], current_frame: int, cam_xy: tuple[float, float] | None) -> int:
        """Wait for at least one quiet window, or two when still nearby."""
        if self._failure:
            raise RuntimeError("Local fusion failed") from self._failure
        ready_batch: list[dict] = []
        pending = [tr for tid, tr in tracks.items() if tid not in self._submitted_ids
                   and len(tr.frames) >= self.min_obs and (not self.committed_only or tr.committed)]
        eligible = ready_members(pending, current_frame, cam_xy, self.settle_frames,
                                 self.settle_dist_m) if self.anchors is not None else None
        for tr in pending:
            if eligible is not None:
                if tr.track_id in eligible:
                    self._submitted_ids.add(tr.track_id)
                    ready_batch.append(track_to_dict(tr))
                continue
            age = current_frame - int(tr.frames[-1])
            if age < self.settle_frames:
                continue
            far_enough = True
            if cam_xy is not None:
                c = tr.center
                far_enough = math.hypot(float(c[0]) - cam_xy[0], float(c[1]) - cam_xy[1]) >= self.settle_dist_m
            if age >= self.settle_frames * 2 or far_enough:
                # Co-observed neighbours may leave the view a few frames apart.
                # Wait up to one extra window to resolve them together.
                if self.committed_only and age < 2 * self.settle_frames and any(
                    other.cls == tr.cls and current_frame - other.last_frame < self.settle_frames
                    and math.dist(other.center[:2], tr.center[:2]) <= self.settle_dist_m
                    for other in pending
                ):
                    continue
                self._submitted_ids.add(tr.track_id)
                ready_batch.append(track_to_dict(tr))

        if not ready_batch:
            return 0
        if self.async_worker:
            self._queue.put((ready_batch, current_frame))
        else:
            self._process_batch(ready_batch, current_frame)
        return len(ready_batch)

    def flush(self, tracks: dict[int, OnlineTrack], final_frame: int) -> list[dict]:
        """Settle all remaining unsubmitted tracks at end-of-pass and drain worker."""
        remaining = []
        for tid, tr in tracks.items():
            if tid in self._submitted_ids or len(tr.frames) < self.min_obs or (self.committed_only and not tr.committed):
                continue
            self._submitted_ids.add(tid)
            remaining.append(track_to_dict(tr))
        if remaining:
            if self.async_worker:
                self._queue.put((remaining, final_frame))
            else:
                self._process_batch(remaining, final_frame)
        if self.async_worker and self._thread is not None:
            self._queue.put(self._stop)
            self._queue.join()
            self._thread.join(timeout=15.0)
        if self._failure:
            raise RuntimeError("Local fusion failed") from self._failure
        with self._lock:
            return list(self.settled_tracks)

    def summary(self) -> dict:
        with self._lock:
            total_before = sum(s["before"] for s in self.batch_stats)
            total_after = sum(s["after"] for s in self.batch_stats)
            total_ms = sum(s["elapsed_ms"] for s in self.batch_stats)
            max_ms = max((s["elapsed_ms"] for s in self.batch_stats), default=0.0)
            return {
                "batches": len(self.batch_stats),
                "tracks_before": total_before,
                "tracks_after": total_after,
                "merged_away": max(0, total_before - total_after),
                "total_cpu_ms": round(total_ms, 2),
                "max_batch_ms": round(max_ms, 2),
            }
