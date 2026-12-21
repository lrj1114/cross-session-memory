#!/usr/bin/env python3
"""Offline incremental backfill for missed park events across multi-session patrol videos.

Implements Plan 1 (multi-category OpenCLIP scene anomaly scan + Qwen2.5-VL verification)
and Plan 4 (key-landmark cross-session visual diff + Qwen2.5-VL dual-image comparison)
without rerunning SLAM. Emits a JSON list compatible with `build_multi_memory.py --extra-events`.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sqlite3
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import open_clip
import requests
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from landmark_diff import check_return_view, verified_landmark_change
from memory_visual import Clip  # noqa: E402
from places import PlaceIndex  # noqa: E402
from scene_zone_events import EXTRA_ANOMALY_CATEGORIES, confirm_unloading_sequence, normalize_anomaly_verdict

VLM_URL = "http://127.0.0.1:8799/v1/chat/completions"
VLM_MODEL = "Qwen2.5-VL-7B-Instruct-Q4_K_M"

ANOMALY_CATEGORIES = {
    category: {**config, "max_per_session": config["max_vlm_checks"]}
    for category, config in EXTRA_ANOMALY_CATEGORIES.items()
}


@lru_cache(maxsize=3)
def _pose_records(sid):
    path = HERE / "runs/patrol-08-26" / sid / "live/poses.ndjson"
    if not path.is_file():
        return {}
    with path.open() as poses:
        return {r["frame_idx"]: r for r in map(json.loads, poses)}


def _find_rgb_dir(seq: int, sid: str, metadata: dict) -> Path | None:
    replay = metadata.get("localization_replay") or {}
    cands = [
        PROJECT / metadata["rgb_dir"] if metadata.get("rgb_dir") else None,
        PROJECT / replay["dataset"] / "rgb" if replay.get("dataset") else None,
        (PROJECT / metadata["timestamps_path"]).parent / "rgb" if metadata.get("timestamps_path") else None,
        PROJECT / "data/processed-recordings" / sid / "rgb",
        PROJECT / "new-system/261130/dataset-1280x720/rgb" if seq == 1 else None,
        Path(f"/nvme/jialianzheng/park-memory/phase2-0814-5PbeUA/{sid}/rgb"),
        Path(f"/nvme/jialianzheng/park-memory/patrol-03-07/{sid}/rgb"),
        Path(f"/nvme/jialianzheng/park-memory/patrol-08-26/{sid}/rgb"),
    ]
    return next((c for c in cands if c and c.is_dir()), None)


def _encode_b64(img: Image.Image, max_side: int = 896) -> str:
    im = img.convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _call_vlm_json(images: list[Image.Image], prompt: str) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": _encode_b64(im)}} for im in images
    ]
    content.append({"type": "text", "text": prompt})
    payload = {
        "model": VLM_MODEL,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.05,
        "max_tokens": 300,
        "response_format": {"type": "json_object"},
    }
    resp = requests.post(VLM_URL, json=payload, timeout=90)
    resp.raise_for_status()
    raw = (resp.json()["choices"][0]["message"].get("content") or "").strip()
    try:
        return json.loads(raw)
    except Exception:
        return {"confirmed": False, "raw": raw}


def _nearest_place_and_pos(
    db_con: sqlite3.Connection,
    place_index: PlaceIndex,
    sid: str,
    frame_idx: int,
) -> tuple[str, list[float]] | None:
    """Prefer the actual camera position to the nearest time-adjacent entity."""
    rec = _pose_records(sid).get(frame_idx)
    if rec and rec.get("status") == "localized" and rec.get("pose") is not None:
        pos = [float(axis[3]) for axis in rec["pose"][:3]]
        pid = place_index.assign(pos)
        if pid:
            return pid, pos
    best_dist = 10**9
    best_pair: tuple[str, list[float]] | None = None
    for r in db_con.execute(
        "SELECT place_id, x, y, z, evidence_refs, attributes FROM nodes WHERE session_id=? AND place_id IS NOT NULL",
        (sid,),
    ):
        f = None
        attrs = json.loads(r["attributes"])
        if attrs.get("frame") is not None:
            f = int(attrs["frame"])
        elif attrs.get("frame_start") is not None:
            f = int(attrs["frame_start"])
        else:
            ev = json.loads(r["evidence_refs"])
            if ev and str(ev[0]).endswith(".png"):
                try:
                    f = int(Path(ev[0]).stem)
                except Exception:
                    pass
        if f is not None:
            d = abs(f - frame_idx)
            if d < best_dist:
                best_dist = d
                best_pair = (r["place_id"], [float(r["x"]), float(r["y"]), float(r["z"])])
    return best_pair if best_dist <= 15 else None


def run_backfill(ledger_path: Path, db_path: Path, out_path: Path, device: str = "cuda:2") -> list[dict[str, Any]]:
    t0 = time.time()
    src = sqlite3.connect(f"file:{ledger_path.resolve()}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    db_con = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    db_con.row_factory = sqlite3.Row
    place_index = PlaceIndex.build()

    sessions = []
    clocks = {}
    for r in src.execute("SELECT seq_no, session_id, captured_at, metadata_json FROM sessions ORDER BY seq_no"):
        metadata = json.loads(r["metadata_json"])
        rgb = _find_rgb_dir(r["seq_no"], r["session_id"], metadata)
        if rgb:
            clocks[r["session_id"]] = (PROJECT / metadata["timestamps_path"]
                                        if metadata.get("timestamps_path") else rgb.parent / "timestamps.json")
            frames = sorted(rgb.glob("*.png"))
            sessions.append((r["seq_no"], r["session_id"], r["captured_at"], rgb, frames))
    print(f"[backfill] Loaded {len(sessions)} sessions with RGB frames")

    clip = Clip(device)
    tokenizer = open_clip.get_tokenizer("ViT-B-16")

    # Pre-encode category text prompts
    cat_vecs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cname, cfg in ANOMALY_CATEGORIES.items():
        with torch.inference_mode():
            pt = clip.model.encode_text(tokenizer(cfg["pos_prompts"]).to(device))
            pt = (pt / pt.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
            nt = clip.model.encode_text(tokenizer(cfg["neg_prompts"]).to(device))
            nt = (nt / nt.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
        cat_vecs[cname] = (pt, nt)

    # ------------------------------------------------------------------
    # Plan 1: Scan all 26 sessions with OpenCLIP -> VLM verification
    # ------------------------------------------------------------------
    candidates: dict[str, list[tuple[float, int, str, int, int, Path]]] = {k: [] for k in ANOMALY_CATEGORIES}
    # Also collect fixed landmark frames for Plan 4B
    glass_door_views: list[tuple[int, str, Path, int, np.ndarray]] = []
    sculpture_views: list[tuple[int, str, Path, int, np.ndarray]] = []

    total_scanned = 0
    for seq, sid, captured_at, rgb, frames in sessions:
        n = len(frames)
        # Include the lobby and the entire return. Use dense sampling along the main loop.
        idxs = sorted(
            set(
                list(range(0, min(480, n), 20))
                + list(range(480, min(720, n), 60))
                + list(range(720, max(720, n - 850), 30))
                + list(range(max(0, n - 850), n, 30))
            )
        )
        batch_imgs = []
        batch_f = []
        sess_vecs: dict[int, np.ndarray] = {}

        def flush():
            if not batch_imgs:
                return
            vecs = np.asarray(clip.encode(images=batch_imgs), dtype=np.float32)
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            for bi, fidx in enumerate(batch_f):
                v = vecs[bi]
                sess_vecs[fidx] = v
                for cname, (pt, nt) in cat_vecs.items():
                    pos_s = float((v @ pt.T).max())
                    neg_s = float((v @ nt.T).max())
                    margin = pos_s - neg_s
                    if margin >= ANOMALY_CATEGORIES[cname]["min_margin"]:
                        candidates[cname].append((margin, seq, sid, fidx, n, frames[fidx]))
            batch_imgs.clear()
            batch_f.clear()

        for fidx in idxs:
            p = frames[fidx]
            try:
                batch_imgs.append(clip.transform(Image.open(p).convert("RGB")))
                batch_f.append(fidx)
                total_scanned += 1
            except Exception:
                continue
            if len(batch_imgs) >= 64:
                flush()
        flush()

        # Pick canonical glass-door & sculpture frames for Plan 4B visual diff
        gd_f = min(idxs, key=lambda x: abs(x - 320))
        if gd_f in sess_vecs:
            glass_door_views.append((seq, sid, frames[gd_f], gd_f, sess_vecs[gd_f]))
        sc_f = min(idxs, key=lambda x: abs(x - 540))
        if sc_f in sess_vecs:
            sculpture_views.append((seq, sid, frames[sc_f], sc_f, sess_vecs[sc_f]))

    print(f"[backfill] OpenCLIP scanned {total_scanned} frames in {time.time() - t0:.1f}s")

    emitted: list[dict[str, Any]] = []
    vlm_calls = 0

    for cname, cfg in ANOMALY_CATEGORIES.items():
        ranked = sorted(candidates[cname], key=lambda x: -x[0])
        chosen = []
        per_s: dict[str, int] = {}
        for item in ranked:
            margin, seq, sid, fidx, n, path = item
            if per_s.get(sid, 0) >= cfg["max_per_session"]:
                continue
            if any(c[2] == sid and abs(c[3] - fidx) < 250 for c in chosen):
                continue
            chosen.append(item)
            per_s[sid] = per_s.get(sid, 0) + 1

        print(f"[backfill] Plan 1 category={cname}: verifying {len(chosen)} top candidates via Qwen2.5-VL...")
        for margin, seq, sid, fidx, n, path in chosen:
            im = Image.open(path).convert("RGB")
            vlm_calls += 1
            verdict = normalize_anomaly_verdict(cname, _call_vlm_json([im], cfg["vlm_question"]))
            if cname == "unloading_or_cargo" and verdict.get("action_kind") != "cargo_cart":
                timestamps = json.loads(clocks[sid].read_bytes())
                vlm_calls += 1
                verdict = confirm_unloading_sequence(path.parent, fidx, timestamps, review=_call_vlm_json)
            if verdict.get("confirmed") is True and str(verdict.get("summary_zh") or "").strip():
                located = _nearest_place_and_pos(db_con, place_index, sid, fidx)
                if not located:
                    print(f"[backfill] No reliable position: {sid} {fidx}, {path}")
                    continue
                pid, pos = located
                ev_id = f"backfill:{cname}:{sid}:f{fidx:06d}"
                summary = str(verdict["summary_zh"]).strip()
                evidence = verdict.get("evidence_frames") or [fidx]
                attrs = {
                    "backfill_source": "plan1_scene_anomaly",
                    "anomaly_category": cname,
                    "action_kind": verdict.get("action_kind"),
                    "change_type": verdict.get("change_type"),
                    "clip_margin": round(margin, 4),
                    "frame": fidx,
                    "frame_start": evidence[0],
                    "frame_end": evidence[-1],
                    "evidence_frames": evidence,
                    **{k: verdict[k] for k in ("transfer_confirmed", "transfer_from", "transfer_to") if k in verdict},
                    "count_estimate": verdict.get("count_estimate"),
                }
                emitted.append(
                    {
                        "event_id": ev_id,
                        "session_id": sid,
                        "event_type": cfg["event_type"],
                        "place_id": pid,
                        "position_m": pos,
                        "frame": fidx,
                        "frame_start": evidence[0],
                        "frame_end": evidence[-1],
                        "summary_zh": summary,
                        "evidence_paths": [str(path.parent / f"{f:06d}.png") for f in evidence],
                        "status": "verified",
                        "attributes": attrs,
                    }
                )
                print(f"  [CONFIRMED] S{seq:02d} {sid} f{fidx:06d} ({pid}) margin={margin:.3f} -> {summary}")

    # ------------------------------------------------------------------
    # Plan 4B: Landmark cross-session visual diff (Glass Door & Sculpture)
    # ------------------------------------------------------------------
    print("[backfill] Plan 4B: Running cross-session visual diff on Glass Door & Sculpture landmarks...")
    # 1. Glass door: compare adjacent sessions when cosine similarity drops sharply (< 0.78) or on transitions around extinguisher hits
    ext_sids = {e["session_id"] for e in emitted if e["attributes"].get("anomaly_category") == "fire_extinguisher_pile"}
    for i in range(1, len(glass_door_views)):
        seq_prev, sid_prev, p_prev, _f_prev, v_prev = glass_door_views[i - 1]
        seq_cur, sid_cur, p_cur, f_cur, v_cur = glass_door_views[i]
        sim = float(v_prev @ v_cur)
        if sim < 0.72 or sid_prev in ext_sids or sid_cur in ext_sids:
            vlm_calls += 1
            prompt = (
                f"左图是上一期巡逻（{sid_prev[:8]}）玻璃门入口画面，右图是本期巡逻（{sid_cur[:8]}）同一位置画面。"
                "请对比两图，判断玻璃门入口前是否发生了【大量红色灭火器出现/清理走】或【大型货物/设施显著增减】。"
                "光线、阴影或普通路人变化不算显著变化。"
                "只输出合法 JSON：{\"changed\": true/false, \"change_type\": \"appeared\"|\"departed\"|null, "
                "\"summary_zh\": \"若changed为true，用一句中文说明相比上期出现了什么或清理走了什么（如大量灭火器出现/已清理走）；否则填空\"}"
            )
            verdict = _call_vlm_json([Image.open(p_prev), Image.open(p_cur)], prompt)
            verdict, views = check_return_view(verdict, p_prev, p_cur.parent, _pose_records(sid_cur))
            if "residual_frame" in verdict or verified_landmark_change(verdict):
                if views:
                    f_cur = verdict.get("residual_frame", int(views[-1].stem))
                    p_cur = p_cur.parent / f"{f_cur:06d}.png"
                if "residual_frame" in verdict:
                    verdict = {"change_type": None, "summary_zh": "返程仍可见玻璃门入口处成组灭火器。"}
                p0 = place_index.places[0]
                summary = str(verdict["summary_zh"]).strip()
                emitted.append(
                    {
                        "event_id": f"backfill:landmark_diff:glass_door:{sid_cur}:f{f_cur:06d}",
                        "session_id": sid_cur,
                        "event_type": "object_change",
                        "place_id": "place:map_v1:001",
                        "position_m": list(p0["position_m"]),
                        "frame": f_cur,
                        "frame_start": min([f_cur] + [int(p.stem) for p in views]),
                        "frame_end": max([f_cur] + [int(p.stem) for p in views]),
                        "summary_zh": summary,
                        "evidence_paths": list(dict.fromkeys(map(str, [p_cur, *views, p_prev]))),
                        "status": "verified",
                        "attributes": {
                            "backfill_source": "plan4_landmark_diff",
                            "landmark": "glass_door",
                            "prev_session": sid_prev,
                            "clip_sim": round(sim, 4),
                            "change_type": verdict.get("change_type"),
                            "frame": f_cur,
                        },
                    }
                )
                print(f"  [DIFF GlassDoor] S{seq_prev:02d}->S{seq_cur:02d} (sim={sim:.3f}) -> {summary}")

    # 2. Sculpture state tracking across patrols (wrapped vs. exposed)
    print("[backfill] Plan 4B: Tracking sculpture construction-to-completion timeline...")
    prev_state = None
    p2 = place_index.places[1]  # place:map_v1:002 (雕塑区)
    for seq, sid, p_cur, f_cur, _ in sculpture_views:
        vlm_calls += 1
        prompt = (
            "请查看图片右侧花坛/广场上的【人形群像雕塑】状态。"
            "只输出合法 JSON：{\"visible\": true/false, \"state\": \"under_construction_wrapped\"|\"finished_unwrapped\"|null, "
            "\"summary_zh\": \"若visible为true，用一句简洁中文说明升旗广场旁雕塑当前处于覆膜施工中还是已拆膜建成完工；否则填空\"}"
        )
        verdict = _call_vlm_json([Image.open(p_cur)], prompt)
        if verdict.get("visible") is True and verdict.get("state") in ("under_construction_wrapped", "finished_unwrapped"):
            st = verdict["state"]
            summary = str(verdict.get("summary_zh") or "").strip()
            if st == "under_construction_wrapped" or (prev_state == "under_construction_wrapped" and st == "finished_unwrapped"):
                is_done = st == "finished_unwrapped"
                if is_done:
                    summary = f"升旗广场旁边的雕塑已拆除白色覆盖膜建成完工（上一期仍处于施工覆膜状态）。{summary}"
                emitted.append(
                    {
                        "event_id": f"backfill:landmark_diff:sculpture:{sid}:f{f_cur:06d}",
                        "session_id": sid,
                        "event_type": "object_change" if is_done else "scene_anomaly",
                        "place_id": "place:map_v1:002",
                        "position_m": list(p2["position_m"]),
                        "frame": f_cur,
                        "frame_start": f_cur,
                        "frame_end": f_cur,
                        "summary_zh": summary,
                        "evidence_paths": [str(p_cur)],
                        "status": "verified",
                        "attributes": {
                            "backfill_source": "plan4_landmark_diff",
                            "landmark": "sculpture",
                            "sculpture_state": st,
                            "change_type": "appeared" if is_done else None,
                            "frame": f_cur,
                        },
                    }
                )
                print(f"  [SCULPTURE] S{seq:02d} {sid} f{f_cur:06d} state={st} -> {summary}")
            prev_state = st

    db_con.close()
    src.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(emitted, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[backfill] Done! Emitted {len(emitted)} verified events ({vlm_calls} VLM calls) in {time.time() - t0:.1f}s -> {out_path}")
    return emitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path("/nvme/jialianzheng/park-memory/patrol-08-26-results/20260914_111154/live/memory.sqlite3"),
    )
    parser.add_argument("--db", type=Path, default=HERE / "runs/memory-multi-26.sqlite3")
    parser.add_argument("--out", type=Path, default=HERE / "runs/backfill-events-26.json")
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    run_backfill(args.ledger, args.db, args.out, args.device)


if __name__ == "__main__":
    main()
