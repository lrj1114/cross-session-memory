#!/usr/bin/env python3
"""Build interactive map viewer for the new GroundingDINO + SAM2.1-B Phase 1 remapping."""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
from PIL import Image, ImageDraw
from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from object_quality import filter_human_event_boxes

PROJECT = HERE.parents[1]
WEB_261130 = PROJECT / "new-system/261130/full-9940/web"
DATASET_1280 = PROJECT / "new-system/261130/dataset-1280x720"
TEMPLATE_261130 = PROJECT / "new-system/261130/config/web_template_261130.html"
GUIDE_DIR = PROJECT / "daaam-runtime/multi-session-20261031/technical-guide"
SQLITE_GDINO = HERE / "verification/phase1-gdino-sam2/memory.sqlite3"
EPISODES_GDINO = HERE / "verification/phase1-gdino-sam2/episodes.ndjson"
RICH_EVENTS_JSON = HERE / "verification/phase1-gdino-sam2/rich-events.json"
VEHICLE_MOTION_JSON = HERE / "verification/phase1-gdino-sam2/vehicle-motion-events.json"
XSESSION_CHANGES_JSON = HERE / "verification/phase1-gdino-sam2/cross-session-changes-0813-vs-0827.json"
PHASE2_INC_JSON = HERE / "verification/phase1-gdino-sam2/phase2-0827-incremental.json"
REVIEW_CORRECTIONS_JSON = HERE / "verification/review-corrections-0813-0827.json"
RECHECK_DIR = HERE / "verification/recheck-20261207"
DATASET_0827 = PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
MAP_V2_DIR = HERE / "phase1-gdino-sam2-v2-9940/map"
DSG_V2_PATH = MAP_V2_DIR / "dsg.json"
HUMANS_LOG = MAP_V2_DIR / "humans-detected.jsonl"
OUT_LOCAL = HERE / "verification/web-gdino-sam2"

SESSION = "20260813_152548"
PAGE_NAME = f"全期地图-{SESSION}-gdino-sam2版.html"
ASSET_PREFIX = f"mapgdino-{SESSION}-"

CLASS_ZH = {
    "bench": "园区长椅",
    "fire_cabinet": "消防柜",
    "fire_hydrant": "消火栓",
    "fire_extinguisher": "灭火器",
    "emergency_sign": "消防/应急标识",
    "electrical_box": "配电/金属柜箱",
    "drain_grate": "井盖/格栅",
    "traffic_cone": "路锥",
    "temporary_sign": "临时标牌",
    "sign": "标牌/警示牌",
    "barrier": "隔离围挡/立柱",
    "railing": "护栏/栏杆",
    "building": "建筑/墙体",
    "pillar": "立柱",
    "door": "门/出入口",
    "lamp_post": "灯杆/路灯",
    "tree": "树木",
    "bicycle": "自行车/电动车",
    "bus": "大巴/公交车",
    "car": "整车",
    "cart": "小推车",
    "suitcase": "行李箱",
    "cabinet": "柜体/设施柜",
    "trash_can": "垃圾箱",
    "solar_fan": "太阳能风扇",
    "shelf": "货架/置物架",
    "furniture": "办公桌椅/家具",
    "unclassified": "未分类 (unclassified)",
}

GDINO_DIR = PROJECT / "daaam-runtime/models/grounding-dino-tiny"
GDINO_REFINE_PROMPTS = {
    "car": "car. suv. sedan. van. truck.",
    "bus": "bus. coach.",
    "bicycle": "bicycle. bike. electric bicycle. motorcycle. scooter.",
    "cart": "cart. trolley. handcart. pushcart.",
    "traffic_cone": "traffic cone. road cone. safety cone.",
    "temporary_sign": "warning sign. traffic sign. road sign. sign board.",
    "sign": "sign. warning sign. traffic sign. placard.",
    "barrier": "barrier. barricade. guardrail. bollard.",
    "railing": "railing. handrail. guardrail. fence.",
    "fire_cabinet": "metal box. silver metal cabinet. fire extinguisher box.",
    "electrical_box": "electrical box. junction box. metal cabinet.",
    "drain_grate": "drain grate. manhole cover. storm drain.",
    "bench": "bench. park bench. wooden bench.",
    "trash_can": "trash can. garbage bin. waste bin.",
    "lamp_post": "lamp post. street light. light pole.",
    "pillar": "pillar. column.",
    "door": "door. glass door. gate.",
    "tree": "tree. tree trunk.",
    "building": "building. wall.",
    "shelf": "shelf. storage rack. metal rack.",
    "solar_fan": "fan. solar fan. tripod.",
    "furniture": "desk. chair. table.",
    "unclassified": "object. sign. pole. box. rack. cone. cart.",
}


class GDINOBoxRefiner:
    """Refine fallback 3D-projected boxes using real GroundingDINO-tiny detections."""

    def __init__(self, model_dir: Path):
        self.ok = model_dir.is_dir()
        self.model = None
        self.processor = None
        self.device = "cpu"
        if not self.ok:
            return
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self.torch = torch
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self.processor = AutoProcessor.from_pretrained(str(model_dir))
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(str(model_dir)).to(self.device).eval()
        except Exception:
            self.ok = False

    def refine(self, im: Image.Image, cls: str, target_uv: tuple[float, float], thresh: float = 0.24) -> list[int] | None:
        if not self.ok or self.model is None:
            return None
        prompt = GDINO_REFINE_PROMPTS.get(cls, GDINO_REFINE_PROMPTS["unclassified"])
        with self.torch.inference_mode():
            inputs = self.processor(images=im, text=prompt, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=thresh, text_threshold=thresh, target_sizes=[im.size[::-1]]
            )[0]
        u, v = target_uv
        best = None
        img_area = float(im.width * im.height)
        max_area_ratio = 0.12 if cls == "drain_grate" else 0.35
        min_side = 24 if cls in {"sign", "drain_grate", "traffic_cone"} else 28
        for box, score in zip(res["boxes"].tolist(), res["scores"].tolist()):
            x0, y0, x1, y1 = [int(round(val)) for val in box]
            bw, bh = x1 - x0, y1 - y0
            if bw < min_side or bh < min_side:
                continue
            if (bw * bh) / img_area > max_area_ratio:
                continue
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            dist = math.hypot(cx - u, cy - v)
            contains = (x0 <= u <= x1 and y0 <= v <= y1)
            if not contains and dist > 160.0:
                continue
            rank = (0 if contains else 1, dist - float(score) * 40.0)
            if best is None or rank < best[0]:
                best = (rank, [x0, y0, x1, y1], float(score))
        return (best[1], best[2]) if best else None


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.flush()
            tmp.chmod(0o644)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def atomic_write_json(path: Path, data: dict) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def image_to_data_url(im: Image.Image, maxsize: tuple[int, int] | None = None, quality: int = 82) -> str:
    img = im.convert("RGB")
    if maxsize is not None:
        img = img.copy()
        img.thumbnail(maxsize, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def decimate_mesh_voxel(mesh: dict, voxel_m: float = 0.85) -> dict:
    """Watertight vertex-clustering decimation to slash WebGL triangle count ~3.5-4x while keeping full color."""
    v = np.asarray(mesh["v"], dtype=np.float32)
    rgb = np.asarray(mesh["rgb"], dtype=np.float32)
    f = np.asarray(mesh["f"], dtype=np.int32)
    if len(v) == 0 or len(f) == 0:
        return mesh
    keys = np.floor(v / float(voxel_m)).astype(np.int32)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_new = len(counts)
    new_v = np.zeros((n_new, 3), dtype=np.float32)
    new_rgb = np.zeros((n_new, 3), dtype=np.float32)
    np.add.at(new_v, inv, v)
    np.add.at(new_rgb, inv, rgb)
    new_v /= counts[:, None]
    new_rgb = np.clip(np.round(new_rgb / counts[:, None]), 0, 255).astype(np.int32)
    nf = inv[f]
    keep = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
    nf = nf[keep]
    if len(nf):
        sorted_nf = np.sort(nf, axis=1)
        _, uniq_idx = np.unique(sorted_nf, axis=0, return_index=True)
        nf = nf[np.sort(uniq_idx)]
    return {
        "v": np.round(new_v, 2).tolist(),
        "rgb": new_rgb.tolist(),
        "f": nf.tolist(),
    }


def make_obb_segments(center: list[float], dims: tuple[float, float, float] = (0.55, 0.55, 0.70)) -> list:
    cx, cy, cz = center
    hx, hy, hz = dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0
    corners = [
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
    ]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    segs = []
    for a, b in edges:
        segs.append([round(corners[a][0], 3), round(corners[a][1], 3), round(corners[a][2], 3)])
        segs.append([round(corners[b][0], 3), round(corners[b][1], 3), round(corners[b][2], 3)])
        segs.append([None, None, None])
    return segs


def project_3d_to_box(pos_world: np.ndarray, pose_c2w: np.ndarray, K: np.ndarray, w: int, h: int):
    R = pose_c2w[:3, :3]
    t = pose_c2w[:3, 3]
    p_cam = R.T @ (pos_world - t)
    z = float(p_cam[2])
    if z < 0.35 or z > 35.0:
        return None
    u = float(K[0, 0] * p_cam[0] / z + K[0, 2])
    v = float(K[1, 1] * p_cam[1] / z + K[1, 2])
    if not (16 <= u <= w - 16 and 16 <= v <= h - 16):
        return None
    # Estimated apparent half-size in pixels based on distance z
    half = int(np.clip(420.0 / max(z, 1.2), 42, 170))
    x0 = max(0, int(u - half))
    y0 = max(0, int(v - half))
    x1 = min(w, int(u + half))
    y1 = min(h, int(v + half))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    return [x0, y0, x1, y1], z


def ensure_frame_json(frame_idx: int, timestamps: list[float], asset_dirs: list[Path]) -> tuple[str | None, Image.Image | None]:
    rgb_path = DATASET_1280 / "rgb" / f"{frame_idx:06d}.png"
    if not rgb_path.is_file():
        return None, None
    fname = f"{ASSET_PREFIX}frame-{frame_idx:06d}.json"
    im = Image.open(rgb_path).convert("RGB")
    if not (GUIDE_DIR / fname).is_file():
        payload = {
            "frame": frame_idx,
            "timestamp": float(timestamps[frame_idx]) if 0 <= frame_idx < len(timestamps) else None,
            "width": im.width,
            "height": im.height,
            "image": image_to_data_url(im, quality=82),
        }
        for d in asset_dirs:
            atomic_write_json(d / fname, payload)
    return fname, im


def main() -> None:
    t0 = time.monotonic()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    GUIDE_DIR.mkdir(parents=True, exist_ok=True)
    asset_dirs = [GUIDE_DIR, OUT_LOCAL]
    corrections = json.loads(REVIEW_CORRECTIONS_JSON.read_text(encoding="utf-8"))

    base = json.loads((WEB_261130 / "map-evidence-261130.json").read_text(encoding="utf-8"))
    timestamps = json.loads((DATASET_1280 / "timestamps.json").read_text(encoding="utf-8"))
    cam = json.loads((DATASET_1280 / "camera_info.json").read_text(encoding="utf-8"))
    K = np.asarray(cam["intrinsics"], dtype=float)
    W, H = int(cam["width"]), int(cam["height"])
    poses = np.loadtxt(DATASET_1280 / "pose/poses.txt").reshape(-1, 4, 4)
    cam_xy = poses[::10, :2, 3]

    conn = sqlite3.connect(SQLITE_GDINO)
    sources = {r[0]: json.loads(r[1]) for r in conn.execute("SELECT id, payload FROM memory_records WHERE kind='source'").fetchall()}
    latest_states: dict[str, dict] = {}
    for subj, payload_str in conn.execute(
        "SELECT subject, payload FROM memory_records WHERE kind='state' ORDER BY committed ASC, rowid ASC"
    ).fetchall():
        latest_states[str(subj)] = json.loads(payload_str)
    states = [st for st in latest_states.values() if st.get("status") != "merged_duplicate"]
    conn.close()

    dsg_nodes = {}
    if DSG_V2_PATH.is_file():
        for n in json.loads(DSG_V2_PATH.read_text(encoding="utf-8")).get("nodes", []):
            dsg_nodes[str(n["id"])] = n

    zh_cache_path = HERE / "verification/gdino-sam2-zh-cache.json"
    zh_map = json.loads(zh_cache_path.read_text(encoding="utf-8")) if zh_cache_path.is_file() else {}
    vlm_log_path = HERE / "verification/vlm-review-gdino-sam2.jsonl"
    vlm_by_desc: dict[str, dict] = {}
    if vlm_log_path.is_file():
        for line in vlm_log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = str(rec.get("old_description") or "").strip()
                if key and isinstance(rec.get("vlm"), dict):
                    vlm_by_desc[key] = rec["vlm"]
            except Exception:
                pass

    objects_out = []
    frame_cache: dict[int, tuple[str | None, Image.Image | None]] = {}
    box_refiner = GDINOBoxRefiner(GDINO_DIR)

    for st in states:
        subject = str(st["subject"])
        native_objs = st.get("native_objects") or []
        native_ids = [str(x.get("node_id") or x) for x in native_objs if x]
        m_id = re.search(r":dsg:(\d+)$", subject)
        primary_nid = m_id.group(1) if m_id else (native_ids[0] if native_ids else subject)

        cls = str(st.get("class_name") or "unclassified")
        cls_zh = CLASS_ZH.get(cls, cls)
        mob = str(st.get("mobility") or "movable")
        mob_init = str(st.get("mobility_initial") or mob)
        mob_method = str(st.get("mobility_method") or "category_fallback")
        mob_reason = str(st.get("mobility_reason") or "")
        pos = [round(float(x), 4) for x in (st.get("position_m") or [0.0, 0.0, 0.0])]
        pos_np = np.asarray(pos, dtype=float)
        vi = st.get("valid_interval") or [None, None]
        desc_en = str(st.get("description") or "").strip()

        # Check if any merged native node has a DAAAM-generated native mesh_depth_crop thumbnail
        best_frame = None
        best_box = None
        th_kind = "frame_context"
        for nid in [primary_nid, *native_ids]:
            dn = dsg_nodes.get(nid)
            if not dn:
                continue
            th = (dn.get("attributes", {}).get("metadata") or {}).get("thumbnail") or {}
            fi = th.get("frame_index")
            bx = th.get("crop_xyxy")
            tk = th.get("kind") or ""
            if isinstance(fi, int) and isinstance(bx, list) and len(bx) == 4 and tk != "frame_context":
                best_frame, best_box, th_kind = fi, [int(round(v)) for v in bx], tk
                break

        # Gather candidate observed frames across all merged native objects
        cand_frames = []
        for no in native_objs:
            for hm in (no.get("history_matches") or []):
                fi = hm.get("frame_index")
                if isinstance(fi, int) and 0 <= fi < len(poses):
                    cand_frames.append(fi)
        if not cand_frames:
            for sid in st.get("source_ids", []):
                rec = sources.get(sid)
                if rec and isinstance(rec.get("frame_index"), int):
                    cand_frames.append(rec["frame_index"])
        cand_frames = sorted(set(cand_frames))

        if best_frame is None:
            best_z = 999.0
            step = max(1, len(cand_frames) // 12)
            for fi in cand_frames[::step]:
                proj = project_3d_to_box(pos_np, poses[fi], K, W, H)
                if proj is not None:
                    bx, z = proj
                    if abs(z - 3.5) < abs(best_z - 3.5):
                        best_frame, best_box, best_z, th_kind = fi, bx, z, "position_projection_crop"
            if best_frame is None and cand_frames:
                best_frame = cand_frames[len(cand_frames) // 2]

        correction = corrections["objects"].get(primary_nid)
        need_refine = th_kind in {"position_projection_crop", "frame_context"}
        if not need_refine and best_box is not None and th_kind == "mesh_depth_crop":
            bw_cur, bh_cur = best_box[2] - best_box[0], best_box[3] - best_box[1]
            if min(bw_cur, bh_cur) < 32:
                need_refine = True
        if correction:
            best_frame, best_box, th_kind = correction["frame"], correction["box"], "manual_review_crop"
        elif need_refine and box_refiner.ok:
            probe_frames = []
            if best_frame is not None:
                probe_frames.append(best_frame)
            for fi in cand_frames[::max(1, len(cand_frames) // 8)]:
                if fi not in probe_frames:
                    probe_frames.append(fi)
            best_cand = None
            for fi in probe_frames[:5]:
                proj = project_3d_to_box(pos_np, poses[fi], K, W, H)
                if proj is None:
                    continue
                if fi not in frame_cache:
                    frame_cache[fi] = ensure_frame_json(fi, timestamps, asset_dirs)
                _, probe_im = frame_cache[fi]
                if probe_im is None:
                    continue
                R_f, t_f = poses[fi][:3, :3], poses[fi][:3, 3]
                p_cam_f = R_f.T @ (pos_np - t_f)
                uv_f = (float(K[0, 0] * p_cam_f[0] / p_cam_f[2] + K[0, 2]), float(K[1, 1] * p_cam_f[1] / p_cam_f[2] + K[1, 2]))
                refined = box_refiner.refine(probe_im, cls, uv_f)
                if refined is not None:
                    rbox, rscore = refined
                    rarea = (rbox[2] - rbox[0]) * (rbox[3] - rbox[1])
                    cand_rank = (rscore, min(rarea, 160 * 160))
                    if best_cand is None or cand_rank > best_cand[0]:
                        best_cand = (cand_rank, fi, rbox)
            if best_cand is not None:
                _, best_frame, best_box = best_cand
                th_kind = "gdino_refined_crop"

        frame_url = crop_url = None
        if best_frame is not None:
            if best_frame not in frame_cache:
                frame_cache[best_frame] = ensure_frame_json(best_frame, timestamps, asset_dirs)
            frame_url, im = frame_cache[best_frame]
            if im is not None:
                if best_box is not None:
                    x0, y0, x1, y1 = best_box
                    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
                    px, py = int(bw * 0.25), int(bh * 0.25)
                    cx0, cy0 = max(0, x0 - px), max(0, y0 - py)
                    cx1, cy1 = min(W, x1 + px), min(H, y1 + py)
                    crop_im = im.crop((cx0, cy0, cx1, cy1)).copy()
                    ImageDraw.Draw(crop_im).rectangle([x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0], outline=(255, 110, 0), width=3)
                    crop_url = image_to_data_url(crop_im, maxsize=(260, 200), quality=78)
                else:
                    crop_url = image_to_data_url(im, maxsize=(260, 200), quality=75)

        # Write native_details_url JSON so the right-hand panel renders the full DSG native record table
        dn = dsg_nodes.get(primary_nid) or (dsg_nodes.get(native_ids[0]) if native_ids else None)
        detail_fname = f"{ASSET_PREFIX}{primary_nid}-details.json"
        if dn is not None:
            a = dn.get("attributes") or {}
            m = a.get("metadata") or {}
            bb = a.get("bounding_box") or {}
            mesh_d = a.get("mesh") or {}
            detail_payload = {
                "details": {
                    "node_id": str(dn["id"]),
                    "layer": dn.get("layer", 2),
                    "partition": dn.get("partition", 0),
                    "native_type": a.get("type", "KhronosObjectAttributes"),
                    "semantic_label": a.get("semantic_label", ""),
                    "position": a.get("position", pos),
                    "bounding_box": {
                        "type": bb.get("type", "INVALID"),
                        "center": bb.get("world_P_center") or bb.get("center") or [0.0, 0.0, 0.0],
                        "dimensions": bb.get("dimensions") or [0.0, 0.0, 0.0],
                    },
                    "mesh": {
                        "vertices": len(mesh_d.get("vertices") or []),
                        "faces": len(mesh_d.get("faces") or []),
                        "colored": bool(mesh_d.get("has_colors")),
                    },
                    "first_observed_ns": [str(x) for x in (a.get("first_observed_ns") or [])],
                    "last_observed_ns": [str(x) for x in (a.get("last_observed_ns") or [])],
                    "observations": [
                        {"frame": fi, "timestamp": float(timestamps[fi]) if 0 <= fi < len(timestamps) else None}
                        for fi in cand_frames[:30]
                    ],
                    "trajectory": {
                        "positions": len(a.get("trajectory_positions") or []),
                        "timestamps": len(a.get("trajectory_timestamps") or []),
                        "dynamic_points": len(a.get("dynamic_object_points") or []),
                    },
                    "states": {
                        "is_active": bool(a.get("is_active", False)),
                        "is_predicted": bool(a.get("is_predicted", False)),
                        "registered": bool(a.get("registered", False)),
                    },
                    "metadata_keys": sorted(m.keys()),
                    "source": str(DSG_V2_PATH),
                }
            }
            for d_out in asset_dirs:
                atomic_write_json(d_out / detail_fname, detail_payload)
        else:
            detail_fname = None

        vlm_rec = vlm_by_desc.get(desc_en) if mob_method == "vlm" else None
        vlm_name_zh = str((vlm_rec or {}).get("name_zh") or "").strip()
        if re.search(r"女人|男人|女子|男子|行人|人员|骑车人|小朋友|老人|人$", vlm_name_zh):
            vlm_name_zh = ""
        base_desc_zh = zh_map.get(desc_en, desc_en)
        if mob_method == "vlm":
            display_name_zh = vlm_name_zh or cls_zh
            display_desc_zh = f"【VLM 视觉复核】{mob_reason}" + (f"（原 DAM 描述：{base_desc_zh}）" if base_desc_zh else "")
        elif mob_method == "human_review":
            display_name_zh = cls_zh
            display_desc_zh = f"【人工复核修正】{mob_reason}" + (f"（原 DAM 描述：{base_desc_zh}）" if base_desc_zh else "")
        else:
            display_name_zh = cls_zh
            display_desc_zh = base_desc_zh

        merged_cnt = max(len(native_ids), 1)
        dist_to_path = round(float(np.min(np.linalg.norm(cam_xy - pos_np[:2], axis=1))), 1)
        review_parts = [
            f"GroundingDINO+SAM2 实体类别：{cls_zh} ({cls}) · 可移动性：{('不可移动 immovable' if mob == 'immovable' else '可移动 movable')}（判定：{mob_method}）· 距采集路线约 {dist_to_path} m",
        ]
        if mob_reason and mob_method == "vlm":
            review_parts.append(f"VLM 依据：{mob_reason}")
        if merged_cnt > 1:
            review_parts.append(f"已空间合并 {merged_cnt} 个原生节点：{', '.join(n[-6:] for n in native_ids[:6])}")

        objects_out.append({
            "id": primary_nid,
            "entity_subject": subject,
            "class_name": cls,
            "class_zh": cls_zh,
            "mobility": mob,
            "mobility_initial": mob_init,
            "mobility_changed": bool(st.get("mobility_changed", False)),
            "mobility_method": mob_method,
            "mobility_reason": mob_reason,
            "key_facility": bool(st.get("key_facility", False)),
            "merged_native_count": merged_cnt,
            "merged_native_ids": native_ids,
            "source_kind": "merged_261202" if merged_cnt > 1 else "fg_merged",
            "in_safety_curated": bool(st.get("key_facility", False)),
            "description": desc_en,
            "position": pos,
            "dimensions": [0.55, 0.55, 0.70],
            "observations": max(len(cand_frames), 1),
            "dist_to_path_m": dist_to_path,
            "first": vi[0],
            "last": vi[1],
            "region": "",
            "safety": {
                "name_zh": display_name_zh,
                "name_en": cls.replace("_", " ").title(),
                "category_zh": cls_zh,
                "description_zh": display_desc_zh,
                "review_note_zh": "；".join(review_parts),
            },
            "native_node_url": None,
            "native_details_url": detail_fname,
            "box_segments": make_obb_segments(pos),
            "crop": crop_url,
            "frame": best_frame,
            "frame_url": frame_url,
            "box": best_box,
            "thumbnail_kind": th_kind,
        })

    for obj_i, obj_item in enumerate(objects_out, 1):
        obj_item["index"] = obj_i

    # Load cross-session object state change events (08-13 vs 08-27) + rich single-session events
    events_out = []
    from PIL import ImageFont
    try:
        ev_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        ev_font = ImageFont.load_default()

    def _stamp_ev(im_in: Image.Image, text: str, bg=(24, 57, 67)) -> Image.Image:
        out = im_in.copy()
        dr = ImageDraw.Draw(out)
        tb = dr.textbbox((8, 8), text, font=ev_font)
        dr.rectangle([tb[0] - 4, tb[1] - 3, tb[2] + 6, tb[3] + 3], fill=bg)
        dr.text((8, 8), text, fill=(255, 255, 255), font=ev_font)
        return out

    xsession_raw = []
    if XSESSION_CHANGES_JSON.is_file():
        xsession_raw.extend(json.loads(XSESSION_CHANGES_JSON.read_text(encoding="utf-8")).get("events") or [])
    p2_inc = json.loads(PHASE2_INC_JSON.read_text(encoding="utf-8")) if PHASE2_INC_JSON.is_file() else {}
    # Deduplicate large newly-appeared buses/cars within 8m/4m
    for aev in p2_inc.get("appeared_events") or []:
        apos = aev.get("position") or [0, 0]
        rad = 8.0 if aev.get("class_name") == "bus" else 4.0
        if any(e.get("class_name") == aev.get("class_name") and e.get("change_type") == "appeared" and math.hypot((e.get("position") or [0,0])[0] - apos[0], (e.get("position") or [0,0])[1] - apos[1]) <= rad for e in xsession_raw):
            continue
        xsession_raw.append(aev)

    def append_cross_events(raw_events, target, apply_review):
        for xev in raw_events:
            f1 = int(xev.get("frame_before") or 0)
            f2 = int(xev.get("frame_after") or 0)
            correction = corrections["events"].get(str(xev.get("id")), {}) if apply_review else {}
            if correction.get("frames") != [f1, f2]:
                correction = {}
            xev = {**xev, **correction}
            status = xev.get("status") or "observed"
            reason = xev.get("review_reason") or ""
            required_frames = {"appeared": "clear_frames_before", "departed": "clear_frames_after"}.get(xev.get("change_type"))
            if status == "observed" and required_frames and len(xev.get(required_frames) or []) < 2:
                status = "pending_review"
                reason = "原结果缺少两帧可见性与重检证据，需补证后再计入跨期变化。"
            inactive = status in {"pending_review", "rejected"}
            paired = status == "review_corrected" and bool(correction.get("boxes_before"))
            bxs1 = xev.get("boxes_before") or ([xev["box_before"]] if xev.get("box_before") else [])
            bxs2 = xev.get("boxes_after") or ([xev["box_after"]] if xev.get("box_after") else [])
            is_grp = bool(xev.get("is_group"))
            n1 = len(bxs1) if paired else int(xev.get("count_before", len(bxs1)))
            n2 = len(bxs2) if paired else int(xev.get("count_after", len(bxs2)))
            pair_colors = [(255, 94, 20), (0, 224, 255)]
            if f1 not in frame_cache:
                frame_cache[f1] = ensure_frame_json(f1, timestamps, asset_dirs)
            furl1, im1 = frame_cache[f1]
            p2 = DATASET_0827 / "rgb" / f"{f2:06d}.png"
            im2 = Image.open(p2).convert("RGB") if p2.is_file() else None
            before_url, after_url = None, None
            vb_list = xev.get("views_before") or []
            va_list = xev.get("views_after") or []
            if is_grp and vb_list and va_list:
                tags = ["头", "中", "尾"]
                def _stitch(vlist, ds_dir, col, prefix, bg):
                    rows = []
                    for r_i, vr in enumerate(vlist[:3]):
                        rp = ds_dir / "rgb" / f"{int(vr['frame']):06d}.png"
                        if not rp.is_file():
                            continue
                        imr = Image.open(rp).convert("RGB")
                        drr = ImageDraw.Draw(imr)
                        for bx in vr.get("boxes") or []:
                            if len(bx) == 4:
                                drr.rectangle([int(v) for v in bx], outline=col, width=5)
                        tag = tags[r_i] if r_i < len(tags) else str(r_i + 1)
                        rows.append(_stamp_ev(imr.resize((480, 270)), f"{prefix} {tag}部 f={vr['frame']}", bg=bg))
                    if not rows:
                        return None
                    out_im = Image.new("RGB", (480, 270 * len(rows)))
                    for i_r, rim in enumerate(rows):
                        out_im.paste(rim, (0, i_r * 270))
                    return image_to_data_url(out_im, quality=78)
                before_url = _stitch(vb_list, DATASET_1280, (255, 94, 20), f"08-13 ({n1}个)", (24, 57, 67))
                after_url = _stitch(va_list, DATASET_0827, (14, 165, 233), f"08-27 ({n2}个)", (190, 18, 60))
            else:
                if im1 is not None:
                    a1 = im1.copy()
                    dr1 = ImageDraw.Draw(a1)
                    for i, bx in enumerate(bxs1):
                        if len(bx) == 4:
                            dr1.rectangle([int(v) for v in bx], outline=pair_colors[i % len(pair_colors)] if paired else (255, 94, 20), width=5)
                    lbl1 = f"2026-08-13 ({n1}个) f={f1}" if is_grp else f"2026-08-13 f={f1}"
                    before_url = image_to_data_url(_stamp_ev(a1.resize((520, 292)), lbl1, bg=(24, 57, 67)), quality=80)
                if im2 is not None:
                    a2 = im2.copy()
                    dr2 = ImageDraw.Draw(a2)
                    for i, bx in enumerate(bxs2):
                        if len(bx) == 4:
                            dr2.rectangle([int(v) for v in bx], outline=pair_colors[i % len(pair_colors)] if paired else ((14, 165, 233) if is_grp else (255, 94, 20)), width=5)
                    lbl2 = f"2026-08-27 ({n2}个) f={f2}" if is_grp else f"2026-08-27 f={f2}"
                    after_url = image_to_data_url(_stamp_ev(a2.resize((520, 292)), lbl2, bg=(190, 18, 60)), quality=80)
            nearby = [] if inactive else (xev.get("nearby_objects") or [])
            nearby_str = f"{xev.get('name_zh','物体')} ({n1}→{n2}个)" if is_grp else f"{xev.get('name_zh','物体')}(#{xev.get('short_id','')})"
            if paired:
                nearby_str = "两处停车位，共 2 组车辆配对"
            label = str(xev.get("label") or "跨期物体变化")
            summary = str(xev.get("summary_zh") or "")
            if paired:
                label = "跨期物体变化 · 两处车位换车（08-13→08-27）"
            if inactive:
                review_label = "待补证" if status == "pending_review" else "已撤销"
                label = f"{review_label} · {xev.get('name_zh', '物体')}（08-13→08-27）"
                summary = reason
            additional_views = []
            if not apply_review:
                for period, dataset, primary, field in [
                    ("08-13", DATASET_1280, f1, "clear_frames_before"),
                    ("08-27", DATASET_0827, f2, "clear_frames_after"),
                ]:
                    for frame in xev.get(field) or []:
                        path = dataset / "rgb" / f"{frame:06d}.png"
                        if frame == primary or not path.is_file():
                            continue
                        with Image.open(path) as image:
                            thumb = _stamp_ev(image.convert("RGB").resize((520, 292)), f"2026-{period} f={frame}")
                        additional_views.append({"period": period, "frame": frame, "image": image_to_data_url(thumb, quality=80)})
            target.append({
                "id": str(xev.get("id")),
                "index": len(target) + 1,
                "session_tag": "xsession",
                "episode_kind": "change",
                "event_type": "object_state_change",
                "change_type": str(xev.get("change_type") or "departed"),
                "is_group": is_grp,
                "count_before": n1,
                "count_after": n2,
                "status": status,
                "original_label": str(xev.get("label") or "") if inactive else "",
                "clear_frames_before": xev.get("clear_frames_before") or [],
                "clear_frames_after": xev.get("clear_frames_after") or [],
                "activity_tag": str(xev.get("activity_tag") or "物体变化"),
                "label": label,
                "summary_zh": summary,
                "actor_desc": summary,
                "nearby_objects": nearby,
                "nearby_summary": nearby_str,
                "frame": f1,
                "frame_start": f1,
                "frame_end": f2,
                "frame_count": 2,
                "duration_s": 0.0,
                "displacement_m": 0.0,
                "max_conf": 1.0,
                "position": [round(float(v), 3) for v in (xev.get("position") or [0.0, 0.0, 0.0])[:3]],
                "first": xev.get("timestamp_before"),
                "last": xev.get("timestamp_after"),
                "frame_url": furl1,
                "crop": before_url,
                "full_thumb": after_url or before_url,
                "additional_views": additional_views,
            })

    append_cross_events(xsession_raw, events_out, apply_review=True)

    if VEHICLE_MOTION_JSON.is_file():
        vm_data = json.loads(VEHICLE_MOTION_JSON.read_text(encoding="utf-8"))
        for ev in vm_data.get("events") or []:
            if str(ev.get("status") or "") != "observed":
                continue
            f_start = int(ev.get("frame_start") or ev.get("frame") or 0)
            f_end = int(ev.get("frame_end") or f_start)
            ds_dir = DATASET_1280 if ev.get("session_tag", "p1") == "p1" else DATASET_P2
            if ev.get("session_tag", "p1") == "p1" and f_start not in frame_cache:
                frame_cache[f_start] = ensure_frame_json(f_start, timestamps, asset_dirs)
            furl = frame_cache[f_start][0] if f_start in frame_cache else None
            rgb_s = ds_dir / "rgb" / f"{f_start:06d}.png"
            rgb_e = ds_dir / "rgb" / f"{f_end:06d}.png"
            im_s = Image.open(rgb_s).convert("RGB") if rgb_s.is_file() else None
            im_e = Image.open(rgb_e).convert("RGB") if rgb_e.is_file() else im_s
            crop_url = full_thumb_url = None
            if im_s is not None:
                if ev.get("box_start"):
                    ImageDraw.Draw(im_s).rectangle([int(v) for v in ev["box_start"]], outline=(2, 132, 199), width=5)
                crop_url = image_to_data_url(im_s, maxsize=(480, 270), quality=80)
            if im_e is not None:
                if ev.get("box_end"):
                    ImageDraw.Draw(im_e).rectangle([int(v) for v in ev["box_end"]], outline=(2, 132, 199), width=5)
                full_thumb_url = image_to_data_url(im_e, maxsize=(480, 270), quality=80)
            events_out.append({
                "id": str(ev.get("id")),
                "index": len(events_out) + 1,
                "session_tag": str(ev.get("session_tag") or "p1"),
                "episode_kind": "action",
                "event_type": "dynamic_object_motion",
                "status": "observed",
                "activity_tag": str(ev.get("activity_tag") or "车辆行驶"),
                "label": str(ev.get("label") or "动态物体运动 · 车辆行驶"),
                "summary_zh": str(ev.get("summary_zh") or ""),
                "actor_desc": str(ev.get("summary_zh") or ""),
                "nearby_objects": [],
                "nearby_summary": f"车辆类型：{ev.get('vehicle_class', 'car')} · 均速 {ev.get('avg_speed_mps', 0)} m/s",
                "frame": f_start,
                "frame_start": f_start,
                "frame_end": f_end,
                "frame_count": int(ev.get("frame_count") or 2),
                "duration_s": float(ev.get("duration_s") or 0.0),
                "displacement_m": float(ev.get("displacement_m") or 0.0),
                "human_count": 0,
                "max_conf": 1.0,
                "position": [round(float(v), 3) for v in (ev.get("position") or [0.0, 0.0, 0.0])[:3]],
                "position_end": [round(float(v), 3) for v in (ev.get("position_end") or ev.get("position") or [0.0, 0.0, 0.0])[:3]],
                "first": ev.get("timestamp"),
                "last": ev.get("timestamp_end"),
                "frame_url": furl,
                "crop": crop_url,
                "full_thumb": full_thumb_url,
            })

    if RICH_EVENTS_JSON.is_file():
        rich_data = json.loads(RICH_EVENTS_JSON.read_text(encoding="utf-8"))
        for ev in rich_data.get("events") or []:
            ev_type = str(ev.get("event_type") or "human_activity")
            fi = int(ev.get("frame") or ev.get("frame_start") or 0)
            f_start = int(ev.get("frame_start") or fi)
            f_end = int(ev.get("frame_end") or fi)
            if fi not in frame_cache:
                frame_cache[fi] = ensure_frame_json(fi, timestamps, asset_dirs)
            furl, im = frame_cache[fi]
            crop_url, full_thumb_url = None, None
            if ev_type == "dynamic_object_motion" or (str(ev.get("id") or "").startswith("event:ledger:") and f_end > f_start):
                rgb_s = DATASET_1280 / "rgb" / f"{f_start:06d}.png"
                rgb_e = DATASET_1280 / "rgb" / f"{f_end:06d}.png"
                im_s = Image.open(rgb_s).convert("RGB") if rgb_s.is_file() else im
                im_e = Image.open(rgb_e).convert("RGB") if rgb_e.is_file() else im_s
                if im_s is not None:
                    crop_url = image_to_data_url(im_s, maxsize=(480, 270), quality=78)
                if im_e is not None:
                    full_thumb_url = image_to_data_url(im_e, maxsize=(480, 270), quality=78)
            elif im is not None:
                ann = im.copy()
                dr = ImageDraw.Draw(ann)
                col = (217, 119, 6) if ev_type == "human_object_interaction" else (147, 51, 234)
                best_bx, best_c = None, -1.0
                for b in ev.get("boxes") or []:
                    bx = b.get("bbox_xyxy") or []
                    cf = float(b.get("confidence") or 0.0)
                    if len(bx) == 4:
                        x0, y0, x1, y1 = [int(round(v)) for v in bx]
                        dr.rectangle([x0, y0, x1, y1], outline=col, width=4)
                        if cf > best_c:
                            best_c = cf
                            best_bx = [x0, y0, x1, y1]
                full_thumb_url = image_to_data_url(ann, maxsize=(560, 315), quality=78)
                if best_bx is not None:
                    x0, y0, x1, y1 = best_bx
                    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
                    px, py = max(int(bw * 0.6), 55), max(int(bh * 0.5), 45)
                    crop_url = image_to_data_url(
                        ann.crop((max(0, x0 - px), max(0, y0 - py), min(im.width, x1 + px), min(im.height, y1 + py))),
                        maxsize=(320, 220),
                        quality=80,
                    )
                crop_url = crop_url or full_thumb_url
            nearby = ev.get("nearby_objects") or []
            nearby_str = "、".join(f"{o['name_zh']}(#{o['short_id']}, {o['distance_m']}m)" for o in nearby) if nearby else "5.5m内无已建图固定物体（开阔道路）"
            events_out.append({
                "id": str(ev.get("id")),
                "index": len(events_out) + 1,
                "session_tag": "p1",
                "episode_kind": "action",
                "event_type": ev_type,
                "status": str(ev.get("status") or "observed"),
                "activity_tag": str(ev.get("activity_tag") or ""),
                "label": str(ev.get("label") or ""),
                "summary_zh": str(ev.get("summary_zh") or ""),
                "actor_desc": str(ev.get("summary_zh") or ""),
                "nearby_objects": nearby,
                "nearby_summary": nearby_str,
                "frame": fi,
                "frame_start": f_start,
                "frame_end": f_end,
                "frame_count": int(ev.get("frame_count") or 1),
                "duration_s": float(ev.get("duration_s") or 0.0),
                "displacement_m": float(ev.get("displacement_m") or 0.0),
                "max_conf": float(ev.get("max_conf") or 1.0),
                "position": [round(float(v), 3) for v in (ev.get("position") or [0.0, 0.0, 0.0])[:3]],
                "first": ev.get("timestamp"),
                "last": ev.get("timestamp_end") or ev.get("timestamp"),
                "frame_url": furl,
                "crop": crop_url,
                "full_thumb": full_thumb_url or crop_url,
            })

    def append_phase2_events(raw_events, target):
        for ev in raw_events:
            ev_type = str(ev.get("event_type") or "human_activity")
            fi = int(ev.get("frame") or ev.get("frame_start") or 0)
            f_start = int(ev.get("frame_start") or fi)
            f_end = int(ev.get("frame_end") or fi)
            p2_rgb = DATASET_0827 / "rgb" / f"{fi:06d}.png"
            im = Image.open(p2_rgb).convert("RGB") if p2_rgb.is_file() else None
            crop_url, full_thumb_url = None, None
            if im is not None:
                ann = im.copy()
                dr = ImageDraw.Draw(ann)
                col = (217, 119, 6) if ev_type == "human_object_interaction" else (147, 51, 234)
                best_bx, best_c = None, -1.0
                for b in ev.get("boxes") or []:
                    bx = b.get("bbox_xyxy") or []
                    cf = float(b.get("confidence") or 0.0)
                    if len(bx) == 4:
                        x0, y0, x1, y1 = [int(round(v)) for v in bx]
                        dr.rectangle([x0, y0, x1, y1], outline=col, width=4)
                        if cf > best_c:
                            best_c = cf
                            best_bx = [x0, y0, x1, y1]
                full_thumb_url = image_to_data_url(_stamp_ev(ann.resize((560, 315)), f"2026-08-27 f={fi}", bg=(15, 118, 110)), quality=78)
                if best_bx is not None:
                    x0, y0, x1, y1 = best_bx
                    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
                    px, py = max(int(bw * 0.6), 55), max(int(bh * 0.5), 45)
                    crop_url = image_to_data_url(
                        ann.crop((max(0, x0 - px), max(0, y0 - py), min(im.width, x1 + px), min(im.height, y1 + py))),
                        maxsize=(320, 220),
                        quality=80,
                    )
                crop_url = crop_url or full_thumb_url
            nearby = ev.get("nearby_objects") or []
            nearby_str = "、".join(f"{o['name_zh']}(#{o['short_id']}, {o['distance_m']}m)" for o in nearby) if nearby else "5.5m内无已建图固定物体（开阔道路）"
            target.append({
                "id": str(ev.get("id")),
                "index": len(target) + 1,
                "session_tag": "p2",
                "episode_kind": "action",
                "event_type": ev_type,
                "status": str(ev.get("status") or "observed"),
                "activity_tag": str(ev.get("activity_tag") or ""),
                "label": str(ev.get("label") or ""),
                "summary_zh": str(ev.get("summary_zh") or ""),
                "actor_desc": str(ev.get("summary_zh") or ""),
                "nearby_objects": nearby,
                "nearby_summary": nearby_str,
                "frame": fi,
                "frame_start": f_start,
                "frame_end": f_end,
                "frame_count": int(ev.get("frame_count") or 10),
                "duration_s": float(ev.get("duration_s") or 1.0),
                "displacement_m": 0.0,
                "max_conf": float(ev.get("max_conf") or 0.7),
                "position": [round(float(v), 3) for v in (ev.get("position") or [0.0, 0.0, 0.0])[:3]],
                "first": ev.get("timestamp"),
                "last": ev.get("timestamp_end") or ev.get("timestamp"),
                "frame_url": None,
                "crop": crop_url,
                "full_thumb": full_thumb_url or crop_url,
            })


    append_phase2_events(p2_inc.get("human_events") or [], events_out)

    recheck_events = []
    recheck_cross_path = RECHECK_DIR / XSESSION_CHANGES_JSON.name
    recheck_incremental_path = RECHECK_DIR / PHASE2_INC_JSON.name
    if recheck_cross_path.is_file() and recheck_incremental_path.is_file():
        recheck_cross = json.loads(recheck_cross_path.read_text(encoding="utf-8"))
        recheck_inc = json.loads(recheck_incremental_path.read_text(encoding="utf-8"))
        append_cross_events(recheck_cross.get("events") or [], recheck_events, apply_review=False)
        append_cross_events(recheck_inc.get("appeared_events") or [], recheck_events, apply_review=False)
        append_phase2_events(recheck_inc.get("human_events") or [], recheck_events)

    n_ev_review = sum(e["event_type"] == "object_state_change" and e["status"] in {"pending_review", "rejected"} for e in events_out)
    n_ev_xchg = sum(e["event_type"] == "object_state_change" for e in events_out) - n_ev_review
    n_ev_p2 = sum(1 for e in events_out if e.get("session_tag") == "p2")
    n_ev_hoi = sum(1 for e in events_out if e["event_type"] == "human_object_interaction")
    n_ev_dyn = sum(1 for e in events_out if e["event_type"] == "dynamic_object_motion")
    n_ev_hum = sum(1 for e in events_out if e["event_type"] == "human_activity")

    n_all = len(objects_out)
    n_ev = len(events_out) - n_ev_review
    n_bench = sum(1 for o in objects_out if o["class_name"] == "bench")
    n_car = sum(1 for o in objects_out if o["class_name"] in {"car", "bus"})
    n_box = sum(1 for o in objects_out if o["class_name"] in {"electrical_box", "cabinet", "fire_cabinet"})
    n_cone = sum(1 for o in objects_out if o["class_name"] in {"traffic_cone", "barrier"})
    n_sign = sum(1 for o in objects_out if o["class_name"] in {"sign", "temporary_sign", "emergency_sign"})
    n_immov = sum(1 for o in objects_out if o["mobility"] == "immovable")
    n_mov = sum(1 for o in objects_out if o["mobility"] == "movable")
    n_uncls = sum(1 for o in objects_out if o["class_name"] == "unclassified")
    n_near12 = sum(1 for o in objects_out if o["dist_to_path_m"] <= 12.0)

    light_mesh = decimate_mesh_voxel(base["mesh"], voxel_m=0.85)
    mesh_v_cnt, mesh_f_cnt = len(light_mesh["v"]), len(light_mesh["f"])

    payload = {
        "meta": {
            **base["meta"],
            "session_id": f"{SESSION} (GroundingDINO + SAM2.1-B 全量重跑版)",
            "objects_count": n_all,
            "events_count": n_ev,
            "event_review_count": n_ev_review,
            "immovable_count": n_immov,
            "movable_count": n_mov,
            "benches_count": n_bench,
            "unclassified_count": n_uncls,
            "mesh_vertices_light": mesh_v_cnt,
            "mesh_faces_light": mesh_f_cnt,
        },
        "mesh": light_mesh,
        "camera": base["camera"],
        "regions": base["regions"],
        "places": base["places"],
        "objects": objects_out,
        "events": events_out,
        "recheck_events": recheck_events,
    }

    tpl = TEMPLATE_261130.read_text(encoding="utf-8")
    tpl = tpl.replace(
        ".audit-card.mark-wrong{border-color:#dc2626;background:#fef5f5}",
        ".audit-card.mark-wrong{border-color:#dc2626;background:#fef5f5}\n"
        ".audit-card.mark-bad_box{border-color:#7c3aed;background:#f7f3ff}\n"
        ".audit-card.mark-no_person{border-color:#dc2626;background:#fef2f2}\n"
        ".audit-card.is-ev-xchg{border-color:#e11d48;background:#fff5f7}\n"
        ".audit-card.is-ev-dyn{border-color:#0284c7;background:#f4fbff}\n"
        ".audit-card.is-ev-hoi{border-color:#d97706;background:#fffdf5}\n"
        ".badge-xchg{background:#ffe4e6;color:#9f1239;border:1px solid #fda4af}\n"
        ".audit-card.ev-selected{outline:3px solid #ff5e14;box-shadow:0 4px 16px rgba(255,94,20,.22)}\n"
        ".ev-imgs{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:6px 0}\n"
        ".ev-imgs img{width:100%;height:150px;object-fit:contain;background:#eef3f0;border-radius:6px;border:1px solid #dde6e2;cursor:zoom-in}\n"
        ".ev-summary{font-size:13.5px;color:#143844;background:#f7faf8;border-left:3px solid #207d7e;padding:6px 9px;border-radius:4px;margin:4px 0}\n"
        ".ev-kv{display:grid;grid-template-columns:78px 1fr;gap:3px 6px;font-size:12px;color:#355661;background:#fafcfb;padding:6px 8px;border-radius:6px;border:1px solid #e6eeea;margin:4px 0}\n"
        ".ev-kv b{color:#1d444d}\n"
        ".badge-hoi{background:#fef3c7;color:#92400e;border:1px solid #fcd34d}\n"
        ".badge-dyn{background:#e0f2fe;color:#075985;border:1px solid #7dd3fc}\n"
        ".badge-hum{background:#f3e8ff;color:#6b21a8;border:1px solid #d8b4fe}\n"
        ".badge-obj{background:#eef2ff;color:#3730a3;border:1px solid #c7d2fe}\n"
        ".ev-modal{position:fixed;inset:0;background:rgba(12,24,30,.82);display:none;align-items:center;justify-content:center;z-index:9999;padding:18px}\n"
        ".ev-modal.open{display:flex}\n"
        ".ev-modal-box{background:#fff;border-radius:10px;max-width:1460px;width:100%;max-height:94vh;overflow:auto;padding:16px}\n"
        ".ev-modal-box img{width:100%;height:auto;border-radius:6px;display:block}\n"
        ".ev-modal-pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}\n"
        "@media(max-width:860px){.ev-modal-pair{grid-template-columns:1fr}}\n"
        ".ev-modal-col{background:#f7faf8;border:1px solid #d5e0db;border-radius:8px;padding:8px}\n"
        ".ev-modal-col b{display:block;font-size:13px;color:#183943;margin-bottom:6px}\n"
        ".ev-modal-desc{margin-top:10px;padding:8px 12px;background:#f4f8f6;border-left:4px solid #207d7e;border-radius:4px;font-size:14px;color:#143844}",
    )
    tpl = tpl.replace(
        ".audit-card-actions button.mark-active-wrong{background:#dc2626;color:#fff;border-color:#dc2626}",
        ".audit-card-actions button.mark-active-wrong{background:#dc2626;color:#fff;border-color:#dc2626}\n"
        ".audit-card-actions button.mark-active-bad_box{background:#7c3aed;color:#fff;border-color:#7c3aed}\n"
        ".audit-card-actions button.mark-active-no_person{background:#dc2626;color:#fff;border-color:#dc2626}",
    )
    tpl = tpl.replace(
        ".layout{display:grid;grid-template-columns:320px minmax(420px,1fr) 340px;gap:14px;padding:14px}",
        ".layout{display:grid;grid-template-columns:320px minmax(420px,1fr) 360px;gap:14px;padding:14px;align-items:start}\n"
        ".panel.detail{max-height:calc(66vh + 185px);min-height:660px;overflow-y:auto;overscroll-behavior:contain;scrollbar-gutter:stable}\n"
        "@media(max-width:1150px){.panel.detail{max-height:none;min-height:0;overflow-y:visible}}",
    )
    tpl = tpl.replace(
        '<a href="全期地图-20260813_152548.html" style="margin-right:14px">对比第一期半尺寸版 (640×360) ↗</a>',
        '',
    )
    tpl = tpl.replace(
        '<a href="DAAAM与LT-Mem当前进展汇报.html#maps">返回汇报</a>',
        '',
    )
    tpl = tpl.replace(
        '<a id="debug" target="_blank" rel="noopener">对比第一期原版 ↗</a>',
        '<a id="debug" class="hidden" target="_blank" rel="noopener"></a>',
    )
    tpl = tpl.replace(
        '<button data-tab="environment" class="active">① 看环境与路线</button>',
        '<button data-tab="environment" class="hidden">① 看环境与路线</button>',
    )
    tpl = tpl.replace(
        '<button data-tab="regions">② 看小地点如何聚合</button>',
        '<button data-tab="regions" class="hidden">② 看小地点如何聚合</button>',
    )
    tpl = tpl.replace(
        '<button data-tab="objects">③ 找对象与原始画面</button>',
        f'<button data-tab="objects" class="active">📦 物体记忆巡检（{n_all}个）</button>',
    )
    tpl = tpl.replace(
        '<button data-tab="quality">④ 判断哪里还不可靠</button>',
        '<button data-tab="events">📅 事件记忆巡检</button>\n  <button data-tab="quality" class="hidden">④ 判断哪里还不可靠</button>',
    )
    tpl = tpl.replace(
        '<label><input type="checkbox" id="layer-objects"> 对象候选位置</label>',
        f'<label><input type="checkbox" id="layer-objects"> 物体节点（{n_all}个，按类别分色）</label>\n'
        '      <div style="margin:6px 0 6px 18px;padding:7px 9px;background:#f7faf8;border:1px solid #d5e0db;border-radius:7px;font-size:12px;line-height:1.7;color:#274952">\n'
        '        <div style="font-weight:700;margin-bottom:2px;color:#143844">物体节点颜色图例：</div>\n'
        '        <div style="display:grid;grid-template-columns:1fr 1fr;gap:1px 6px">\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ef4444;margin-right:4px"></i>消防柜/器材</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#16a34a;margin-right:4px"></i>园区长椅</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#2563eb;margin-right:4px"></i>汽车/大巴</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#f97316;margin-right:4px"></i>路锥/围挡</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#eab308;margin-right:4px"></i>标牌/警示牌</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#9333ea;margin-right:4px"></i>配电/柜箱</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#06b6d4;margin-right:4px"></i>井盖/格栅</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ec4899;margin-right:4px"></i>垃圾桶/推车</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#64748b;margin-right:4px"></i>其他/未分类</span>\n'
        '          <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#ff2d55;border:2px solid #ffe082;margin-right:3px;vertical-align:-1px"></i>当前选中</span>\n'
        '        </div>\n'
        '      </div>',
    )
    tpl = tpl.replace(
        "objects:['查找安全器材与前景物体','默认优先展示安全与重点器材（含从背景/合并前找回的灭火器、消防标识与路锥），可切换全部 158 个前景物体。'],",
        f"objects:['物体记忆节点（{n_all}个）','按类别分色显示全部静态物体节点。鼠标悬停地图上的节点可在右侧即时预览，点击则锁定高亮并定位下方卡片。'],",
    )
    tpl = tpl.replace(
        "title.textContent=`#${idx+1} `+(o.safety?.name_zh||o.description.slice(0,60));",
        "title.textContent=`#${o.index||(idx+1)} `+(o.safety?.name_zh||o.description.slice(0,60));",
    )
    tpl = tpl.replace(
        "            im.src=o.crop;im.loading='lazy';\n"
        "            im.alt=o.thumbnail_kind==='frame_context'?'原图整帧参考':'候选位置附近的原图裁剪';\n"
        "            top.append(im);",
        "            im.src=o.crop;im.loading='lazy';\n"
        "            im.style.cursor='zoom-in';im.title='点击放大查看高清原图';\n"
        "            im.alt=o.thumbnail_kind==='frame_context'?'原图整帧参考':'候选位置附近的原图裁剪';\n"
        "            im.onclick=e=>{e.stopPropagation();openObjectZoom(o);};\n"
        "            top.append(im);",
    )
    tpl = tpl.replace(
        "$('detail-title').textContent=o.safety?.category_zh==='消防器材与标识'?'🚒 消防器材 / 安全对象详情':o.safety?'安全与对象详情':'对象片段 '+o.id;",
        "$('detail-title').textContent=`📦 物体节点详情 · #${o.index||''} (ID ${String(o.id).slice(-6)})`;",
    )
    tpl = tpl.replace(
        "$('object-name').textContent=o.safety?[o.safety.name_zh,o.safety.name_en].filter(Boolean).join(' / '):'';",
        "$('object-name').textContent=(o.index?`#${o.index} `:'')+(o.safety?[o.safety.name_zh,o.safety.name_en].filter(Boolean).join(' / '):'');",
    )
    tpl = tpl.replace(
        "        for(const o of activePool()){\n"
        "            const isFire=o.safety?.category_zh==='消防器材与标识';\n"
        "            const isDyn=Boolean(EXTRAS.dynamic_by_id[String(o.id)]);\n"
        "            const col=isDyn?'#0284c7':isFire?'#e02424':o.source_kind==='fe_raw'?'#8b5cf6':'#d58a27';\n"
        "            dot(projection2D(o.position),o===currentObject?6:isFire||isDyn?5.2:3.0,col,o===currentObject||isFire||isDyn);\n"
        "        }",
        "        for(const o of activePool()){\n"
        "            if(o===currentObject)continue;\n"
        "            const col=objClassColor(o);\n"
        "            const isHov=(o===hoveredObject);\n"
        "            const p2d=projection2D(o.position);\n"
        "            dot(p2d,isHov?7.0:4.4,col,isHov||o.class_name==='fire_cabinet'||o.class_name==='bench');\n"
        "            if(isHov){c.save();c.beginPath();c.arc(p2d[0],p2d[1],11,0,Math.PI*2);c.lineWidth=2.5;c.strokeStyle='#06b6d4';c.stroke();c.restore();}\n"
        "        }\n"
        "        if(currentObject&&currentObject.position){\n"
        "            const op=projection2D(currentObject.position);\n"
        "            c.save();\n"
        "            c.beginPath();c.arc(op[0],op[1],16,0,Math.PI*2);c.fillStyle='rgba(255,45,85,0.22)';c.fill();c.lineWidth=3;c.strokeStyle='#ffffff';c.stroke();\n"
        "            c.beginPath();c.arc(op[0],op[1],9,0,Math.PI*2);c.fillStyle='#ff2d55';c.fill();c.lineWidth=2.5;c.strokeStyle='#ffe082';c.stroke();\n"
        "            const otag='#'+(currentObject.index||'')+' '+(currentObject.safety?.name_zh||'');\n"
        "            c.font='bold 12px system-ui,sans-serif';const otw=c.measureText(otag).width+12;\n"
        "            c.fillStyle='#183943';c.fillRect(op[0]-otw/2,op[1]-33,otw,18);\n"
        "            c.fillStyle='#ffe082';c.fillText(otag,op[0]-otw/2+6,op[1]-20);\n"
        "            c.restore();\n"
        "        }",
    )
    tpl = tpl.replace(
        '<label><input type="checkbox" id="layer-unmerged"> 合并前未合并物体（1,205个，紫点）</label>',
        '<label><input type="checkbox" id="layer-events"> 结构化事件记忆点（按类型分色）</label>\n'
        '      <label class="hidden"><input type="checkbox" id="layer-unmerged"> 未合并</label>\n'
        '      <div style="margin:6px 0 4px 18px;padding:7px 9px;background:#f7faf8;border:1px solid #d5e0db;border-radius:7px;font-size:12px;line-height:1.75;color:#274952">\n'
        '        <div style="font-weight:700;margin-bottom:2px;color:#143844">事件点颜色图例：</div>\n'
        f'        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#e11d48;margin-right:6px"></span><b>玫红点</b>：跨期物体变化（08-13→08-27）</div>\n'
        f'        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#d97706;margin-right:6px"></span><b>橙点</b>：人-物交互事件</div>\n'
        f'        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#9333ea;margin-right:6px"></span><b>紫点</b>：人物活动事件</div>\n'
        f'        <div><span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#0284c7;margin-right:6px"></span><b>蓝点</b>：动态物体运动</div>\n'
        '        <div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#ff2d55;border:2px solid #ffe082;margin-right:5px;vertical-align:-1px"></span><b>红心黄圈+#号</b>：当前选中（青虚线连关联物体）</div>\n'
        '      </div>',
    )
    tpl = tpl.replace(
        '<p class="muted" id="map-caption">',
        '<div style="display:flex;flex-wrap:wrap;gap:10px 14px;align-items:center;font-size:12px;color:#244852;background:#f4f8f6;border:1px solid #d5e0db;border-radius:7px;padding:6px 10px;margin:6px 0 4px">\n'
        '      <b>地图事件图例：</b>\n'
        f'      <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#e11d48;margin-right:4px"></i>跨期物体变化</span>\n'
        f'      <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#d97706;margin-right:4px"></i>人-物交互</span>\n'
        f'      <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#9333ea;margin-right:4px"></i>人物活动</span>\n'
        f'      <span><i style="display:inline-block;width:9px;height:9px;border-radius:50%;background:#0284c7;margin-right:4px"></i>动态物体</span>\n'
        '      <span><i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#ff2d55;border:2px solid #ffe082;margin-right:4px;vertical-align:-1px"></i>当前选中（青虚线连关联物体）</span>\n'
        '    </div>\n'
        '    <p class="muted" id="map-caption">',
    )
    tpl = tpl.replace(
        """      <select id="object-scope" style="min-width:290px">
        <option value="all" selected>📚 全部收录对象（158 前景 + 找回安全器材与长椅）</option>
        <option value="safety">🛡️ 安全与重点设施精选（含消防/长椅/柜箱/路锥）</option>
        <option value="merged">📦 在线合并后前景物体（158个）</option>
        <option value="dynamic">🏃 动态物体（10个，带轨迹点）</option>
        <option value="unmerged">🧩 合并前未合并物体（1,205个）</option>
      </select>""",
        f"""      <select id="object-scope" style="min-width:300px">
        <option value="all" selected>📚 全部 GroundingDINO+SAM2 实体（{n_all}个 · 0人/0碎片）</option>
        <option value="safety">🛡️ 重点设施（长椅/柜箱/路锥/标牌/井盖）</option>
        <option value="immovable">🔒 仅不可移动物体（immovable · {n_immov}个）</option>
        <option value="movable">🚚 仅可移动物体（movable · {n_mov}个）</option>
      </select>""",
    )
    tpl = tpl.replace(
        """    <div id="diag-pills" class="audit-pills">
      <button type="button" class="audit-pill active" data-diag="all">全部</button>
      <button type="button" class="audit-pill" data-diag="fire">🔥 消防器材/标识</button>
      <button type="button" class="audit-pill" data-diag="bench">🪑 园区长椅</button>
      <button type="button" class="audit-pill" data-diag="box">⚡ 配电/金属柜箱</button>
      <button type="button" class="audit-pill" data-diag="cone">🚧 路锥/围挡</button>
      <button type="button" class="audit-pill" data-diag="sign">🪧 警示/标牌</button>
      <button type="button" class="audit-pill" data-diag="car_part">🚗 疑似车辆零件过分割</button>
      <button type="button" class="audit-pill" data-diag="cloth_part">👕 疑似衣物/人体过分割</button>
      <button type="button" class="audit-pill" data-diag="marked_issue">⚠️ 仅看已标异常</button>
    </div>""",
        f"""    <div id="diag-pills" class="audit-pills">
      <button type="button" class="audit-pill active" data-diag="all">全部 ({n_all})</button>
      <button type="button" class="audit-pill" data-diag="near12">📍 路线 12m 内 ({n_near12})</button>
      <button type="button" class="audit-pill" data-diag="bench">🪑 园区长椅 ({n_bench})</button>
      <button type="button" class="audit-pill" data-diag="car">🚗 整车/大巴 ({n_car})</button>
      <button type="button" class="audit-pill" data-diag="box">⚡ 柜箱/消防柜 ({n_box})</button>
      <button type="button" class="audit-pill" data-diag="cone">🚧 路锥/围挡 ({n_cone})</button>
      <button type="button" class="audit-pill" data-diag="sign">🪧 标牌 ({n_sign})</button>
      <button type="button" class="audit-pill" data-diag="immovable">🔒 不可移动 ({n_immov})</button>
      <button type="button" class="audit-pill" data-diag="movable">🚚 可移动 ({n_mov})</button>
      <button type="button" class="audit-pill" data-diag="unclassified">❓ 未分类 ({n_uncls})</button>
      <button type="button" class="audit-pill" data-diag="marked_issue">⚠️ 已标异常</button>
    </div>""",
    )
    tpl = tpl.replace(
        '    <div id="objects" class="result-list audit-grid"></div>\n  </section>',
        '    <div id="objects" class="result-list audit-grid"></div>\n  </section>\n'
        '  <section id="event-controls" class="panel wide hidden">\n'
        '    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px">\n'
        '      <h2 style="margin:0">📅 结构化事件记忆巡检</h2>\n'
        '      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center">\n'
        '        <label for="event-source">结果来源</label>\n'
        '        <select id="event-source"><option value="published">已发布</option>'
        + ('<option value="recheck">重跑结果 · 12-07</option>' if recheck_events else '') + '</select>\n'
        '        <input id="event-search" type="search" placeholder="搜索行为描述、交互物体（如 长椅/汽车/推车）或帧号…" style="min-width:300px">\n'
        '        <span id="ev-audit-stats" class="audit-stats">已核对 0 段</span>\n'
        '        <span id="ev-sync-status" class="badge badge-fg">☁️ 审核结果直存服务器</span>\n'
        '      </div>\n'
        '    </div>\n'
        '    <div id="ev-pills" class="audit-pills" style="margin-bottom:10px">\n'
        f'      <button type="button" class="audit-pill active" data-evf="all">全部事件 ({n_ev})</button>\n'
        f'      <button type="button" class="audit-pill" data-evf="xchg">🔄 跨期物体变化 08-13→08-27 ({n_ev_xchg})</button>\n'
        '      <button type="button" class="audit-pill" data-evf="pending">待补证</button>\n'
        '      <button type="button" class="audit-pill" data-evf="rejected">已撤销</button>\n'
        f'      <button type="button" class="audit-pill" data-evf="p2">📅 第2期 08-27 人物/交互 ({n_ev_p2})</button>\n'
        f'      <button type="button" class="audit-pill" data-evf="hoi">🤝 人-物交互 ({n_ev_hoi})</button>\n'
        f'      <button type="button" class="audit-pill" data-evf="dyn">🚌 动态物体运动 ({n_ev_dyn})</button>\n'
        f'      <button type="button" class="audit-pill" data-evf="human">🚶 人物活动 ({n_ev_hum})</button>\n'
        '      <button type="button" class="audit-pill" data-evf="issue">🚩 仅看已标异常</button>\n'
        '    </div>\n'
        '    <p id="event-found" class="muted"></p>\n'
        '    <div id="events-grid" class="audit-grid" style="grid-template-columns:repeat(auto-fill,minmax(420px,1fr))"></div>\n'
        '  </section>\n'
        '  <div id="ev-modal" class="ev-modal" onclick="this.classList.remove(\'open\')">\n'
        '    <div class="ev-modal-box" onclick="event.stopPropagation()">\n'
        '      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">\n'
        '        <b id="ev-modal-title" style="font-size:16px"></b>\n'
        '        <button type="button" onclick="$(\'ev-modal\').classList.remove(\'open\')">关闭</button>\n'
        '      </div>\n'
        '      <img id="ev-modal-img" alt="事件高清图">\n'
        '      <div id="ev-modal-pair" class="ev-modal-pair hidden"></div>\n'
        '      <div id="ev-modal-desc" class="ev-modal-desc hidden"></div>\n'
        '    </div>\n'
        '  </div>',
    )
    tpl = tpl.replace(
        """function activePool(){
    const s=$('object-scope')?.value||'safety';
    if(s==='safety')return MAP.objects.filter(o=>o.in_safety_curated);
    if(s==='merged')return MAP.objects.filter(o=>o.source_kind==='fg_merged');
    if(s==='dynamic')return MAP.objects.filter(o=>Boolean(EXTRAS.dynamic_by_id[String(o.id)]));
    if(s==='unmerged')return unmergedPool;
    return MAP.objects;
}""",
        """function activePool(){
    const s=$('object-scope')?.value||'all';
    if(s==='safety')return MAP.objects.filter(o=>o.in_safety_curated);
    if(s==='immovable')return MAP.objects.filter(o=>o.mobility==='immovable');
    if(s==='movable')return MAP.objects.filter(o=>o.mobility==='movable');
    return MAP.objects;
}""",
    )
    tpl = tpl.replace(
        "const texts={",
        "const texts={\n        events:['人物事件分流抽样','GroundingDINO+SAM2 在建图上游已将 7,307 帧人物检测直接分流至事件记忆，彻底不写入物体节点。'],",
    )
    tpl = tpl.replace(
        "$('object-controls').classList.toggle('hidden',t!=='objects'&&t!=='environment');",
        "$('object-controls').classList.toggle('hidden',t!=='objects'&&t!=='environment');\n"
        "    $('event-controls').classList.toggle('hidden',t!=='events');\n"
        "    if($('layer-objects'))$('layer-objects').checked=(t==='objects'||t==='environment');\n"
        "    if($('layer-events'))$('layer-events').checked=(t==='events');",
    )
    tpl = tpl.replace(
        "if(t==='objects'||t==='environment')search();",
        "if(t==='objects'||t==='environment')search();\n    if(t==='events')renderEvents();",
    )
    tpl = tpl.replace(
        """        if(diagFilter==='fire'&&cat!=='消防器材与标识')return false;
        if(diagFilter==='bench'&&cat!=='园区长椅'&&!/\\bbench\\b/i.test(o.description||''))return false;
        if(diagFilter==='box'&&cat!=='配电与安全柜箱')return false;
        if(diagFilter==='cone'&&cat!=='路锥与隔离设施')return false;
        if(diagFilter==='sign'&&cat!=='安全与警示标牌')return false;
        if(diagFilter==='car_part'&&dtag!=='car_part')return false;
        if(diagFilter==='cloth_part'&&dtag!=='cloth_part')return false;""",
        """        if(diagFilter==='near12'&&(o.dist_to_path_m??99)>12)return false;
        if(diagFilter==='bench'&&o.class_name!=='bench')return false;
        if(diagFilter==='car'&&!['car','bus'].includes(o.class_name))return false;
        if(diagFilter==='box'&&!['electrical_box','cabinet','fire_cabinet'].includes(o.class_name))return false;
        if(diagFilter==='cone'&&!['traffic_cone','barrier'].includes(o.class_name))return false;
        if(diagFilter==='sign'&&!['sign','temporary_sign','emergency_sign'].includes(o.class_name))return false;
        if(diagFilter==='immovable'&&o.mobility!=='immovable')return false;
        if(diagFilter==='movable'&&o.mobility!=='movable')return false;
        if(diagFilter==='unclassified'&&o.class_name!=='unclassified')return false;""",
    )
    tpl = tpl.replace(
        "if(diagFilter==='marked_issue'&&mk!=='split'&&mk!=='wrong')return false;",
        "if(diagFilter==='marked_issue'&&mk!=='split'&&mk!=='wrong'&&mk!=='bad_box')return false;",
    )
    tpl = tpl.replace(
        '<span id="audit-stats" class="audit-stats">已核对 0 个</span>',
        '<span id="audit-stats" class="audit-stats">已核对 0 个</span>'
        '<span id="server-sync-status" class="badge badge-fg">☁️ 审核结果直存服务器</span>',
    )
    tpl = tpl.replace(
        "const AUDIT_KEY='daaam_audit_261130_v1';\nlet auditMarks={};\ntry{auditMarks=JSON.parse(localStorage.getItem(AUDIT_KEY)||'{}')||{}}catch(e){auditMarks={}}",
        """const AUDIT_KEY='daaam_audit_gdino_sam2_v2';
let auditMarks={};
let auditNotes={};
try{
    const saved=JSON.parse(localStorage.getItem(AUDIT_KEY)||'{}')||{};
    auditMarks=saved.marks||{};auditNotes=saved.notes||{};
}catch(e){auditMarks={};auditNotes={}}
async function syncReviewToServer(oid){
    const o=objects.get(String(oid));
    const payload={id:String(oid),mark:auditMarks[String(oid)]||'',note:auditNotes[String(oid)]||'',name_zh:o?.safety?.name_zh||'',class_name:o?.class_name||'',frame:o?.frame??null,position:o?.position||null};
    const pill=$('server-sync-status');
    try{
        if(pill)pill.textContent='☁️ 正在同步服务器…';
        const res=await fetch('/api/review-261202',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
        if(!res.ok)throw Error('HTTP '+res.status);
        const r=await res.json();
        if(pill){pill.className='badge badge-fg';pill.textContent='☁️ 已直存服务器 ('+r.saved_count+'条 · '+(r.updated_at||'').slice(11)+')';}
    }catch(err){
        if(pill){pill.className='badge badge-warn';pill.textContent='⚠️ 仅存浏览器本地（'+err.message+'）';}
    }
}
async function loadReviewFromServer(){
    try{
        // Push any local-only marks first so earlier clicks are preserved
        for(const oid of Object.keys(auditMarks)){if(objects.has(String(oid)))await syncReviewToServer(oid);}
        const res=await fetch('/api/review-261202');
        if(!res.ok)return;
        const data=await res.json();
        const items=data.items||{};
        let loaded=0;
        for(const [k,v] of Object.entries(items)){
            if(!objects.has(String(k)))continue;
            if(v.mark)auditMarks[k]=v.mark;
            if(v.note)auditNotes[k]=v.note;
            loaded++;
        }
        try{localStorage.setItem(AUDIT_KEY,JSON.stringify({marks:auditMarks,notes:auditNotes}))}catch(e){}
        updateAuditStats();
        const pill=$('server-sync-status');
        if(pill&&loaded>0){pill.className='badge badge-fg';pill.textContent='☁️ 已加载服务器审核记录 ('+loaded+'条)';}
        if(mode==='objects'||mode==='environment')search(false);
    }catch(e){}
}""",
    )
    tpl = tpl.replace(
        "try{localStorage.setItem(AUDIT_KEY,JSON.stringify(auditMarks))}catch(e){}",
        "try{localStorage.setItem(AUDIT_KEY,JSON.stringify({marks:auditMarks,notes:auditNotes}))}catch(e){}",
    )
    tpl = tpl.replace(
        """    let ok=0,sp=0,wr=0;
    for(const v of Object.values(auditMarks)){if(v==='ok')ok++;else if(v==='split')sp++;else if(v==='wrong')wr++}
    el.textContent=`已核对 ${ok+sp+wr} 个 · ✅ 正确 ${ok} · ✂️ 过分割 ${sp} · ❌ 误识别 ${wr}`;""",
        """    let ok=0,sp=0,wr=0,bb=0;
    for(const v of Object.values(auditMarks)){if(v==='ok')ok++;else if(v==='split')sp++;else if(v==='wrong')wr++;else if(v==='bad_box')bb++}
    el.textContent=`已核对 ${ok+sp+wr+bb} 个 · ✅ 正确 ${ok} · ✂️ 过分割 ${sp} · ❌ 误识别 ${wr} · 📦 框选错误 ${bb}`;""",
    )
    tpl = tpl.replace(
        """        for(const [val,lbl,cls] of [['ok','✅ 正确','mark-active-ok'],['split','✂️ 过分割','mark-active-split'],['wrong','❌ 误识别','mark-active-wrong']]){
            const mb=document.createElement('button');
            mb.type='button';mb.textContent=lbl;
            if(mk===val)mb.className=cls;
            mb.onclick=()=>{
                if(auditMarks[oid]===val)delete auditMarks[oid];
                else auditMarks[oid]=val;
                saveAuditMarks();
                search(false);
            };
            actions.append(mb);
        }
        card.append(actions);""",
        """        for(const [val,lbl,cls] of [['ok','✅ 正确','mark-active-ok'],['split','✂️ 过分割','mark-active-split'],['wrong','❌ 误识别','mark-active-wrong'],['bad_box','📦 框选错误','mark-active-bad_box']]){
            const mb=document.createElement('button');
            mb.type='button';mb.textContent=lbl;
            if(mk===val)mb.className=cls;
            mb.onclick=()=>{
                if(auditMarks[oid]===val)delete auditMarks[oid];
                else auditMarks[oid]=val;
                saveAuditMarks();
                syncReviewToServer(oid);
                search(false);
            };
            actions.append(mb);
        }
        card.append(actions);
        const noteRow=document.createElement('div');
        noteRow.style.cssText='display:flex;gap:6px;align-items:center;margin-top:4px';
        const noteIn=document.createElement('input');
        noteIn.type='text';
        noteIn.value=auditNotes[oid]||'';
        noteIn.placeholder='填错误原因或真实类别（如：框偏了/实际是路灯）回车直存服务器…';
        noteIn.style.cssText='flex:1;font-size:12px;padding:4px 8px;border:1px solid #c9d6d2;border-radius:5px';
        const saveNote=()=>{
            const v=noteIn.value.trim();
            if(v)auditNotes[oid]=v; else delete auditNotes[oid];
            saveAuditMarks();
            syncReviewToServer(oid);
        };
        noteIn.onchange=saveNote;
        noteIn.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();saveNote();noteIn.blur()}};
        noteRow.append(noteIn);
        card.append(noteRow);""",
    )
    tpl = tpl.replace(
        "if(mk)card.classList.add('mark-'+mk);",
        "if(mk)card.classList.add('mark-'+mk);",
    )
    tpl = tpl.replace(
        "selectMode(location.hash.startsWith('#object=')",
        "loadReviewFromServer();\nselectMode(location.hash.startsWith('#object=')",
    )
    tpl = tpl.replace(
        "const [tagTxt,tagCls]=sourceTagLabel(o.source_kind);\n        const sb=document.createElement('span');sb.className='badge '+tagCls;sb.textContent=tagTxt;badges.append(sb);",
        "const mb=document.createElement('span');mb.className='badge '+(o.mobility==='immovable'?'badge-fg':'badge-warn');mb.textContent=(o.mobility==='immovable'?'🔒 不可移动':'🚚 可移动');badges.append(mb);\n        if((o.merged_native_count||1)>1){const mg=document.createElement('span');mg.className='badge badge-bg';mg.textContent='🔗 已合并 '+o.merged_native_count+' 个节点';badges.append(mg);}",
    )
    tpl = tpl.replace(
        '<figure class="source-evidence">',
        '<div id="event-compare-photos" class="hidden" style="margin:8px 0"></div>\n      <figure id="source-evidence-fig" class="source-evidence">',
    )
    tpl = tpl.replace(
        'async function selectObject(id){',
        'async function selectObject(id){\n    currentEvent=null;\n    if($(\'event-compare-photos\'))$(\'event-compare-photos\').classList.add(\'hidden\');\n    if($(\'source-evidence-fig\'))$(\'source-evidence-fig\').classList.remove(\'hidden\');\n    if($(\'description-zh-label\'))$(\'description-zh-label\').textContent=\'DAM 模型描述 · 中文翻译\';',
    )
    tpl = tpl.replace(
        "    drawFlat();\n}",
        "    if(plotReady&&window.Plotly){try{Plotly.purge(plot);}catch(e){}plotReady=false;}\n    drawFlat();\n}",
    )
    tpl = tpl.replace(
        "Plotly.newPlot(plot,traces,{margin:{l:0,r:0,t:0,b:0},paper_bgcolor:'white',showlegend:false,scene},",
        "Plotly.newPlot(plot,traces,{margin:{l:0,r:0,t:0,b:0},paper_bgcolor:'white',showlegend:false,hovermode:false,scene},",
    )
    tpl = tpl.replace(
        "58,801顶点 / 149,014面 (0.45m体素)",
        f"{mesh_v_cnt:,}顶点 / {mesh_f_cnt:,}面 (0.85m 轻量化体素)",
    )
    tpl = tpl.replace(
        "    if($('layer-objects').checked){",
        "    if($('layer-events')&&$('layer-events').checked){\n"
        "        for(const ev of mapEvents){\n"
        "            if(ev.position&&ev!==currentEvent)dot(projection2D(ev.position),5.4,ev.event_type==='object_state_change'?'#e11d48':(ev.event_type==='dynamic_object_motion'?'#0284c7':(ev.event_type==='human_object_interaction'?'#d97706':'#9333ea')),false);\n"
        "        }\n"
        "    }\n"
        "    if(currentEvent&&currentEvent.position&&!isReviewEvent(currentEvent)){\n"
        "        const ep=projection2D(currentEvent.position);\n"
        "        c.save();c.setLineDash([5,4]);c.strokeStyle='#0284c7';c.lineWidth=2.5;\n"
        "        for(const nb of (currentEvent.nearby_objects||[])){\n"
        "            if(!nb.position)continue;\n"
        "            const np=projection2D(nb.position);\n"
        "            c.beginPath();c.moveTo(ep[0],ep[1]);c.lineTo(np[0],np[1]);c.stroke();\n"
        "            dot(np,5.5,'#0284c7',true);\n"
        "        }\n"
        "        c.setLineDash([]);\n"
        "        c.beginPath();c.arc(ep[0],ep[1],15,0,Math.PI*2);c.fillStyle='rgba(255,45,85,0.22)';c.fill();c.lineWidth=3;c.strokeStyle='#ffffff';c.stroke();\n"
        "        c.beginPath();c.arc(ep[0],ep[1],9,0,Math.PI*2);c.fillStyle='#ff2d55';c.fill();c.lineWidth=2.5;c.strokeStyle='#ffe082';c.stroke();\n"
        "        const tag='#'+currentEvent.index;\n"
        "        c.font='bold 12px system-ui,sans-serif';const tw=c.measureText(tag).width+10;\n"
        "        c.fillStyle='#183943';c.fillRect(ep[0]-tw/2,ep[1]-31,tw,17);\n"
        "        c.fillStyle='#ffe082';c.fillText(tag,ep[0]-tw/2+5,ep[1]-18);\n"
        "        c.restore();\n"
        "    }\n"
        "    if($('layer-objects').checked){",
    )
    tpl = tpl.replace(
        "    const o=fullClickPool.length?nearest(fullClickPool,point,o=>o.position,14):null;\n"
        "    if(o&&(!r||mode==='objects')){if(mode!=='objects')selectMode('objects');selectObject(o.id)}",
        "    const ev=($('layer-events')&&$('layer-events').checked&&mapEvents.length)?nearest(mapEvents,point,e=>e.position,14):null;\n"
        "    const o=fullClickPool.length?nearest(fullClickPool,point,o=>o.position,14):null;\n"
        "    if(ev&&(mode==='events'||!o)){selectEvent(ev);return;}\n"
        "    if(o&&(!r||mode==='objects')){currentEvent=null;if(mode!=='objects')selectMode('objects');selectObject(o.id)}",
    )
    tpl = tpl.replace(
        "selectMode(location.hash.startsWith('#object=')",
        """let currentEvent=null;
let hoveredObject=null;
let hoveredEvent=null;
function objClassColor(o){
    const cl=(o&&o.class_name)||'';
    if(cl==='fire_cabinet'||cl==='fire_extinguisher'||cl==='fire_hydrant')return '#ef4444';
    if(cl==='bench')return '#16a34a';
    if(cl==='car'||cl==='bus')return '#2563eb';
    if(cl==='traffic_cone'||cl==='barrier')return '#f97316';
    if(cl==='sign'||cl==='temporary_sign'||cl==='emergency_sign')return '#eab308';
    if(cl==='electrical_box'||cl==='cabinet')return '#9333ea';
    if(cl==='drain_grate')return '#06b6d4';
    if(cl==='trash_can'||cl==='cart'||cl==='bicycle'||cl==='motorcycle')return '#ec4899';
    return '#64748b';
}
function openSingleModal(title,src){
    $('ev-modal-title').textContent=title;
    $('ev-modal-img').classList.remove('hidden');
    $('ev-modal-img').src=src||'';
    if($('ev-modal-pair')){$('ev-modal-pair').classList.add('hidden');$('ev-modal-pair').replaceChildren();}
    if($('ev-modal-desc')){$('ev-modal-desc').classList.add('hidden');$('ev-modal-desc').textContent='';}
    $('ev-modal').classList.add('open');
}
function openEventZoom(ev){
    if(!ev)return;
    const isX=ev.event_type==='object_state_change';
    const isD=ev.event_type==='dynamic_object_motion';
    $('ev-modal-title').textContent=`#${ev.index} ${ev.label}`;
    $('ev-modal-img').classList.add('hidden');
    const pair=$('ev-modal-pair');
    pair.replaceChildren();
    pair.classList.remove('hidden');
    const items=[
        [ev.crop||ev.full_thumb||'', isX?`① 2026-08-13 原状（第 ${ev.frame_start} 帧）`:(isD?`① 起点帧（第 ${ev.frame_start} 帧）`:`① 关键人物放大（第 ${ev.frame} 帧）`)],
        [ev.full_thumb||ev.crop||'', isX?`② 2026-08-27 对比图（第 ${ev.frame_end} 帧）`:(isD?`② 终点帧（第 ${ev.frame_end} 帧）`:`② 1280×720 完整原图（第 ${ev.frame} 帧）`)],
    ];
    for(const view of ev.additional_views||[])items.push([view.image,`2026-${view.period} 补充视角（第 ${view.frame} 帧）`]);
    for(const [src,cap] of items){
        if(!src)continue;
        const col=document.createElement('div');col.className='ev-modal-col';
        const b=document.createElement('b');b.textContent=cap;
        const im=document.createElement('img');im.src=src;im.alt=cap;
        col.append(b,im);pair.append(col);
    }
    const descEl=$('ev-modal-desc');
    const txt=ev.summary_zh||ev.actor_desc||'';
    if(descEl&&txt){descEl.textContent=eventDescriptionLabel(ev)+'：'+txt;descEl.classList.remove('hidden');}
    else if(descEl){descEl.classList.add('hidden');}
    $('ev-modal').classList.add('open');
}
async function openObjectZoom(o){
    if(!o)return;
    const title=`#${o.index||''} ${o.safety?.name_zh||o.class_name||'物体'}（ID ${String(o.id).slice(-6)} · 第 ${o.frame??'—'} 帧）`;
    openSingleModal(title,o.crop||'');
    if(o.frame_url){
        try{
            const r=await fetch(o.frame_url);
            if(r.ok){
                const d=await r.json();
                if(d.image){
                    if(o.box&&o.box.length===4){
                        const img=new Image();
                        img.onload=()=>{
                            const cv=document.createElement('canvas');
                            cv.width=img.width;cv.height=img.height;
                            const g=cv.getContext('2d');
                            g.drawImage(img,0,0);
                            const [x0,y0,x1,y1]=o.box;
                            g.strokeStyle='#ff5e14';g.lineWidth=6;
                            g.strokeRect(x0,y0,x1-x0,y1-y0);
                            $('ev-modal-img').src=cv.toDataURL('image/jpeg',0.9);
                        };
                        img.src=d.image;
                    }else{
                        $('ev-modal-img').src=d.image;
                    }
                }
            }
        }catch(e){}
    }
}
async function previewObjectSidebar(o){
    if(!o)return;
    if($('event-compare-photos'))$('event-compare-photos').classList.add('hidden');
    if($('source-evidence-fig'))$('source-evidence-fig').classList.remove('hidden');
    if($('description-zh-label'))$('description-zh-label').textContent='DAM 模型描述 · 中文翻译';
    $('intro').classList.add('hidden');$('selection').classList.remove('hidden');$('region-detail').classList.add('hidden');
    $('detail-title').textContent=`👁️ 悬停预览 · 物体节点 #${o.index||''} (ID ${String(o.id).slice(-6)})`;
    $('object-name').textContent=(o.index?`#${o.index} `:'')+(o.safety?[o.safety.name_zh,o.safety.name_en].filter(Boolean).join(' / '):'');
    $('object-category').textContent=o.safety?.category_zh||'';
    const sb=$('source-badges');if(sb){sb.replaceChildren();const mb=document.createElement('span');mb.className='badge '+(o.mobility==='immovable'?'badge-fg':'badge-warn');mb.textContent=(o.mobility==='immovable'?'🔒 不可移动':'🚚 可移动');sb.append(mb);}
    if($('merge-history-box'))$('merge-history-box').classList.add('hidden');
    $('description-zh').textContent=o.safety?.description_zh||'';
    $('description').textContent=o.description||'';
    for(const elId of ['description-zh-label','description-en-label'])$(elId).classList.toggle('hidden',!o.safety);
    $('review-note').textContent=o.safety?.review_note_zh||'';
    $('review-note').classList.toggle('hidden',!o.safety?.review_note_zh);
    $('observation').textContent='保存观测 '+o.observations+' 次 · '+date(o.first)+' ～ '+date(o.last)+'（北京时间）';
    $('native-details').classList.add('hidden');
    const gen=++photoRevision;
    await loadPhoto(o,gen);
}
if($('source-image')){$('source-image').style.cursor='zoom-in';$('source-image').title='点击放大查看高清大图';$('source-image').onclick=()=>{if(currentObject||hoveredObject)openObjectZoom(currentObject||hoveredObject);else if($('source-image').src)openSingleModal($('object-name').textContent||'原图',$('source-image').src);};}
if($('focus-image')){$('focus-image').style.cursor='zoom-in';$('focus-image').title='点击放大查看高清大图';$('focus-image').onclick=()=>{if(currentObject||hoveredObject)openObjectZoom(currentObject||hoveredObject);};}
let _hoverTimer=0;
canvas.addEventListener('mousemove',event=>{
    if(use3D||pan)return;
    const now=Date.now();
    if(now-_hoverTimer<75)return;
    _hoverTimer=now;
    const rect=canvas.getBoundingClientRect();
    const point=[(event.clientX-rect.left)*900/rect.width,(event.clientY-rect.top)*680/rect.height];
    const clickPool=$('layer-objects').checked?activePool():[];
    const o=clickPool.length?nearest(clickPool,point,x=>x.position,13):null;
    const ev=($('layer-events')&&$('layer-events').checked&&mapEvents.length)?nearest(mapEvents,point,e=>e.position,13):null;
    canvas.style.cursor=(o||ev)?'pointer':'grab';
    if(ev&&(mode==='events'||!o)){
        if(hoveredEvent!==ev){hoveredEvent=ev;hoveredObject=null;scheduleFlat();}
        return;
    }
    if(o!==hoveredObject){
        hoveredObject=o;hoveredEvent=null;
        scheduleFlat();
        if(o)previewObjectSidebar(o);
    }
});
async function selectEvent(ev){
    if(!ev)return;
    currentEvent=ev;
    currentObject=null;
    if($('layer-events'))$('layer-events').checked=true;
    for(const el of document.querySelectorAll('#events-grid .audit-card')){
        el.classList.toggle('ev-selected',el.dataset.evId===String(ev.id));
    }
    const [rx,ry]=rotateWorld(ev.position);
    flatView=fitView([rx-11,rx+11,ry-11,ry+11]);scheduleFlat();
    $('intro').classList.add('hidden');$('selection').classList.remove('hidden');$('region-detail').classList.add('hidden');
    if($('focus-preview'))$('focus-preview').classList.add('hidden');
    if($('source-evidence-fig'))$('source-evidence-fig').classList.add('hidden');
    if($('merge-history-box'))$('merge-history-box').classList.add('hidden');
    if($('source-badges'))$('source-badges').replaceChildren();
    const typeLbl=ev.event_type==='object_state_change'?'🔄 跨期物体变化 (08-13→08-27)':(ev.event_type==='dynamic_object_motion'?'🚌 动态物体运动':(ev.event_type==='human_object_interaction'?'🤝 人-物交互事件':'🚶 人物活动事件'));
    $('detail-title').textContent=typeLbl+' #'+ev.index;
    $('object-name').textContent=ev.label;
    $('object-category').textContent='类型：'+ev.event_type+' · 关联物体：'+(ev.nearby_summary||'无');
    const cmp=$('event-compare-photos');
    if(cmp){
        cmp.replaceChildren();
        cmp.classList.remove('hidden');
        const isX=ev.event_type==='object_state_change';
        const isD=ev.event_type==='dynamic_object_motion'||(String(ev.id||'').startsWith('event:ledger:')&&ev.frame_end>ev.frame_start);
        const pairs=[
            [ev.crop, isX?`① 2026-08-13 原状（帧 #${ev.frame_start}，橙框标出目标位置 · 点击放大）`:(isD?`① 起点帧 #${ev.frame_start}（点击放大）`:`① 关键人物检测框放大（帧 #${ev.frame} · 点击放大）`)],
            [ev.full_thumb, isX?`② 2026-08-27 对比图（帧 #${ev.frame_end}，同 3D 位置橙框 · 点击放大）`:(isD?`② 终点帧 #${ev.frame_end}（点击放大）`:`② 1280×720 完整原图带框（帧 #${ev.frame} · 点击放大）`)],
        ];
        for(const [src,cap] of pairs){
            if(!src)continue;
            const wrap=document.createElement('div');
            wrap.style.cssText='margin-bottom:8px;background:#f7faf8;border:1px solid #d5e0db;border-radius:8px;padding:6px';
            const lbl=document.createElement('div');
            lbl.style.cssText='font-size:12px;font-weight:700;color:#183943;margin-bottom:4px';
            lbl.textContent=cap;
            const im=document.createElement('img');
            im.src=src;im.alt=cap;
            im.style.cssText='width:100%;height:auto;border-radius:6px;display:block;cursor:zoom-in';
            im.onclick=()=>openEventZoom(ev);
            wrap.append(lbl,im);cmp.append(wrap);
        }
    }
    $('description-zh-label').textContent=eventDescriptionLabel(ev);
    $('description-zh').textContent=ev.summary_zh||ev.actor_desc;$('description').textContent='';
    $('description-zh-label').classList.remove('hidden');$('description-en-label').classList.add('hidden');
    if(ev.event_type==='object_state_change'){
        $('review-note').textContent='3D位置：['+ev.position.map(v=>Number(v).toFixed(2)).join(', ')+'] m · 对比帧：08-13 第 '+ev.frame_start+' 帧 vs 08-27 第 '+ev.frame_end+' 帧（相隔 14 天）';
    }else{
        $('review-note').textContent='3D位置：['+ev.position.map(v=>Number(v).toFixed(2)).join(', ')+'] m · 段内位移约 '+(ev.displacement_m||0)+' m · 帧段 '+ev.frame_start+'→'+ev.frame_end+'（代表帧 #'+ev.frame+'，共 '+ev.frame_count+' 帧，持续 '+ev.duration_s+' 秒）';
    }
    $('review-note').classList.remove('hidden');
    $('observation').textContent='时间段：'+date(ev.first)+' → '+date(ev.last)+'（北京时间）';
    $('native-details').classList.add('hidden');
    const dp=document.querySelector('.panel.detail');if(dp)dp.scrollTop=0;
}
const EV_KEY='daaam_event_review_v8';
let evMarks={}, evNotes={}, evFilter='all';
let eventSource='published';
let eventPool=MAP.events||[];
function isReviewEvent(ev){
    return ev.event_type==='object_state_change'&&['pending_review','rejected'].includes(ev.status);
}
let mapEvents=eventPool.filter(ev=>!isReviewEvent(ev));
const eventFilters={
    all:['全部结果',()=>true],
    xchg:['跨期物体变化',ev=>ev.event_type==='object_state_change'&&!isReviewEvent(ev)],
    pending:['待补证',ev=>ev.status==='pending_review'],
    rejected:['已撤销',ev=>ev.status==='rejected'],
    p2:['第2期 08-27 人物/交互',ev=>ev.session_tag==='p2'],
    hoi:['人-物交互',ev=>ev.event_type==='human_object_interaction'],
    dyn:['动态物体运动',ev=>ev.event_type==='dynamic_object_motion'],
    human:['人物活动',ev=>ev.event_type==='human_activity'],
    issue:['仅看已标异常',ev=>['no_person','bad_box','wrong'].includes(evMarks[ev.id])],
};
function setEventSource(source){
    eventSource=source==='recheck'&&(MAP.recheck_events||[]).length?'recheck':'published';
    $('event-source').value=eventSource;
    eventPool=(eventSource==='recheck'?MAP.recheck_events:MAP.events)||[];
    mapEvents=eventPool.filter(ev=>!isReviewEvent(ev));
    evFilter=eventSource==='recheck'?'xchg':'all';
    if(currentEvent){
        currentEvent=null;
        $('selection').classList.add('hidden');
        $('intro').classList.remove('hidden');
    }
    hoveredEvent=null;
    $('event-search').value='';
    for(const id of ['ev-audit-stats','ev-sync-status'])$(id).classList.toggle('hidden',eventSource==='recheck');
    updateEventFilters();
}
function updateEventFilters(){
    for(const p of $('ev-pills').querySelectorAll('[data-evf]')){
        const key=p.dataset.evf;
        const [label, match]=eventFilters[key];
        const count=(key==='all'?mapEvents:eventPool).filter(match).length;
        p.classList.toggle('hidden',eventSource==='recheck'&&(key==='issue'||(['rejected','dyn'].includes(key)&&!count)));
        p.classList.toggle('active',key===evFilter);
        p.textContent=key==='issue'?label:`${label} (${count})`;
    }
}
function eventDescriptionLabel(ev){
    return isReviewEvent(ev)||ev.status==='review_corrected'?'复核说明':'VLM 描述';
}
try{const s=JSON.parse(localStorage.getItem(EV_KEY)||'{}');evMarks=s.marks||{};evNotes=s.notes||{};}catch(e){}
function fmtTimeShort(ts){if(!ts)return '—';const d=new Date(ts*1000);return d.toLocaleTimeString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false});}
function updateEvStats(){
    let ok=0,np=0,bb=0,wr=0;
    for(const v of Object.values(evMarks)){if(v==='ok')ok++;else if(v==='no_person')np++;else if(v==='bad_box')bb++;else if(v==='wrong')wr++;}
    if($('ev-audit-stats'))$('ev-audit-stats').textContent=`已核对 ${ok+np+bb+wr} 段 · ✅ 正确 ${ok} · 👻 无人 ${np} · 📦 框错 ${bb} · ❌ 描述错 ${wr}`;
}
async function syncEventReview(ev){
    const id=ev.id;
    const payload={id,mark:evMarks[id]||'',note:evNotes[id]||'',name_zh:ev.label,class_name:'event_'+ev.event_type,frame:ev.frame,position:ev.position};
    const pill=$('ev-sync-status');
    try{
        if(pill)pill.textContent='☁️ 同步中…';
        const r=await fetch('/api/review-261202',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
        if(!r.ok)throw Error('HTTP '+r.status);
        const j=await r.json();
        if(pill)pill.textContent='☁️ 已直存服务器 ('+j.saved_count+'条 · '+(j.updated_at||'').slice(11)+')';
    }catch(e){if(pill)pill.textContent='⚠️ 同步失败：'+e.message;}
}
async function loadEventReviewsFromServer(){
    try{
        const r=await fetch('/api/review-261202');
        if(!r.ok)return;
        const j=await r.json();
        const items=j.items||{};
        const valid=new Set((MAP.events||[]).map(e=>e.id));
        for(const [k,v] of Object.entries(items)){
            if(!valid.has(k))continue;
            if(v.mark)evMarks[k]=v.mark;
            if(v.note)evNotes[k]=v.note;
        }
        localStorage.setItem(EV_KEY,JSON.stringify({marks:evMarks,notes:evNotes}));
        if(mode==='events')renderEvents();
    }catch(e){}
}
function renderEvents(){
    updateEvStats();
    const q=($('event-search')?.value||'').trim().toLowerCase();
    const isRecheck=eventSource==='recheck';
    const list=(evFilter==='all'?mapEvents:eventPool).filter(ev=>{
        if(!eventFilters[evFilter][1](ev))return false;
        if(!q)return true;
        return [ev.id,ev.label,ev.original_label,ev.summary_zh,ev.nearby_summary,ev.event_type,ev.frame,ev.frame_start,ev.frame_end,isRecheck?'':evNotes[ev.id]].filter(Boolean).join(' ').toLowerCase().includes(q);
    });
    const source=eventSource==='recheck'?'重跑结果':'已发布';
    const count=key=>eventPool.filter(eventFilters[key][1]).length;
    $('event-found').textContent=`${source} · 跨期变化 ${count('xchg')} 段 · 待补证 ${count('pending')} 条${isRecheck?'':' · 已撤销 '+count('rejected')+' 条'} · 当前显示 ${list.length} 条`;
    const grid=$('events-grid');grid.replaceChildren();
    for(const ev of list){
        const isXchg=ev.event_type==='object_state_change';
        const isDyn=ev.event_type==='dynamic_object_motion';
        const isHoi=ev.event_type==='human_object_interaction';
        const mk=isRecheck?'':evMarks[ev.id]||'';
        const card=document.createElement('div');
        card.className='audit-card'+(isXchg?' is-ev-xchg':(isDyn?' is-ev-dyn':(isHoi?' is-ev-hoi':'')))+(mk?' mark-'+mk:'')+(currentEvent&&currentEvent.id===ev.id?' ev-selected':'');
        card.dataset.evId=String(ev.id);
        card.style.cursor='pointer';
        card.onclick=async(e)=>{
            if(e.target.closest('button,input,img,a'))return;
            await selectEvent(ev);
            window.scrollTo({top:0,behavior:'smooth'});
        };
        const typeBadge=isReviewEvent(ev)?'<span class="badge">'+(ev.status==='rejected'?'已撤销':'待补证')+'</span>':(isXchg?'<span class="badge badge-xchg">🔄 跨期物体变化 08-13→08-27</span>':(isDyn?'<span class="badge badge-dyn">🚌 动态物体运动</span>':(isHoi?'<span class="badge badge-hoi">🤝 人-物交互</span>':'<span class="badge badge-hum">🚶 人物活动</span>')));
        const head=document.createElement('div');
        head.innerHTML=`<div class="audit-card-title">#${ev.index} ${escape(ev.label)}</div>
            <div style="margin-top:4px">${typeBadge}
            ${isXchg?`<span class="badge">📅 08-13 帧${ev.frame_start} → 08-27 帧${ev.frame_end}</span>`:`<span class="badge">⏱️ ${fmtTimeShort(ev.first)}→${fmtTimeShort(ev.last)} (${ev.duration_s}s · ${ev.frame_count}帧)</span>`}
            ${(!isDyn&&!isXchg)?`<span class="badge">置信度 ${Number(ev.max_conf||0).toFixed(2)}</span>`:''}</div>`;
        card.append(head);

        const imgs=document.createElement('div');imgs.className='ev-imgs';
        const i1=document.createElement('img');i1.src=ev.crop||ev.full_thumb||'';i1.loading='lazy';i1.title=isXchg?'2026-08-13 原状（点击放大）':(isDyn?'起点帧（点击放大）':'关键人物放大（点击放大）');
        const i2=document.createElement('img');i2.src=ev.full_thumb||ev.crop||'';i2.loading='lazy';i2.title=isXchg?'2026-08-27 变化后（点击放大）':(isDyn?'终点帧（点击放大）':'1280×720 关键帧原图（点击放大）');
        i1.onclick=()=>openEventZoom(ev);
        i2.onclick=()=>openEventZoom(ev);
        imgs.append(i1,i2);card.append(imgs);

        const sum=document.createElement('div');sum.className='ev-summary';
        sum.textContent=eventDescriptionLabel(ev)+'：'+(ev.summary_zh||ev.actor_desc||'—');
        card.append(sum);

        const objs=ev.nearby_objects||[];
        const objHtml=ev.status==='review_corrected'?escape(ev.nearby_summary):isReviewEvent(ev)?escape(ev.original_label):objs.length
            ? objs.map(o=>`<span class="badge badge-obj">${escape(o.name_zh)} (#${escape(o.short_id)}${isXchg?'':' · '+o.distance_m+'m'})</span>`).join('')
            : '<span style="color:#6d848b">5.5 m 内无已建图固定物体</span>';
        const kv=document.createElement('div');kv.className='ev-kv';
        kv.innerHTML=isXchg
            ? `<b>变化物体：</b><div>${objHtml}</div>
               <b>空间位置：</b><div>[${ev.position.map(v=>Number(v).toFixed(2)).join(', ')}] m（SE(3) 对齐中位残差 0.81 m）</div>
               <b>对比证据：</b><div>2026-08-13 帧 #${ev.frame_start} vs 2026-08-27 帧 #${ev.frame_end}</div>`
            : `<b>关联物体：</b><div>${objHtml}</div>
               <b>空间位置：</b><div>[${ev.position.map(v=>Number(v).toFixed(2)).join(', ')}] m · 位移约 ${ev.displacement_m||0} m</div>
               <b>证据帧段：</b><div>帧 ${ev.frame_start} → ${ev.frame_end}（代表帧 #${ev.frame}）</div>`;
        card.append(kv);

        const act=document.createElement('div');act.className='audit-card-actions';
        const locBtn=document.createElement('button');locBtn.type='button';locBtn.textContent='📍 地图定位';
        locBtn.onclick=async()=>{await selectEvent(ev);window.scrollTo({top:0,behavior:'smooth'});};
        act.append(locBtn);
        card.append(act);
        grid.append(card);
        if(isRecheck)continue;
        const btns=isXchg?[['ok','✅ 变化属实'],['bad_box','📦 框偏/遮挡'],['wrong','❌ 未变化(误报)']]:(isDyn?[['ok','✅ 正确'],['bad_box','📦 轨迹/框错'],['wrong','❌ 描述错']]:[['ok','✅ 正确'],['no_person','👻 无人误检'],['bad_box','📦 框选错误'],['wrong','❌ 描述错']]);
        for(const [val,lbl] of btns){
            const b=document.createElement('button');b.type='button';b.textContent=lbl;
            if(mk===val)b.className='mark-active-'+val;
            b.onclick=()=>{
                if(evMarks[ev.id]===val)delete evMarks[ev.id]; else evMarks[ev.id]=val;
                localStorage.setItem(EV_KEY,JSON.stringify({marks:evMarks,notes:evNotes}));
                syncEventReview(ev);renderEvents();
            };
            act.append(b);
        }
        const inp=document.createElement('input');inp.type='text';inp.value=evNotes[ev.id]||'';
        inp.style.cssText='width:100%;margin-top:6px;padding:5px 8px;border:1px solid #c2d0ce;border-radius:6px;font:inherit;font-size:12.5px';
        inp.placeholder='填错误原因或实际行为（回车直存服务器）…';
        const saveN=()=>{const v=inp.value.trim();if(v)evNotes[ev.id]=v;else delete evNotes[ev.id];localStorage.setItem(EV_KEY,JSON.stringify({marks:evMarks,notes:evNotes}));syncEventReview(ev);};
        inp.onchange=saveN;inp.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();saveN();inp.blur();}};
        card.append(inp);
    }
}
if($('ev-pills')){
    for(const p of $('ev-pills').querySelectorAll('.audit-pill')){
        p.onclick=()=>{
            for(const x of $('ev-pills').querySelectorAll('.audit-pill'))x.classList.remove('active');
            p.classList.add('active');evFilter=p.dataset.evf;renderEvents();
        };
    }
}
if($('event-search'))$('event-search').oninput=renderEvents;
if($('event-source'))$('event-source').onchange=e=>{
    setEventSource(e.target.value);
    renderEvents();
    scheduleFlat();
};
if($('layer-events'))$('layer-events').onchange=()=>{if($('layer-events').checked&&mode!=='events')selectMode('events');else scheduleFlat();};
if($('layer-objects'))$('layer-objects').addEventListener('change',()=>{if($('layer-objects').checked&&mode==='events')selectMode('objects');});
loadEventReviewsFromServer();
setEventSource(location.hash==='#event-recheck'?'recheck':'published');
if(['#event-controls','#event-recheck'].includes(location.hash))selectMode('events');
else
selectMode(location.hash.startsWith('#object=')""",
    )

    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (
        tpl.replace("__PLOTLY__", get_plotlyjs())
        .replace("__DATA__", json_str)
        .replace("__SESSION__", f"园区 4D 记忆巡检（08-13 + 08-27 两期 · {n_all} 物体 / {n_ev} 事件）")
    )
    atomic_write_json(OUT_LOCAL / "map-evidence-gdino-sam2.json", payload)
    atomic_write_text(OUT_LOCAL / PAGE_NAME, page)
    atomic_write_text(GUIDE_DIR / PAGE_NAME, page)

    print(json.dumps({
        "url": f"http://localhost:8766/guide/{PAGE_NAME}",
        "live_objects": n_all,
        "benches": n_bench,
        "cars_buses": n_car,
        "boxes": n_box,
        "cones": n_cone,
        "signs": n_sign,
        "immovable": n_immov,
        "movable": n_mov,
        "unclassified": n_uncls,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
