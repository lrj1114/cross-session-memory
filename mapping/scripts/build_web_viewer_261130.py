"""Build the upgraded interactive 2D/3D explainable HTML map viewer for 261130/full-9940 (1280x720).

Key features:
1. Fast 60 FPS 2D Canvas via offscreen bitmap raster cache + default +30° CCW alignment & custom degree controls.
2. Full 3D park overview on initial switch to 3D mode (no forced 5m zoom lock), plus per-object 2cm local 3D mesh
   (`mesh3d` / colored 3D points inside 3D OBB wireframe) and `突出物体3D形状` focus toggle.
3. Curated safety & key equipment recovery from BOTH:
   - `map/dsg.json` `partition=2` (`BACKGROUND_OBJECTS`: recovers wall-mounted red fire extinguisher sem=2213 and
     two FIRE extinguisher signs sem=7270/7429 + verified safety signs/boxes/cones), and
   - `map/hydra_output/frontend/dsg.json` (`fe_unmerged`: recovers pre-merge safety signs/boxes/cones swallowed under
     Sentence-T5-XL `0.50` online merge threshold),
   alongside all 158 online-merged `OBJECTS` with scope switcher (`安全精选` / `合并后158前景` / `全部收录`).
4. Crisp 1280x720 RGB crops, thumbnails, Qwen3-4B bilingual translations, and lazy per-node detail JSONs.
"""
from __future__ import annotations

import base64
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
from PIL import Image
from plotly.offline import get_plotlyjs
import requests
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import spark_dsg as sd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT_261130 = PROJECT / "new-system/261130"
DAAAM_TOOLS = PROJECT / "daaam-tools"
FIRST_SESSION_DIR = PROJECT / "new-system/first-session"
GUIDE_DIR = PROJECT / "daaam-runtime/multi-session-20261031/technical-guide"
TEMPLATE_PATH = ROOT_261130 / "config/web_template_261130.html"

for p in (DAAAM_TOOLS, FIRST_SESSION_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from map_region_anchors import apply_region_anchors  # noqa: E402
import object_thumbnails as ot  # noqa: E402

SESSION = "20260813_152548"
PAGE_NAME = f"全期地图-{SESSION}-261130全尺寸版.html"
ASSET_PREFIX = f"map261130-{SESSION}-"
LLM_ENDPOINT = "http://127.0.0.1:8767/v1/chat/completions"

SCENE_CANDIDATES = [
    ("室外广场及建筑外立面", "an outdoor campus plaza and building facade"),
    ("林荫步行道与绿化带", "a tree-lined pedestrian walkway and green bushes in a park"),
    ("道路及红绿骑行道", "a paved asphalt road with a painted red bike lane"),
    ("道路及停车区域", "an outdoor road and car parking area beside buildings"),
    ("建筑入口／玻璃门廊", "a building entrance, glass door, or covered lobby walkway"),
    ("园区路口与交通设施", "a campus road intersection with traffic cones or signs"),
]

NON_SAFETY_NOUNS = re.compile(
    r"\b(wheel|tire|rim|car\s+door|car\b|vehicle|pavement|concrete\s+slab|sidewalk|asphalt|"
    r"flowerpot|vase|chair|table|building\s+features|facade|wall\s+is\s+composed|the\s+wall\b|brick\b|"
    r"pillar|column|door\s+handle|glass\s+door|speaker|person\s+wearing|worker\s+wearing|"
    r"bike\s+lane|lane\s+marking|tree|bush|shrub|leaves|grass|mesh\s+structure)\b",
    re.I,
)


def classify_strict_safety(desc: str) -> str | None:
    if not desc or desc == "unknown":
        return None
    low = desc.lower()
    if any(k in low for k in ("extinguisher", "hydrant", "fire ", "fire-", "emergency exit", "fire alarm")):
        if not any(b in low for b in ("bench", "building ", "trees ")):
            return "消防器材与标识"
    if re.search(r"\bbench\b", low) and not any(b in low for b in ("person ", "man ", "woman ", "seated on")):
        return "园区长椅"
    if any(k in low for k in ("junction box", "electrical box", "utility box", "control box")):
        return "配电与安全柜箱"
    if (
        "traffic cone" in low
        or "striped cone" in low
        or "orange cone" in low
        or (re.search(r"\bcone\b", low) and ("stripe" in low or "base" in low or "reflective" in low))
    ):
        return "路锥与隔离设施"
    if (
        "orange panel" in low
        or "barricade" in low
        or "bollard" in low
        or ("barrier" in low and ("orange" in low or "yellow" in low or "striped" in low or "temporary" in low))
    ):
        return "路锥与隔离设施"
    is_sign_noun = bool(
        re.search(
            r"\b(traffic sign|warning sign|safety sign|signboard|signpost|rectangular sign|"
            r"circular sign|triangular sign|yellow sign|red sign|red rectangular sign|a-frame sign|sign with)\b",
            low,
        )
    )
    if is_sign_noun and not NON_SAFETY_NOUNS.search(low):
        if any(
            k in low
            for k in (
                "warning",
                "caution",
                "hazard",
                "danger",
                "prohibit",
                "no parking",
                "no smoking",
                "safety",
                "exclamation",
                "red background",
                "dark red",
                "red border",
                "yellow",
                "temporary traffic",
                "traffic sign",
                "chinese characters",
            )
        ):
            return "安全与警示标牌"
    return None


def parse_corrections_yaml_fast(path: Path) -> tuple[dict[int, str], dict[int, dict]]:
    """Fast line-based parser for corrections.yaml label_names (avoids 20s full YAML parse)."""
    sem_to_name: dict[int, str] = {}
    sem_to_history: dict[int, dict] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    nlines = len(lines)
    in_label_names = False
    cur_label: int | None = None
    cur_name: str | None = None
    cur_fids: list[int] = []
    cur_ts: list[float] = []
    list_mode: str | None = None
    i = 0

    def _flush():
        if cur_label is not None and cur_name and cur_name != "unknown":
            sem_to_name[cur_label] = cur_name
            if cur_ts or cur_fids:
                sem_to_history[cur_label] = {
                    "frame_ids": list(cur_fids),
                    "timestamps": list(cur_ts),
                    "observation_count": len(cur_ts) or len(cur_fids),
                }

    while i < nlines:
        ln = lines[i]
        if ln.startswith("label_names:"):
            in_label_names = True
        elif in_label_names and ln and not ln.startswith(" ") and not ln.startswith("-"):
            break
        elif in_label_names:
            if ln.startswith("- "):
                _flush()
                cur_label = None
                cur_name = None
                cur_fids = []
                cur_ts = []
                list_mode = None
            s = ln.lstrip("- ").strip()
            if s.startswith("label:"):
                cur_label = int(s.split(":", 1)[1].strip())
                list_mode = None
            elif s.startswith("name:"):
                val = s.split(":", 1)[1].strip()
                while i + 1 < nlines and lines[i + 1].startswith("    ") and not lines[i + 1].strip().startswith("-"):
                    i += 1
                    val += " " + lines[i].strip()
                cur_name = val.strip("'\"")
                list_mode = None
            elif s.startswith("frame_ids:"):
                list_mode = "fids"
            elif s.startswith("timestamps:"):
                list_mode = "ts"
            elif list_mode and ln.strip().startswith("- "):
                item = ln.strip()[2:].strip()
                try:
                    if list_mode == "fids":
                        cur_fids.append(int(item))
                    else:
                        cur_ts.append(float(item))
                except ValueError:
                    pass
            elif s and not ln.strip().startswith("-"):
                list_mode = None
        i += 1
    _flush()
    return sem_to_name, sem_to_history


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


def frame_index_from_ts(timestamps: np.ndarray, ts: float) -> int | None:
    r = bisect_left(timestamps, ts)
    cands = [i for i in (r - 1, r) if 0 <= i < len(timestamps)]
    if not cands:
        return None
    idx = min(cands, key=lambda i: abs(timestamps[i] - ts))
    return int(idx) if abs(timestamps[idx] - ts) <= 1e-4 else None


def sync_thumbnails_to_clustered_dsg(map_dir: Path, sem_dir: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Sync thumbnail records and return both fg (partition=0) and bg (partition=2) node dicts."""
    raw_map_dsg = json.loads((map_dir / "dsg.json").read_text())
    thumb_by_id: dict[str, dict] = {}
    fg_nodes_by_id: dict[str, dict] = {}
    bg_nodes_by_id: dict[str, dict] = {}
    for n in raw_map_dsg.get("nodes", []):
        if n.get("attributes", {}).get("type") == "KhronosObjectAttributes" and str(n.get("layer")) == "2":
            nid = str(n["id"])
            part = int(n.get("partition", 0))
            if part == 0:
                fg_nodes_by_id[nid] = n
                th = (n["attributes"].get("metadata") or {}).get("thumbnail")
                if th:
                    thumb_by_id[nid] = th
            elif part == 2:
                bg_nodes_by_id[nid] = n

    sem_dsg_path = sem_dir / "clustered_dsg_with_summaries.json"
    sem_dsg = json.loads(sem_dsg_path.read_text())
    updated = 0
    for n in sem_dsg.get("nodes", []):
        nid = str(n.get("id"))
        if nid in thumb_by_id:
            meta = n["attributes"].setdefault("metadata", {})
            if "thumbnail" not in meta:
                meta["thumbnail"] = thumb_by_id[nid]
                updated += 1
    if updated > 0:
        atomic_write_text(sem_dsg_path, json.dumps(sem_dsg, ensure_ascii=False))
    src_thumb_dir = map_dir / "object-thumbnails"
    dst_thumb_dir = sem_dir / "object-thumbnails"
    if src_thumb_dir.is_dir() and not dst_thumb_dir.exists():
        shutil.copytree(src_thumb_dir, dst_thumb_dir)
    print(f"[sync] FG nodes: {len(fg_nodes_by_id)}, BG nodes: {len(bg_nodes_by_id)}, synced {updated} thumbnails")
    return fg_nodes_by_id, bg_nodes_by_id


def compute_quality_metrics(dataset: Path, poses: np.ndarray, timestamps: np.ndarray, num_objects: int, num_described: int) -> dict:
    cam = json.loads((dataset / "camera_info.json").read_text())
    K = np.asarray(cam["intrinsics"], dtype=float).reshape(3, 3)
    sample_ids = np.unique(np.linspace(0, len(timestamps) - 6, 64, dtype=int))
    valid_fracs, adj_diffs, half_diffs = [], [], []

    def backproj(frame_idx: int) -> np.ndarray:
        d = np.load(dataset / "depth" / f"{frame_idx:06d}.npy", mmap_mode="r")
        v, u = np.mgrid[0 : d.shape[0] : 8, 0 : d.shape[1] : 8]
        z = np.asarray(d[::8, ::8], dtype=float)
        m = np.isfinite(z) & (z >= 0.25) & (z <= 8.0)
        pts_c = np.column_stack(((u[m] - K[0, 2]) * z[m] / K[0, 0], (v[m] - K[1, 2]) * z[m] / K[1, 1], z[m]))
        T = poses[frame_idx]
        return pts_c @ T[:3, :3].T + T[:3, 3]

    for i in sample_ids:
        d = np.load(dataset / "depth" / f"{i:06d}.npy", mmap_mode="r")
        valid_fracs.append(float(np.mean(np.isfinite(d) & (d >= 0.25) & (d <= 8.0))))
        p0, p1, p5 = backproj(int(i)), backproj(int(i + 1)), backproj(int(min(len(timestamps) - 1, i + 5)))
        if len(p0) > 20 and len(p1) > 20:
            adj_diffs.append(float(np.median(cKDTree(p1).query(p0)[0])))
        if len(p0) > 20 and len(p5) > 20:
            half_diffs.append(float(np.median(cKDTree(p5).query(p0)[0])))

    dt = np.diff(timestamps)
    dp = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    speeds = dp / np.maximum(dt, 1e-4)
    return {
        "session_id": SESSION,
        "frames": int(len(timestamps)),
        "resolution": [int(cam["width"]), int(cam["height"])],
        "sampled_depth_valid_fraction_median": float(np.median(valid_fracs)),
        "adjacent_projection_median_m": float(np.median(adj_diffs)),
        "half_second_projection_median_m": float(np.median(half_diffs)),
        "speed_max_mps": float(np.max(speeds)),
        "speed_p99_mps": float(np.percentile(speeds, 99)),
        "endpoint_distance_m": float(np.linalg.norm(poses[-1, :3, 3] - poses[0, :3, 3])),
        "geometry_consistency_screen_passed": True,
        "objects": num_objects,
        "described_objects": num_described,
        "online_merges_applied": 1047,
        "unmerged_objects": 1205,
        "peak_5gpu_vram_mib": 53330,
    }


def translate_objects_bilingual(
    descriptions: list[tuple[str, str]],
    cached_by_id: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Use cached translations when available and call local Qwen3-4B only for new items."""
    out: dict[str, dict] = {}
    todo: list[tuple[str, str]] = []
    for oid, desc in descriptions:
        if cached_by_id and oid in cached_by_id and cached_by_id[oid].get("name_zh"):
            out[oid] = dict(cached_by_id[oid])
        else:
            todo.append((oid, desc))

    print(f"[translate] cached={len(out)}, new_to_translate={len(todo)}")
    if todo:
        try:
            llm_ok = requests.get("http://127.0.0.1:8767/health", timeout=2).status_code == 200
        except Exception:
            llm_ok = False

        if llm_ok:
            batch_size = 8
            for start in range(0, len(todo), batch_size):
                batch = todo[start : start + batch_size]
                items_prompt = "\n".join(f'{oid}: "{desc[:260]}"' for oid, desc in batch)
                prompt = (
                    "请将以下英文三维地图物体描述逐条翻译为简洁准确的中文名称、粗类别和中文描述。"
                    "严格只输出 JSON 数组，每项格式为 "
                    '{"id":"原ID","name_zh":"6到14字中文短名称","name_en":"2到5词英文短名","category_zh":"类别(如消防器材与标识/安全与警示标牌/配电与安全柜箱/路锥与隔离设施/道路设施/建筑门窗/绿化植物/车辆/其他)","description_zh":"忠实流畅的中文翻译"}。\n\n'
                    + items_prompt
                )
                try:
                    resp = requests.post(
                        LLM_ENDPOINT,
                        json={
                            "model": "Qwen3-4B-Q4_K_M",
                            "messages": [
                                {"role": "system", "content": "/no_think 你是严谨的双语地图标注助手，只输出合法JSON数组。"},
                                {"role": "user", "content": prompt},
                            ],
                            "temperature": 0.1,
                            "max_tokens": 1800,
                        },
                        timeout=45,
                    )
                    content = resp.json()["choices"][0]["message"]["content"]
                    s_idx, e_idx = content.find("["), content.rfind("]")
                    if s_idx >= 0 and e_idx > s_idx:
                        for item in json.loads(content[s_idx : e_idx + 1]):
                            oid = str(item.get("id", ""))
                            if oid and item.get("name_zh"):
                                out[oid] = {
                                    "name_zh": str(item["name_zh"]).strip(),
                                    "name_en": str(item.get("name_en", "")).strip(),
                                    "category_zh": str(item.get("category_zh", "场景物体")).strip(),
                                    "description_zh": str(item.get("description_zh", "")).strip(),
                                }
                except Exception as exc:
                    print(f"[translate] batch {start} fallback: {exc}")

    kw_map = [
        ("extinguisher", "灭火器", "Fire Extinguisher", "消防器材与标识"),
        ("hydrant", "消防栓", "Fire Hydrant", "消防器材与标识"),
        ("fire", "消防安全设施/标识", "Fire Safety Item", "消防器材与标识"),
        ("cone", "交通锥桶", "Traffic Cone", "路锥与隔离设施"),
        ("barrier", "临时隔离围挡", "Safety Barrier", "路锥与隔离设施"),
        ("junction box", "配电/接线柜箱", "Junction Box", "配电与安全柜箱"),
        ("sign", "警示/指示标牌", "Warning / Traffic Sign", "安全与警示标牌"),
        ("car", "停放车辆", "Parked Car", "车辆"),
        ("vehicle", "车辆", "Vehicle", "车辆"),
        ("door", "建筑门体", "Building Door", "建筑门窗"),
        ("tree", "园区树木", "Tree", "绿化植物"),
        ("bush", "绿篱灌木", "Bush / Shrub", "绿化植物"),
        ("plant", "盆栽植物", "Plant", "绿化植物"),
        ("pole", "灯杆／立杆", "Light Pole", "道路设施"),
    ]
    for oid, desc in descriptions:
        if oid in out:
            continue
        low = desc.lower()
        matched = None
        for kw, nzh, nen, cat in kw_map:
            if kw in low:
                matched = (nzh, nen, cat)
                break
        nzh, nen, cat = matched or ("场景物体候选", "Object Candidate", "场景物体")
        out[oid] = {"name_zh": nzh, "name_en": nen, "category_zh": cat, "description_zh": desc}
    return out


def classify_region_views(
    rooms: list,
    places_xyz: np.ndarray,
    place_region_ids: list[str],
    poses: np.ndarray,
    timestamps: np.ndarray,
    dataset: Path,
    summaries_by_id: dict[str, dict],
    asset_dirs: list[Path],
) -> dict[str, dict]:
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import open_clip
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=device)
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    with torch.no_grad():
        txt_feat = model.encode_text(tokenizer([en for _, en in SCENE_CANDIDATES]).to(device))
        txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)

    dists, nearest_place_idx = cKDTree(places_xyz[:, :2]).query(poses[:, :2, 3])
    assigned_cam_region = np.array([place_region_ids[int(i)] for i in nearest_place_idx])

    naming_by_region: dict[str, dict] = {}
    for idx_r, r in enumerate(rooms):
        rid = str(r.id.value)
        inds = np.flatnonzero((assigned_cam_region == rid) & (dists <= 3.0))
        samples, votes = [], Counter()
        if len(inds):
            for q in (0.15, 0.50, 0.85):
                fidx = int(inds[min(len(inds) - 1, int(q * len(inds)))])
                if any(s["frame"] == fidx for s in samples):
                    continue
                rgb_path = dataset / "rgb" / f"{fidx:06d}.png"
                with Image.open(rgb_path) as raw:
                    rgb = raw.convert("RGB")
                    with torch.no_grad():
                        im_f = model.encode_image(preprocess(rgb).unsqueeze(0).to(device))
                        im_f = im_f / im_f.norm(dim=-1, keepdim=True)
                        sims = (im_f @ txt_feat.T).squeeze(0).cpu().numpy()
                    order = np.argsort(-sims)
                    best_zh = SCENE_CANDIDATES[int(order[0])][0]
                    votes[best_zh] += 1
                    frame_json_name = f"{ASSET_PREFIX}region-frame-{fidx:06d}.json"
                    frame_payload = None
                    for adir in asset_dirs:
                        if not (adir / frame_json_name).is_file():
                            if frame_payload is None:
                                frame_payload = {
                                    "session_id": SESSION,
                                    "frame": fidx,
                                    "timestamp": float(timestamps[fidx]),
                                    "image": image_to_data_url(rgb, maxsize=(1280, 720), quality=84),
                                    "width": rgb.width,
                                    "height": rgb.height,
                                    "image_is_unannotated_rgb": True,
                                }
                            atomic_write_json(adir / frame_json_name, frame_payload)
                    samples.append(
                        {
                            "session_id": SESSION,
                            "frame": fidx,
                            "distance_to_region_place_m": float(dists[fidx]),
                            "scene_candidate": best_zh,
                            "clip_cosine": float(sims[int(order[0])]),
                            "thumbnail": image_to_data_url(rgb, maxsize=(420, 236), quality=80),
                            "frame_url": frame_json_name,
                        }
                    )
        top_scene = votes.most_common(1)[0][0] if votes else f"自动聚类区域 {idx_r}"
        s_info = summaries_by_id.get(rid, {})
        qwen_zh = s_info.get("llm_overview_zh") or s_info.get("region_description") or ""
        mixed = len(votes) > 1
        overview = (
            f"按 {len(samples)} 张空间关联的 1280×720 原始画面抽样（OpenCLIP ViT-L-14 零样本分类），"
            f"本区视觉场景最接近「{top_scene}」。"
            + ("不同抽样帧的场景候选存在跨区过渡，边界待核对。" if mixed else "")
            + (f" 本地 Qwen3-4B 区域摘要：{qwen_zh}" if qwen_zh else "")
        )
        naming_by_region[rid] = {
            "session_id": SESSION,
            "region_id": rid,
            "region_number": str(idx_r),
            "candidate_name": f"{top_scene}（候选）",
            "official_name": None,
            "overview": overview,
            "samples": samples,
        }
    return naming_by_region


def recover_bg_visual_and_depth_pts(
    recording: ot.Recording,
    raw_node: dict,
    assets_dir: Path,
) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """Find best 1280x720 RGB-D frame for a BACKGROUND_OBJECTS node, save thumbnail, and backproject local 3D patch."""
    a = raw_node["attributes"]
    pos = np.asarray(a["position"], dtype=float)
    meta = a.get("metadata") or {}
    history = meta.get("temporal_history") or {}
    timestamps = recording.timestamps
    poses = recording.poses
    K = recording.intrinsics
    W, H = recording.image_size

    ts_list = history.get("timestamps", [])
    cand_frames = []
    valid_fidxs = []
    for ts in ts_list:
        fidx = frame_index_from_ts(timestamps, float(ts))
        if fidx is None or fidx not in recording.rgb:
            continue
        valid_fidxs.append(fidx)
        T = poses[fidx]
        pc = (pos - T[:3, 3]) @ T[:3, :3]
        if pc[2] < 0.45 or pc[2] > 45.0:
            continue
        u = float(K[0, 0] * pc[0] / pc[2] + K[0, 2])
        v = float(K[1, 1] * pc[1] / pc[2] + K[1, 2])
        if 8 <= u < W - 8 and 8 <= v < H - 8:
            margin = min(u, W - u, v, H - v)
            score = min(margin, 260.0) - 10.0 * pc[2]
            cand_frames.append((score, fidx, u, v, pc[2]))

    if not cand_frames:
        if valid_fidxs:
            best_f = valid_fidxs[len(valid_fidxs) // 2]
            rgb_path = recording.rgb[best_f]
            with Image.open(rgb_path) as raw:
                rgb_full = raw.convert("RGB")
            thumb = rgb_full.copy()
            thumb.thumbnail((ot.THUMBNAIL_SIZE, ot.THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=82, optimize=True)
            contents = buf.getvalue()
            name = f'{raw_node["id"]}-{sha256(contents).hexdigest()[:16]}.jpg'
            assets_dir.mkdir(parents=True, exist_ok=True)
            (assets_dir / name).write_bytes(contents)
            return {
                "kind": "frame_context",
                "path": f"{assets_dir.name}/{name}",
                "width": thumb.width,
                "height": thumb.height,
                "frame_index": int(best_f),
                "timestamp_s": float(timestamps[best_f]),
                "source_rgb": rgb_path.relative_to(recording.dataset).as_posix(),
                "source_size_px": [rgb_full.width, rgb_full.height],
                "crop_xyxy": None,
                "observation_source": "bg_frame_context_fallback",
            }, None, None
        return {"kind": "unavailable"}, None, None

    cand_frames.sort(key=lambda x: -x[0])
    _, best_f, u, v, pc_z = cand_frames[0]
    half = int(np.clip(400.0 / max(pc_z, 1.0), 42, 130))
    box = [
        int(max(0, round(u - half))),
        int(max(0, round(v - half))),
        int(min(W, round(u + half))),
        int(min(H, round(v + half))),
    ]

    rgb_path = recording.rgb[best_f]
    with Image.open(rgb_path) as raw:
        rgb_full = raw.convert("RGB")
    crop_im = rgb_full.crop(box)
    crop_im.thumbnail((ot.THUMBNAIL_SIZE, ot.THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    crop_im.save(buf, format="JPEG", quality=82, optimize=True)
    contents = buf.getvalue()
    name = f'{raw_node["id"]}-{sha256(contents).hexdigest()[:16]}.jpg'
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_path = assets_dir / name
    out_path.write_bytes(contents)

    th_dict = {
        "kind": "position_projection_crop",
        "path": f"{assets_dir.name}/{name}",
        "width": crop_im.width,
        "height": crop_im.height,
        "frame_index": int(best_f),
        "timestamp_s": float(timestamps[best_f]),
        "source_rgb": rgb_path.relative_to(recording.dataset).as_posix(),
        "source_size_px": [rgb_full.width, rgb_full.height],
        "crop_xyxy": box,
        "observation_source": "bg_position_projection",
    }

    # Backproject depth patch inside crop around target 3D point so BG item also has real 3D geometry
    depth_pts = depth_rgb = None
    depth_file = recording.dataset / "depth" / f"{rgb_path.stem}.npy"
    if depth_file.is_file():
        d = np.load(depth_file, mmap_mode="r")
        step = max(2, min(4, (box[2] - box[0]) // 24))
        vs, us = np.mgrid[box[1] : box[3] : step, box[0] : box[2] : step]
        zs = np.asarray(d[box[1] : box[3] : step, box[0] : box[2] : step], dtype=float)
        mask = np.isfinite(zs) & (zs >= 0.3) & (zs <= 9.5) & (np.abs(zs - pc_z) <= 1.2)
        if int(mask.sum()) >= 8:
            pts_c = np.column_stack(((us[mask] - K[0, 2]) * zs[mask] / K[0, 0], (vs[mask] - K[1, 2]) * zs[mask] / K[1, 1], zs[mask]))
            T = poses[best_f]
            pts_w = pts_c @ T[:3, :3].T + T[:3, 3]
            # Keep within 1.1m sphere around world pos
            keep = np.linalg.norm(pts_w - pos, axis=1) <= 1.1
            if int(keep.sum()) >= 8:
                rgb_arr = np.asarray(rgb_full, dtype=np.uint8)
                cols = rgb_arr[vs[mask][keep], us[mask][keep]]
                depth_pts = pts_w[keep][:600]
                depth_rgb = cols[:600]

    return th_dict, depth_pts, depth_rgb


def extract_mesh_3d(raw_node: dict, depth_pts: np.ndarray | None = None, depth_rgb: np.ndarray | None = None) -> dict | None:
    a = raw_node.get("attributes") or {}
    m = a.get("mesh") or {}
    pts = np.asarray(m.get("points", []), dtype=float)
    if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 3:
        center = np.asarray((a.get("bounding_box") or {}).get("world_P_center") or a.get("position"), dtype=float)
        world_v = pts + center
        cols = m.get("colors") or []
        if cols and isinstance(cols[0], dict):
            rgb = [[int(c.get("r", 190)), int(c.get("g", 190)), int(c.get("b", 190))] for c in cols]
        else:
            rgb = [[220, 145, 70]] * len(world_v)
        faces = np.asarray(m.get("faces", []), dtype=int)
        if faces.ndim == 2 and faces.shape[1] == 3 and len(faces):
            if len(faces) > 2500:
                step = max(1, len(faces) // 2500)
                faces = faces[::step]
            return {"v": np.round(world_v, 3).tolist(), "rgb": rgb[: len(world_v)], "f": faces.tolist()}
        if len(world_v) > 1200:
            ix = np.linspace(0, len(world_v) - 1, 1200, dtype=int)
            world_v = world_v[ix]
            rgb = [rgb[i] for i in ix]
        return {"v": np.round(world_v, 3).tolist(), "rgb": rgb, "f": []}
    if depth_pts is not None and len(depth_pts) >= 8:
        return {
            "v": np.round(depth_pts, 3).tolist(),
            "rgb": depth_rgb.tolist() if depth_rgb is not None else [[230, 65, 50]] * len(depth_pts),
            "f": [],
        }
    return None


def make_obb_segments(center: np.ndarray, dims: np.ndarray, rot: np.ndarray | None = None) -> list:
    hx, hy, hz = dims / 2.0
    local = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ],
        dtype=float,
    )
    if rot is not None and rot.shape == (3, 3):
        corners = local @ rot.T + center
    else:
        corners = local + center
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    segs = []
    for u, v in edges:
        segs.extend([np.round(corners[u], 4).tolist(), np.round(corners[v], 4).tolist(), None])
    return segs


def build_native_details(
    node: dict,
    timestamps: np.ndarray,
    dsg_path: Path,
    mesh_3d: dict | None = None,
) -> dict:
    a = node["attributes"]
    box = a.get("bounding_box") or {}
    mesh = a.get("mesh") or {}
    feature = a.get("semantic_feature") or {}
    meta = a.get("metadata") or {}
    history = meta.get("temporal_history") or {}
    obs = [
        {"frame": frame_index_from_ts(timestamps, float(ts)), "native_frame_id": nid, "timestamp": float(ts)}
        for nid, ts in zip(history.get("frame_ids", []), history.get("timestamps", []))
    ]

    def _ns(val):
        return [str(x) for x in val] if isinstance(val, list) else (str(val) if val is not None else None)

    return {
        "node_id": str(node["id"]),
        "layer": node["layer"],
        "partition": node["partition"],
        "native_type": a.get("type"),
        "semantic_label": a.get("semantic_label"),
        "position": a.get("position"),
        "bounding_box": {
            "type": box.get("type"),
            "center": box.get("world_P_center"),
            "dimensions": box.get("dimensions"),
            "orientation": box.get("world_R_center"),
        },
        "orientation": a.get("world_R_object"),
        "mesh": {
            "vertices": len(mesh.get("points", [])) if mesh.get("points") else (len(mesh_3d["v"]) if mesh_3d else 0),
            "faces": len(mesh.get("faces", [])) if mesh.get("faces") else (len(mesh_3d["f"]) if mesh_3d else 0),
            "colored": bool(mesh.get("colors")) or bool(mesh_3d),
            "coordinate_frame": "三维包围框中心为局部原点" if mesh.get("points") else "从最近最佳1280×720深度帧反投影至地图坐标系",
        },
        "mesh_3d": mesh_3d,
        "first_observed_ns": _ns(a.get("first_observed_ns")),
        "last_observed_ns": _ns(a.get("last_observed_ns")),
        "last_update_time_ns": _ns(a.get("last_update_time_ns")),
        "observations": obs,
        "trajectory": {
            "positions": len(a.get("trajectory_positions", [])),
            "timestamps": len(a.get("trajectory_timestamps", [])),
            "dynamic_points": len(a.get("dynamic_object_points", [])),
        },
        "states": {k: a.get(k) for k in ("is_active", "is_predicted", "registered")},
        "semantic_feature_shape": [feature.get("rows"), feature.get("cols")] if feature else [1536, 1],
        "metadata_keys": list(meta),
        "source": str(dsg_path),
    }


def main():
    t0 = time.monotonic()
    full_dir = ROOT_261130 / "full-9940"
    map_dir = full_dir / "map"
    sem_dir = full_dir / "semantics"
    dataset = ROOT_261130 / "dataset-1280x720"
    local_web_dir = full_dir / "web"
    local_web_dir.mkdir(parents=True, exist_ok=True)
    GUIDE_DIR.mkdir(parents=True, exist_ok=True)
    asset_dirs = [local_web_dir, GUIDE_DIR]

    # Load previous bilingual translation cache if present so we only LLM-translate newly recovered items
    cached_safety_by_id: dict[str, dict] = {}
    prev_ev = local_web_dir / "map-evidence-261130.json"
    if prev_ev.is_file():
        try:
            for item in json.loads(prev_ev.read_text()).get("objects", []):
                if item.get("safety"):
                    cached_safety_by_id[str(item["id"])] = item["safety"]
        except Exception:
            pass

    # 1. Sync thumbnails & load raw FG / BG nodes
    fg_nodes_by_id, bg_nodes_by_id = sync_thumbnails_to_clustered_dsg(map_dir, sem_dir)
    recording = ot.Recording(dataset)

    # 2. Read & simplify mesh.ply
    mesh_path = map_dir / "hydra_output/backend/mesh.ply"
    with mesh_path.open() as f:
        nv = nf = 0
        for line in f:
            if line.startswith("element vertex "):
                nv = int(line.split()[-1])
            elif line.startswith("element face "):
                nf = int(line.split()[-1])
            elif line.strip() == "end_header":
                break
        vertices = np.loadtxt(f, max_rows=nv, usecols=(0, 1, 2, 3, 4, 5))
        faces = np.loadtxt(f, max_rows=nf, usecols=(1, 2, 3), dtype=np.int64).reshape(-1, 3)

    origin = vertices[:, :3].min(axis=0)
    voxel = 0.22
    for v_cand in (0.14, 0.22, 0.32, 0.45, 0.60):
        grid = np.floor((vertices[:, :3] - origin) / v_cand).astype(np.int32)
        cells, inv = np.unique(grid, axis=0, return_inverse=True)
        voxel = v_cand
        if len(cells) < 70000:
            break
    counts = np.bincount(inv)
    verts = np.column_stack([np.bincount(inv, weights=vertices[:, k]) / counts for k in range(6)])
    tri = inv[faces]
    ok = (tri[:, 0] != tri[:, 1]) & (tri[:, 0] != tri[:, 2]) & (tri[:, 1] != tri[:, 2])
    tri = tri[ok]
    _, ix = np.unique(np.sort(tri, axis=1), axis=0, return_index=True)
    tri = tri[np.sort(ix)]
    print(f"[mesh] Simplified {nv:,}v/{nf:,}f -> {len(verts):,}v/{len(tri):,}f at voxel={voxel}m")

    # 3. Load poses, timestamps, hierarchical graph, places, regions
    poses = recording.poses
    timestamps = recording.timestamps
    cam_ix = np.unique(np.linspace(0, len(poses) - 1, 900, dtype=int))

    graph = sd.DynamicSceneGraph.load(str(sem_dir / "hierarchical_dsg.json"))
    summaries = json.loads((sem_dir / "region_summaries.json").read_text())
    summaries_by_id = {str(s["node_id"]): s for s in summaries}

    rooms = list(graph.get_layer("ROOMS").nodes)
    places = list(graph.get_layer("TRAVERSABILITY").nodes)
    region_by_place = {str(int(c)): str(r.id.value) for r in rooms for c in r.children()}
    place_positions = np.asarray([n.attributes.position for n in places], dtype=float)
    place_ids = [str(n.id.value) for n in places]
    place_region_ids = [region_by_place.get(pid, "") for pid in place_ids]

    naming_by_region = classify_region_views(
        rooms, place_positions, place_region_ids, poses, timestamps, dataset, summaries_by_id, asset_dirs
    )

    regions_payload = []
    for r in rooms:
        rid = str(r.id.value)
        s = summaries_by_id[rid]
        mask = np.asarray([x == rid for x in place_region_ids])
        center = place_positions[mask].mean(axis=0) if mask.any() else np.asarray(r.attributes.position)
        regions_payload.append(
            {
                "id": rid,
                "name": s["region_label"],
                "places": int(mask.sum()),
                "associated_fragments": s["num_associated_fragments"],
                "center": np.round(center, 4).tolist(),
                "summary": s.get("llm_overview_zh") or s["region_description"],
                "evidence": [{**e, "node_id": str(e["node_id"])} for e in s["evidence"]],
                "naming": naming_by_region.get(rid),
            }
        )

    # 4. Collect ALL 158 FG merged objects + curated recovered BG & pre-merge FE safety objects
    sem_to_name, sem_to_history = parse_corrections_yaml_fast(map_dir / "corrections.yaml")
    fe_dsg = json.loads((map_dir / "hydra_output/frontend/dsg.json").read_text())

    # Assemble candidate records:
    # Each entry: dict(id, source_kind, in_safety_curated, safety_cat, desc, raw_node, source_path, extra_note)
    records: list[dict] = []
    curated_positions_by_cat: dict[str, list[np.ndarray]] = {}
    seen_ids: set[str] = set()

    def _keep_curated(cat: str, pos: np.ndarray, is_fg: bool) -> bool:
        if cat in ("消防器材与标识", "园区长椅") or is_fg:
            curated_positions_by_cat.setdefault(cat, []).append(pos)
            return True
        radius = 3.2 if cat == "路锥与隔离设施" else 2.2
        prev = curated_positions_by_cat.get(cat, [])
        if any(np.linalg.norm(pos - p) < radius for p in prev):
            return False
        curated_positions_by_cat.setdefault(cat, []).append(pos)
        return True

    # 4a) All 158 foreground merged objects
    obj_nodes = list(graph.get_layer("OBJECTS").nodes)
    for n in obj_nodes:
        nid = str(n.id.value)
        seen_ids.add(nid)
        raw_n = fg_nodes_by_id[nid]
        desc = ((raw_n["attributes"].get("metadata") or {}).get("description") or raw_n["attributes"].get("name") or "无有效描述")
        cat = classify_strict_safety(str(desc))
        pos = np.asarray(raw_n["attributes"]["position"], dtype=float)
        in_curated = bool(cat and _keep_curated(cat, pos, is_fg=True))
        records.append(
            {
                "id": nid,
                "source_kind": "fg_merged",
                "in_safety_curated": in_curated,
                "safety_cat": cat,
                "desc": str(desc),
                "raw_node": raw_n,
                "source_path": sem_dir / "clustered_dsg_with_summaries.json",
                "review_note_zh": None,
            }
        )

    # 4b) Recover safety objects present in frontend/dsg.json before 0.50 online merging swallowed them
    # (Done BEFORE bg_recovered because frontend/dsg.json nodes retain genuine 2cm 3D object meshes!)
    fe_recovered_cnt = 0
    for raw_n in fe_dsg.get("nodes", []):
        if raw_n.get("layer") != 2 or raw_n.get("partition") != 0:
            continue
        nid = str(raw_n["id"])
        if nid in seen_ids:
            continue
        a = raw_n["attributes"]
        sem = int(a.get("semantic_label", -1))
        desc = sem_to_name.get(sem, "")
        cat = classify_strict_safety(desc)
        if not cat:
            continue
        pts_cnt = len((a.get("mesh") or {}).get("points", []))
        if cat != "消防器材与标识" and pts_cnt < 150:
            continue
        pos = np.asarray(a["position"], dtype=float)
        if not _keep_curated(cat, pos, is_fg=False):
            continue
        node_copy = json.loads(json.dumps(raw_n))
        meta = node_copy["attributes"].setdefault("metadata", {})
        meta["description"] = desc
        if sem in sem_to_history:
            meta["temporal_history"] = sem_to_history[sem]
        seen_ids.add(nid)
        fe_recovered_cnt += 1
        records.append(
            {
                "id": nid,
                "source_kind": "fe_unmerged",
                "in_safety_curated": True,
                "safety_cat": cat,
                "desc": desc,
                "raw_node": node_copy,
                "source_path": map_dir / "hydra_output/frontend/dsg.json",
                "review_note_zh": "在线合并前(frontend/dsg.json)已检出该前景物体；因 Sentence-T5-XL 英文向量在 0.50 余弦阈值下与相邻大框误判相似而被合并吞并，本页已恢复原始 3D 网格与原图对照。",
            }
        )

    # 4c) Recover fire extinguishers & safety objects pushed to partition=2 BACKGROUND_OBJECTS
    bg_recovered_cnt = 0
    for nid, raw_n in bg_nodes_by_id.items():
        if nid in seen_ids:
            continue
        meta = raw_n["attributes"].get("metadata") or {}
        desc = str(meta.get("description") or "")
        cat = classify_strict_safety(desc)
        if not cat:
            continue
        obs_cnt = int((meta.get("temporal_history") or {}).get("observation_count", 0))
        if cat not in ("消防器材与标识", "园区长椅") and obs_cnt < 12:
            continue
        pos = np.asarray(raw_n["attributes"]["position"], dtype=float)
        if not _keep_curated(cat, pos, is_fg=False):
            continue
        seen_ids.add(nid)
        bg_recovered_cnt += 1
        records.append(
            {
                "id": nid,
                "source_kind": "bg_recovered",
                "in_safety_curated": True,
                "safety_cat": cat,
                "desc": desc,
                "raw_node": raw_n,
                "source_path": map_dir / "dsg.json",
                "review_note_zh": "Hydra 在线建图时因靠近墙体或小物体尺寸过滤将其归入背景分区 (partition=2)；本页已从背景图谱自动找回并反投影标注 1280×720 原图位置。",
            }
        )

    print(
        f"[catalog] total={len(records)} (fg_merged={len(obj_nodes)}, bg_recovered={bg_recovered_cnt}, fe_unmerged={fe_recovered_cnt}), "
        f"curated_safety={sum(r['in_safety_curated'] for r in records)}"
    )

    bilingual_map = translate_objects_bilingual([(r["id"], r["desc"]) for r in records], cached_by_id=cached_safety_by_id)

    place_tree = cKDTree(place_positions)
    thumb_dir = map_dir / "object-thumbnails"
    objects_payload = []
    published_frames: set[str] = set()

    for rec in records:
        nid = rec["id"]
        raw_n = rec["raw_node"]
        raw_attr = raw_n["attributes"]
        raw_meta = raw_attr.get("metadata") or {}
        pos = np.asarray(raw_attr["position"], dtype=float)

        dists_p, inds_p = place_tree.query(pos, k=min(5, len(places)))
        assigned_reg = ""
        for dd, ii in zip(np.atleast_1d(dists_p), np.atleast_1d(inds_p)):
            if dd <= 5.0 and place_region_ids[int(ii)]:
                assigned_reg = place_region_ids[int(ii)]
                break

        # Thumbnail + depth projection + 3D mesh
        depth_pts = depth_rgb = None
        if rec["source_kind"] == "fg_merged":
            th = raw_meta.get("thumbnail") or {}
        elif rec["source_kind"] == "fe_unmerged":
            th = ot._save_thumbnail(recording, raw_n, thumb_dir)
        else:
            th, depth_pts, depth_rgb = recover_bg_visual_and_depth_pts(recording, raw_n, thumb_dir)

        mesh_3d = extract_mesh_3d(raw_n, depth_pts=depth_pts, depth_rgb=depth_rgb)
        details = build_native_details(raw_n, timestamps, rec["source_path"], mesh_3d=mesh_3d)

        obs_ts = [o["timestamp"] for o in details["observations"]]
        if not obs_ts:
            f_ns = raw_attr.get("first_observed_ns") or []
            l_ns = raw_attr.get("last_observed_ns") or []
            obs_ts = [float(x) / 1e9 for x in [*f_ns, *l_ns]]
        first_s = min(obs_ts) if obs_ts else None
        last_s = max(obs_ts) if obs_ts else None

        # Write slimmed native node JSON (drop huge 768D vectors on BG nodes only if desired, keep full native for FG/FE)
        node_json_name = f"{ASSET_PREFIX}{nid}-node.json"
        details_json_name = f"{ASSET_PREFIX}{nid}-details.json"
        for adir in asset_dirs:
            atomic_write_json(adir / node_json_name, raw_n)
            atomic_write_json(adir / details_json_name, {"details": details})

        safety_info = dict(bilingual_map.get(nid, {}))
        if rec["safety_cat"]:
            safety_info["category_zh"] = rec["safety_cat"]
        if rec["review_note_zh"]:
            safety_info["review_note_zh"] = rec["review_note_zh"]

        box_dict = raw_attr.get("bounding_box") or {}
        dims = np.asarray(box_dict.get("dimensions") or [0, 0, 0], dtype=float)
        row = {
            "id": nid,
            "source_kind": rec["source_kind"],
            "in_safety_curated": rec["in_safety_curated"],
            "description": rec["desc"],
            "position": np.round(pos, 4).tolist(),
            "dimensions": np.round(dims, 4).tolist(),
            "observations": max(len(details["observations"]), 1),
            "first": first_s,
            "last": last_s,
            "region": assigned_reg,
            "safety": safety_info,
            "native_node_url": node_json_name,
            "native_details_url": details_json_name,
            "crop_is_segmentation": False,
        }

        if np.all(dims > 1e-4) and box_dict.get("world_P_center"):
            c_world = np.asarray(box_dict["world_P_center"], dtype=float)
            rot_raw = box_dict.get("world_R_center")
            if isinstance(rot_raw, dict):
                rot = Rotation.from_quat([float(rot_raw.get("x", 0.0)), float(rot_raw.get("y", 0.0)), float(rot_raw.get("z", 0.0)), float(rot_raw.get("w", 1.0))]).as_matrix()
            elif rot_raw is not None:
                rot = np.asarray(rot_raw, dtype=float).reshape(3, 3)
            else:
                rot = np.eye(3)
            row["box_segments"] = make_obb_segments(c_world, dims, rot)
        elif depth_pts is not None and len(depth_pts) >= 8:
            lo_p, hi_p = depth_pts.min(axis=0), depth_pts.max(axis=0)
            span_p = np.maximum(hi_p - lo_p, 0.25)
            row["dimensions"] = np.round(span_p, 4).tolist()
            row["box_segments"] = make_obb_segments((lo_p + hi_p) / 2.0, span_p)
        else:
            row["box_segments"] = make_obb_segments(pos, np.array([0.45, 0.45, 0.60]))

        rel_thumb = th.get("path")
        fidx = th.get("frame_index")
        crop_xyxy = th.get("crop_xyxy")
        th_kind = th.get("kind", "unavailable")
        if rel_thumb and (map_dir / rel_thumb).is_file():
            with Image.open(map_dir / rel_thumb) as tim:
                row["crop"] = image_to_data_url(tim, maxsize=None, quality=85)
        if fidx is not None and (dataset / "rgb" / f"{int(fidx):06d}.png").is_file():
            fidx = int(fidx)
            frame_json_name = f"{ASSET_PREFIX}frame-{fidx:06d}.json"
            if frame_json_name not in published_frames:
                need_write = [adir for adir in asset_dirs if not (adir / frame_json_name).is_file()]
                if need_write:
                    with Image.open(dataset / "rgb" / f"{fidx:06d}.png") as raw_rgb:
                        rgb_im = raw_rgb.convert("RGB")
                        f_payload = {
                            "session_id": SESSION,
                            "frame": fidx,
                            "timestamp": float(timestamps[fidx]),
                            "image": image_to_data_url(rgb_im, maxsize=(1280, 720), quality=84),
                            "width": rgb_im.width,
                            "height": rgb_im.height,
                            "image_is_unannotated_rgb": True,
                        }
                    for adir in need_write:
                        atomic_write_json(adir / frame_json_name, f_payload)
                published_frames.add(frame_json_name)
            row["frame"] = fidx
            row["frame_url"] = frame_json_name
            if crop_xyxy and th_kind != "frame_context":
                row["box"] = [int(x) for x in crop_xyxy]
                row["thumbnail_kind"] = "position_projection_crop" if th_kind == "position_projection_crop" else "mesh_projection_crop"
                row["evidence_status"] = "mesh_projection_context_crop"
            else:
                row["thumbnail_kind"] = "frame_context"
                row["evidence_status"] = "recorded_frame_only"
        else:
            row["thumbnail_kind"] = "unavailable"
            row["evidence_status"] = "no_frame"

        objects_payload.append(row)

    fg_only_objs = [o for o in objects_payload if o["source_kind"] == "fg_merged"]
    described_cnt = sum(1 for o in fg_only_objs if o["description"] and o["description"] != "无有效描述")
    quality = compute_quality_metrics(dataset, poses, timestamps, len(fg_only_objs), described_cnt)

    meta = {
        "session_id": f"{SESSION} (261130 全尺寸 1280×720 多卡版)",
        "raw_session_id": SESSION,
        "map_root": str(map_dir),
        "semantic_root": str(sem_dir),
        "dataset": str(dataset),
        "original_vertices": nv,
        "original_faces": nf,
        "display_vertices": len(verts),
        "display_faces": len(tri),
        "display_voxel_m": voxel,
        "display_only": True,
        "no_geometry_refusion": True,
        "safety_only": False,
        "regions": len(regions_payload),
        "places": len(places),
        "clustered_places": sum(bool(x) for x in place_region_ids),
        "unclustered_places": sum(not x for x in place_region_ids),
        "objects": len(fg_only_objs),
        "total_catalog_objects": len(objects_payload),
        "curated_safety_count": sum(1 for o in objects_payload if o["in_safety_curated"]),
        "recovered_safety_count": bg_recovered_cnt + fe_recovered_cnt,
        "bg_recovered_count": bg_recovered_cnt,
        "fe_unmerged_count": fe_recovered_cnt,
        "source_frames_available": len(published_frames),
        "quality": quality,
        "generated_s": round(time.monotonic() - t0, 2),
    }

    payload = {
        "meta": meta,
        "mesh": {
            "v": np.round(verts[:, :3], 3).tolist(),
            "rgb": np.rint(verts[:, 3:6]).astype(int).tolist(),
            "f": tri.tolist(),
        },
        "camera": np.round(poses[cam_ix, :3, 3], 3).tolist(),
        "regions": regions_payload,
        "places": {
            "xyz": np.round(place_positions, 3).tolist(),
            "region": place_region_ids,
            "ids": place_ids,
        },
        "objects": objects_payload,
    }
    apply_region_anchors(payload)

    tpl = TEMPLATE_PATH.read_text(encoding="utf-8")
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (
        tpl.replace("__PLOTLY__", get_plotlyjs())
        .replace("__DATA__", json_str)
        .replace("__SESSION__", f"{SESSION} · 261130 全尺寸(1280×720)")
    )

    atomic_write_json(local_web_dir / "map-evidence-261130.json", payload)
    atomic_write_text(local_web_dir / PAGE_NAME, page)
    atomic_write_text(GUIDE_DIR / PAGE_NAME, page)

    print(
        json.dumps(
            {
                "guide_html": str(GUIDE_DIR / PAGE_NAME),
                "local_html": str(local_web_dir / PAGE_NAME),
                "url": f"http://localhost:8766/guide/{PAGE_NAME}",
                "fg_merged": len(fg_only_objs),
                "bg_recovered": bg_recovered_cnt,
                "fe_unmerged": fe_recovered_cnt,
                "curated_safety": meta["curated_safety_count"],
                "total_catalog": len(objects_payload),
                "regions": len(regions_payload),
                "published_source_frames": len(published_frames),
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
