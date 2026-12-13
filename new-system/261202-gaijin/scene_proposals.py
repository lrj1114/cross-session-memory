"""Optional SceneLM-style sparse proposals from an explicit local VLM."""

import base64
from io import BytesIO
import json
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image

from event_memory import EventMemoryService
from inspection import _Inspection, _frame_ids, _id, _policy, _uniq
from object_quality import normalize_label


_VISIBLE = {"visible_surface", "clear_behind_prior"}
_OPERATIONS = {"ADD", "EDIT", "REMOVE"}
_MAX_PROPOSALS = 24
_MAX_RESPONSE_BYTES = 1024 * 1024
_IMAGE_BYTE_BUDGET = 24 * 1024 * 1024


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class LocalSceneVLM:
    """Call an OpenAI-compatible multimodal chat endpoint on loopback."""

    def __init__(self, endpoint, model, *, timeout=60):
        url = urlsplit(endpoint or "")
        if (url.scheme not in {"http", "https"} or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.username or url.password or url.fragment):
            raise ValueError("the SceneLM model endpoint must be an HTTP(S) loopback URL")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("the SceneLM model name is required")
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())

    def __call__(self, image, visible_objects):
        image = image.copy()
        image.thumbnail((1280, 1280))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88)
        data_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        slots = json.dumps(visible_objects, ensure_ascii=False, separators=(",", ":"))
        prompt = (
            "根据当前园区 RGB 画面与下面的可见旧物体列表，给出少量值得复核的稀疏变更提案。"
            "只返回 JSON 数组。每项包含 operation、entity_id、class_name、description。"
            "operation 只能是 ADD、EDIT、REMOVE。ADD 的 entity_id 为 null；"
            "EDIT 和 REMOVE 必须使用列表中已有的 entity_id。"
            "仅建议可见的完整非人类物体，不输出人员、衣物、车灯或轮胎等局部。"
            "深度状态 clear_behind_prior 可作为原位置缺席候选，不能判定实际移走。"
            "不要根据光线、视角、措辞差异或遮挡提出变更。没有明确线索时返回 []。"
            f"\n可见旧物体列表\n{slots}"
        )
        body = {
            "model": self.model, "temperature": 0, "max_tokens": 1200,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
        }
        request = Request(self.endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"}, method="POST")
        with self.opener.open(request, timeout=self.timeout) as response:
            data = response.read(_MAX_RESPONSE_BYTES + 1)
        if len(data) > _MAX_RESPONSE_BYTES:
            raise ValueError("the SceneLM endpoint response exceeds its budget")
        text = json.loads(data)["choices"][0]["message"]["content"].strip()
        if text.startswith("```"):
            text = text.partition("\n")[2].rpartition("```")[0].strip()
        return json.loads(text)


def _audited_rgb(memory, frame, as_of):
    evidence = memory.read_evidence(frame["source_id"], budget=_IMAGE_BYTE_BUDGET,
                                    as_of=as_of, include_content=True)
    if evidence["availability_status"] != "retained":
        return None
    primary = next((row for row in evidence["assets"] if row["path"] == evidence["locator"]), None)
    rgb = next((row for row in evidence["assets"] if row.get("role") in {"rgb", "rgb_frame"}), primary)
    if rgb is None:
        return None
    with Image.open(BytesIO(base64.b64decode(rgb["content_base64"]))) as image:
        return image.convert("RGB")


def _visible_targets(inspection, states, frame_id):
    targets = {}
    for entity, state in sorted(states.items()):
        active = inspection._last_active(state)
        visibility = inspection._visibility(active, frame_id)
        if visibility["status"] not in _VISIBLE or active.get("presence") == "absent_at_prior":
            continue
        targets[entity] = {
            "entity_id": entity, "class_name": active["class_name"],
            "description": active.get("description", "")[:300], "mobility": active["mobility"],
            "visibility": visibility["status"], "projected_pixel": visibility["pixel"],
        }
    return targets


def _validate_proposals(raw, targets, frame_id, frame, segment_id, model):
    if not isinstance(raw, list) or len(raw) > _MAX_PROPOSALS:
        raise ValueError("the SceneLM proposal response must be a bounded JSON list")
    proposals = {}
    for command in raw:
        if not isinstance(command, dict):
            raise ValueError("each SceneLM proposal must be a JSON object")
        operation = command.get("operation")
        entity_id = command.get("entity_id")
        label = command.get("class_name")
        description = command.get("description")
        if not isinstance(operation, str) or operation not in _OPERATIONS:
            raise ValueError("invalid SceneLM operation")
        if operation in {"EDIT", "REMOVE"} and (not isinstance(entity_id, str) or entity_id not in targets):
            continue
        if operation == "ADD" and entity_id is not None:
            continue
        if not isinstance(description, str) or not description.strip() or len(description) > 800:
            continue
        if label is not None and (not isinstance(label, str) or len(label) > 100):
            continue
        if normalize_label(label or description) in {"person", "human_fragment", "vehicle_fragment"}:
            continue
        sources = [frame["source_id"]]
        if frame.get("depth_source_id"):
            sources.append(frame["depth_source_id"])
        text = description.strip()
        proposal_id = _id("proposal", segment_id, frame_id, model, operation, entity_id, label, text)
        proposals[proposal_id] = {
            "id": proposal_id, "operation": operation, "entity_id": entity_id,
            "class_name": label, "description": text, "frame_ids": [frame_id], "source_ids": _uniq(sources),
            "generator": {"style": "scenelm_sparse_proposal", "model": model},
        }
    return list(proposals.values())


def _selected_frames(frames, max_frames):
    frame_ids = _frame_ids({"frame_ids": list(frames)})
    if all("timestamp" in frame for frame in frames.values()):
        frame_ids.sort(key=lambda frame_id: frames[frame_id]["timestamp"])
    if len(frame_ids) <= max_frames:
        return frame_ids
    if max_frames == 1:
        return [frame_ids[len(frame_ids) // 2]]
    return [frame_ids[round(i * (len(frame_ids) - 1) / (max_frames - 1))] for i in range(max_frames)]


def propose_scenes(memory, segment, *, endpoint=None, model=None, policy=None, max_frames=8, provider=None):
    """Return a segment with sparse proposals while leaving the source ledger read-only.

    A provider is a callable accepting a verified RGB Pillow image and the list
    of depth-visible tracks. The built-in provider uses only local loopback.
    """
    if type(max_frames) is not int or max_frames < 1:
        raise ValueError("max_frames must be a positive integer")
    model_name = model or ("injected-provider" if provider is not None else None)
    output = dict(segment, proposals=list(segment.get("proposals", [])))
    policy = _policy(policy)
    with EventMemoryService(":memory:", evidence_root=memory.evidence_root,
                            evidence_roots=memory.evidence_roots) as staging:
        memory.layers.db.backup(staging.layers.db)
        inspection = _Inspection(staging, segment, policy)
        inspection._record_source_rows()
        alignment = inspection._alignment()
        metadata = {"model": model_name, "policy": policy.version, "alignment": alignment,
                    "processed_frames": [], "generated_count": 0}
        output["scene_proposal_generation"] = metadata
        if not alignment["passed"] or not inspection.frames:
            return output
        provider = LocalSceneVLM(endpoint, model) if provider is None else provider
        existing = {proposal["id"] for proposal in output["proposals"]}
        states = inspection._read_live()
        for frame_id in _selected_frames(inspection.frames, max_frames):
            frame, _ = inspection._frame(frame_id)
            depth = inspection._depth(frame_id, frame)
            if depth is None or depth.ndim != 2 or not (np.isfinite(depth) & (depth > 0)).any():
                continue
            image = _audited_rgb(staging, frame, inspection.available)
            if image is None:
                continue
            targets = _visible_targets(inspection, states, frame_id)
            received = provider(image, list(targets.values()))
            proposals = _validate_proposals(received, targets, frame_id, frame, inspection.segment_id, model_name)
            metadata["processed_frames"].append(frame_id)
            for proposal in proposals:
                if proposal["id"] not in existing:
                    existing.add(proposal["id"])
                    output["proposals"].append(proposal)
                    metadata["generated_count"] += 1
    return output
