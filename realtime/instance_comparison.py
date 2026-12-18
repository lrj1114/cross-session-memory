"""Read-only cross-recording proof sheets. Kept separate from reviewed QA data."""

from __future__ import annotations

import base64
import json

from workspace_paths import HERE, PROJECT

TARGETS = {
    "furniture": "椅子与桌子",
    "traffic_cone": "路锥",
    "temporary_sign": "标牌与立柱",
    "bench": "长椅",
    "lamp_post": "灯柱",
    "trash_can": "垃圾桶",
    "building": "建筑",
    "railing": "护栏",
    "fire_cabinet": "消防柜",
}


def comparison(first, second, crop):
    sessions = []
    for run in (first, second):

        def read(file, run=run):
            return json.loads((run / file).read_bytes())

        stats = read("runtime.json")
        sid = stats["session_id"]
        dataset = PROJECT / "daaam-runtime/multi-session-20261031/datasets" / sid

        def jpg(frame, box, dataset=dataset, sid=sid, **kwargs):
            data = crop(frame, box, dataset=dataset, **kwargs)
            if not data:
                raise FileNotFoundError(f"{sid} f{frame}")
            return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")

        products = []
        for t in read("tracks.json"):
            label = t["class_name"]
            if label not in TARGETS or t.get("group_observation"):
                continue
            frame = t["best_frame"]
            view = next(
                (v for v in t.get("instance_views", []) if v["frame_idx"] == frame),
                None,
            )
            name = (t.get("furniture_auto") or {}).get("name") or {
                "striped_cone": "黄黑路锥",
                "warning_cone": "警示路锥",
                "reflective_post": "反光立柱",
                "parking_a_frame": "A 字标牌",
            }.get(t.get("subtype"), TARGETS[label])
            products.append(
                {
                    "id": t["track_id"],
                    "label": label,
                    "name": name,
                    "frame": frame,
                    "xy": t["position_m"][:2],
                    "entity": t.get("matched_entity_id"),
                    "views": t["num_obs"],
                    "image": jpg(frame, t["best_box"], view=view),
                }
            )
        groups = []
        for g in read("groups.json"):
            for ref in g.get("references", []):
                groups.append(
                    {
                        "name": g["name"],
                        "label": g["class_name"],
                        "count": len(g["members"]),
                        "members": [m["track_id"] for m in g["members"]],
                        "frame": ref["frame"],
                        "shown": [b["member_number"] for b in ref["boxes"]],
                        "image": jpg(
                            ref["frame"], ref["bbox"], member_boxes=ref["boxes"]
                        ),
                    }
                )
        sessions.append(
            {
                "sid": sid,
                "date": sid[4:6] + "-" + sid[6:8],
                "fps": stats["wall_fps"],
                "products": products,
                "groups": groups,
            }
        )
    template = (HERE / "web/instance_comparison.html").read_text()
    data = json.dumps(
        {"sessions": sessions, "targets": TARGETS}, ensure_ascii=False
    ).replace("<", r"\u003c")
    return template.replace("/*__INPUT__*/", data)
