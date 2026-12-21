"""Replay the 26-patrol catalog and the supplied image variants against the local HTTP API.

These checks detect regressions on this snapshot. They cannot prove that no
event occurred in an unfilmed interval or replace review of the footage.
"""

import argparse
import base64
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs/current/v4/qa-eval-q1-q26"
CASES = [
    ("15:17:30", "09-14", "至少 20 具", "未拍到全部清走"),
    ("未能确认", "水带"),
    ("无法确定开走", "039"),
    ("08-20", "拆膜"),
    ("未确认卸货", "无法确定常见卸货时段", "09:47:48", "门口取下或交接货物"),
    ("09-13", "09-11", "没有巡逻录像"),
    ("没有可确认的施工时段", "交通锥"),
    ("10:52", "没有巡逻录像", "不能确定", "11:13:46"),
    ("11:13:46", "下方右段", "无法确认停放"),
    ("09-11", "消防柜", "右下角", "无法单独确认消防栓"),
    ("09-14", "围挡", "挖掘机", "无法确认"),
    ("09-11", "5 个交通锥", "6 个交通锥", "整点"),
    ("3 辆", "驶入", "无法确定"),
    ("请提供",),
    ("08-14", "08-18", "08-27", "抽查"),
    ("6 个消防柜",),
    ("09-14", "1 期", "0 次"),
    ("12 次", "9 期"),
    ("1 次", "09-11", "疑似"),
    ("4 期", "未确认"),
    ("消防栓", "灭火器", "2 个巡逻日"),
    ("08-20", "6 天"),
    ("92 条", "09:00-10:00", "15:00-16:00"),
    ("92 条", "10 个区域", "18 条", "左转"),
    ("09:00-10:00", "15:00-16:00"),
    ("未确认卸货", "无法确定常见卸货时段", "09:47:48", "门口取下或交接货物"),
]


def run(port, output):
    base = f"http://127.0.0.1:{port}/api/qa/"
    session = requests.Session()
    session.trust_env = False
    catalog = session.get(base + "catalog", timeout=30).json()
    questions = [v["question"] for v in catalog["examples"]]
    assert len(questions) == len(CASES)
    overview = session.get(base + "map", timeout=60).json()
    assert len(overview["sessions"]) == 26
    poly = next(p["polygon_xy"] for p in overview["places"] if p["id"].endswith(":011"))
    cases = [(i, None) for i in range(1, 27)] + [(7, "polygon")]
    cases.extend(
        (int(p.name[1:3]), p)
        for p in sorted((DOC / "q1_q26_test_images").glob("*.jpg"))
    )
    assert len(cases) == 41
    transfer_cases = [
        (
            "这么多期视频里面有没有卸货的事件",
            ("26 期", "1 次从手推车卸货", "第 19 期", "大巴侧舱", "未确认从机动车卸货"),
        ),
        ("从大巴卸货了吗？", ("未确认从大巴卸货",)),
        ("第19期有人给大巴装货吗？", ("确认向大巴装货 1 次", "2026-08-27", "大巴侧舱")),
        ("最新一期有卸货吗？", ("1 期", "确认卸货 0 次")),
    ]
    questions.extend(q for q, _ in transfer_cases)
    expected_answers = CASES + [words for _, words in transfer_cases]
    cases.extend((i, None) for i in range(27, len(questions) + 1))
    rows = []
    for i, p in cases:
        data = {"question": questions[i - 1], "snapshot": catalog["snapshot"]}
        if i == 7 and p:
            data["question"] = "图中标出的这个区域，最近一次进行施工是在什么时间段？"
        if p == "polygon":
            data["polygon_xy"] = poly
        elif p:
            data["image"] = (
                "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()
            )
        label = p.name if isinstance(p, Path) else p or "text"
        start = time.monotonic()
        res = session.post(base + "ask", json=data, timeout=200)
        elapsed = round(time.monotonic() - start, 3)
        d = res.json()
        answer = d.get("answer", d.get("error", ""))
        tools = d.get("tool_calls", [])
        cites = d.get("citations", [])
        expected = expected_answers[i - 1]
        errors = []
        if not res.ok or d.get("snapshot") != catalog["snapshot"]:
            errors.append("HTTP or snapshot")
        if i == 14 and p:
            pid = "place:map_v1:" + re.search("p([0-9]{3})", p.name)[1]
            expected = ("1 辆",) if pid.endswith("002") else ("未检索到",)
            if (
                len(tools) < 2
                or tools[0]["args"].get("intent") != "scene_to_place"
                or tools[1]["args"].get("place_ids") != [pid]
                or tools[1]["args"].get("relative_time") != "今天"
            ):
                errors.append("image location / date")
        if (
            i == 16
            and p
            and (not tools or tools[0]["args"].get("intent") != "object_to_class")
        ):
            errors.append("image count")
        if (
            i == 7
            and p
            and (
                not tools
                or tools[0]["args"].get("intent")
                != ("scene_to_place" if "scene" in label else "map_region")
            )
        ):
            errors.append("map / scene")
        errors.extend(word for word in expected if word not in answer)
        if i in (5, 17, 20, 26) or i > 26:
            if re.search(
                "灭火器|红色瓶|红色屏|消防柜",
                answer + "".join(c["text"] for c in cites),
            ):
                errors.append("unrelated evidence")
            for c in cites:
                attrs = c["attributes"]
                if attrs.get("transfer_confirmed") is True:
                    if (
                        i not in (27, 29)
                        or attrs.get("transfer_from") != "handcart"
                        or attrs.get("transfer_to") != "bus"
                    ):
                        errors.append("transfer direction or scope")
                elif (
                    attrs.get("review_subject") != "unloading_check"
                    or c["relation"] != "卸货线索（未确认）"
                ):
                    errors.append("unlabelled or unrelated clue")
            if i in (5, 26) and any(not c["place_id"].endswith(":001") for c in cites):
                errors.append("different entrance")
            if i in (17, 20, 28, 30) and cites:
                errors.append("no in-scope evidence in this snapshot")
            if (
                i in (27, 29)
                and sum(
                    c["attributes"].get("transfer_confirmed") is True for c in cites
                )
                != 1
            ):
                errors.append("expected one transfer")
        if i not in (6, 14, 17, 20, 28, 30) and not cites:
            errors.append("missing citation")
        if i == 15 and (
            answer.count("0 具") != 3
            or {c["session_id"][:8] for c in cites}
            != {"20260814", "20260818", "20260827"}
        ):
            errors.append("date set")
        if i == 18 and len(cites) != 12:
            errors.append("encounters")
        if i in {8, 9, 13, 14, 17} and any(
            not c["session_id"].startswith("20260914") for c in cites
        ):
            errors.append("wrong day")
        if i in {10, 12, 19} and any(
            not c["session_id"].startswith("20260911") for c in cites
        ):
            errors.append("wrong patrol")
        for j, c in enumerate(cites):
            if not c["evidence_refs"]:
                errors.append(f"citation {j} has no frame")
                continue
            for frame in range(len(c["evidence_refs"])):
                params = {"id": d["id"], "citation": j, "frame": frame}
                with session.get(base + "evidence", params=params, timeout=30) as img:
                    if not img.ok or not img.headers.get("Content-Type", "").startswith(
                        "image/"
                    ):
                        errors.append(f"citation {j} frame {frame} unreadable")
        row = {
            "case": f"Q{i:02d}" if i <= 26 else f"Transfer{i - 26:02d}",
            "input": label,
            "question": data["question"],
            "status": res.status_code,
            "answer": answer,
            "engine": d.get("engine"),
            "elapsed_s": elapsed,
            "issues": errors,
            "citations": [c["id"] for c in cites],
            "frames_checked": sum(len(c["evidence_refs"]) for c in cites),
            "calls": [
                {k: t[k] for k in ("tool", "args", "summary", "filter")} for t in tools
            ],
        }
        print(row["case"], label, res.status_code, elapsed, errors, flush=True)
        rows.append(row)
    output.write_text(
        json.dumps(
            {"snapshot": catalog["snapshot"], "results": rows},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    if any(r["issues"] for r in rows):
        raise SystemExit("Review issues in " + str(output))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    run(args.port, args.output)
