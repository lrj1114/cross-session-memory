"""Render paired review evidence from a frozen regression audit."""

import json
from hashlib import sha256
from html import escape

LABELS = {
    "oversegmentation": "过分割",
    "wrong_name": "名称错",
    "wrong_class": "类别错",
    "wrong_box": "框选错",
    "unhelpful_box": "框选无意义",
    "duplicate": "重复",
    "blurry_thumbnail": "模糊",
    "other": "其他",
    "correct": "人工确认正确",
    "uncertain": "待核",
}


def panel(run, baseline, payload, assets):
    report = run / "regression.json"
    if not report.is_file():
        return ""
    data = json.loads(report.read_text())
    if (
        data["old_sha256"] != sha256((baseline / "tracks.json").read_bytes()).hexdigest()
        or data["reviewed_sha256"] != sha256((run / "tracks.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Regression audit is for a different version")
    previous = json.loads((baseline / "evaluation.json").read_text())["object_detection"]
    current = payload["obj"]
    metrics = (
        f"旧报告使用 {previous['gt_objects']} 个审定单体。新版使用 {current['gt_objects']} 个单体，已归档的重复实体和组框证据从单体评分中排除。"
        if previous["gt_objects"] != current["gt_objects"]
        else f"两份报告均使用 {current['gt_objects']} 个审定单体。"
    )
    tracks = {r["track_id"]: r for r in payload["tracks"]}
    rows = []
    for row in data["rows"]:
        old = row["old_id"]
        old_image = next((baseline / "track-crops").glob(f"track-v4-{old}-*.jpg"), None)
        if old_image is None:
            raise ValueError(f"Missing old crop {old}")
        assets[old_image.name] = old_image
        rev = row["review"]
        label = rev.get("error_type") or rev.get("status") or "补充案例"
        details = " · ".join(
            filter(None, [LABELS.get(label, label), row["case"], rev.get("note"), rev.get("correction")])
        )
        targets = []
        for i in dict.fromkeys(
            row["direct_ids"] + row["parent_ids"] + row["source_ids"] + row["duplicate_targets"]
        ):
            if i not in tracks:
                continue
            t = tracks[i]
            targets.append(f"""<a href="{escape(t["crop"])}" target="_blank" rel="noopener">
                <img loading="lazy" alt="新版轨迹 {i}" src="{escape(t["crop"])}">新 #{i} {escape(t["class_zh"])}</a>""")
        if not targets:
            targets.append("<span>无确定的期末对应框</span>")
        reasons = list(dict.fromkeys(s.get("reason", "") for s in row["semantic"] if s.get("reason")))
        rows.append(f"""<article data-old="{old}" data-group="{escape(rev.get("status", "extra"))}" data-state="{escape(row["status"])}">
        <a href="/guide/{old_image.name}" target="_blank" rel="noopener"><img src="/guide/{old_image.name}" loading="lazy" alt="旧版轨迹 {old}">旧 #{old} {escape(row["old_class"])}</a>
        <div><b>{escape(row["status_zh"])}</b><br>{escape(details)}<br>{escape(" · ".join(reasons))}<br>
        <a target="_blank" rel="noopener" href="/frame?session={data["session"]}&amp;index={row["frame"]}">原帧 {row["frame"]} ↗</a></div>
        <div class="reg-images">{"".join(targets)}</div></article>""")
    return f"""<style>
    #regression{{border:1px solid #c5dbd4;padding:10px 14px;border-radius:8px;color:#214951;background:#f8fbfa}}
    #regression summary{{font-weight:650}}#regression p{{font-size:14px}}
    #regression article{{display:grid;grid-template-columns:155px 1fr 35%;gap:12px;font-size:14px;align-items:center;padding:12px;border-bottom:1px solid #dce6e2}}
    #regression article[hidden]{{display:none}}#regression img{{width:138px;height:94px;background:#eee;object-fit:contain;display:block}}
    #regression .reg-images{{display:flex;gap:12px;flex-wrap:wrap}}
    #regression-list{{max-height:480px;overflow:auto}}
    @media(max-width:720px){{#regression article{{grid-template-columns:1fr 1fr}}.reg-images{{grid-column:1/-1}}}}
    </style>
    <details id="regression"><summary>按旧编号回看物体错例与对照（{len(rows)}）</summary>
    <p>{metrics} 旧报告精确率 {previous["precision_vs_gt"]:.1%}、召回率 {previous["recall_overall"]:.1%}。本次精确率 {current["precision_vs_gt"]:.1%}、召回率 {current["recall_overall"]:.1%}。部分旧例参与了视觉校准。</p>
    <p>左侧是 v4 原框，中间是同帧追查结果，右侧是有依据关联的新版轨迹。点图放大。拦截、暂缓或未关联都不能直接算作修复。新版 ID 已重新分配。</p>
    <div class="v4-toolbar"><input type="search" id="reg-query" placeholder="旧编号或关键词，如 345" aria-label="旧编号或关键词">
    <select id="reg-group" aria-label="标注范围"><option value="">全部</option><option value="error">人工标错</option><option value="correct">应当保留</option><option value="uncertain">人工待核</option><option value="extra">补充案例</option><option value="remaining">同框同类仍在</option></select>
    <span id="reg-count"></span></div><div id="regression-list">{"".join(rows)}</div></details>
    <script>(()=>{{
      const group=document.getElementById('reg-group'), q=document.getElementById('reg-query'), list=document.getElementById('regression-list');
      function update(){{
        const query=q.value.trim().replace(/^#/,'').toLowerCase();let n=0;
        for(const row of list.children){{
          const matches=/^[0-9]+$/.test(query)?row.dataset.old===query:row.textContent.toLowerCase().includes(query);
          row.hidden=!matches||(group.value==='remaining'?row.dataset.state!=='still_present':!!group.value&&row.dataset.group!==group.value);
          if(!row.hidden)n++;
        }}
        document.getElementById('reg-count').textContent=n+' 项';list.scrollTop=0;
      }}
      group.onchange=q.oninput=update;update();
    }})()</script>"""
