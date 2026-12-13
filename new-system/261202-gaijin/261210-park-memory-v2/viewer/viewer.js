"use strict";

const node = id => document.getElementById(id);
const classes = {
    bench: "长椅", fire_cabinet: "消防柜", fire_hydrant: "消火栓", fire_extinguisher: "灭火器",
    emergency_sign: "应急标识", electrical_box: "配电箱", drain_grate: "井盖/格栅",
    traffic_cone: "路锥", temporary_sign: "临时标牌", sign: "标牌", barrier: "隔离围挡",
    railing: "护栏", building: "建筑", pillar: "立柱", door: "门", lamp_post: "路灯",
    tree: "树木", bicycle: "自行车/电动车", bus: "大巴", car: "汽车", cart: "手推车",
    suitcase: "行李箱", cabinet: "柜体", trash_can: "垃圾箱", solar_fan: "太阳能风扇",
    shelf: "货架", furniture: "家具", unclassified: "未分类", person: "人物"
};
const statuses = {
    live: {title: "在库", color: "#218077"},
    replaced: {title: "换新", color: "#a43e49"},
    departed: {title: "离开", color: "#b9701f"},
    archived: {title: "归档", color: "#6a7780"}
};
const eventTypes = {
    object_change: {title: "跨期物体变化", color: "#ad3451"},
    human_object_interaction: {title: "人－物交互", color: "#a96719"},
    human_activity: {title: "人物活动", color: "#75459b"},
    dynamic_object_motion: {title: "车辆运动", color: "#24668e"}
};
const changes = {appeared: "新增", replaced: "换新", departed: "离开", group_modified: "组内变化"};
const observationKinds = {seen: "实体观测", state: "状态更新", member: "组内观测"};
const decisions = {
    baseline: "基线导入", continued: "延续", reactivated: "重新入库",
    baseline_group: "基线分组", coverage_completion: "盲区补全", pending_identity: "待确认身份",
    appeared: "新增", replaced: "换新", departed: "离开", group_location_continued: "组位置延续",
    ten_complete_patrols_unseen: "连续 10 次完整巡检未观测", visually_verified_clear_and_empty: "视觉确认离开",
    visually_verified_same_slot_replacement: "视觉确认换新"
};
const reviews = {
    legacy_import: "第 1 期历史结果导入", pending: "待人工复核",
    evidence_rechecked: "原图证据已复查", prior_human_correction: "沿用既有人工修正"
};
const sessions = [];
const histories = new Map();
let snapshot = {entities: [], events: [], route: []};
let currentIndex = -1;
let selection = null;
let listKind = "entity";
let map = null;
let playTimer = null;
let snapshotRevision = 0;
let detailRevision = 0;

function h(tag, text = "", className = "") {
    const element = document.createElement(tag);
    if (text) element.textContent = text;
    if (className) element.className = className;
    return element;
}

async function readJson(path, params = {}) {
    const query = new URLSearchParams(params);
    const response = await fetch(query.size ? `${path}?${query}` : path, {cache: "no-store"});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
}

function className(name) { return classes[name] || name; }
function entityTitle(entity) {
    return `${className(entity.class_name)}${entity.entity_kind === "group" ? "组" : ""}`;
}
function eventTitle(event) {
    const type = eventTypes[event.event_type]?.title || event.event_type;
    return changes[event.change_type] ? `${type} · ${changes[event.change_type]}` : type;
}
function statusLabel(status) { return statuses[status]?.title || status || "—"; }
function localCoordinates(value) {
    return value?.map(coordinate => Number(coordinate).toFixed(2)).join("，") || "—";
}
function launchDetails(title, action) {
    const button = h("button", title, "detail-link");
    button.type = "button";
    button.onclick = action;
    return button;
}

function visibleRows() {
    if (listKind === "entity") {
        const term = node("entity-search").value.trim().toLowerCase();
        const status = node("status-filter").value;
        const kind = node("entity-kind").value;
        return snapshot.entities.filter(entity => (
            (status === "all" || entity.status === status) &&
            (kind === "all" || entity.entity_kind === kind) &&
            `${entityTitle(entity)} ${entity.class_name} ${entity.desc_zh || ""} ${entity.entity_id}`
                .toLowerCase().includes(term)
        ));
    }
    const term = node("event-search").value.trim().toLowerCase();
    const type = node("event-filter").value;
    return snapshot.events.filter(event => (
        (type === "all" || event.event_type === type) &&
        `${eventTitle(event)} ${event.summary_zh} ${event.event_id}`.toLowerCase().includes(term)
    ));
}

function pointFor(row, kind) {
    if (!row) return null;
    if (kind === "entity") {
        return {
            id: row.entity_id, kind, position: row.position_m, label: entityTitle(row),
            size: row.entity_kind === "group" ? 6 : 4, color: statuses[row.status]?.color || "#426175"
        };
    }
    return {
        id: row.event_id, kind, position: row.position_m, end: row.position_end, label: eventTitle(row),
        size: 5, color: eventTypes[row.event_type]?.color || "#426175"
    };
}

function renderCatalog() {
    const rows = visibleRows();
    const selected = selection?.kind === "entity"
        ? snapshot.entities.find(item => item.entity_id === selection.id)
        : snapshot.events.find(item => item.event_id === selection?.id);
    const marker = pointFor(selected, selection?.kind);
    node("map-focus").disabled = !map || !marker?.position;
    const total = listKind === "entity" ? snapshot.entities.length : snapshot.events.length;
    node("catalog-count").textContent = `${rows.length} / ${total} ${listKind === "entity" ? "个实体" : "条事件"}`;
    const items = document.createDocumentFragment();
    for (const row of rows) {
        const point = pointFor(row, listKind);
        const button = h("button", "", "catalog-item");
        button.type = "button";
        button.style.setProperty("--item-color", point.color);
        button.setAttribute("aria-pressed", selection?.id === point.id);
        const title = h("strong", point.label);
        button.append(title);
        if (listKind === "entity") {
            const seen = row.last_seen_seq === sessions[currentIndex]?.seq_no
                ? "本期观测" : `最近观测第 ${row.last_seen_seq ?? "—"} 期`;
            button.append(h("small", `${statusLabel(row.status)} · ${seen}`));
            if (row.desc_zh) button.append(h("small", row.desc_zh.length > 44 ? row.desc_zh.slice(0, 44) + "…" : row.desc_zh));
        } else {
            button.append(h("small", row.summary_zh));
        }
        const kind = listKind;
        button.onclick = () => selectRecord(kind, point.id);
        items.append(button);
    }
    if (!rows.length) items.append(h("p", "当前筛选没有记录。", "muted"));
    node("catalog").replaceChildren(items);
    map?.update(rows.map(row => pointFor(row, listKind)), snapshot.route, marker);
}

function setKind(kind) {
    listKind = kind;
    for (const key of ["entity", "event"]) {
        const active = key === kind;
        const button = node(`${key}-tab`);
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", active);
        node(`${key}-filters`).classList.toggle("hidden", !active);
    }
    renderCatalog();
}

function selectRecord(kind, id) {
    selection = {kind, id};
    setKind(kind);
    setSideView("detail");
    syncUrl();
    renderDetail();
}

async function openMapRecord(kind, id, sessionId) {
    const index = sessions.findIndex(period => period.session_id === sessionId);
    if (index >= 0 && index !== currentIndex) {
        stopPlay();
        if (!await changePeriod(index)) return;
    }
    selectRecord(kind, id);
    if (sessionId) map?.focus();
}

function setSideView(view) {
    for (const name of ["qa", "detail"]) {
        const active = name === view;
        const button = node(`${name}-tab`);
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", active);
        node(`${name}-view`).classList.toggle("hidden", !active);
    }
}

function syncUrl() {
    const period = sessions[currentIndex];
    if (!period) return;
    const url = new URL(location.href);
    url.searchParams.set("session_id", period.session_id);
    url.searchParams.delete("entity_id");
    url.searchParams.delete("event_id");
    if (selection) url.searchParams.set(`${selection.kind}_id`, selection.id);
    history.replaceState({}, "", url);
}

function makeMeta(fields) {
    const list = h("dl", "", "memory-meta");
    for (const [label, value] of fields) {
        if (value === null || value === undefined || value === "") continue;
        list.append(h("dt", label), h("dd", String(value)));
    }
    return list;
}

function detailSection(title) {
    const section = h("section", "", "detail-section");
    section.append(h("h4", title));
    return section;
}

function paintEvidence(item, image, container, crop) {
    const {naturalWidth: width, naturalHeight: height} = image;
    const boxes = (item.boxes?.length ? item.boxes : [item.bbox]).filter(box =>
        Array.isArray(box) && box.length === 4 && box.every(Number.isFinite) &&
        0 <= box[0] && box[0] < box[2] && box[2] <= width &&
        0 <= box[1] && box[1] < box[3] && box[3] <= height);
    if (crop && boxes.length) {
        const left = Math.max(0, Math.floor(Math.min(...boxes.map(box => box[0]))) - 16);
        const top = Math.max(0, Math.floor(Math.min(...boxes.map(box => box[1]))) - 16);
        const right = Math.min(width, Math.ceil(Math.max(...boxes.map(box => box[2]))) + 16);
        const bottom = Math.min(height, Math.ceil(Math.max(...boxes.map(box => box[3]))) + 16);
        const canvas = h("canvas");
        canvas.width = right - left;
        canvas.height = bottom - top;
        canvas.setAttribute("role", "img");
        canvas.setAttribute("aria-label", image.alt);
        const context = canvas.getContext("2d");
        context.drawImage(image, left, top, canvas.width, canvas.height, 0, 0, canvas.width, canvas.height);
        context.strokeStyle = "#ff8b1f";
        context.lineWidth = 3;
        for (const [x0, y0, x1, y1] of boxes) context.strokeRect(x0 - left, y0 - top, x1 - x0, y1 - y0);
        image.replaceWith(canvas);
        return;
    }
    for (const [left, top, right, bottom] of boxes) {
        const mark = h("span");
        mark.style.left = `${100 * left / width}%`;
        mark.style.top = `${100 * top / height}%`;
        mark.style.width = `${100 * (right - left) / width}%`;
        mark.style.height = `${100 * (bottom - top) / height}%`;
        container.append(mark);
    }
    if (!boxes.length && Array.isArray(item.anchor) && item.anchor.length === 2 && item.anchor.every(Number.isFinite)) {
        const mark = h("span", "", "evidence-anchor");
        mark.style.left = `${100 * item.anchor[0] / width}%`;
        mark.style.top = `${100 * item.anchor[1] / height}%`;
        container.append(mark);
    }
}

function attachEvidenceImage(container, item, crop = false) {
    const image = h("img");
    image.alt = item.caption || item.filename || "观测原图";
    if (crop) image.loading = "lazy";
    image.onload = () => paintEvidence(item, image, container, crop);
    image.onerror = () => image.replaceWith(h("small", "原图文件无法读取。", "memory-error"));
    container.append(image);
    image.src = item.url;
}

function openEvidence(item) {
    const dialog = h("dialog", "", "evidence-modal");
    dialog.setAttribute("aria-label", "观测原图");
    const controls = h("div", "", "evidence-modal-controls");
    const close = h("button", "关闭");
    close.addEventListener("click", () => dialog.close());
    controls.append(h("strong", item.caption || item.filename || "观测原图"), close);
    const photo = h("div", "", "evidence-image");
    attachEvidenceImage(photo, item);
    dialog.append(controls, photo);
    dialog.addEventListener("close", () => dialog.remove(), {once: true});
    document.body.append(dialog);
    dialog.showModal();
}

function evidenceGrid(items, crop = false) {
    const grid = h("div", "", "evidence-grid");
    for (const item of items) {
        const figure = h("figure");
        const link = h("a", "", "evidence-image");
        link.href = item.url;
        link.target = "_blank";
        link.rel = "noopener";
        link.addEventListener("click", event => {
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            openEvidence(item);
        });
        attachEvidenceImage(link, item, crop);
        figure.append(link, h("figcaption", item.caption ? `${item.caption} · ${item.filename}` : item.filename));
        grid.append(figure);
    }
    return grid;
}

function displayAnswer(result) {
    const target = node("qa-answer");
    target.replaceChildren(h("p", result.answer, "qa-response"));
    if (result.evidence_inspection) {
        const inspection = result.evidence_inspection;
        const section = detailSection("原图细查");
        section.id = "qa-evidence-inspection";
        if (inspection.answer) section.append(h("p", inspection.answer, "qa-response"));
        if (inspection.message || !inspection.answer) {
            const style = inspection.status === "ok" ? "muted" : "memory-error";
            section.append(h("p", inspection.message || "原图细查未返回内容。", style));
        }
        target.append(section);
    }
    const points = (result.map_points || []).map(point => ({
        ...point, kind: point.event_id ? "event" : "entity", id: point.event_id || point.entity_id,
        position: point.position_m, sessionId: point.session_id
    }));
    map?.setAnswers(points);
    node("qa-layer-control").classList.toggle("hidden", !points.length);
    if (points.length && map) {
        const locations = detailSection("关联点位");
        locations.append(launchDetails(`在地图定位 ${points.length} 个点位`, () => map.focusAnswers()));
        const list = h("div", "", "qa-point-list");
        for (const point of points) {
            if (!point.id) continue;
            const title = point.label?.split(/[。！？]/, 1)[0] ||
                `${point.kind === "event" ? "事件" : "实体"} · ${localCoordinates(point.position)}`;
            list.append(launchDetails(
                `${point.sessionId ? formatPeriod(point.sessionId) + " · " : ""}${title}`,
                () => openMapRecord(point.kind, point.id, point.sessionId)
            ));
        }
        if (list.childElementCount) locations.append(list);
        target.append(locations);
        map.focusAnswers();
    }
    if (result.evidence?.length) {
        const section = detailSection("原图证据");
        section.append(evidenceGrid(result.evidence.map(item => ({
            ...item,
            caption: [item.session_id && formatPeriod(item.session_id),
                Number.isInteger(item.frame) && `帧 ${item.frame}`].filter(Boolean).join(" · ")
        }))));
        target.append(section);
    }
}

async function askMemory(event) {
    event.preventDefault();
    const question = node("qa-question").value.trim();
    const period = sessions[currentIndex];
    const submit = node("qa-submit");
    if (!question || !period || submit.disabled) return;
    const status = node("qa-status");
    submit.disabled = true;
    status.classList.remove("memory-error");
    status.textContent = "正在检索主账本…";
    node("qa-answer").replaceChildren();
    node("qa-layer-control").classList.add("hidden");
    map?.setAnswers([]);
    try {
        const response = await fetch("/api/ask", {
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({question, session_id: period.session_id,
                entity_id: selection?.kind === "entity" ? selection.id : null})
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
        status.textContent = Number.isInteger(result.matched_count) && result.status !== "unavailable"
            ? `${result.matched_count} 条匹配 · 查询时选择${formatPeriod(period.session_id)}` : "";
        displayAnswer(result);
    } catch (error) {
        status.classList.add("memory-error");
        status.textContent = `问答查询失败。${error.message}`;
    } finally {
        submit.disabled = false;
    }
}

const intakeRoutes = {
    visual_relocalization: "视觉重定位",
    lidar_then_visual_fallback: "激光优先，视觉兜底",
    lidar_height_review_then_visual_fallback: "激光高度复核，视觉兜底"
};

function reportMetric(value, unit, decimals = 2) {
    return Number.isFinite(value) ? `${value.toFixed(decimals)} ${unit}` : "—";
}

function auditCell(title, notes = []) {
    const cell = h("td", title);
    cell.append(...notes.map(note => h("small", note)));
    return cell;
}

function auditLidar(row) {
    if (!row.lidar) return auditCell(row.group === "B" ? "转视觉路线" : "暂无报告");
    const report = row.lidar;
    const notes = [report.covers_source ? `全程 GICP · ${report.window_seconds} 秒窗` : "短窗口回放"];
    if (report.covers_source && Number.isFinite(report.candidate_residual_median_m)) {
        notes.push(`候选残差中位数 ${reportMetric(report.candidate_residual_median_m, "m", 3)}`);
    } else if (Number.isFinite(report.minimum_held_out_median_m)) {
        notes.push(`留出残差中位数最低 ${reportMetric(report.minimum_held_out_median_m, "m", 3)}`);
    }
    notes.push(report.metric_accuracy_accepted ? "精度已验收" : "待独立验收");
    return auditCell(`候选 ${report.candidate_windows} / ${report.windows} 窗口`, notes);
}

function auditVisual(row) {
    if (!row.visual) return auditCell("暂无报告");
    const report = row.visual;
    const notes = [
        report.covers_source ? "全程回放" : `片段 · 起始帧 ${report.start_frame} · 步长 ${report.stride}`,
        report.independent_accuracy_accepted ? "精度已验收" : "待独立验收"
    ];
    if (Number.isFinite(report.pnp_depth_residual_median_m)) {
        notes.splice(1, 0, `深度残差中位数 ${reportMetric(report.pnp_depth_residual_median_m, "m", 3)}`);
    }
    return auditCell(`定位 ${report.localized_count} / ${report.frame_count} 帧`, notes);
}

async function refreshRecordingAudit() {
    const status = node("recording-audit-status");
    const refresh = node("refresh-recording-audit");
    const tbody = node("recording-audit-table").tBodies[0];
    if (refresh.disabled) return;
    refresh.disabled = true;
    status.classList.remove("memory-error");
    status.textContent = "正在读取验收报告…";
    try {
        const audit = await readJson("/api/recording-audit");
        status.textContent = audit.recording_count
            ? `${audit.recording_count} 期已检查 · A 组 ${audit.groups.A || 0} 期 · B 组 ${audit.groups.B || 0} 期 · 正式账本 ${audit.admitted_count} 期`
            : "暂无录制验收报告";
        const rows = document.createDocumentFragment();
        for (const record of audit.rows) {
            const row = h("tr");
            const period = h("th", record.session_id);
            period.scope = "row";
            const group = record.group ? `${record.group} 组` : "待分类";
            const codecs = record.sampled_codecs.map(codec => codec === "none" ? "无压缩" : "LZ4");
            const sensor = `${record.depth_width} × ${record.depth_height}${codecs.length ? ` · ${codecs.join(" / ")}` : ""}`;
            const admission = auditCell(intakeRoutes[record.route] || "待判定", [
                `轨迹候选${record.trajectory_candidate_allowed ? "可用" : "停用"}`,
                `速度峰值 ${reportMetric(record.max_speed_m_s, "m/s")} · 高度跨度 ${reportMetric(record.height_span_m, "m")}`
            ]);
            const ledger = h("td", record.admitted ? "已入库" : "待入库", record.admitted ? "recording-admitted" : "muted");
            row.append(period, auditCell(group, [sensor]), admission, auditLidar(record), auditVisual(record), ledger);
            rows.append(row);
        }
        tbody.replaceChildren(rows);
    } catch (error) {
        status.classList.add("memory-error");
        status.textContent = `验收报告读取失败（${error.message}）。`;
    } finally {
        refresh.disabled = false;
    }
}

async function renderDetail() {
    const currentRevision = ++detailRevision;
    const detail = node("memory-detail");
    if (!selection) {
        detail.replaceChildren(h("p", "选择实体、事件或地图点位。", "muted"));
        return;
    }
    if (selection.kind === "event") {
        const event = snapshot.events.find(item => item.event_id === selection.id);
        if (event) renderEventDetail(detail, event);
        else detail.replaceChildren(h("p", "这条事件属于其他巡检期次。", "muted"));
        return;
    }
    const entityId = selection.id;
    const active = snapshot.entities.find(item => item.entity_id === entityId);
    detail.replaceChildren(h("p", "正在读取物体历史…", "muted"));
    try {
        if (!histories.has(entityId)) histories.set(entityId, await readJson("/api/entity", {entity_id: entityId}));
        if (currentRevision !== detailRevision) return;
        renderEntityDetail(detail, histories.get(entityId), active, sessions[currentIndex]);
    } catch (error) {
        if (currentRevision !== detailRevision) return;
        detail.replaceChildren(h("p", `物体历史读取失败（${error.message}）。`, "memory-error"));
    }
}

function renderEventDetail(detail, event) {
    detail.replaceChildren(h("h3", eventTitle(event)), h("p", event.summary_zh));
    detail.append(makeMeta([
        ["期次", event.session_id],
        ["主坐标／米", localCoordinates(event.position_m)],
        ["起始时刻", formatEventTime(event.event_time_s)],
        ["持续时间", Number.isFinite(event.duration_s) ? `${event.duration_s.toFixed(1)} 秒` : null],
        ["置信度", Number.isFinite(event.confidence) ? `${Math.round(event.confidence * 100)}%` : null],
        ["视觉复核", {high: "高置信度", medium: "中置信度", low: "低置信度"}[event.review_confidence]],
        ["复核来源", reviews[event.human_review] || event.human_review],
        ["事件 ID", event.event_id]
    ]));
    if (event.evidence.length) {
        const section = detailSection(event.event_type === "object_change" ? "跨期对照原图" : "巡检原图证据");
        const evidence = event.evidence.map(item => ({
            ...item,
            caption: Number.isInteger(item.frame) ? `帧 ${item.frame}` : ""
        }));
        const periods = [...new Set(evidence.map(item => item.session_id).filter(Boolean))];
        if (event.event_type === "object_change" && periods.length > 1) {
            const comparison = h("div", "", "evidence-periods");
            for (const id of periods) {
                const column = h("section");
                column.append(h("h5", formatPeriod(id)), evidenceGrid(evidence.filter(item => item.session_id === id)));
                comparison.append(column);
            }
            section.append(comparison);
        } else {
            section.append(evidenceGrid(evidence));
        }
        detail.append(section);
    }
    if (event.entity_id || event.related_entity_id) {
        const section = detailSection("关联物体");
        for (const id of new Set([event.entity_id, event.related_entity_id].filter(Boolean))) {
            const entity = snapshot.entities.find(item => item.entity_id === id);
            section.append(launchDetails(
                entity ? `${entityTitle(entity)} · ${statusLabel(entity.status)}` : id,
                () => selectRecord("entity", id)
            ));
        }
        detail.append(section);
    }
}

function formatEventTime(time) {
    if (!Number.isFinite(time)) return null;
    if (time < 1e9) return `${time.toFixed(1)} 秒`;
    return new Date(time * 1000).toISOString().slice(0, 19).replace("T", " ") + " UTC";
}

function formatPeriod(sessionId) {
    const session = sessions.find(period => period.session_id === sessionId);
    return session ? `第 ${session.seq_no} 期` : sessionId;
}

function renderEntityDetail(detail, record, active, period) {
    const entity = record.entity;
    detail.replaceChildren(h("h3", entityTitle(entity)));
    if (entity.desc_zh) detail.append(h("p", entity.desc_zh));
    detail.append(makeMeta([
        ["本期状态", active ? statusLabel(active.status) : "尚未首次观测"],
        ["首见期次", `第 ${entity.first_seen_seq} 期`],
        ["最近观测", active?.last_seen_seq ? `第 ${active.last_seen_seq} 期` : null],
        ["主坐标／米", active ? localCoordinates(active.position_m) : null],
        ["可移动性", {movable: "可移动", immovable: "不可移动"}[entity.mobility]],
        ["实体 ID", entity.entity_id]
    ]));
    const recent = record.observations.findLast(item =>
        item.seq_no <= period.seq_no && item.observation_kind === "seen" && item.evidence);
    const proofPeriod = recent ? record.observations.filter(item => item.session_id === recent.session_id) : [];
    const imageRecord = item => ({
        ...item.evidence,
        bbox: item.bbox_2d || item.evidence.bbox,
        caption: [
            item.observation_kind === "member" ? `组内节点 ${item.native_dsg_id || ""}` : null,
            item.evidence.representative_member ? "组代表成员" : null,
            Array.isArray(item.valid_interval) ? `帧 ${item.valid_interval[0]}–${item.valid_interval[1]}` : null
        ].filter(Boolean).join(" · ")
    });
    const proof = proofPeriod.filter(item => item.observation_kind === "seen" && item.evidence).map(imageRecord);
    const memberProof = proofPeriod.filter(item => item.observation_kind === "member" && item.evidence).map(imageRecord);
    const proofLabel = recent?.session_id === period.session_id ? "本期" :
        `最近观测 · ${formatPeriod(recent?.session_id)}`;
    if (proof.length) {
        const section = detailSection(`${proofLabel}原图`);
        section.append(evidenceGrid(proof, true));
        detail.append(section);
    }
    if (memberProof.length) {
        const group = h("details", "", "detail-section");
        group.append(h("summary", `${proofLabel}组内证据 · ${memberProof.length} 个原生节点`), evidenceGrid(memberProof, true));
        detail.append(group);
    }
    const historySection = detailSection("实体演化");
    const historyList = h("div", "", "memory-timeline");
    const bySession = new Map();
    for (const item of record.observations) {
        if (!bySession.has(item.session_id)) bySession.set(item.session_id, []);
        bySession.get(item.session_id).push(item);
    }
    for (const [sessionId, records] of bySession) {
        const meaningful = records.filter(item => item.observation_kind !== "member");
        const states = meaningful.length ? meaningful : records.slice(0, 1);
        for (const item of states) {
            const title = `第 ${item.seq_no} 期 · ${observationKinds[item.observation_kind] || item.observation_kind}`;
            const button = launchDetails(title, () => {
                const index = sessions.findIndex(candidate => candidate.session_id === sessionId);
                if (index >= 0) changePeriod(index);
            });
            button.className = "timeline-item";
            button.setAttribute("aria-current", sessionId === period.session_id);
            const decision = decisions[item.decision] || item.decision;
            const verdict = decision ? ` · ${decision}` : "";
            const memberCount = records.length - meaningful.length;
            const members = memberCount ? ` · ${memberCount} 个组内观测` : "";
            button.append(h("small", `${statusLabel(item.status_after)}${verdict}${members}`));
            historyList.append(button);
        }
    }
    historySection.append(historyList);
    detail.append(historySection);
    if (record.edges.length) {
        const section = detailSection("关系");
        for (const edge of record.edges.filter(edge => edge.seq_no <= period.seq_no)) {
            const outgoing = edge.src_id === entity.entity_id;
            const related = outgoing ? edge.dst_id : edge.src_id;
            const relatedClass = outgoing ? edge.dst_class : edge.src_class;
            const labels = {
                REPLACED_BY: outgoing ? "换新后的物体" : "换新前的物体",
                IN_GROUP: outgoing ? "所属组" : "组成员",
                PARTICIPATED_IN: outgoing ? "参与的事件" : "参与的人物",
                INTERACTED_WITH: outgoing ? "交互对象" : "交互来源"
            };
            const label = labels[edge.edge_type] || edge.edge_type;
            section.append(launchDetails(
                `第 ${edge.seq_no} 期 · ${label} · ${className(relatedClass) || related}`,
                () => openMapRecord(edge.related_event ? "event" : "entity", related, edge.session_id)
            ));
        }
        if (section.childElementCount > 1) detail.append(section);
    }
}

function markPeriodControls() {
    const empty = currentIndex < 0;
    node("period").disabled = empty;
    node("period-slider").disabled = empty || sessions.length < 2;
    node("previous-period").disabled = currentIndex <= 0;
    node("next-period").disabled = empty || currentIndex >= sessions.length - 1;
    node("play").disabled = empty || sessions.length < 2;
    node("period").value = String(currentIndex);
    node("period-slider").value = currentIndex;
}

async function changePeriod(index) {
    if (!sessions[index]) return;
    const period = sessions[index];
    const revision = ++snapshotRevision;
    const note = node("session-note");
    note.classList.remove("memory-error");
    note.textContent = `正在加载第 ${period.seq_no} 期…`;
    try {
        const slice = await readJson("/api/session", {session_id: period.session_id});
        if (revision !== snapshotRevision) return false;
        snapshot = slice;
        currentIndex = index;
        const sourceTime = period.captured_at || "";
        const isUtc = sourceTime.endsWith("+00:00") || sourceTime.endsWith("Z");
        const date = sourceTime ? sourceTime.replace("T", " ").slice(0, 19) + (isUtc ? " UTC" : "") : period.session_id;
        const residual = Number.isFinite(period.icp_median_err) ? ` · ICP 中位残差 ${period.icp_median_err.toFixed(2)} m` : "";
        note.textContent = `${date} · ${period.map_version}${residual}`;
        node("qa-scope").textContent = `当前第 ${period.seq_no} 期`;
        if (!node("qa-submit").dataset.ready) {
            node("qa-submit").dataset.ready = "true";
            node("qa-submit").disabled = false;
        }
        markPeriodControls();
        syncUrl();
        renderCatalog();
        renderDetail();
        return true;
    } catch (error) {
        if (revision !== snapshotRevision) return false;
        stopPlay();
        markPeriodControls();
        note.classList.add("memory-error");
        note.textContent = `第 ${period.seq_no} 期读取失败（${error.message}）。`;
        return false;
    }
}

function stopPlay() {
    if (playTimer !== null) clearTimeout(playTimer);
    playTimer = null;
    node("play").textContent = "播放";
}

function startPlay() {
    if (playTimer !== null) {
        stopPlay();
        return;
    }
    let next = currentIndex >= sessions.length - 1 ? 0 : currentIndex + 1;
    node("play").textContent = "暂停";
    const advance = async () => {
        await changePeriod(next);
        if (playTimer === null) return;
        next++;
        if (next >= sessions.length) stopPlay();
        else playTimer = setTimeout(advance, 1500);
    };
    playTimer = setTimeout(advance, 0);
}

async function init() {
    node("open-recording-audit").onclick = () => {
        node("recording-audit").showModal();
        refreshRecordingAudit();
    };
    node("refresh-recording-audit").onclick = refreshRecordingAudit;
    node("qa-tab").onclick = () => setSideView("qa");
    node("detail-tab").onclick = () => setSideView("detail");
    node("qa-form").onsubmit = askMemory;
    for (const example of node("qa-examples").querySelectorAll("button")) {
        example.onclick = () => {
            node("qa-question").value = example.value;
            node("qa-question").focus();
        };
    }
    node("entity-tab").onclick = () => setKind("entity");
    node("event-tab").onclick = () => setKind("event");
    node("period").onchange = event => { stopPlay(); changePeriod(Number(event.target.value)); };
    node("period-slider").oninput = event => { stopPlay(); changePeriod(Number(event.target.value)); };
    node("previous-period").onclick = () => { stopPlay(); changePeriod(currentIndex - 1); };
    node("next-period").onclick = () => { stopPlay(); changePeriod(currentIndex + 1); };
    node("play").onclick = startPlay;
    for (const key of ["entity-search", "status-filter", "entity-kind", "event-search", "event-filter"]) {
        node(key).oninput = renderCatalog;
    }
    const [meshResult, sessionResult, configResult] = await Promise.allSettled([
        readJson("/map_v1.json"), readJson("/api/sessions"), readJson("/api/config")
    ]);
    node("person-option").hidden = configResult.value?.allow_person_search !== true;
    if (meshResult.status === "fulfilled") {
        const data = meshResult.value;
        map = new ParkMap(data, openMapRecord);
        node("map-note").textContent = `${data.map_version} · 第 1 期彩色网格 · ${data.voxel_m} m 展示体素`;
    } else {
        node("map-note").textContent = "底图读取失败。";
    }
    if (sessionResult.status === "rejected") {
        node("session-note").textContent = `主账本读取失败（${sessionResult.reason.message}）。`;
        node("session-note").classList.add("memory-error");
        return;
    }
    sessions.push(...sessionResult.value);
    if (!sessions.length) {
        node("session-note").textContent = "主账本暂无巡检期次。";
        return;
    }
    sessions.forEach((period, index) => {
        const option = h("option", `第 ${period.seq_no} 期 · ${period.session_id}`);
        option.value = index;
        node("period").append(option);
    });
    node("period-slider").max = sessions.length - 1;
    const query = new URLSearchParams(location.search);
    if (query.has("entity_id")) selection = {kind: "entity", id: query.get("entity_id")};
    else if (query.has("event_id")) selection = {kind: "event", id: query.get("event_id")};
    if (selection) {
        setKind(selection.kind);
        setSideView("detail");
    }
    const requestedIndex = sessions.findIndex(period => period.session_id === query.get("session_id"));
    await changePeriod(requestedIndex >= 0 ? requestedIndex : sessions.length - 1);
}

init();
