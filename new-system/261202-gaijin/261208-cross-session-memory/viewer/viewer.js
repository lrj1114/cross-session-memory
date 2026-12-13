"use strict";

const node = id => document.getElementById(id);
const classes = {
    bench: "长椅", fire_cabinet: "消防柜", fire_hydrant: "消火栓", fire_extinguisher: "灭火器",
    emergency_sign: "应急标识", electrical_box: "配电箱", drain_grate: "井盖/格栅",
    traffic_cone: "路锥", temporary_sign: "临时标牌", sign: "标牌", barrier: "隔离围挡",
    railing: "护栏", building: "建筑", pillar: "立柱", door: "门", lamp_post: "路灯",
    tree: "树木", bicycle: "自行车/电动车", bus: "大巴", car: "汽车", cart: "手推车",
    suitcase: "行李箱", cabinet: "柜体", trash_can: "垃圾箱", solar_fan: "太阳能风扇",
    shelf: "货架", furniture: "家具", unclassified: "未分类"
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
const changes = {appeared: "新增", replaced: "换新", departed: "离开"};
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
    node("catalog-count").textContent = `${rows.length} / ${total} ${listKind === "entity" ? "个物体记录" : "条事件"}`;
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
    syncUrl();
    renderDetail();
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

function evidenceGrid(items) {
    const grid = h("div", "", "evidence-grid");
    for (const item of items) {
        const figure = h("figure");
        const link = h("a", "", "evidence-image");
        link.href = item.url;
        link.target = "_blank";
        link.rel = "noopener";
        const image = h("img");
        image.src = item.url;
        image.loading = "lazy";
        image.alt = item.caption || item.filename;
        image.onload = () => {
            const box = item.bbox;
            if (!image.naturalWidth || !image.naturalHeight) return;
            const overlay = h("span");
            if (Array.isArray(box) && box.length === 4 && box.every(Number.isFinite)) {
                const [left, top, right, bottom] = box;
                overlay.style.left = `${100 * left / image.naturalWidth}%`;
                overlay.style.top = `${100 * top / image.naturalHeight}%`;
                overlay.style.width = `${100 * (right - left) / image.naturalWidth}%`;
                overlay.style.height = `${100 * (bottom - top) / image.naturalHeight}%`;
            } else if (Array.isArray(item.anchor) && item.anchor.length === 2 && item.anchor.every(Number.isFinite)) {
                overlay.classList.add("evidence-anchor");
                overlay.style.left = `${100 * item.anchor[0] / image.naturalWidth}%`;
                overlay.style.top = `${100 * item.anchor[1] / image.naturalHeight}%`;
            } else return;
            link.append(overlay);
        };
        image.onerror = () => {
            link.replaceWith(h("small", "原图文件无法读取。", "memory-error"));
        };
        link.append(image);
        figure.append(link, h("figcaption", item.caption ? `${item.caption} · ${item.filename}` : item.filename));
        grid.append(figure);
    }
    return grid;
}

async function renderDetail() {
    const currentRevision = ++detailRevision;
    const detail = node("memory-detail");
    if (!selection) {
        detail.replaceChildren(h("p", "选择物体、事件或地图点位。", "muted"));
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
        ["物体 ID", entity.entity_id]
    ]));
    const thisPeriod = record.observations.filter(item => item.session_id === period.session_id);
    const imageRecord = item => ({
        ...item.evidence,
        bbox: item.bbox_2d || item.evidence.bbox,
        caption: [
            item.observation_kind === "member" ? `组内节点 ${item.native_dsg_id || ""}` : null,
            Array.isArray(item.valid_interval) ? `帧 ${item.valid_interval[0]}–${item.valid_interval[1]}` : null
        ].filter(Boolean).join(" · ")
    });
    const proof = thisPeriod.filter(item => item.observation_kind !== "member" && item.evidence).map(imageRecord);
    const memberProof = thisPeriod.filter(item => item.observation_kind === "member" && item.evidence).map(imageRecord);
    if (proof.length) {
        const section = detailSection("本期原图");
        section.append(evidenceGrid(proof));
        detail.append(section);
    }
    if (memberProof.length) {
        const group = h("details", "", "detail-section");
        group.append(h("summary", `本期组内证据 · ${memberProof.length} 个原生节点`), evidenceGrid(memberProof));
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
            const label = edge.edge_type === "REPLACED_BY"
                ? outgoing ? "换新后的物体" : "换新前的物体"
                : outgoing ? "所属组" : "组成员";
            section.append(launchDetails(
                `第 ${edge.seq_no} 期 · ${label} · ${className(relatedClass) || related}`,
                () => selectRecord("entity", related)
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
        if (revision !== snapshotRevision) return;
        snapshot = slice;
        currentIndex = index;
        const sourceTime = period.captured_at || "";
        const isUtc = sourceTime.endsWith("+00:00") || sourceTime.endsWith("Z");
        const date = sourceTime ? sourceTime.replace("T", " ").slice(0, 19) + (isUtc ? " UTC" : "") : period.session_id;
        const residual = Number.isFinite(period.icp_median_err) ? ` · ICP 中位残差 ${period.icp_median_err.toFixed(2)} m` : "";
        note.textContent = `${date} · ${period.map_version}${residual}`;
        markPeriodControls();
        syncUrl();
        renderCatalog();
        renderDetail();
    } catch (error) {
        if (revision !== snapshotRevision) return;
        stopPlay();
        markPeriodControls();
        note.classList.add("memory-error");
        note.textContent = `第 ${period.seq_no} 期读取失败（${error.message}）。`;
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
    const [meshResult, sessionResult] = await Promise.allSettled([
        readJson("/map_v1.json"), readJson("/api/sessions")
    ]);
    if (meshResult.status === "fulfilled") {
        const data = meshResult.value;
        map = new ParkMap(data, selectRecord);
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
    if (selection) setKind(selection.kind);
    const requestedIndex = sessions.findIndex(period => period.session_id === query.get("session_id"));
    await changePeriod(requestedIndex >= 0 ? requestedIndex : sessions.length - 1);
}

init();
