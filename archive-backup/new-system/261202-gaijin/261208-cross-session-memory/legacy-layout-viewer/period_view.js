// Add period slices to the backed-up GDINO/SAM2 viewer.
const periodViews = MAP.session_views;
const periodSelect = $('period-select');
for (const [key, view] of Object.entries(periodViews)) {
    periodSelect.add(new Option(view.label || key, key));
}
const params = new URLSearchParams(location.search);
const requestedPeriod = params.get('session_id');
let activePeriod = Object.hasOwn(periodViews, requestedPeriod) ? requestedPeriod : 'all';
periodSelect.value = activePeriod;

const eventsById = new Map((MAP.events || []).map(event => [String(event.id), event]));
function periodObjects() {
    return periodViews[activePeriod].object_ids.map(id => objects.get(String(id)));
}
function periodEvents() {
    return periodViews[activePeriod].event_ids.map(id => eventsById.get(String(id)));
}
function activeCamera() {
    const view = periodViews[activePeriod];
    return view.camera_paths ? view.camera_paths.flatMap((route, index) => index ? [null, ...route] : route) : view.camera || MAP.camera;
}

function describePeriod() {
    const pool = periodObjects();
    const events = periodEvents();
    const view = periodViews[activePeriod];
    $('period-summary').textContent = view.note || `${pool.length} 个物体 · ${events.length} 条事件`;
    $('object-tab').textContent = `📦 物体记忆巡检（${pool.length}）`;
    $('event-tab').textContent = `📅 事件记忆巡检（${events.length}）`;
    $('object-layer-label').textContent = `物体节点（${pool.length} 个，按类别分色）`;
    if (mode === 'objects') $('mode-title').textContent = `物体记忆节点（${pool.length} 个）`;

    const matches = {
        all: () => true,
        near12: o => (o.dist_to_path_m ?? Infinity) <= 12,
        bench: o => o.class_name === 'bench',
        car: o => ['car', 'bus'].includes(o.class_name),
        box: o => ['electrical_box', 'cabinet', 'fire_cabinet'].includes(o.class_name),
        cone: o => ['traffic_cone', 'barrier'].includes(o.class_name),
        sign: o => ['sign', 'temporary_sign', 'emergency_sign'].includes(o.class_name),
        immovable: o => o.mobility === 'immovable',
        movable: o => o.mobility === 'movable',
        unclassified: o => o.class_name === 'unclassified'
    };
    for (const pill of $('diag-pills').querySelectorAll('[data-diag]')) {
        const match = matches[pill.dataset.diag];
        if (match) pill.textContent = `${pill.textContent.replace(/\s*\(\d+\)\s*$/, '')} (${pool.filter(match).length})`;
    }
    for (const option of $('object-scope').options) {
        if (option.value === 'all') option.textContent = `全部收录对象（${pool.length} 个）`;
        if (option.value === 'immovable') option.textContent = `仅不可移动物体（${pool.filter(matches.immovable).length} 个）`;
        if (option.value === 'movable') option.textContent = `仅可移动物体（${pool.filter(matches.movable).length} 个）`;
    }
}

function eventMarkerColor(ev) {
    if (ev.event_type === 'object_state_change') return '#e11d48';
    if (ev.event_type === 'dynamic_object_motion') return '#0284c7';
    if (ev.event_type === 'human_object_interaction') return '#d97706';
    return '#9333ea';
}
function sync3DPeriod() {
    const camera = activeCamera();
    P.restyle(plot, {x: [xyz(camera, 0)], y: [xyz(camera, 1)], z: [xyz(camera, 2)]}, [1]);
    const positions = mapEvents.map(ev => ev.position);
    P.restyle(plot, {
        x: [xyz(positions, 0)], y: [xyz(positions, 1)], z: [xyz(positions, 2)],
        customdata: [mapEvents.map(ev => ev.id)],
        text: [mapEvents.map(ev => escape(ev.label))],
        'marker.color': [mapEvents.map(eventMarkerColor)],
        visible: $('layer-events').checked,
    }, [9]);
}

function showPeriod(key, updateURL = true) {
    if (!Object.hasOwn(periodViews, key)) return;
    activePeriod = key;
    periodSelect.value = key;
    if (updateURL) {
        const url = new URL(location.href);
        if (key === 'all') url.searchParams.delete('session_id');
        else url.searchParams.set('session_id', key);
        history.replaceState(null, '', url);
    }
    currentObject = currentEvent = hoveredObject = hoveredEvent = null;
    photoRevision++;
    $('selection').classList.add('hidden');
    $('intro').classList.remove('hidden');
    $('event-compare-photos').classList.add('hidden');
    $('ev-modal').classList.remove('open');
    P.restyle(plot, {visible: false}, [6, 7, 8]);
    $('detail-title').textContent = '原图证据与对象详情';
    $('search').value = '';
    $('object-scope').value = 'all';
    diagFilter = 'all';
    for (const pill of $('diag-pills').querySelectorAll('[data-diag]')) {
        pill.classList.toggle('active', pill.dataset.diag === diagFilter);
    }
    setEventSource();
    describePeriod();
    sync3DObjects();
    sync3DPeriod();
    if (mode === 'events') renderEvents();
    else search();
    overview();
}

function objectPeriodLabel(object) {
    return object.period_label || (object.observed_phase ? `第 ${object.observed_phase} 期` : '');
}
function addPeriodBadge(object, container) {
    const label = objectPeriodLabel(object);
    if (!label) return;
    const badge = document.createElement('span');
    badge.className = 'badge badge-bg';
    badge.textContent = label;
    container.append(badge);
}
function openRecordingObject(record, key = record.review_session_id) {
    if (key && key !== activePeriod) showPeriod(key);
    selectMode('objects');
    selectObject(record.id);
}
function appendSignGroupDetails(object, container) {
    if (object.sign_group_view_id) {
        const group = objects.get(object.sign_group_view_id);
        if (group) {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'period-history-button';
            button.textContent = `打开${group.safety.name_zh}`;
            button.onclick = () => openRecordingObject(group);
            container.append(button);
        }
    }
    const members = (object.group_members || []).map(id => objects.get(id)).filter(Boolean);
    if (!members.length) return;
    const details = document.createElement('details');
    details.className = 'sign-group-details';
    details.open = currentObject === object;
    const heading = document.createElement('summary');
    heading.textContent = `组成员（${members.length} 块）`;
    const list = document.createElement('ul');
    for (const member of members) {
        const row = document.createElement('li');
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = member.safety.name_zh;
        button.onclick = () => openRecordingObject(member);
        if (member.crop) {
            const image = document.createElement('img');
            image.src = member.crop;
            image.alt = member.safety.name_zh;
            image.loading = 'lazy';
            row.append(image);
        }
        const description = document.createElement('div');
        const position = document.createElement('small');
        position.textContent = vector(member.position);
        description.append(button, position);
        if (member.frame_url) {
            const source = document.createElement('a');
            source.href = member.frame_url;
            source.target = '_blank';
            source.rel = 'noopener';
            source.textContent = `原图 · 帧 ${member.frame}`;
            description.append(source);
        }
        row.append(description);
        list.append(row);
    }
    details.append(heading, list);
    container.append(details);
}
function showEntityHistory(object) {
    const container = $('entity-history');
    container.replaceChildren();
    if (!object.memory_entity_id) return;
    appendSignGroupDetails(object, container);
    const keys = Object.keys(periodViews).filter(key => key !== 'all');
    const visits = keys.map(key => ({
        key,
        record: objects.get(object.group_visits?.[key]) ||
            periodViews[key].object_ids.map(id => objects.get(String(id)))
            .find(candidate => candidate.memory_entity_id === object.memory_entity_id)
    })).filter(visit => visit.record);
    if (visits.length < 2) return;
    const text = document.createElement('strong');
    text.textContent = '跨期观测 · ';
    container.append(text);
    for (const {key, record} of visits) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'period-history-button';
        button.textContent = `${objectPeriodLabel(record) || periodViews[key].label || key} · 帧 ${record.frame ?? '—'}`;
        button.disabled = key === activePeriod && String(record.id) === String(object.id);
        button.onclick = () => openRecordingObject(record, key);
        container.append(button);
    }
    if (object.history) {
        for (const row of object.history.filter(row => row.frame_url &&
                 (row.decision === 'fixed_supplement' ||
                  (row.phase === object.observed_phase && row.frame !== object.frame)))) {
            const link = document.createElement('a');
            link.href = row.frame_url;
            link.target = '_blank';
            link.rel = 'noopener';
            link.textContent = `补充原图 · 帧 ${row.frame}`;
            container.append(' ', link);
        }
    }
}

async function readObjectFrame(object) {
    if (/\.json(?:[?#]|$)/i.test(object.frame_url)) return readDetailJSON(object.frame_url);
    return {image: object.frame_url, frame: object.frame};
}

async function showSavedThumbnail(object, generation) {
    if (!object.crop) return;
    const thumb = new Image();
    thumb.src = object.crop;
    await thumb.decode();
    if (generation !== photoRevision) return;
    const canvas = $('focus-image');
    canvas.width = thumb.naturalWidth;
    canvas.height = thumb.naturalHeight;
    canvas.getContext('2d').drawImage(thumb, 0, 0);
    $('focus-preview-caption').textContent = object.thumbnail_kind === 'group_representative_crop'
        ? '组代表成员证据' : object.sign_review_role === 'group'
            ? '组成员同框证据' : object.thumbnail_kind === 'projected_context'
                ? '投影位置附近 · 目标框待核' : '观测帧缩略图 · 目标位置待核';
    $('focus-preview').classList.remove('hidden');
}

function appendPhotoBoxes(figure, boxes, width, height) {
    for (const box of boxes.map(box => evidenceBox(box, width, height)).filter(Boolean)) {
        const marker = document.createElement('span');
        const [left, top, right, bottom] = box;
        marker.className = 'period-evidence-box';
        marker.style.cssText = `left:${100*left/width}%;top:${100*top/height}%;width:${100*(right-left)/width}%;height:${100*(bottom-top)/height}%`;
        figure.append(marker);
    }
}

function appendEvidenceImage(column, view, label) {
    const figure = document.createElement('div');
    figure.className = 'period-evidence-image';
    const image = document.createElement('img');
    image.src = view.original_url || view.image;
    image.alt = label;
    figure.append(image);
    const annotate = () => {
        const width = image.naturalWidth, height = image.naturalHeight;
        appendPhotoBoxes(figure, view.boxes || [view.box], width, height);
        if (Array.isArray(view.anchor_uv) && view.anchor_uv.length === 2 && width && height) {
            const marker = document.createElement('span');
            marker.className = 'period-evidence-anchor';
            marker.style.cssText = `left:${100*view.anchor_uv[0]/width}%;top:${100*view.anchor_uv[1]/height}%`;
            figure.append(marker);
        }
    };
    if (image.complete && image.naturalWidth) annotate();
    else image.addEventListener('load', annotate, {once: true});
    column.append(figure);
    if (view.original_url) {
        const link = document.createElement('a');
        link.href = view.original_url;
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = '打开原始图像';
        column.append(link);
    }
}

function openEventZoom(ev) {
    if (!ev) return;
    $('ev-modal-title').textContent = `#${ev.index} ${ev.label}`;
    $('ev-modal-img').classList.add('hidden');
    const pair = $('ev-modal-pair');
    pair.replaceChildren();
    pair.classList.remove('hidden');
    const eventViews = ev.evidence_views || [];
    const before = eventViews.filter(view => view.period === '08-13');
    const after = eventViews.filter(view => view.period === '08-27');
    let views = eventViews;
    if (before.length && after.length) {
        pair.classList.add('period-paired');
        views = [];
        for (let i = 0; i < Math.max(before.length, after.length); i++) {
            views.push(before[i] || null, after[i] || null);
        }
    } else {
        pair.classList.remove('period-paired');
    }
    if (!views.length) {
        views = [
            {image: ev.crop || ev.full_thumb, frame: ev.frame_start},
            {image: ev.full_thumb || ev.crop, frame: ev.frame_end},
            ...(ev.additional_views || []),
        ];
    }
    for (const view of views) {
        const column = document.createElement('div');
        column.className = 'ev-modal-col';
        pair.append(column);
        if (!view || !(view.original_url || view.image)) continue;
        const caption = document.createElement('b');
        caption.textContent = `${view.period ? `2026-${view.period} · ` : ''}原图第 ${view.frame ?? '—'} 帧`;
        column.append(caption);
        appendEvidenceImage(column, view, caption.textContent);
    }
    const description = $('ev-modal-desc');
    const summary = ev.summary_zh || ev.actor_desc || '';
    description.textContent = summary;
    description.classList.toggle('hidden', !summary);
    $('ev-modal').classList.add('open');
}
