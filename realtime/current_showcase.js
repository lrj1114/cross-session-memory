// Latest objects form one layer. The patrol selector changes only event evidence and its route.
const latestMap = MAP.current_state;
const latestRecords = latestMap ? latestMap.objects.concat(latestMap.groups || []) : [];
const lastPatrol = latestMap?.sessions.at(-1);
let eventPatrol = lastPatrol;
let currentMode = false;
for (const object of latestRecords) objects.set(object.id, object);

function isParking(object) {
    return object?.class_name === 'two_wheeler_parking';
}

function showParkingEvidence(object, container) {
    const group = isParking(object) ? object : objects.get(object.parking_group);
    const buttons = document.createElement('div');
    buttons.className = 'current-visits';
    const add = (text, click) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = text;
        button.onclick = click;
        buttons.append(button);
    };
    if (object === group) {
        add('查看停车区组框 · 帧 ' + group.frame, () => openObjectZoom(group));
    } else {
        add('打开' + group.name + ' · ' + group.index, () => openRecordingObject(group));
    }
    for (const review of group.parking_reviews) {
        const id = '#' + review.index;
        if (review.alias_of != null) {
            if (object !== group && review.alias_of !== object.track_id) continue;
            const label = '原始框 · 与 #' + review.alias_of + ' 的代表帧为同一辆车';
            add(id + ' ' + label, () => openObjectZoom({...review, class_name:label}));
        } else if (object === group) {
            if (review.split_boxes.length) {
                add(id + ' 复核分框', () => openObjectZoom({...review, crop:review.frame_url,
                    class_name:'分车复核 · 仅供核对', group_member_boxes:review.split_boxes}));
            }
            add(id + ' 原始混合框', () => openObjectZoom({...review, class_name:'原始混合框'}));
        }
    }
    container.append(buttons);
    if (object !== group) return;
    const heading = document.createElement('strong');
    heading.textContent = '组内观测 · 按轨迹查看原图';
    const tracks = document.createElement('div');
    tracks.className = 'current-visits';
    for (const track of historyMembers(group)) {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = '#' + track.index + ' · 帧 ' + track.frame;
        button.onclick = () => openObjectZoom(track);
        tracks.append(button);
    }
    if (tracks.childElementCount) container.append(heading, tracks);
}

function currentEventFromURL() {
    const id = params.get('event_id');
    if (!latestMap || !id) return;
    const event = eventsById.get(id);
    if (event?.current_record) return event;
    if (params.get('sources') === 'current' || (!event && !params.has('sources'))) {
        return eventsById.get('current:' + id);
    }
}
function useCurrentByDefault(event, object) {
    if (!latestMap) return false;
    if (event?.current_record || object?.source_kind === 'current') return true;
    if (event || object || ['#regression','#v4'].includes(location.hash)) return false;
    if (params.has('sources')) return params.get('sources') === 'current';
    return !['session_id','track','group'].some(key=>params.has(key));
}
function setCurrentQuery(url) {
    url.searchParams.set('sources', 'current');
    if ($('layer-events').checked) url.searchParams.set('event_session', eventPatrol.session_id);
    else url.searchParams.delete('event_session');
}
function selectCurrentSession(sid) {
    const session = latestMap.sessions.find(p => p.session_id === sid);
    if (session) {
        eventPatrol = session;
        $('layer-events').checked = true;
    }
}
function syncCurrentControls() {
    if (!latestMap) return;
    document.body.classList.toggle('current-map', currentMode);
    $('preset-current').setAttribute('aria-pressed', String(currentMode));
    $('preset-comparison').setAttribute('aria-pressed', String(!currentMode));
    $('current-event-control').hidden = !currentMode;
    $('current-events').value = $('layer-events').checked ? eventPatrol.session_id : '';
}
function setupCurrentControls() {
    if (!latestMap) return;
    $('map-view-controls').hidden = false;
    const menu = $('current-events');
    for (const patrol of [...latestMap.sessions].reverse()) {
        const n = latestMap.events.filter(e => e.session_id === patrol.session_id).length;
        menu.add(new Option(`第 ${patrol.seq_no} 期 · ${patrol.stamp} · ${n} 条`, patrol.session_id));
    }
    $('preset-current').onclick = () => {
        if (currentMode) return;
        $('layer-objects').checked = true;
        $('layer-events').checked = false;
        eventPatrol = lastPatrol;
        window.setMapSources({current:true});
    };
    $('preset-comparison').onclick = () => {
        if (!currentMode) return;
        const key = incKeys.get(eventPatrol.view_id) || 'p1';
        window.setMapSources({[key]:true});
    };
    menu.onchange = () => {
        selectCurrentSession(menu.value);
        $('layer-events').checked = Boolean(menu.value);
        if (!menu.value) {
            $('layer-objects').checked = true;
            eventPatrol = lastPatrol;
        }
        window.setMapSources({current:true});
    };
    $('layer-events').addEventListener('change', () => {
        if (!currentMode) return;
        syncCurrentControls();
        const url = new URL(location.href);
        url.searchParams.delete('event_id');
        setCurrentQuery(url);
        history.replaceState(null, '', url);
        window.dispatchEvent(new Event('map-sources-changed'));
    });
}
function currentSummary(objects, events) {
    const count = name => objects.filter(o=>o.class_name === name).length;
    $('period-summary').textContent =
        `截至第 ${lastPatrol.seq_no} 期 · ${objects.length} 个物体 · 长椅 ${count('bench')} 张 · 交通锥 ${count('traffic_cone')} 个`;
    $('event-layer-label').textContent =
        `第 ${eventPatrol.seq_no} 期事件（${events.length} 条，含跨期变化 ${events.filter(e=>e.is_model_change).length} 条）`;
}
function showCurrentVisits(object, container) {
    if (isParking(object) && object.visits.length===1) return;
    const heading = document.createElement('strong');
    heading.textContent = '历次观测 · 点击查看原图';
    const visits = document.createElement('div');
    visits.className = 'current-visits';
    for (const v of [...object.visits].reverse()) {
        const button = document.createElement('button');
        button.type = 'button';
        const label = '第 ' + v.seq_no + ' 期' + (v.track_id == null ? '' : ' #' + v.track_id);
        button.textContent = label;
        button.title = (latestMap.sessions.find(p=>p.session_id===v.session_id)?.stamp || '') +
            ' · 第 ' + v.frame + ' 帧' + (v.id === object.anchor_id ? ' · 地图坐标来源' : '');
        button.disabled = !v.frame_url;
        button.onclick = () => openObjectZoom({...v, index:object.index+' · '+label,
            class_name:object.class_zh, crop:v.frame_url});
        visits.append(button);
    }
    container.append(heading, visits);
}
function showCurrentLink(object, container) {
    if (!latestMap || object.source_kind !== 'incremental' || (!isParking(object) && object.track_id == null)) return;
    const target = isParking(object) ? latestMap.groups?.find(g=>g.memory_entity_id===object.memory_entity_id) :
        latestMap.objects.find(row=>row.visits.some(v=>
        v.session_id === object.session_id && v.track_id != null && String(v.track_id) === String(object.track_id)));
    if (!target) return;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = '查看最新园区中的 ' + target.index + ' 和历次观测';
    button.onclick = () => {
        $('preset-current').click();
        selectObject(target.id, false);
    };
    container.append(button);
}
