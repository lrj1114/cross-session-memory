(() => {
    'use strict';

    const byId = id => document.getElementById(id);
    const toolbar = document.querySelector('.period-toolbar');
    const flatCanvas = byId('flat');
    if (!toolbar || !flatCanvas) return;

    toolbar.insertAdjacentHTML('beforeend', `
        <div class="park-v2-tools">
            <button id="open-weighted-remap" type="button">全帧重建地图</button>
            <button id="open-fast-remap" type="button">快速重建试验</button>
            <button id="open-memory-qa" type="button" aria-controls="memory-qa-panel" aria-expanded="false">记忆问答</button>
            <button id="open-recording-audit" type="button" aria-haspopup="dialog">录制验收</button>
        </div>`);
    document.body.insertAdjacentHTML('beforeend', `
        <aside id="memory-qa-panel" class="park-v2-qa" aria-labelledby="park-v2-qa-heading" hidden>
            <div class="park-v2-heading">
                <h2 id="park-v2-qa-heading">记忆问答</h2>
                <button id="close-memory-qa" type="button">关闭</button>
            </div>
            <form id="qa-form">
                <label for="qa-question">查询已入库的地点、物体或期次变化</label>
                <textarea id="qa-question" rows="3" maxlength="500" required
                    placeholder="例如：08-13 到 08-27 有什么变化？"></textarea>
                <div class="park-v2-tools">
                    <button id="qa-submit" type="submit">查询</button>
                    <span id="qa-scope" class="muted"></span>
                </div>
            </form>
            <div id="qa-examples" class="park-v2-tools" aria-label="示例问题">
                <button type="button" value="08-13 到 08-27 有什么变化？">对比两期</button>
                <button type="button" value="大巴有什么变化？">查看大巴变化</button>
            </div>
            <p id="qa-status" class="muted" role="status"></p>
            <div id="qa-answer"></div>
        </aside>
        <dialog id="recording-audit" class="park-v2-audit" aria-labelledby="recording-audit-title">
            <div class="park-v2-heading">
                <h2 id="recording-audit-title">录制验收</h2>
                <div class="park-v2-tools">
                    <button id="refresh-recording-audit" type="button">刷新</button>
                    <form method="dialog"><button type="submit" autofocus>关闭</button></form>
                </div>
            </div>
            <p id="recording-audit-status" role="status"></p>
            <p class="muted">激光列展示车体配准候选。激光与视觉优先显示已完成的全程报告，正式回放以主账本状态为准。</p>
            <div class="park-v2-table-scroll" tabindex="0" role="region" aria-label="逐期验收数据">
                <table id="recording-audit-table">
                    <thead><tr><th scope="col">录制期次</th><th scope="col">传感器分组</th>
                        <th scope="col">准入路由</th><th scope="col">激光配准</th>
                        <th scope="col">视觉回放</th><th scope="col">正式账本</th></tr></thead>
                    <tbody></tbody>
                </table>
            </div>
        </dialog>`);

    const qa = byId('memory-qa-panel');
    const question = byId('qa-question');
    const status = byId('qa-status');
    const answer = byId('qa-answer');
    const submit = byId('qa-submit');
    const audit = byId('recording-audit');
    const unmergedLayer = byId('layer-unmerged');
    const firstPeriod = Object.keys(periodViews).find(key => key !== 'all');
    function openRemap(weighted) {
        const url = new URL('/fast-remap', location.origin);
        const selected = byId('period-select').value;
        if (weighted) url.searchParams.set('geometry', 'weighted');
        if (selected !== 'all') url.searchParams.set('session_id', selected);
        location.assign(url);
    }
    byId('open-weighted-remap').onclick = () => openRemap(true);
    byId('open-fast-remap').onclick = () => openRemap(false);
    let unmergedRestricted = false;
    let unmergedChecked = unmergedLayer?.checked;
    const overlay = document.createElement('canvas');
    overlay.id = 'qa-map-overlay';
    overlay.setAttribute('aria-hidden', 'true');
    overlay.hidden = true;
    flatCanvas.parentElement.classList.add('park-v2-map-host');
    flatCanvas.after(overlay);
    const ink = overlay.getContext('2d');
    const traceTag = 'park-v2-answers';
    const markerColor = '#0873a7';
    let points = [];
    let markersVisible = true;
    let framePending = false;
    let tracePending = false;
    let pointRevision = 0;
    let traceRevision = -1;
    let renderedProjection = '';

    function element(tag, text = '', className = '') {
        const node = document.createElement(tag);
        node.textContent = text;
        if (className) node.className = className;
        return node;
    }

    function button(text, onClick, id) {
        const node = element('button', text);
        node.type = 'button';
        if (id) node.id = id;
        node.onclick = onClick;
        return node;
    }

    function section(title, id) {
        const node = element('section', '', 'park-v2-result-section');
        if (id) node.id = id;
        node.append(element('h3', title));
        return node;
    }

    async function loadJson(url, options) {
        const response = await fetch(url, {cache: 'no-store', ...options});
        const data = await response.json().catch(() => null);
        if (!response.ok || !data) throw new Error(data?.error || `HTTP ${response.status}`);
        return data;
    }

    function scopeLabel() {
        return periodViews[activePeriod]?.label || '两期总览';
    }

    function openQa(open) {
        qa.hidden = !open;
        byId('open-memory-qa').setAttribute('aria-expanded', open);
        if (open) {
            byId('qa-scope').textContent = scopeLabel();
            question.focus();
        } else {
            byId('open-memory-qa').focus();
        }
    }

    function setPoints(next) {
        points = next.filter(point => Array.isArray(point.position_m) &&
            point.position_m.length === 3 && point.position_m.every(Number.isFinite));
        markersVisible = true;
        pointRevision++;
        renderedProjection = '';
        requestPaint();
    }

    function requestPaint() {
        if (framePending) return;
        framePending = true;
        requestAnimationFrame(paint);
    }

    function paint() {
        framePending = false;
        const onMap = markersVisible ? points : [];
        overlay.dataset.markerCount = String(onMap.length);
        overlay.hidden = !ink || !onMap.length || use3D;
        if (!overlay.hidden) {
            const pixels = onMap.map(point => projection2D(point.position_m));
            const left = flatCanvas.offsetLeft;
            const top = flatCanvas.offsetTop;
            const width = flatCanvas.clientWidth;
            const height = flatCanvas.clientHeight;
            const projection = [left, top, width, height, flatCanvas.width, flatCanvas.height, ...pixels.flat()].join(',');
            if (projection !== renderedProjection) {
                renderedProjection = projection;
                overlay.width = flatCanvas.width;
                overlay.height = flatCanvas.height;
                Object.assign(overlay.style, {left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px`});
                ink.fillStyle = markerColor;
                ink.strokeStyle = 'white';
                ink.lineWidth = 2;
                for (const [x, y] of pixels) {
                    ink.beginPath();
                    ink.moveTo(x, y - 10);
                    ink.lineTo(x + 10, y);
                    ink.lineTo(x, y + 10);
                    ink.lineTo(x - 10, y);
                    ink.closePath();
                    ink.fill();
                    ink.stroke();
                }
            }
        }
        syncThree(onMap);
        if (onMap.length) requestPaint();
    }

    function syncThree(onMap) {
        if (!plotReady || !window.Plotly || !Array.isArray(plot.data) || tracePending) return;
        const slot = plot.data.findIndex(trace => trace.meta === traceTag);
        const revision = pointRevision;
        if ((slot >= 0 && traceRevision === revision) || (slot < 0 && !onMap.length)) return;
        const coords = [0, 1, 2].map(axis => onMap.map(point => point.position_m[axis]));
        tracePending = true;
        const updateTrace = () => slot < 0 ? Plotly.addTraces(plot, {
            type: 'scatter3d', mode: 'markers', name: '问答点位', meta: traceTag,
            x: coords[0], y: coords[1], z: coords[2], hoverinfo: 'skip',
            marker: {symbol: 'diamond', color: markerColor, size: 8, line: {color: 'white', width: 2}}
        }) : Plotly.restyle(plot, {x: [coords[0]], y: [coords[1]], z: [coords[2]], visible: !!onMap.length}, [slot]);
        Promise.resolve().then(updateTrace).then(() => {
            traceRevision = revision;
        }).catch(error => console.warn('问答点位载入失败', error)).finally(() => {
            tracePending = false;
            if (pointRevision !== revision) requestPaint();
        });
    }

    function focusPositions(positions) {
        if (!positions.length) return;
        const axis = (coords, index) => {
            const values = coords.map(point => point[index]);
            return [Math.min(...values), Math.max(...values)];
        };
        const rotated = positions.map(point => rotateWorld(point));
        const [[xmin, xmax], [ymin, ymax]] = [axis(rotated, 0), axis(rotated, 1)];
        flatView = fitView([xmin - 9, xmax + 9, ymin - 9, ymax + 9]);
        scheduleFlat();
        if (use3D && plotReady) {
            const ranges = {};
            ['x', 'y', 'z'].forEach((name, index) => {
                const [lo, hi] = axis(positions, index);
                const pad = index === 2 ? 4 : 9;
                ranges[`scene.${name}axis.range`] = [lo - pad, hi + pad];
            });
            Plotly.relayout(plot, ranges);
        }
        requestPaint();
    }

    async function locateRecord(point) {
        const event = point.event_id && eventsById.get(String(point.event_id));
        const period = point.session_id || event?.session_id;
        if (period && period !== activePeriod && Object.hasOwn(periodViews, period)) showPeriod(period);
        if (event) {
            selectMode('events');
            await selectEvent(event);
        } else if (point.entity_id) {
            const object = periodObjects().find(item => item?.memory_entity_id === point.entity_id);
            if (object) {
                selectMode('objects');
                await selectObject(object.id);
            }
        }
        focusPositions([point.position_m]);
    }

    function evidenceCard(item) {
        const figure = element('figure');
        const link = element('a', '', 'park-v2-evidence-image');
        const frame = Number.isInteger(item.frame) ? `帧 ${item.frame}` : null;
        const caption = [periodViews[item.session_id]?.label || item.session_id, frame].filter(Boolean).join(' · ');
        link.href = item.url;
        link.target = '_blank';
        link.rel = 'noopener';
        const image = element('img');
        image.alt = caption || '原图证据';
        image.loading = 'lazy';
        image.onload = () => {
            const mark = element('span');
            if (Array.isArray(item.bbox) && item.bbox.length === 4 && item.bbox.every(Number.isFinite)) {
                const [left, top, right, bottom] = item.bbox;
                Object.assign(mark.style, {left: `${100 * left / image.naturalWidth}%`, top: `${100 * top / image.naturalHeight}%`,
                    width: `${100 * (right - left) / image.naturalWidth}%`, height: `${100 * (bottom - top) / image.naturalHeight}%`});
            } else if (Array.isArray(item.anchor) && item.anchor.length === 2 && item.anchor.every(Number.isFinite)) {
                mark.className = 'park-v2-evidence-anchor';
                mark.style.left = `${100 * item.anchor[0] / image.naturalWidth}%`;
                mark.style.top = `${100 * item.anchor[1] / image.naturalHeight}%`;
            } else return;
            link.append(mark);
        };
        image.onerror = () => link.replaceWith(element('span', '原图文件读取失败。', 'park-v2-error'));
        image.src = item.url;
        link.append(image);
        figure.append(link, element('figcaption', caption || item.filename || '原图'));
        return figure;
    }

    function showAnswer(result) {
        answer.replaceChildren(element('p', result.answer, 'qa-response'));
        if (result.evidence_inspection) {
            const detail = section('原图细查', 'qa-evidence-inspection');
            const inspection = result.evidence_inspection;
            if (inspection.answer) detail.append(element('p', inspection.answer, 'qa-response'));
            if (inspection.message || !inspection.answer) {
                detail.append(element('p', inspection.message || '原图细查未返回内容。', inspection.status === 'ok' ? 'muted' : 'park-v2-error'));
            }
            answer.append(detail);
        }
        setPoints(result.map_points || []);
        if (points.length) {
            const location = section('关联点位');
            const controls = element('div', '', 'park-v2-tools');
            const hide = button('隐藏点位', () => {
                markersVisible = !markersVisible;
                pointRevision++;
                hide.textContent = markersVisible ? '隐藏点位' : '显示点位';
                requestPaint();
            });
            const locate = button(`在地图定位 ${points.length} 个点位`, () => {
                markersVisible = true;
                pointRevision++;
                hide.textContent = '隐藏点位';
                focusPositions(points.map(point => point.position_m));
            }, 'qa-focus-results');
            controls.append(locate, hide);
            const list = element('div', '', 'park-v2-point-list');
            list.id = 'qa-map-points';
            for (const point of points) {
                const label = point.label?.split(/[。！？]/, 1)[0] || '地图位置';
                list.append(button(label, () => locateRecord(point)));
            }
            location.append(controls, list);
            answer.append(location);
            focusPositions(points.map(point => point.position_m));
        }
        const images = (result.evidence || []).filter(item => typeof item.url === 'string' && item.url.startsWith('/api/evidence?'));
        if (images.length) {
            const evidence = section('原图证据');
            const cards = element('div', '', 'evidence-grid park-v2-evidence');
            cards.append(...images.map(evidenceCard));
            evidence.append(cards);
            answer.append(evidence);
        }
    }

    async function ask(event) {
        event.preventDefault();
        const text = question.value.trim();
        if (!text || submit.disabled) return;
        const scope = scopeLabel();
        const context = {question: text};
        if (activePeriod !== 'all') context.session_id = activePeriod;
        if (currentObject?.memory_entity_id) context.entity_id = currentObject.memory_entity_id;
        submit.disabled = true;
        status.classList.remove('park-v2-error');
        status.textContent = '正在检索主账本…';
        answer.replaceChildren();
        setPoints([]);
        try {
            const result = await loadJson('/api/ask', {method: 'POST', headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(context)});
            status.textContent = Number.isInteger(result.matched_count) && result.status !== 'unavailable'
                ? `${result.matched_count} 条匹配 · ${scope}` : '';
            showAnswer(result);
        } catch (error) {
            status.classList.add('park-v2-error');
            status.textContent = `问答查询失败（${error.message}）。`;
        } finally {
            submit.disabled = false;
        }
    }

    const routeNames = {visual_relocalization: '视觉重定位', lidar_then_visual_fallback: '激光优先，视觉兜底',
        lidar_height_review_then_visual_fallback: '激光高度复核，视觉兜底'};
    const metric = (value, unit, digits = 2) => Number.isFinite(value) ? `${value.toFixed(digits)} ${unit}` : '—';
    function auditCell(title, notes = []) {
        const cell = element('td', title);
        cell.append(...notes.map(note => element('small', note)));
        return cell;
    }

    function radarCell(record) {
        const data = record.lidar;
        if (!data) return auditCell(record.group === 'B' ? '转视觉路线' : '暂无报告');
        const residual = data.covers_source ? data.candidate_residual_median_m : data.minimum_held_out_median_m;
        const notes = [data.covers_source ? `全程 GICP · ${data.window_seconds} 秒窗` : '短窗口回放'];
        if (Number.isFinite(residual)) {
            const label = data.covers_source ? '候选留出残差中位数' : '留出残差中位数最低';
            notes.push(`${label} ${metric(residual, 'm', 3)}`);
        }
        notes.push(data.metric_accuracy_accepted ? '精度已验收' : '待独立验收');
        return auditCell(`候选 ${data.candidate_windows} / ${data.windows} 窗口`, notes);
    }

    function visualCell(record) {
        const data = record.visual;
        if (!data) return auditCell('暂无报告');
        const notes = [data.covers_source ? '全程回放' : `片段 · 起始帧 ${data.start_frame} · 步长 ${data.stride}`];
        if (Number.isFinite(data.pnp_depth_residual_median_m)) notes.push(`深度残差中位数 ${metric(data.pnp_depth_residual_median_m, 'm', 3)}`);
        notes.push(data.independent_accuracy_accepted ? '精度已验收' : '待独立验收');
        return auditCell(`定位 ${data.localized_count} / ${data.frame_count} 帧`, notes);
    }

    async function refreshAudit() {
        const auditStatus = byId('recording-audit-status');
        const refresh = byId('refresh-recording-audit');
        if (refresh.disabled) return;
        refresh.disabled = true;
        auditStatus.classList.remove('park-v2-error');
        auditStatus.textContent = '正在读取验收报告…';
        try {
            const data = await loadJson('/api/recording-audit');
            auditStatus.textContent = data.recording_count
                ? `${data.recording_count} 期已检查 · A 组 ${data.groups.A || 0} 期 · B 组 ${data.groups.B || 0} 期 · 正式账本 ${data.admitted_count} 期`
                : '暂无录制验收报告';
            const rows = data.rows.map(record => {
                const row = element('tr');
                const header = element('th', record.session_id);
                header.scope = 'row';
                const codecs = record.sampled_codecs.map(codec => codec === 'none' ? '无压缩' : 'LZ4');
                const group = auditCell(record.group ? `${record.group} 组` : '待分类',
                    [[`${record.depth_width} × ${record.depth_height}`, ...codecs].join(' · ')]);
                const route = auditCell(routeNames[record.route] || '待判定', [
                    `轨迹候选${record.trajectory_candidate_allowed ? '可用' : '停用'}`,
                    `轨迹速度峰值 ${metric(record.max_speed_m_s, 'm/s')} · 高度跨度 ${metric(record.height_span_m, 'm')}`
                ]);
                const ledger = element('td', record.admitted ? '已入库' : '待入库', record.admitted ? 'park-v2-admitted' : 'muted');
                row.append(header, group, route, radarCell(record), visualCell(record), ledger);
                return row;
            });
            byId('recording-audit-table').tBodies[0].replaceChildren(...rows);
        } catch (error) {
            auditStatus.classList.add('park-v2-error');
            auditStatus.textContent = `验收报告读取失败（${error.message}）。`;
        } finally {
            refresh.disabled = false;
        }
    }

    byId('open-memory-qa').onclick = () => openQa(qa.hidden);
    byId('close-memory-qa').onclick = () => openQa(false);
    qa.addEventListener('keydown', event => {
        if (event.key === 'Escape') openQa(false);
    });
    const updateScope = () => {
        byId('qa-scope').textContent = scopeLabel();
        const restrictUnmerged = activePeriod !== 'all' && activePeriod !== firstPeriod;
        if (!unmergedLayer || restrictUnmerged === unmergedRestricted) return;
        if (restrictUnmerged) unmergedChecked = unmergedLayer.checked;
        unmergedRestricted = restrictUnmerged;
        unmergedLayer.disabled = restrictUnmerged;
        unmergedLayer.checked = restrictUnmerged ? false : unmergedChecked;
        scheduleFlat();
    };
    new MutationObserver(updateScope).observe(byId('period-summary'), {childList: true});
    updateScope();
    byId('qa-form').onsubmit = ask;
    for (const example of byId('qa-examples').querySelectorAll('button')) {
        example.onclick = () => {
            question.value = example.value;
            question.focus();
        };
    }
    byId('open-recording-audit').onclick = () => {
        audit.showModal();
        refreshAudit();
    };
    byId('refresh-recording-audit').onclick = refreshAudit;
})();
