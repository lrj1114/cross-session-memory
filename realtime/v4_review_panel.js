(() => {
  const endpoint = '/api/v4/reviews';
  const statusLabels = {
    unreviewed: '未标注',
    correct: '判定正确',
    error: '有错误',
    uncertain: '证据不足',
  };
  const issueLabels = {
    false_positive: '误报 / 目标不存在',
    wrong_class: '类别错误',
    wrong_box: '识别框错误',
    wrong_position: '位置错误',
    wrong_identity: '身份关联错误',
    duplicate: '重复',
    wrong_merge: '合并错误',
    wrong_type: '变化类型错误',
    wrong_history: '历史物体或位置关联错误',
    wrong_verdict: '模型复核判错',
    wrong_activity: '活动或交互描述错误',
    wrong_subject: '人物或涉及物体错误',
    wrong_time: '时间或帧段错误',
    weak_evidence: '图片或证据不支持',
    missed: '漏检 / 漏报',
    other: '其他',
  };
  const trackIssueLabels = {
    wrong_class: '类别错',
    wrong_box: '框选错',
    wrong_name: '名称错',
    wrong_position: '位置错',
    duplicate: '重复（可与相邻节点合并）',
    weak_evidence: '证据有误',
    blurry_thumbnail: '缩略图模糊',
    oversegmentation: '过分割（物体的一部分）',
    unhelpful_box: '框选无意义',
    other: '其他',
  };
  const trackStatusLabels = {correct: '正确', uncertain: '待核'};
  const issuesByKind = {
    change: ['false_positive', 'wrong_type', 'wrong_position', 'wrong_history', 'duplicate',
      'wrong_verdict', 'missed', 'weak_evidence', 'other'],
    event: ['false_positive', 'wrong_activity', 'wrong_subject', 'wrong_time', 'wrong_position',
      'duplicate', 'weak_evidence', 'other'],
  };
  const changeLabels = {appeared: '新增', replaced: '更换', departed: '离开', occluded: '固定设施被遮挡', moved: '移动'};
  const eventLabels = {
    human_activity: '人物活动',
    human_object_interaction: '人–物交互',
    dynamic_object_motion: '物体运动',
  };
  const eventSourceLabels = {legacy_import: '历史导入', pending: '待核', evidence_rechecked: '证据复核'};
  const activityStatusLabels = {
    accepted: '自动提取 · 待人工标注',
    pending_person: '人员证据待核',
    rejected_person: '模型判无人物',
    pending_interaction: '交互待核',
    pending_motion: '运动待核',
    rejected_static: '模型判为静止',
  };
  const interactionBasisLabels = {
    legacy_proximity: '按邻近关系推断交互，待核',
    image: '画面支持交互',
    multiframe_visual: '多帧画面支持交互',
    agent_original_frame_review: '已对照原图复核',
  };
  const machineLabels = {confirmed: '模型通过', unconfirmed: '模型未通过', pending: '模型待核'};
  const verdictLabels = {
    same_place: '同一地点',
    same_slot: '同一车位',
    same_object: '同一物体',
    box_is_target: '框内为目标',
    history_visible: '历史位置可见',
    history_has_target: '历史已有该目标',
    position_clear: '位置可见',
    object_gone: '物体已离开',
    cabinet_visible_before: '历史箱体清晰',
    foreground_blocks: '两个视角均有前景遮挡',
  };
  const reviews = new Map();
  // The backing store also holds earlier runs. Count only IDs on the current page.
  const pageKeys = new Set();
  const trackDrafts = new Map();
  const savingTracks = new Set();
  const key = (kind, id) => kind + '\u0000' + String(id);
  let loadVersion = 0;
  let reviewsLoaded = false;
  let storageMessage = '正在读取标注…';
  let storageLine;
  let reportDetails;
  let dialog;
  let activeEditor;

  function make(tag, className = '', text = '') {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function button(text, callback = null, className = 'v4r-button') {
    const el = make('button', className, text);
    el.type = 'button';
    if (callback) el.addEventListener('click', callback);
    return el;
  }

  function options(values, selected) {
    const select = make('select');
    for (const [value, label] of Object.entries(values)) select.add(new Option(label, value));
    select.value = selected;
    return select;
  }

  function field(form, name, label, control) {
    control.name = name;
    const wrapper = make('label', 'v4r-field', label);
    wrapper.append(control);
    form.append(wrapper);
    return control;
  }

  function mediaURL(value) {
    if (typeof value !== 'string' || !value) return '';
    if (/^data:image\/(jpeg|png|webp);base64,/i.test(value)) return value;
    try {
      const url = new URL(value, location.href);
      return url.origin === location.origin && /^https?:$/.test(url.protocol) ? url.href : '';
    } catch {
      return '';
    }
  }

  function mediaRows(source) {
    return (Array.isArray(source) ? source : source ? [source] : []).map(row =>
      typeof row === 'string' ? {url: row} : row
    );
  }

  function evidenceLinks(parent, evidence) {
    for (const [index, row] of mediaRows(evidence).entries()) {
      const url = mediaURL(row.url);
      if (!url || url.startsWith('data:')) continue;
      const link = make('a', 'v4r-link', row.label || (row.frame ? '原帧 ' + row.frame : '证据 ' + (index + 1)));
      link.href = url;
      link.target = '_blank';
      link.rel = 'noopener';
      parent.append(link);
    }
  }

  function status(kind, id) {
    return reviews.get(key(kind, id))?.status || 'unreviewed';
  }

  function attach(container, item) {
    pageKeys.add(key(item.kind, item.id));
    const area = make('div', 'v4r-action');
    area.dataset.reviewKind = item.kind;
    area.dataset.reviewId = String(item.id);
    const state = make('span', 'v4r-status');
    const edit = button('标注', () => openEditor(item));
    edit.setAttribute('aria-label', '人工标注 ' + item.label);
    area.addEventListener('click', event => event.stopPropagation());
    if (item.original) evidenceLinks(area, item.original);
    area.append(state, edit);
    container.append(area);
    paintAction(area);
    return area;
  }

  function paintAction(area) {
    const review = reviews.get(key(area.dataset.reviewKind, area.dataset.reviewId));
    const state = review?.status || 'unreviewed';
    const badge = area.querySelector('.v4r-status');
    badge.dataset.status = state;
    badge.textContent = statusLabels[state];
    badge.title = review?.error_type ? (issueLabels[review.error_type] || review.error_type) : '';
    area.querySelector('button').textContent = state === 'unreviewed' ? '标注' : '编辑标注';
  }

  function attachTrack(container, item) {
    const id = String(item.id);
    const area = make('div', 'v4r-inline-review');
    area.dataset.reviewKind = item.kind;
    area.dataset.reviewId = id;
    const choices = make('div', 'v4r-inline-choices');
    choices.setAttribute('role', 'group');
    choices.setAttribute('aria-label', '人工判定 ' + item.label);
    for (const [state, label] of Object.entries(trackStatusLabels)) {
      const choice = button(label);
      choice.dataset.reviewStatus = state;
      choices.append(choice);
    }
    for (const [code, label] of Object.entries(trackIssueLabels)) {
      const choice = button(label);
      choice.dataset.reviewIssue = code;
      choices.append(choice);
    }
    const previous = make('span', 'v4r-inline-previous v4r-muted');
    previous.hidden = true;
    const noteRow = make('div', 'v4r-inline-note');
    const note = make('textarea');
    note.name = 'note';
    note.rows = 1;
    note.maxLength = 4000;
    note.placeholder = '备注（可选）';
    note.setAttribute('aria-label', '备注 ' + item.label);
    const noteSave = button('保存备注');
    noteSave.dataset.reviewNote = '';
    noteRow.append(note, noteSave);
    const footer = make('div', 'v4r-inline-footer');
    evidenceLinks(footer, item.original);
    const detail = button('详细');
    detail.dataset.reviewDetail = '';
    detail.setAttribute('aria-label', '详细标注 ' + item.label);
    const clear = button('清除标注');
    clear.dataset.reviewStatus = 'unreviewed';
    clear.title = '清除本条判定、备注和更正';
    const feedback = make('span', 'v4r-inline-feedback');
    feedback.setAttribute('role', 'status');
    footer.append(detail, clear, feedback);
    area.append(choices, previous, noteRow, footer);
    note.addEventListener('input', () => {
      const savedNote = reviews.get(key(item.kind, id))?.note || '';
      if (note.value === savedNote) trackDrafts.delete(id);
      else trackDrafts.set(id, note.value);
      noteSave.disabled = !trackDrafts.has(id);
      feedback.textContent = '';
    });
    area.addEventListener('click', event => {
      event.stopPropagation();
      const control = event.target.closest('button');
      if (!control || control.disabled) return;
      if (control.hasAttribute('data-review-detail')) {
        openEditor(item);
        return;
      }
      void saveTrack(area, item, note.value, control.dataset);
    });
    container.append(area);
    paintTrack(area);
  }

  function paintTrack(area) {
    const id = area.dataset.reviewId;
    const review = reviews.get(key('track', id));
    const state = review?.status || 'unreviewed';
    const code = review?.error_type;
    const saving = savingTracks.has(id);
    const disabled = !reviewsLoaded || saving;
    const note = area.querySelector('[name=note]');
    const value = trackDrafts.get(id) ?? review?.note ?? '';
    note.disabled = disabled;
    if (note.value !== value) note.value = value;
    for (const control of area.querySelectorAll('button')) {
      const {reviewIssue, reviewStatus} = control.dataset;
      control.disabled = disabled;
      if (reviewStatus === 'unreviewed') control.hidden = state === 'unreviewed';
      else if (reviewStatus) control.setAttribute('aria-pressed', String(state === reviewStatus));
      else if (reviewIssue) {
        control.setAttribute('aria-pressed', String(state === 'error' && code === reviewIssue));
      }
    }
    const previous = area.querySelector('.v4r-inline-previous');
    previous.hidden = state !== 'error' || !code || Object.hasOwn(trackIssueLabels, code);
    previous.textContent = previous.hidden ? '' : '原标注 · ' + (issueLabels[code] || code);
    const noteSave = area.querySelector('[data-review-note]');
    noteSave.disabled = disabled || !trackDrafts.has(id);
    noteSave.title = state === 'unreviewed' ? '仅保存备注时，标记为待核' : '保存备注';
    const feedback = area.querySelector('.v4r-inline-feedback');
    if (saving) {
      delete feedback.dataset.failed;
      feedback.textContent = '保存中…';
    }
  }

  async function saveTrack(area, item, note, {reviewIssue, reviewStatus}) {
    const id = String(item.id);
    if (!reviewsLoaded || savingTracks.has(id)) return;
    const previous = reviews.get(key(item.kind, id));
    const state = reviewIssue ? 'error' : (reviewStatus || previous?.status || 'uncertain');
    const values = {
      kind: item.kind,
      id,
      status: state,
      error_type: reviewIssue || (reviewStatus ? '' : previous?.error_type || ''),
      correction: previous?.correction || '',
      note: note.trim(),
    };
    savingTracks.add(id);
    paintTrack(area);
    let message;
    let saved;
    try {
      saved = await save(values);
      trackDrafts.delete(id);
      message = state === 'unreviewed' ? '已清除' : reviewIssue || reviewStatus ? '已保存' : '备注已保存';
      updateStorageCount();
    } catch (error) {
      message = '保存失败 · ' + error.message;
    } finally {
      savingTracks.delete(id);
      const visibleArea = area.isConnected ? area : document.querySelector(
        '.v4r-inline-review[data-review-id="' + CSS.escape(id) + '"]');
      if (visibleArea) {
        paintTrack(visibleArea);
        const feedback = visibleArea.querySelector('.v4r-inline-feedback');
        feedback.dataset.failed = String(!saved);
        feedback.textContent = message;
      }
    }
    if (saved) notifyUpdated(saved, previous?.status || 'unreviewed');
  }

  function notifyUpdated(review, previousStatus) {
    window.dispatchEvent(new CustomEvent('v4-review-updated', {
      detail: {kind: review.kind, id: review.id, statusChanged: review.status !== previousStatus},
    }));
  }

  function numberText(value, decimals) {
    return Number.isFinite(value) ? value.toFixed(decimals) : '';
  }

  function locationText(position) {
    if (!Number.isFinite(position?.[0]) || !Number.isFinite(position?.[1])) return '';
    return '地图 XY ' + numberText(position[0], 2) + ', ' + numberText(position[1], 2) + ' m';
  }

  function sourceDate(sessionId) {
    return sessionId ? sessionId.slice(4, 6) + '-' + sessionId.slice(6, 8) : '';
  }

  function setStorageMessage(message) {
    storageMessage = message;
    if (storageLine) storageLine.textContent = message;
  }

  function updateStorageCount() {
    const all = [...reviews.values()].filter(row => row.kind === 'report' || pageKeys.has(key(row.kind, row.id)));
    const errors = all.filter(row => row.status === 'error' && row.kind !== 'report').length;
    const reports = all.filter(row => row.kind === 'report').length;
    setStorageMessage('本页已标注 ' + (all.length - reports) + ' 条 · 有错误 ' + errors + ' 条 · 漏检补记 ' + reports + ' 条');
  }

  async function request(init) {
    const response = await fetch(endpoint, {cache: 'no-store', credentials: 'same-origin', ...init});
    if (!response.headers.get('content-type')?.includes('application/json')) {
      throw new Error('本地标注服务未连接');
    }
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || '标注请求未成功');
    return body;
  }

  async function refresh() {
    const version = ++loadVersion;
    try {
      const {reviews: saved} = await request();
      if (version !== loadVersion) return;
      reviews.clear();
      for (const row of saved) reviews.set(key(row.kind, row.id), row);
      reviewsLoaded = true;
      refreshDisplay();
      window.dispatchEvent(new CustomEvent('v4-reviews-loaded'));
    } catch (error) {
      if (version === loadVersion) setStorageMessage('读取标注失败 · ' + error.message);
    }
  }

  async function save(values) {
    const {review} = await request({
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(values),
    });
    ++loadVersion;
    const rowKey = key(review.kind, review.id);
    if (review.status === 'unreviewed') reviews.delete(rowKey);
    else reviews.set(rowKey, review);
    if (!reviewsLoaded) void refresh();
    return review;
  }

  function refreshDisplay() {
    for (const area of document.querySelectorAll('.v4r-action')) paintAction(area);
    for (const area of document.querySelectorAll('.v4r-inline-review')) paintTrack(area);
    updateStorageCount();
    if (reportDetails) reportDetails.render();
  }

  function ensureEditor() {
    if (dialog) return;
    dialog = make('dialog', 'v4r-dialog');
    dialog.id = 'v4-review-editor';
    dialog.setAttribute('aria-labelledby', 'v4-review-editor-title');
    dialog.addEventListener('cancel', event => {
      if (activeEditor?.saving) event.preventDefault();
    });
    document.body.append(dialog);
  }

  function buildEditor(title, intro, evidence) {
    ensureEditor();
    const form = make('form', 'v4r-form');
    const heading = make('h3', '', title);
    heading.id = 'v4-review-editor-title';
    form.append(heading);
    if (intro) form.append(make('p', 'v4r-muted', intro));
    const images = mediaRows(evidence);
    if (images.length) {
      const strip = make('div', 'v4r-evidence');
      const imageUrl = mediaURL(images[0].url);
      if (imageUrl) {
        const image = make('img');
        image.src = imageUrl;
        image.alt = images[0].label || '标注证据';
        strip.append(image);
      }
      const links = make('div', 'v4r-evidence-links');
      evidenceLinks(links, images);
      strip.append(links);
      form.append(strip);
    }
    dialog.replaceChildren(form);
    return form;
  }

  function submitEditor(form, values, existing) {
    const failure = make('p', 'v4r-error');
    failure.setAttribute('role', 'alert');
    const actions = make('div', 'v4r-dialog-actions');
    const clear = existing ? button('清除标注', event => {
      const submit = event.currentTarget;
      commit({kind: existing.kind, id: existing.id, status: 'unreviewed'}, submit);
    }) : null;
    const cancel = button('取消', () => dialog.close());
    const apply = make('button', 'v4r-button primary', '保存标注');
    apply.type = 'submit';
    actions.append(cancel);
    if (clear) actions.append(clear);
    actions.append(apply);
    form.append(failure, actions);
    const state = {saving: false};
    activeEditor = state;

    async function commit(row, submit) {
      if (state.saving) return;
      state.saving = true;
      for (const control of actions.querySelectorAll('button')) control.disabled = true;
      failure.textContent = '';
      const text = submit.textContent;
      submit.textContent = '保存中…';
      try {
        const review = await save(row);
        if (review.kind === 'track') trackDrafts.delete(review.id);
        dialog.close();
        refreshDisplay();
        notifyUpdated(review, existing?.status || 'unreviewed');
      } catch (error) {
        failure.textContent = '保存失败 · ' + error.message;
      } finally {
        state.saving = false;
        for (const control of actions.querySelectorAll('button')) control.disabled = false;
        submit.textContent = text;
      }
    }

    form.addEventListener('submit', event => {
      event.preventDefault();
      commit(values(), apply);
    });
    dialog.showModal();
  }

  function openEditor(item) {
    const existing = reviews.get(key(item.kind, item.id));
    const isTrack = item.kind === 'track';
    const statusOptions = isTrack ? {error: statusLabels.error, ...trackStatusLabels} : {
      error: statusLabels.error, correct: statusLabels.correct, uncertain: statusLabels.uncertain,
    };
    const form = buildEditor('人工标注 · ' + item.label, item.intro, item.evidence || item.original);
    const outcome = field(form, 'status', '人工判定', options(statusOptions, existing?.status || 'error'));
    const issues = isTrack ? trackIssueLabels :
      Object.fromEntries(issuesByKind[item.kind].map(code => [code, issueLabels[code]]));
    const issueOptions = {'': '请选择问题', ...issues};
    const code = existing?.error_type;
    if (code && !Object.hasOwn(issueOptions, code)) {
      issueOptions[code] = (issueLabels[code] || code) + '（原标注）';
    }
    const issue = field(form, 'error_type', '错误类型', options(issueOptions, existing?.error_type || ''));
    const correction = field(form, 'correction', '正确结果（可选）', make('input'));
    correction.placeholder = {
      track: '例：门框，重复轨迹 #15',
      change: '例：同一辆车，未更换',
      event: '例：人物步行经过，未发生交互',
    }[item.kind];
    correction.maxLength = 1024;
    correction.value = existing?.correction || '';
    const note = field(form, 'note', '依据或备注（可选）', make('textarea'));
    note.rows = 3;
    note.maxLength = 4000;
    note.value = (isTrack ? trackDrafts.get(String(item.id)) : undefined) ?? existing?.note ?? '';
    function applyOutcome() {
      issue.required = outcome.value === 'error';
      issue.disabled = outcome.value !== 'error';
      issue.parentElement.hidden = issue.disabled;
    }
    outcome.addEventListener('change', applyOutcome);
    applyOutcome();
    submitEditor(form, () => ({
      kind: item.kind,
      id: String(item.id),
      status: outcome.value,
      error_type: issue.disabled ? '' : issue.value,
      correction: correction.value.trim(),
      note: note.value.trim(),
    }), existing);
  }

  function openReport(existing) {
    const form = buildEditor(existing ? '编辑漏检补记' : '补记漏检',
      '记录列表中没有出现的物体、活动或变化。');
    let category;
    let period;
    if (!existing) {
      category = field(form, 'category', '类别', options({
        '物体': '物体', '跨期变化': '跨期变化', '活动事件': '活动事件',
      }, '物体'));
      period = field(form, 'period', '期次', options({
        '08-27': '08-27', '08-13': '08-13', '08-13 至 08-27': '08-13 至 08-27',
      }, '08-27'));
    }
    const where = field(form, 'correction', existing ? '类别、期次、位置' : '地点、轨迹号或帧号', make('input'));
    where.maxLength = existing ? 1024 : 980;
    where.placeholder = '例：区域 12，第二期第 3600 帧';
    where.value = existing?.correction || '';
    where.required = true;
    const note = field(form, 'note', '实际看到了什么', make('textarea'));
    note.maxLength = 4000;
    note.rows = 4;
    note.value = existing?.note || '';
    note.required = true;
    submitEditor(form, () => ({
      kind: 'report',
      ...(existing ? {id: existing.id} : {}),
      status: 'error',
      error_type: 'missed',
      correction: existing ? where.value.trim() : [category.value, period.value, where.value.trim()].join(' · '),
      note: note.value.trim(),
    }), existing);
  }

  function renderChange(card, row) {
    const departure = row.stage === 'live' && row.change_type === 'departed';
    const held = departure && row.review_stage !== 'local';
    const stage = held ? '期末离开复核' : departure ? '流式离开复核' : row.stage === 'live' ? '流式' : '期末重放';
    const kind = changeLabels[row.change_type] || row.change_type;
    const name = row.class_label || row.class_name;
    const label = stage + ' #' + row.seq + ' · ' + kind + ' ' + name;
    card.append(make('h4', '', label));
    const revisited = row.conflict === 'entity_reobserved';
    const meta = [revisited ? '已撤销，回访时再次观测到该物体' : machineLabels[row.machine_status], row.tier1 ? '一级预警' : '',
      Number.isInteger(row.detected_frame) ? (departure && !held ? '空位证据 f' : 'f') + row.detected_frame : '',
      row.track_id == null ? '' : '轨迹 #' + row.track_id, locationText(row.position_m)];
    if (departure && !held && Number.isInteger(row.submitted_frame)) meta.push('送审 f' + row.submitted_frame);
    if (revisited && Number.isInteger(row.reobserved_frame)) meta.push('回访 f' + row.reobserved_frame);
    if (held) {
      meta.push('帧号对应空位证据，整段结束后送审');
    } else if (Number.isFinite(row.total_alert_latency_s)) {
      meta.push('估算 ' + numberText(row.total_alert_latency_s, 2) + ' s');
    }
    card.append(make('div', 'v4r-muted', meta.filter(Boolean).join(' · ')));
    const verdict = Object.entries(verdictLabels).filter(([field]) => typeof row.verdict?.[field] === 'boolean')
      .map(([field, label]) => label + ' ' + (row.verdict[field] ? '✓' : '×'));
    if (verdict.length) card.append(make('p', '', verdict.join(' · ')));
    if (row.audit) {
      const distance = Number.isFinite(row.audit.dist_m) ? ' · ' + numberText(row.audit.dist_m, 2) + ' m' : '';
      const audit = make('div', 'v4r-muted', '匹配审定样例' + distance);
      audit.title = row.audit.summary || '';
      card.append(audit);
    }
    const evidence = [];
    if (row.comparison) evidence.push({url: row.comparison, label: '对比图'});
    if (row.current_frame?.url) evidence.push({url: row.current_frame.url, label: departure ? '空位证据原帧' : '触发原帧'});
    const links = make('div', 'v4r-evidence-links');
    evidenceLinks(links, evidence);
    card.append(links);
    attach(card, {kind: 'change', id: row.id, label, intro: row.audit?.summary, evidence});
  }

  function renderEvent(card, row) {
    const when = sourceDate(row.session_id);
    const proximity = row.interaction_basis === 'legacy_proximity';
    const type = proximity ? '人物经过 · 交互待核' : eventLabels[row.event_type] || row.event_type;
    const frames = Number.isInteger(row.frame_start) && Number.isInteger(row.frame_end)
      ? 'f' + row.frame_start + '–' + row.frame_end : '';
    const fresh = row.source === 'v4';
    const label = [when, type, frames].filter(Boolean).join(' · ');
    card.dataset.eventSource = row.source;
    card.dataset.eventStatus = row.status;
    card.append(make('h4', '', label));
    const labels = fresh ? activityStatusLabels : eventSourceLabels;
    const meta = [
      fresh ? (row.activity_source === 'online' ? 'v4 在线活动' : 'v4 单期事件回放') : '历史账本',
      proximity ? "仅有位置邻近证据，未确认接触或操作" : labels[row.status] || row.status,
      interactionBasisLabels[row.interaction_basis] || '',
      locationText(row.position_m),
      row.position_source === 'camera_pose_fallback' ? '相机位置估计' : '',
      row.position_source === 'unlocalized' ? '地图位置未确认' : '',
      row.mask_frames_without_pose_pair ? row.mask_frames_without_pose_pair + ' 张证据缺少成对位姿' : '',
    ];
    card.append(make('div', 'v4r-muted', meta.filter(Boolean).join(' · ')));
    card.append(make('p', '', row.summary));
    if (row.model_summary) {
      card.append(make('div', 'v4r-muted', '上方为原帧复核说明。模型原文为“' + row.model_summary + '”'));
    }
    const evidence = row.evidence || [];
    const links = make('div', 'v4r-evidence-links');
    evidenceLinks(links, evidence);
    card.append(links);
    attach(card, {kind: 'event', id: row.id, label, intro: row.summary, evidence});
  }

  function addList(container, settings) {
    const {kind, title, detail, rows, categoryOf, categoryLabel, categories, searchable, renderer} = settings;
    const section = make('details', 'v4r-list');
    section.id = 'v4-review-' + kind;
    section.append(make('summary', '', title + ' · ' + rows.length + ' 条'));
    section.append(make('p', 'v4r-muted v4r-explanation', detail));
    const filters = make('div', 'v4r-filters');
    const category = field(filters, 'category', categoryLabel, options(categories, 'all'));
    const review = field(filters, 'review', '人工标注', options({all: '全部', ...statusLabels}, 'all'));
    const search = field(filters, 'search', '搜索', make('input'));
    search.type = 'search';
    const count = make('span', 'v4r-muted');
    count.setAttribute('aria-live', 'polite');
    filters.append(count);
    const grid = make('div', 'v4r-grid');
    section.append(filters, grid);
    container.append(section);

    function render() {
      const query = search.value.trim().toLowerCase();
      const visible = rows.filter(row =>
        (category.value === 'all' || category.value === categoryOf(row)) &&
        (review.value === 'all' || review.value === status(kind, row.id)) &&
        (!query || searchable(row).toLowerCase().includes(query)));
      const cards = document.createDocumentFragment();
      for (const row of visible) {
        const card = make('article', 'v4r-entry');
        renderer(card, row);
        cards.append(card);
      }
      if (!visible.length) cards.append(make('p', 'v4r-muted', '没有符合筛选条件的记录。'));
      grid.replaceChildren(cards);
      count.textContent = '显示 ' + visible.length + ' / ' + rows.length + ' 条';
    }
    category.addEventListener('change', render);
    review.addEventListener('change', render);
    search.addEventListener('input', render);
    window.addEventListener('v4-review-updated', event => {
      if (event.detail.kind === kind && review.value !== 'all') render();
    });
    window.addEventListener('v4-reviews-loaded', () => {
      if (review.value !== 'all') render();
    });
    render();
  }

  function mount(container, data) {
    if (!container || container.dataset.reviewMounted) return;
    container.dataset.reviewMounted = 'true';
    for (const t of window.__V4_DATA__.tracks) pageKeys.add(key('track', data.track_scope + ':' + t.track_id));
    for (const row of data.changes || []) pageKeys.add(key('change', row.id));
    for (const row of data.events || []) pageKeys.add(key('event', row.id));
    const header = make('div', 'v4r-header');
    header.append(make('h3', '', '人工标注'));
    storageLine = make('p', 'v4r-muted', storageMessage);
    storageLine.setAttribute('role', 'status');
    header.append(storageLine);
    header.append(button('重新读取标注', refresh), button('补记漏检', () => openReport(), 'v4r-button primary'));
    container.append(header);

    addList(container, {
      kind: 'change',
      title: '自动变化候选',
      detail: '这里可以分别复核流式和期末重放输出。同一变化可能在两次输出中各有一条记录。',
      rows: data.changes || [],
      categoryOf: row => row.stage,
      categoryLabel: '运行阶段',
      categories: {all: '全部候选', live: '流式', replay: '期末重放'},
      searchable: row => [row.seq, row.change_type, changeLabels[row.change_type], row.class_label,
        row.class_name, row.track_id, row.detected_frame, row.audit?.summary].join(' '),
      renderer: renderChange,
    });
    const activity = data.activity;
    const activityIntro = activity?.historical_run ? '沿用 v4 原活动结果，本轮只重跑物体和变化。原回放提取 '
      : activity?.source === 'online' ? 'v4 在线活动提取 ' : 'v4 单期事件回放提取 ';
    const historyOptions = {'20260827_151638': '历史账本 · 08-27', '20260813_152548': '历史账本 · 08-13'};
    addList(container, {
      kind: 'event',
      title: '人物活动等事件',
      detail: activity
        ? activityIntro + activity.events + ' 条事件，另有 ' + activity.candidates
          + ' 条待核或被模型拦截的候选。用“结果来源”查看 v4 结果或两期历史账本。'
          + '人物局部和整帧使用同一帧的黄色人物框。'
          + (activity.masks ? '候选掩码图中紫色为人物、青色为车辆、橙色为 RGB-D 运动候选。' : '')
        : '历史账本提供两期人物活动、人–物交互和物体运动记录。',
      rows: data.events || [],
      categoryOf: row => row.source === 'v4'
        ? (row.status === 'accepted' ? 'v4_events' : 'v4_candidates') : row.session_id,
      categoryLabel: '结果来源',
      categories: {
        all: '全部来源',
        ...(activity ? {v4_events: activity.source === 'online' ? 'v4 在线活动' : 'v4 提取事件', v4_candidates: 'v4 其余候选'} : {}),
        ...historyOptions,
      },
      searchable: row => [row.summary, eventLabels[row.event_type], sourceDate(row.session_id), row.frame_start,
        row.frame_end, activityStatusLabels[row.status]].join(' '),
      renderer: renderEvent,
    });

    const section = make('details', 'v4r-list');
    section.id = 'v4-review-reports';
    const heading = make('summary');
    const list = make('div', 'v4r-grid');
    section.append(heading, list);
    container.append(section);
    reportDetails = {render() {
      const rows = [...reviews.values()].filter(row => row.kind === 'report');
      heading.textContent = '漏检补记 · ' + rows.length + ' 条';
      list.replaceChildren();
      for (const row of rows) {
        const item = make('article', 'v4r-entry');
        item.append(make('h4', '', row.correction), make('p', '', row.note),
          button('编辑补记', () => openReport(row)));
        list.append(item);
      }
      if (!rows.length) list.append(make('p', 'v4r-muted', '没有漏检补记。'));
    }};
    reportDetails.render();
    refresh();
  }

  window.V4Review = {attach, attachTrack, mount, refresh, status};
})();
