  // Each image has a single owner. Removing src cancels the superseded request
  // without sharing decode promises, timers or blob URLs between the two views.
  function requestV4Image(image, url, timeout, done) {
    const timer = setTimeout(() => finish(false), timeout);
    function finish(ok, cancelled = false) {
      clearTimeout(timer);
      image.onload = image.onerror = null;
      if (!ok) image.removeAttribute('src');
      if (!cancelled) done(ok);
    }
    image.onload = () => finish(image.naturalWidth > 0 && image.naturalHeight > 0);
    image.onerror = () => finish(false);
    image.src = url;
    return () => finish(false, true);
  }

  const framePanel = document.createElement('details');
  framePanel.id = 'v4-frame-context';
  framePanel.innerHTML = `
    <summary></summary>
    <button type="button" id="v4-frame-switch" class="v4r-button" hidden></button>
    <div id="v4-frame-status" role="status"></div>
    <div id="v4-frame-body" hidden>
      <div class="v4-frame-tools">
        <label><input id="v4-frame-box-toggle" type="checkbox" checked> 显示目标框</label>
        <a id="v4-frame-original" target="_blank" rel="noopener">原图 ↗</a>
        <button id="v4-frame-zoom" type="button" class="v4r-button">放大</button>
      </div>
      <button type="button" id="v4-frame-photo" aria-label="放大完整画面">
        <span id="v4-frame-box" aria-hidden="true"></span>
      </button>
    </div>`;
  const frameSummary = framePanel.querySelector('summary');
  const frameSwitch = framePanel.querySelector('#v4-frame-switch');
  const frameStatus = framePanel.querySelector('#v4-frame-status');
  const frameBody = framePanel.querySelector('#v4-frame-body');
  const framePhoto = framePanel.querySelector('#v4-frame-photo');
  const frameRect = framePanel.querySelector('#v4-frame-box');
  const frameCheck = framePanel.querySelector('#v4-frame-box-toggle');
  const frameOriginal = framePanel.querySelector('#v4-frame-original');
  const frameZoom = framePanel.querySelector('#v4-frame-zoom');
  const frameViewer = $('v4-frame-viewer');
  let frameTrack, upperView, cancelFrame, frameDelay;
  function releaseFrame() {
    clearTimeout(frameDelay);
    cancelFrame?.();
    cancelFrame = null;
    framePhoto.querySelector('img')?.remove();
    framePhoto.querySelectorAll('.v4-section-box').forEach(box => box.remove());
    frameBody.hidden = true;
    frameStatus.replaceChildren();
  }
  function discardFrame() {
    if (frameViewer.open) frameViewer.close();
    frameTrack = null;
    framePanel.ontoggle = null;
    framePanel.open = false;
    framePanel.remove();
    releaseFrame();
  }
  function loadFrame() {
    const track = frameTrack;
    if (!track || track !== window.selectedV4Track || !framePanel.open) return;
    releaseFrame();
    frameStatus.textContent = '正在加载完整画面…';
    const image = new Image();
    image.id = 'v4-frame-image';
    image.alt = frameSummary.textContent;
    image.decoding = 'async';
    cancelFrame = requestV4Image(image, frameOriginal.href, 8000, ok => {
      cancelFrame = null;
      if (track !== frameTrack || !framePanel.open) return;
      if (!ok) {
        frameStatus.textContent = '完整画面读取失败 ';
        frameStatus.append(v4DetailButton('重试', loadFrame));
        return;
      }
      const w = image.naturalWidth, h = image.naturalHeight;
      const regions = upperView ? [upperView.box] :
        track.section_boxes?.length ? track.section_boxes : [track.best_box];
      const boxes = regions.map(box => evidenceBox(box, w, h)).filter(Boolean);
      frameCheck.parentElement.hidden = !boxes.length;
      frameRect.hidden = !boxes.length || !frameCheck.checked;
      boxes.forEach(([l, t, r, b], i) => {
        const mark = i ? document.createElement('span') : frameRect;
        if (i) {
          mark.className = 'v4-section-box';
          mark.hidden = !frameCheck.checked;
          framePhoto.append(mark);
        }
        Object.assign(mark.style, {left: 100*l/w+'%', top: 100*t/h+'%',
          width: 100*(r-l)/w+'%', height: 100*(b-t)/h+'%'});
      });
      frameStatus.textContent = upperView ? '黄框标出可见的局部' :
        boxes.length > 1 ? `同一处护栏的 ${boxes.length} 段，间隙单独保留` :
        track.asset_evidence?.projected ? '黄框为历史投影估计范围' : '';
      frameViewer.style.width = `min(96vw, ${w+24}px, calc(${78*w/h}dvh + 24px))`;
      framePhoto.prepend(image);
      frameBody.hidden = false;
    });
  }

  function chooseFrame(view) {
    upperView = view;
    const frame = view ? view.frame_idx : frameTrack.best_frame;
    const name = view ? `局部遮挡 · 来源 #${view.track_id}` : `完整画面 · #${frameTrack.track_id}`;
    frameSummary.textContent = `${name} · 第 ${frame} 帧`;
    frameSwitch.textContent = view ? '返回最佳观测帧' : '局部遮挡时的原图';
    frameOriginal.href = trackFrameUrl(frame);
  }

  // Reattach the selected photo after a transient hover, without refetching it.
  function attachFrame(track) {
    if (track !== frameTrack) {
      discardFrame();
      frameTrack = track;
      chooseFrame(null);
      const extra = track.asset_evidence?.upper_views?.find(view => Number.isInteger(view.frame_idx));
      frameSwitch.hidden = !extra;
      frameSwitch.onclick = () => {
        chooseFrame(upperView ? null : extra);
        loadFrame();
      };
      frameCheck.checked = true;
      framePanel.ontoggle = () => {
        releaseFrame();
        if (framePanel.open) frameDelay = setTimeout(loadFrame, 180);
      };
    }
    $('source-badges').append(framePanel);
  }
  frameCheck.onchange = () => {
    framePhoto.querySelectorAll('#v4-frame-box,.v4-section-box').forEach(mark => mark.hidden = !frameCheck.checked);
  };
  framePhoto.onclick = frameZoom.onclick = () => {
    if (frameViewer.open) return frameViewer.close();
    // Move the already loaded image and its overlay, avoiding a second transfer.
    $('v4-frame-title').textContent = frameSummary.textContent;
    frameViewer.append(frameBody);
    frameZoom.textContent = '关闭';
    framePhoto.setAttribute('aria-label', '关闭放大画面');
    frameViewer.showModal();
  };
  frameViewer.onclose = () => {
    frameZoom.textContent = '放大';
    framePhoto.setAttribute('aria-label', '放大完整画面');
    framePanel.append(frameBody);
  };
  function clearTrackSelection() {
    window.selectedV4Track = window.hoveredV4Track = null;
    discardFrame();
  }
  $('clear').addEventListener('click', clearTrackSelection);
  $('period-select').addEventListener('change', clearTrackSelection);
  window.discardV4Frame = discardFrame;
