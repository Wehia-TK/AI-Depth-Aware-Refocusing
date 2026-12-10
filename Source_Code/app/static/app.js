(() => {
  "use strict";

  // Standard photographic f-stop scale mapped to optical aperture gain
  const F_STOPS = [1.2, 1.4, 1.8, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0];

  function sliderToFStop(val) {
    const t = Math.max(0, Math.min(1, Number(val) / 100));
    // Logarithmic interpolation from f/1.2 to f/16
    const fNumber = 1.2 * Math.pow(16.0 / 1.2, t);
    // Snap gently to clean display precision
    return fNumber < 10 ? Number(fNumber.toFixed(1)) : Math.round(fNumber);
  }

  function fStopToApertureGain(fNumber) {
    // Reference f/2.8 -> aperture gain 1.0; f/1.2 -> ~2.33; f/16 -> ~0.18
    return Number((2.8 / Math.max(fNumber, 0.8)).toFixed(3));
  }

  // Application State
  const state = {
    sessionId: null,
    sourceName: "",
    width: 0,
    height: 0,
    focusPresets: { near: 0.85, mid: 0.5, far: 0.15 },

    // Optical parameters
    focusDepth: 0.75,
    focusPoint: null, // { x, y } in image pixel coordinates
    fStop: 2.8,
    aperture: 1.0,
    maxBlurRadius: 24,
    focalRange: 0.025,
    highlightBoost: 0.4,
    bokehShape: "disk",
    method: "occlusion_layered",
    numLayers: 12,
    useGuidedRefinement: true,
    subjectLock: true,
    lockedSubject: null,

    // View & interaction state
    viewMode: "single", // single | split | compare | maps
    splitLeftSource: "original", // original | uniform
    splitRatio: 0.5,
    draggingSplit: false,
    activeMap: "refined", // refined | raw | coc
    loupeEnabled: false,
    pointerImg: null, // { x, y } in image pixels when hovering canvas
    reticlePulseUntil: 0,

    // Cached Image elements & data URIs
    images: {
      original: null,
      refocused: null,
      uniform: null,
      rawDepth: null,
      refinedDepth: null,
      coc: null,
      subjectMask: null,
    },
    refocusedDataUrl: null,
    compareCache: null,

    // Request control
    debounceTimer: null,
    refocusAbort: null,
    compareAbort: null,
    uniformAbort: null,
    // Monotonic request tokens: a response is applied only if it is still the latest one,
    // so a slow, superseded render can never overwrite a newer image.
    refocusSeq: 0,
    compareSeq: 0,
    uniformSeq: 0,
    busyCount: 0,
  };

  // DOM References
  const el = {
    canvas: document.getElementById("studioCanvas"),
    canvasStage: document.getElementById("canvasStage"),
    compareGrid: document.getElementById("compareGrid"),
    dropZone: document.getElementById("dropZone"),
    emptyState: document.getElementById("emptyState"),
    busyBadge: document.getElementById("busyBadge"),
    busyText: document.getElementById("busyText"),
    focusReadoutText: document.getElementById("focusReadoutText"),
    splitControls: document.getElementById("splitControls"),
    mapControls: document.getElementById("mapControls"),
    mapLegend: document.getElementById("mapLegend"),
    legendLeft: document.getElementById("legendLeft"),
    legendRight: document.getElementById("legendRight"),
    legendBar: document.getElementById("legendBar"),

    sampleGrid: document.getElementById("sampleGrid"),
    sampleCount: document.getElementById("sampleCount"),
    fileInput: document.getElementById("fileInput"),
    downloadBtn: document.getElementById("downloadBtn"),
    loupeToggle: document.getElementById("loupeToggle"),

    sliderFocusDepth: document.getElementById("sliderFocusDepth"),
    valFocusDepth: document.getElementById("valFocusDepth"),
    sliderFocalRange: document.getElementById("sliderFocalRange"),
    valFocalRange: document.getElementById("valFocalRange"),
    sliderFStop: document.getElementById("sliderFStop"),
    valAperture: document.getElementById("valAperture"),
    apertureBadge: document.getElementById("apertureBadge"),
    sliderMaxBlur: document.getElementById("sliderMaxBlur"),
    valMaxBlur: document.getElementById("valMaxBlur"),
    sliderHighlight: document.getElementById("sliderHighlight"),
    valHighlight: document.getElementById("valHighlight"),
    sliderLayers: document.getElementById("sliderLayers"),
    valLayers: document.getElementById("valLayers"),
    selectMethod: document.getElementById("selectMethod"),
    selectDepthModel: document.getElementById("selectDepthModel"),
    toggleGuided: document.getElementById("toggleGuided"),
    toggleSubjectLock: document.getElementById("toggleSubjectLock"),

    telDevice: document.getElementById("telDevice"),
    telModel: document.getElementById("telModel"),
    telRes: document.getElementById("telRes"),
    telDepthMs: document.getElementById("telDepthMs"),
    telRenderMs: document.getElementById("telRenderMs"),
    telStatus: document.getElementById("telStatus"),
  };

  const ctx = el.canvas.getContext("2d");

  // Reference-counted busy indicator: overlapping requests (e.g. an aborted render and its
  // replacement) each call setBusy(true)/setBusy(false), and the badge clears only when the
  // last one finishes instead of when the first (superseded) one does.
  function setBusy(isBusy, label = "Rendering...") {
    if (isBusy) {
      state.busyCount += 1;
      el.busyText.textContent = label;
      el.busyBadge.classList.remove("hidden");
      el.telStatus.textContent = label;
    } else {
      state.busyCount = Math.max(0, state.busyCount - 1);
      if (state.busyCount === 0) {
        el.busyBadge.classList.add("hidden");
        el.telStatus.textContent = "Ready";
      }
    }
  }

  function loadImageFromSrc(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = (err) => reject(err);
      img.src = src;
    });
  }

  function updateFocusReadout() {
    if (!state.sessionId) {
      el.focusReadoutText.textContent = "Click photo to set focus plane";
      return;
    }
    const dStr = state.focusDepth.toFixed(2);
    if (state.focusPoint) {
      const lockSuffix = state.lockedSubject ? ` · Locked: ${state.lockedSubject}` : "";
      el.focusReadoutText.textContent =
        `Focus: (${state.focusPoint.x}, ${state.focusPoint.y}) · d = ${dStr}${lockSuffix}`;
    } else {
      el.focusReadoutText.textContent = `Focus Plane · Disparity d = ${dStr}`;
    }
  }

  function syncSlidersFromState() {
    el.sliderFocusDepth.value = state.focusDepth.toFixed(2);
    el.valFocusDepth.textContent = state.focusDepth.toFixed(2);
    el.sliderFocalRange.value = state.focalRange;
    el.valFocalRange.textContent = state.focalRange.toFixed(3);
    el.valAperture.textContent = `f/${state.fStop}`;
    el.apertureBadge.textContent = `f/${state.fStop}`;
    el.valMaxBlur.textContent = `${state.maxBlurRadius} px`;
    el.valHighlight.textContent = state.highlightBoost.toFixed(1);
    el.valLayers.textContent = String(state.numLayers);
    el.selectMethod.value = state.method;
    el.toggleGuided.checked = state.useGuidedRefinement;
    if (el.toggleSubjectLock) el.toggleSubjectLock.checked = state.subjectLock;
    updateFocusReadout();
  }

  // Canvas Layout & Drawing
  function resizeCanvasToImage() {
    if (!state.width || !state.height) return;
    el.canvas.width = state.width;
    el.canvas.height = state.height;
    renderCanvas();
  }

  function getActivePrimaryImage() {
    if (state.viewMode === "maps") {
      if (state.activeMap === "raw") return state.images.rawDepth;
      if (state.activeMap === "coc") return state.images.coc || state.images.refinedDepth;
      if (state.activeMap === "subject") return state.images.subjectMask || state.images.original;
      return state.images.refinedDepth;
    }
    return state.images.refocused || state.images.original;
  }

  function getSplitLeftImage() {
    if (state.splitLeftSource === "uniform" && state.images.uniform) {
      return state.images.uniform;
    }
    return state.images.original;
  }

  function renderCanvas() {
    if (!state.sessionId || !state.width || !state.height) {
      ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
      return;
    }

    const w = el.canvas.width;
    const h = el.canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (state.viewMode === "split") {
      const leftImg = getSplitLeftImage();
      const rightImg = state.images.refocused || state.images.original;
      const splitX = Math.round(w * state.splitRatio);

      if (rightImg) ctx.drawImage(rightImg, 0, 0, w, h);
      if (leftImg) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, splitX, h);
        ctx.clip();
        ctx.drawImage(leftImg, 0, 0, w, h);
        ctx.restore();
      }

      // Draw split divider line & handle
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.95)";
      ctx.lineWidth = Math.max(2, w * 0.0025);
      ctx.beginPath();
      ctx.moveTo(splitX, 0);
      ctx.lineTo(splitX, h);
      ctx.stroke();

      // Center drag knob
      const knobR = Math.max(12, Math.min(18, w * 0.02));
      ctx.fillStyle = "rgba(11, 13, 17, 0.88)";
      ctx.beginPath();
      ctx.arc(splitX, h / 2, knobR, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.stroke();

      // Left / Right arrows in knob
      ctx.fillStyle = "#eef2f8";
      ctx.font = `600 ${Math.round(knobR * 0.9)}px sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("‹ ›", splitX, h / 2 + 1);

      // Corner labels
      drawCornerTag(
        ctx,
        state.splitLeftSource === "uniform" ? "Uniform Blur" : "Original",
        12,
        12,
        "left"
      );
      drawCornerTag(ctx, formatMethodLabel(state.method), w - 12, 12, "right");
      ctx.restore();
    } else {
      const primary = getActivePrimaryImage();
      if (primary) {
        ctx.drawImage(primary, 0, 0, w, h);
      }
    }

    // Draw Click-to-Focus Reticle (in Single and Split modes)
    if (state.focusPoint && (state.viewMode === "single" || state.viewMode === "split")) {
      drawFocusReticle(ctx, state.focusPoint.x, state.focusPoint.y, w);
    }

    // Draw 3x Magnifier Loupe if active
    if (state.loupeEnabled && state.pointerImg && state.viewMode !== "compare") {
      drawMagnifierLoupe(ctx, state.pointerImg.x, state.pointerImg.y, w, h);
    }
  }

  function drawCornerTag(context, text, x, y, align) {
    context.save();
    context.font = "600 12px Inter, Segoe UI, sans-serif";
    const padX = 9;
    const textW = context.measureText(text).width;
    const boxW = textW + padX * 2;
    const boxH = 24;
    const bx = align === "right" ? x - boxW : x;

    context.fillStyle = "rgba(11, 13, 17, 0.78)";
    context.strokeStyle = "rgba(255, 255, 255, 0.16)";
    context.lineWidth = 1;
    context.beginPath();
    context.roundRect(bx, y, boxW, boxH, 6);
    context.fill();
    context.stroke();

    context.fillStyle = "#eef2f8";
    context.textAlign = "left";
    context.textBaseline = "middle";
    context.fillText(text, bx + padX, y + boxH / 2);
    context.restore();
  }

  function drawFocusReticle(context, x, y, imgW) {
    const now = performance.now();
    const pulsing = now < state.reticlePulseUntil;
    const pulsePhase = pulsing ? (state.reticlePulseUntil - now) / 550 : 0;
    const baseR = Math.max(14, Math.min(26, imgW * 0.028));
    const r = baseR + (pulsing ? pulsePhase * 12 : 0);

    context.save();
    // Outer soft shadow ring
    context.strokeStyle = "rgba(0, 0, 0, 0.65)";
    context.lineWidth = 3.5;
    context.beginPath();
    context.arc(x, y, r, 0, Math.PI * 2);
    context.stroke();

    // Inner bright cyan ring
    context.strokeStyle = "#38bdf8";
    context.lineWidth = 1.8;
    context.beginPath();
    context.arc(x, y, r, 0, Math.PI * 2);
    context.stroke();

    // Crosshair ticks
    const tickIn = r * 0.42;
    const tickOut = r * 1.35;
    context.beginPath();
    context.moveTo(x - tickOut, y);
    context.lineTo(x - tickIn, y);
    context.moveTo(x + tickIn, y);
    context.lineTo(x + tickOut, y);
    context.moveTo(x, y - tickOut);
    context.lineTo(x, y - tickIn);
    context.moveTo(x, y + tickIn);
    context.lineTo(x, y + tickOut);
    context.stroke();

    // Center dot
    context.fillStyle = "#f59e0b";
    context.beginPath();
    context.arc(x, y, 2.6, 0, Math.PI * 2);
    context.fill();
    context.restore();

    if (pulsing) {
      requestAnimationFrame(renderCanvas);
    }
  }

  function drawMagnifierLoupe(context, px, py, imgW, imgH) {
    const zoom = 3.0;
    const loupeR = Math.max(58, Math.min(92, Math.round(Math.min(imgW, imgH) * 0.16)));
    const srcHalf = loupeR / zoom;

    // Keep loupe inside canvas bounds
    let cx = px;
    let cy = py;
    if (cy - loupeR - 14 > 0) {
      cy = py - loupeR - 18;
    } else {
      cy = py + loupeR + 18;
    }
    cx = Math.max(loupeR + 8, Math.min(imgW - loupeR - 8, cx));
    cy = Math.max(loupeR + 8, Math.min(imgH - loupeR - 8, cy));

    context.save();
    // Drop shadow
    context.shadowColor = "rgba(0, 0, 0, 0.75)";
    context.shadowBlur = 18;
    context.beginPath();
    context.arc(cx, cy, loupeR, 0, Math.PI * 2);
    context.fillStyle = "#090b0f";
    context.fill();
    context.shadowBlur = 0;

    // Clip to circle
    context.save();
    context.beginPath();
    context.arc(cx, cy, loupeR, 0, Math.PI * 2);
    context.clip();

    const sx = px - srcHalf;
    const sy = py - srcHalf;
    const sw = srcHalf * 2;
    const sh = srcHalf * 2;

    if (state.viewMode === "split") {
      const leftImg = getSplitLeftImage();
      const rightImg = state.images.refocused || state.images.original;
      const splitX = imgW * state.splitRatio;
      const loupeSplitX = cx + (splitX - px) * zoom;

      if (rightImg) {
        context.drawImage(rightImg, sx, sy, sw, sh, cx - loupeR, cy - loupeR, loupeR * 2, loupeR * 2);
      }
      if (leftImg && loupeSplitX > cx - loupeR) {
        context.save();
        context.beginPath();
        context.rect(cx - loupeR, cy - loupeR, Math.min(loupeR * 2, loupeSplitX - (cx - loupeR)), loupeR * 2);
        context.clip();
        context.drawImage(leftImg, sx, sy, sw, sh, cx - loupeR, cy - loupeR, loupeR * 2, loupeR * 2);
        context.restore();
      }
      if (loupeSplitX >= cx - loupeR && loupeSplitX <= cx + loupeR) {
        context.strokeStyle = "#38bdf8";
        context.lineWidth = 1.5;
        context.beginPath();
        context.moveTo(loupeSplitX, cy - loupeR);
        context.lineTo(loupeSplitX, cy + loupeR);
        context.stroke();
      }
    } else {
      const img = getActivePrimaryImage();
      if (img) {
        context.drawImage(img, sx, sy, sw, sh, cx - loupeR, cy - loupeR, loupeR * 2, loupeR * 2);
      }
    }

    // Center crosshair in loupe
    context.strokeStyle = "rgba(56, 189, 248, 0.7)";
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(cx - 8, cy);
    context.lineTo(cx + 8, cy);
    context.moveTo(cx, cy - 8);
    context.lineTo(cx, cy + 8);
    context.stroke();
    context.restore();

    // Outer bezel
    context.strokeStyle = "#38bdf8";
    context.lineWidth = 2.5;
    context.beginPath();
    context.arc(cx, cy, loupeR, 0, Math.PI * 2);
    context.stroke();

    // 3x Badge
    context.fillStyle = "rgba(11, 13, 17, 0.9)";
    context.beginPath();
    context.roundRect(cx - 20, cy + loupeR - 20, 40, 17, 8);
    context.fill();
    context.fillStyle = "#38bdf8";
    context.font = "700 10px monospace";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText("3.0×", cx, cy + loupeR - 11.5);
    context.restore();
  }

  function formatMethodLabel(method) {
    const map = {
      occlusion_layered: "Occlusion-Aware Layered",
      gather_bokeh: "Gather Bokeh",
      naive_depth: "Naive Depth Blur",
      uniform: "Uniform Blur",
    };
    return map[method] || method;
  }

  // Coordinate mapping from client mouse event to image pixels
  function clientToImageCoords(evt) {
    const rect = el.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return { x: 0, y: 0 };
    const nx = (evt.clientX - rect.left) / rect.width;
    const ny = (evt.clientY - rect.top) / rect.height;
    return {
      x: Math.max(0, Math.min(state.width - 1, Math.round(nx * state.width))),
      y: Math.max(0, Math.min(state.height - 1, Math.round(ny * state.height))),
      normX: Math.max(0, Math.min(1, nx)),
    };
  }

  // API Calls
  async function initHealthAndSamples() {
    try {
      const [healthRes, samplesRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/samples"),
      ]);
      if (healthRes.ok) {
        const h = await healthRes.json();
        el.telDevice.textContent = String(h.device || "cpu").toUpperCase();
        el.telModel.textContent = h.model_name || "unknown";
        if (el.selectDepthModel && h.model_key) {
          el.selectDepthModel.value = h.model_key;
        }
      }
      if (samplesRes.ok) {
        const data = await samplesRes.json();
        renderSampleGallery(data.samples || []);
        // Auto-load the first sample for immediate studio experience
        if (data.samples && data.samples.length > 0) {
          await loadSampleSession(data.samples[0].id);
        }
      }
    } catch (err) {
      el.telStatus.textContent = "Backend unreachable";
    }
  }

  function renderSampleGallery(samples) {
    el.sampleCount.textContent = `${samples.length} scenes`;
    el.sampleGrid.innerHTML = "";
    samples.forEach((s) => {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "sample-item";
      item.dataset.sampleId = s.id;
      item.title = s.description || s.name;
      item.innerHTML = `
        <img src="${s.preview_url}" alt="${s.name}" loading="lazy" />
        <span class="sample-badge ${s.category}">${s.category}</span>
        <div class="sample-overlay">
          <span class="sample-name">${s.name}</span>
        </div>
      `;
      item.addEventListener("click", () => loadSampleSession(s.id));
      el.sampleGrid.appendChild(item);
    });
  }

  function highlightActiveSample(sampleId) {
    document.querySelectorAll(".sample-item").forEach((node) => {
      node.classList.toggle("active", node.dataset.sampleId === sampleId);
    });
  }

  async function hydrateSession(payload, activeSampleId = null) {
    state.sessionId = payload.session_id;
    state.sourceName = payload.source_name || "photo";
    state.width = payload.width;
    state.height = payload.height;
    state.focusPoint = null;
    state.lockedSubject = null;
    state.images.uniform = null;
    state.images.subjectMask = null;
    state.compareCache = null;

    if (payload.focus_presets) {
      state.focusPresets = payload.focus_presets;
      if (typeof payload.focus_presets.near === "number") {
        state.focusDepth = payload.focus_presets.near;
      }
    } else {
      state.focusPresets = { near: 0.85, mid: 0.5, far: 0.15 };
    }

    const [origImg, rawImg, refImg] = await Promise.all([
      loadImageFromSrc(payload.original_b64),
      loadImageFromSrc(payload.raw_depth_b64),
      loadImageFromSrc(payload.refined_depth_b64),
    ]);

    state.images.original = origImg;
    state.images.rawDepth = rawImg;
    state.images.refinedDepth = refImg;
    state.images.refocused = origImg;

    el.emptyState.classList.add("hidden");
    el.downloadBtn.disabled = false;
    el.telDevice.textContent = String(payload.device || "cpu").toUpperCase();
    el.telModel.textContent = payload.model_name || "unknown";
    el.telRes.textContent = `${payload.width} × ${payload.height}`;
    el.telDepthMs.textContent = `${payload.depth_ms} ms`;

    highlightActiveSample(activeSampleId);
    syncSlidersFromState();
    resizeCanvasToImage();

    await triggerActiveViewRender();
  }

  async function loadSampleSession(sampleId) {
    setBusy(true, "Estimating depth...");
    try {
      const res = await fetch("/api/session/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: sampleId }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const payload = await res.json();
      await hydrateSession(payload, sampleId);
    } catch (err) {
      el.telStatus.textContent = "Failed to load sample";
    } finally {
      setBusy(false);
    }
  }

  async function uploadImageFile(file) {
    if (!file) return;
    setBusy(true, "Estimating depth...");
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/session/upload", {
        method: "POST",
        body: form,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const payload = await res.json();
      await hydrateSession(payload, null);
    } catch (err) {
      el.telStatus.textContent = "Upload failed";
    } finally {
      setBusy(false);
    }
  }

  function buildCommonPayload(useClickCoords) {
    const body = {
      session_id: state.sessionId,
      focus_depth: state.focusDepth,
      aperture: state.aperture,
      max_blur_radius: state.maxBlurRadius,
      focal_range: state.focalRange,
      bokeh_shape: state.bokehShape,
      num_layers: state.numLayers,
      highlight_boost: state.highlightBoost,
      use_guided_refinement: state.useGuidedRefinement,
      subject_lock: state.subjectLock,
    };
    if ((useClickCoords || state.subjectLock) && state.focusPoint) {
      body.focus_x = state.focusPoint.x;
      body.focus_y = state.focusPoint.y;
    }
    return body;
  }

  async function requestRefocus(useClickCoords = false) {
    if (!state.sessionId) return;
    if (state.refocusAbort) state.refocusAbort.abort();
    state.refocusAbort = new AbortController();
    const seq = ++state.refocusSeq;

    setBusy(true, useClickCoords && state.subjectLock ? "Locking subject & refocusing..." : "Refocusing...");
    try {
      const body = buildCommonPayload(useClickCoords);
      body.method = state.method;

      const res = await fetch("/api/refocus", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: state.refocusAbort.signal,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (seq !== state.refocusSeq) return;

      state.focusDepth = Number(data.resolved_focus_depth);
      state.lockedSubject = data.subject_locked ? data.locked_subject : null;
      state.refocusedDataUrl = data.image_b64;

      const loaders = [
        loadImageFromSrc(data.image_b64),
        loadImageFromSrc(data.coc_b64),
        data.subject_mask_b64 ? loadImageFromSrc(data.subject_mask_b64) : Promise.resolve(null),
      ];
      const [refocusedImg, cocImg, subjectMaskImg] = await Promise.all(loaders);
      if (seq !== state.refocusSeq) return;
      state.images.refocused = refocusedImg;
      state.images.coc = cocImg;
      state.images.subjectMask = subjectMaskImg;

      el.telRenderMs.textContent = `${data.render_ms} ms`;
      syncSlidersFromState();
      renderCanvas();

      // If Split mode compares against Uniform Blur, keep Uniform Blur fresh too
      if (state.viewMode === "split" && state.splitLeftSource === "uniform") {
        requestUniformReference();
      }
    } catch (err) {
      if (err.name !== "AbortError" && seq === state.refocusSeq) {
        el.telStatus.textContent = "Render error";
      }
    } finally {
      setBusy(false);
    }
  }

  async function requestUniformReference() {
    if (!state.sessionId) return;
    if (state.uniformAbort) state.uniformAbort.abort();
    state.uniformAbort = new AbortController();
    const seq = ++state.uniformSeq;
    try {
      const body = buildCommonPayload(false);
      body.method = "uniform";
      const res = await fetch("/api/refocus", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: state.uniformAbort.signal,
      });
      if (!res.ok) return;
      const data = await res.json();
      const uniformImg = await loadImageFromSrc(data.image_b64);
      if (seq !== state.uniformSeq) return;
      state.images.uniform = uniformImg;
      renderCanvas();
    } catch (err) {
      // Ignore abort errors
    }
  }

  async function requestCompareAll() {
    if (!state.sessionId) return;
    if (state.compareAbort) state.compareAbort.abort();
    state.compareAbort = new AbortController();
    const seq = ++state.compareSeq;

    setBusy(true, "Rendering 4 methods...");
    try {
      const body = buildCommonPayload(false);
      body.methods = ["uniform", "naive_depth", "occlusion_layered", "gather_bokeh"];

      const res = await fetch("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: state.compareAbort.signal,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (seq !== state.compareSeq) return;

      state.compareCache = data;
      el.telRenderMs.textContent = `${data.total_render_ms} ms (4×)`;

      for (const method of body.methods) {
        const entry = data.results[method];
        if (!entry) continue;
        const imgEl = document.getElementById(`cmp-img-${method}`);
        const msEl = document.getElementById(`cmp-ms-${method}`);
        if (imgEl) imgEl.src = entry.image_b64;
        if (msEl) msEl.textContent = `${entry.render_ms} ms`;
      }
    } catch (err) {
      if (err.name !== "AbortError" && seq === state.compareSeq) {
        el.telStatus.textContent = "Comparison error";
      }
    } finally {
      setBusy(false);
    }
  }

  function triggerActiveViewRender(useClickCoords = false) {
    if (state.viewMode === "compare") {
      return requestCompareAll();
    }
    return requestRefocus(useClickCoords);
  }

  function scheduleDebouncedRender(delayMs = 95) {
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => {
      triggerActiveViewRender(false);
    }, delayMs);
  }

  // View Mode Switching
  function setViewMode(mode) {
    state.viewMode = mode;
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === mode);
    });

    const isCompare = mode === "compare";
    el.canvasStage.classList.toggle("hidden", isCompare);
    el.compareGrid.classList.toggle("hidden", !isCompare);
    el.splitControls.classList.toggle("hidden", mode !== "split");
    el.mapControls.classList.toggle("hidden", mode !== "maps");
    el.mapLegend.classList.toggle("hidden", mode !== "maps");

    if (mode === "maps") {
      updateMapLegend();
    }
    if (mode === "split" && state.splitLeftSource === "uniform" && !state.images.uniform) {
      requestUniformReference();
    }
    if (mode === "compare") {
      requestCompareAll();
    } else {
      renderCanvas();
    }
  }

  function updateMapLegend() {
    if (state.activeMap === "coc") {
      el.legendLeft.textContent = "Far BG (-CoC)";
      el.legendRight.textContent = "Near FG (+CoC)";
      el.legendBar.className = "legend-bar coc";
    } else if (state.activeMap === "subject") {
      el.legendLeft.textContent = "Background";
      el.legendRight.textContent = "Locked Subject";
      el.legendBar.className = "legend-bar coc";
    } else {
      el.legendLeft.textContent = "Far (0.0)";
      el.legendRight.textContent = "Near (1.0)";
      el.legendBar.className = "legend-bar inferno";
    }
  }

  // Event Wiring
  function bindEvents() {
    // View mode buttons
    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => setViewMode(btn.dataset.view));
    });

    // Split left source buttons
    document.querySelectorAll("[data-split-left]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.splitLeftSource = btn.dataset.splitLeft;
        document.querySelectorAll("[data-split-left]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        if (state.splitLeftSource === "uniform" && !state.images.uniform) {
          requestUniformReference();
        }
        renderCanvas();
      });
    });

    // Optical map sub-buttons
    document.querySelectorAll("[data-map]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.activeMap = btn.dataset.map;
        document.querySelectorAll("[data-map]").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        updateMapLegend();
        renderCanvas();
      });
    });

    // Click a 2x2 compare card to inspect it in Single view
    document.querySelectorAll(".compare-card").forEach((card) => {
      card.addEventListener("click", () => {
        const chosen = card.dataset.method;
        if (chosen) {
          state.method = chosen;
          el.selectMethod.value = chosen;
          setViewMode("single");
          requestRefocus(false);
        }
      });
    });

    // Loupe toggle
    el.loupeToggle.addEventListener("click", () => {
      state.loupeEnabled = !state.loupeEnabled;
      el.loupeToggle.classList.toggle("active", state.loupeEnabled);
      renderCanvas();
    });

    window.addEventListener("keydown", (evt) => {
      if (evt.key.toLowerCase() === "l" && document.activeElement.tagName !== "INPUT") {
        state.loupeEnabled = !state.loupeEnabled;
        el.loupeToggle.classList.toggle("active", state.loupeEnabled);
        renderCanvas();
      }
    });

    // Canvas mouse interactions: Click-to-Focus, Split Drag, Loupe Hover
    el.canvas.addEventListener("pointerdown", (evt) => {
      if (!state.sessionId) return;
      const pt = clientToImageCoords(evt);

      if (state.viewMode === "split") {
        const splitX = state.width * state.splitRatio;
        if (Math.abs(pt.x - splitX) <= Math.max(18, state.width * 0.035)) {
          state.draggingSplit = true;
          el.canvas.setPointerCapture(evt.pointerId);
          return;
        }
      }

      if (state.viewMode === "single" || state.viewMode === "split") {
        state.focusPoint = { x: pt.x, y: pt.y };
        state.reticlePulseUntil = performance.now() + 550;
        updateFocusReadout();
        renderCanvas();
        requestRefocus(true);
      }
    });

    el.canvas.addEventListener("pointermove", (evt) => {
      if (!state.sessionId) return;
      const pt = clientToImageCoords(evt);
      state.pointerImg = { x: pt.x, y: pt.y };

      if (state.draggingSplit && state.viewMode === "split") {
        state.splitRatio = Math.max(0.03, Math.min(0.97, pt.normX));
        renderCanvas();
        return;
      }

      if (state.viewMode === "split") {
        const splitX = state.width * state.splitRatio;
        el.canvas.style.cursor =
          Math.abs(pt.x - splitX) <= Math.max(18, state.width * 0.035)
            ? "ew-resize"
            : "crosshair";
      } else {
        el.canvas.style.cursor = state.loupeEnabled ? "none" : "crosshair";
      }

      if (state.loupeEnabled) {
        renderCanvas();
      }
    });

    el.canvas.addEventListener("pointerup", () => {
      state.draggingSplit = false;
    });

    el.canvas.addEventListener("pointerleave", () => {
      state.draggingSplit = false;
      state.pointerImg = null;
      if (state.loupeEnabled) renderCanvas();
    });

    // Sliders (debounced)
    el.sliderFocusDepth.addEventListener("input", () => {
      state.focusDepth = Number(el.sliderFocusDepth.value);
      state.focusPoint = null;
      state.lockedSubject = null;
      el.valFocusDepth.textContent = state.focusDepth.toFixed(2);
      updateFocusReadout();
      renderCanvas();
      scheduleDebouncedRender();
    });

    el.sliderFocalRange.addEventListener("input", () => {
      state.focalRange = Number(el.sliderFocalRange.value);
      el.valFocalRange.textContent = state.focalRange.toFixed(3);
      scheduleDebouncedRender();
    });

    el.sliderFStop.addEventListener("input", () => {
      state.fStop = sliderToFStop(el.sliderFStop.value);
      state.aperture = fStopToApertureGain(state.fStop);
      el.valAperture.textContent = `f/${state.fStop}`;
      el.apertureBadge.textContent = `f/${state.fStop}`;
      scheduleDebouncedRender();
    });

    el.sliderMaxBlur.addEventListener("input", () => {
      state.maxBlurRadius = Number(el.sliderMaxBlur.value);
      el.valMaxBlur.textContent = `${state.maxBlurRadius} px`;
      scheduleDebouncedRender();
    });

    el.sliderHighlight.addEventListener("input", () => {
      state.highlightBoost = Number(el.sliderHighlight.value);
      el.valHighlight.textContent = state.highlightBoost.toFixed(1);
      scheduleDebouncedRender();
    });

    el.sliderLayers.addEventListener("input", () => {
      state.numLayers = Number(el.sliderLayers.value);
      el.valLayers.textContent = String(state.numLayers);
      scheduleDebouncedRender();
    });

    // Presets
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.preset;
        const val = state.focusPresets?.[key];
        if (typeof val === "number") {
          state.focusDepth = val;
          state.focusPoint = null;
          state.lockedSubject = null;
          syncSlidersFromState();
          renderCanvas();
          triggerActiveViewRender(false);
        }
      });
    });

    // Bokeh shape buttons
    document.querySelectorAll("#shapeControl .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.bokehShape = btn.dataset.shape;
        document.querySelectorAll("#shapeControl .seg-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        triggerActiveViewRender(false);
      });
    });

    // Renderer method select
    el.selectMethod.addEventListener("change", () => {
      state.method = el.selectMethod.value;
      triggerActiveViewRender(false);
    });

    // Depth Model switcher (Depth Anything V2 Base vs Small)
    if (el.selectDepthModel) {
      el.selectDepthModel.addEventListener("change", async () => {
        const modelKey = el.selectDepthModel.value;
        setBusy(true, `Switching depth model (${modelKey})...`);
        try {
          const res = await fetch("/api/model", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_key: modelKey, session_id: state.sessionId }),
          });
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const data = await res.json();
          el.telModel.textContent = data.model_name || modelKey;
          if (data.depth_ms !== undefined) el.telDepthMs.textContent = `${data.depth_ms} ms`;
          if (data.raw_depth_b64 && data.refined_depth_b64) {
            const [rawImg, refImg] = await Promise.all([
              loadImageFromSrc(data.raw_depth_b64),
              loadImageFromSrc(data.refined_depth_b64),
            ]);
            state.images.rawDepth = rawImg;
            state.images.refinedDepth = refImg;
          }
          await triggerActiveViewRender(Boolean(state.focusPoint));
        } catch (err) {
          el.telStatus.textContent = "Model switch failed";
        } finally {
          setBusy(false);
        }
      });
    }

    // RGB-Guided Refinement toggle
    el.toggleGuided.addEventListener("change", () => {
      state.useGuidedRefinement = el.toggleGuided.checked;
      triggerActiveViewRender(false);
    });

    // AI Subject Lock toggle
    if (el.toggleSubjectLock) {
      el.toggleSubjectLock.addEventListener("change", () => {
        state.subjectLock = el.toggleSubjectLock.checked;
        if (!state.subjectLock) state.lockedSubject = null;
        updateFocusReadout();
        triggerActiveViewRender(Boolean(state.focusPoint));
      });
    }

    // File Upload & Drag-and-Drop
    el.fileInput.addEventListener("change", () => {
      if (el.fileInput.files && el.fileInput.files[0]) {
        uploadImageFile(el.fileInput.files[0]);
        el.fileInput.value = "";
      }
    });

    ["dragenter", "dragover"].forEach((evtName) => {
      el.dropZone.addEventListener(evtName, (evt) => {
        evt.preventDefault();
        el.dropZone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((evtName) => {
      el.dropZone.addEventListener(evtName, (evt) => {
        evt.preventDefault();
        el.dropZone.classList.remove("drag-over");
      });
    });
    el.dropZone.addEventListener("drop", (evt) => {
      const file = evt.dataTransfer?.files?.[0];
      if (file) uploadImageFile(file);
    });

    // Export Refocused PNG
    el.downloadBtn.addEventListener("click", () => {
      if (!state.refocusedDataUrl) return;
      const cleanName = state.sourceName.replace(/[^a-zA-Z0-9_-]+/g, "_");
      const link = document.createElement("a");
      link.href = state.refocusedDataUrl;
      link.download = `${cleanName}_${state.method}_d${state.focusDepth.toFixed(2)}.png`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    });
  }

  // Initialize Studio
  state.fStop = sliderToFStop(el.sliderFStop.value);
  state.aperture = fStopToApertureGain(state.fStop);
  syncSlidersFromState();
  bindEvents();
  initHealthAndSamples();
})();
