/* EcoBin frontend controller: plain ES6 JavaScript, no build step or CDN calls. */
(() => {
  "use strict";

  const BIN_KEYS = ["paper_bin", "containers_bin", "general_waste"];
  const LIVE_POLL_MS = 330; // ~3 FPS

  const state = {
    config: {
      classes: ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
      bins: {
        paper_bin: ["paper", "cardboard"],
        containers_bin: ["plastic", "metal", "glass"],
        general_waste: ["trash"],
      },
      bin_labels: {
        paper_bin: "Paper & Cardboard Bin",
        containers_bin: "Containers Bin (Plastic, Metal, Glass)",
        general_waste: "General Waste Bin",
      },
      default_threshold: 0.6,
      max_entropy_ratio: 0.85,
      live_smoothing: { window_size_n: 5, stability_frames_m: 3 },
    },
    stats: { total: 0, accept: 0, refuse: 0, uncertain: 0 },
    stream: null,
    pollTimer: null,
    inFlight: false,
    probBuffer: [],
    recentDecisionKeys: [],
    stableDecision: null,
    lastCountedKey: null,
    uploadRows: [],
    hwConnected: false,
    lastHwStateKey: null,
  };

  const el = (id) => document.getElementById(id);

  function showGlobalAlert(msg) {
    const box = el("global-alert");
    if (!msg) {
      box.classList.add("hidden");
      box.textContent = "";
      return;
    }
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  function showCameraStatus(msg, isHidden = false) {
    const box = el("camera-status");
    if (isHidden || !msg) {
      box.classList.add("hidden");
      box.textContent = "";
      return;
    }
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  function updateStats(decision) {
    state.stats.total += 1;
    if (decision === "ACCEPT") state.stats.accept += 1;
    else if (decision === "REFUSE") state.stats.refuse += 1;
    else state.stats.uncertain += 1;
    renderStats();
  }

  function renderStats() {
    el("stat-total").textContent = String(state.stats.total);
    el("stat-accept").textContent = String(state.stats.accept);
    el("stat-refuse").textContent = String(state.stats.refuse);
    el("stat-uncertain").textContent = String(state.stats.uncertain);
  }

  function initProbBars() {
    const wrap = el("live-prob-bars");
    wrap.innerHTML = "";
    for (const cls of state.config.classes) {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span>${cls}</span>
        <div class="prob-track"><div class="prob-fill" id="bar-${cls}"></div></div>
        <span id="pct-${cls}">0%</span>
      `;
      wrap.appendChild(row);
    }
  }

  function renderProbBars(probsMap) {
    for (const cls of state.config.classes) {
      const val = Number(probsMap[cls] || 0);
      const pct = Math.round(val * 100);
      const bar = el(`bar-${cls}`);
      const txt = el(`pct-${cls}`);
      if (bar) bar.style.width = `${pct}%`;
      if (txt) txt.textContent = `${pct}%`;
    }
  }

  function classToBin(cls) {
    for (const [binName, members] of Object.entries(state.config.bins)) {
      if (members.includes(cls)) return binName;
    }
    return null;
  }

  function normalizedEntropy(probsArr) {
    const k = probsArr.length;
    if (k <= 1) return 0;
    let sum = 0;
    for (const v of probsArr) sum += Math.max(v, 1e-12);
    let h = 0;
    for (const v of probsArr) {
      const p = Math.max(v, 1e-12) / sum;
      h -= p * Math.log(p);
    }
    return h / Math.log(k);
  }

  function evaluateSmoothedProbs(probsMap, threshold, selectedBin) {
    const classes = state.config.classes;
    const arr = classes.map((c) => Number(probsMap[c] || 0));
    let topIdx = 0;
    for (let i = 1; i < arr.length; i++) {
      if (arr[i] > arr[topIdx]) topIdx = i;
    }
    const topClass = classes[topIdx];
    const confidence = arr[topIdx];
    const entropyRatio = normalizedEntropy(arr);
    const maxEnt = Number(state.config.max_entropy_ratio || 0.85);

    if (confidence < threshold || entropyRatio > maxEnt) {
      return {
        top_class: topClass,
        confidence,
        entropy_ratio: entropyRatio,
        correct_bin: null,
        correct_bin_label: "Uncertain",
        decision: "UNCERTAIN",
        lid_open: false,
        message:
          entropyRatio > maxEnt
            ? "Unclear or empty scene — hold the waste item closer."
            : `Confidence ${(confidence * 100).toFixed(0)}% < ${(threshold * 100).toFixed(0)}% threshold — hold closer / try again.`,
        probabilities: probsMap,
      };
    }

    const correctBin = classToBin(topClass);
    const correctLabel = state.config.bin_labels[correctBin] || correctBin;
    if (!selectedBin || selectedBin === "sort") {
      return {
        top_class: topClass,
        confidence,
        entropy_ratio: entropyRatio,
        correct_bin: correctBin,
        correct_bin_label: correctLabel,
        decision: "ACCEPT",
        lid_open: true,
        message: `Open ${correctLabel} for ${topClass} (${(confidence * 100).toFixed(0)}%).`,
        probabilities: probsMap,
      };
    }

    const selectedLabel = state.config.bin_labels[selectedBin] || selectedBin;
    if (correctBin === selectedBin) {
      return {
        top_class: topClass,
        confidence,
        entropy_ratio: entropyRatio,
        correct_bin: correctBin,
        correct_bin_label: correctLabel,
        decision: "ACCEPT",
        lid_open: true,
        message: `ACCEPTED by ${selectedLabel}: ${topClass} belongs here.`,
        probabilities: probsMap,
      };
    }
    return {
      top_class: topClass,
      confidence,
      entropy_ratio: entropyRatio,
      correct_bin: correctBin,
      correct_bin_label: correctLabel,
      decision: "REFUSE",
      lid_open: false,
      message: `REFUSED by ${selectedLabel}: ${topClass} belongs in ${correctLabel}!`,
      probabilities: probsMap,
    };
  }

  function resetSmoother() {
    state.probBuffer = [];
    state.recentDecisionKeys = [];
    state.stableDecision = null;
    state.lastCountedKey = null;
  }

  function pushLiveFrame(rawProbsMap, latencyMs) {
    const nFrames = Number(el("smooth-n-input").value);
    const mStable = Number(el("stable-m-input").value);
    const threshold = Number(el("threshold-slider").value);
    const selectedBin = el("bin-mode-select").value;

    state.probBuffer.push(rawProbsMap);
    while (state.probBuffer.length > nFrames) state.probBuffer.shift();

    const avgProbs = {};
    for (const cls of state.config.classes) {
      let total = 0;
      for (const frame of state.probBuffer) total += Number(frame[cls] || 0);
      avgProbs[cls] = total / state.probBuffer.length;
    }

    const candidate = evaluateSmoothedProbs(avgProbs, threshold, selectedBin);
    const key = `${candidate.decision}:${candidate.correct_bin || "none"}`;
    state.recentDecisionKeys.push(key);
    while (state.recentDecisionKeys.length > mStable) state.recentDecisionKeys.shift();

    const isSteady =
      state.recentDecisionKeys.length === mStable &&
      state.recentDecisionKeys.every((k) => k === key);

    let shown;
    if (isSteady) {
      state.stableDecision = candidate;
      shown = candidate;
      const announceKey = `${candidate.decision}:${candidate.top_class}:${candidate.correct_bin}`;
      if (state.lastCountedKey !== announceKey && candidate.decision !== "UNCERTAIN") {
        updateStats(candidate.decision);
        state.lastCountedKey = announceKey;
      }
      notifyHardware(candidate);
    } else if (state.stableDecision) {
      shown = { ...state.stableDecision, probabilities: avgProbs };
    } else {
      shown = {
        ...candidate,
        decision: "UNCERTAIN",
        lid_open: false,
        correct_bin: null,
        message: `Stabilizing (${state.recentDecisionKeys.length}/${mStable} frames)...`,
      };
    }

    renderLiveUI(shown, latencyMs, selectedBin);
  }

  function renderLiveUI(res, latencyMs, selectedBin) {
    renderProbBars(res.probabilities);
    el("overlay-label").textContent = `${res.top_class} (${res.decision})`;
    el("overlay-conf").textContent = `${(res.confidence * 100).toFixed(0)}%`;

    const card = el("live-result-card");
    card.classList.remove("state-neutral", "state-accept", "state-refuse", "state-uncertain");

    if (res.decision === "ACCEPT") {
      card.classList.add("state-accept");
      el("live-decision-badge").textContent = "ACCEPTED — LID OPEN";
      el("live-decision-title").textContent = res.correct_bin_label;
    } else if (res.decision === "REFUSE") {
      card.classList.add("state-refuse");
      el("live-decision-badge").textContent = "REFUSED — WRONG BIN";
      el("live-decision-title").textContent = `Use ${res.correct_bin_label}`;
    } else {
      card.classList.add("state-uncertain");
      el("live-decision-badge").textContent = "UNCERTAIN — LID SHUT";
      el("live-decision-title").textContent = "Hold item closer / try again";
    }

    el("live-decision-msg").textContent = res.message;
    el("live-top-class").textContent = res.top_class;
    el("live-confidence").textContent = `${(res.confidence * 100).toFixed(1)}%`;
    el("live-latency").textContent = `${latencyMs.toFixed(1)} ms`;

    updateBinSimulator(res, selectedBin);
  }

  function updateBinSimulator(res, selectedBin) {
    const modeText =
      selectedBin === "sort"
        ? "Mode: Sort for me"
        : `Standing at: ${state.config.bin_labels[selectedBin] || selectedBin}`;
    el("sim-mode-caption").textContent = modeText;

    for (const binKey of BIN_KEYS) {
      const unit = el(`sim-${binKey}`);
      const pill = el(`state-${binKey}`);
      unit.classList.remove("is-open", "is-refused", "is-target");

      if (selectedBin !== "sort" && selectedBin === binKey) {
        unit.classList.add("is-target");
      }

      if (res.decision === "ACCEPT" && res.correct_bin === binKey) {
        unit.classList.add("is-open");
        pill.textContent = "OPEN (ACCEPTED)";
      } else if (res.decision === "REFUSE" && selectedBin === binKey) {
        unit.classList.add("is-refused");
        pill.textContent = "REFUSED";
      } else if (res.decision === "REFUSE" && res.correct_bin === binKey) {
        unit.classList.add("is-target");
        pill.textContent = "USE THIS BIN";
      } else {
        pill.textContent = "CLOSED";
      }
    }
  }

  async function refreshCameraDevices() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === "videoinput");
      const sel = el("camera-select");
      const current = sel.value;
      sel.innerHTML = "";
      if (cams.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No camera found";
        sel.appendChild(opt);
        return;
      }
      cams.forEach((cam, idx) => {
        const opt = document.createElement("option");
        opt.value = cam.deviceId;
        opt.textContent = cam.label || `Camera ${idx + 1}`;
        sel.appendChild(opt);
      });
      if (current && cams.some((c) => c.deviceId === current)) sel.value = current;
    } catch (_) {
      // Ignore enumerate failure before permissions are granted.
    }
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCameraStatus("Webcam API (getUserMedia) is unavailable in this browser context.");
      return;
    }
    stopCamera();
    showCameraStatus("", true);
    resetSmoother();

    const deviceId = el("camera-select").value;
    const constraints = {
      video: deviceId ? { deviceId: { exact: deviceId } } : { facingMode: "environment" },
      audio: false,
    };

    try {
      state.stream = await navigator.mediaDevices.getUserMedia(constraints);
      const video = el("webcam-video");
      video.srcObject = state.stream;
      await video.play();
      await refreshCameraDevices();

      el("btn-start-cam").disabled = true;
      el("btn-stop-cam").disabled = false;
      el("overlay-label").textContent = "Scanning...";
      state.pollTimer = setInterval(captureAndPredictFrame, LIVE_POLL_MS);
    } catch (err) {
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        showCameraStatus("Camera permission denied. Allow camera access in browser settings or use the Upload tab.");
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        showCameraStatus("No webcam detected on this laptop. Use the Upload tab to test photos.");
      } else {
        showCameraStatus(`Could not start camera: ${err.message}`);
      }
    }
  }

  function stopCamera() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    const video = el("webcam-video");
    video.srcObject = null;
    el("btn-start-cam").disabled = false;
    el("btn-stop-cam").disabled = true;
    el("overlay-label").textContent = "Camera stopped";
    el("overlay-conf").textContent = "—";
  }

  async function captureAndPredictFrame() {
    if (state.inFlight || !state.stream) return;
    const video = el("webcam-video");
    if (video.readyState < 2 || video.videoWidth === 0) return;

    state.inFlight = true;
    try {
      const canvas = el("capture-canvas");
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
      if (!blob) return;

      const form = new FormData();
      form.append("file", blob, "frame.jpg");
      form.append("threshold", el("threshold-slider").value);
      form.append("selected_bin", el("bin-mode-select").value);

      const resp = await fetch("/api/predict", { method: "POST", body: form });
      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        showCameraStatus(errData.detail || `Server error (${resp.status}).`);
        return;
      }
      const data = await resp.json();
      showCameraStatus("", true);
      pushLiveFrame(data.probabilities, data.inference_ms || 0);
    } catch (err) {
      showCameraStatus(`Connection error while sending frame: ${err.message}`);
    } finally {
      state.inFlight = false;
    }
  }

  // --- UPLOAD TAB ---
  async function handleFilesUpload(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    const status = el("upload-status");
    status.textContent = `Classifying ${files.length} image(s)...`;
    status.classList.remove("hidden");

    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    form.append("threshold", el("threshold-slider").value);
    form.append("selected_bin", el("bin-mode-select").value);

    try {
      const resp = await fetch("/api/predict_batch", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) {
        status.textContent = data.detail || `Upload failed (${resp.status}).`;
        return;
      }

      status.textContent = `Classified ${data.summary.total} image(s) in ${data.total_inference_ms} ms total.`;
      const grid = el("upload-grid");

      data.items.forEach((item, idx) => {
        updateStats(item.decision);
        if (idx === data.items.length - 1) notifyHardware(item, true);
        const fileObj = files[idx];
        const previewUrl = URL.createObjectURL(fileObj);
        state.uploadRows.push({
          filename: item.filename || fileObj.name,
          top_class: item.top_class,
          confidence: item.confidence,
          correct_bin: item.correct_bin_label,
          decision: item.decision,
          inference_ms: item.inference_ms,
        });

        const card = document.createElement("article");
        card.className = "thumb-card";
        card.innerHTML = `
          <img src="${previewUrl}" alt="${item.filename || fileObj.name}">
          <div class="thumb-body">
            <div class="thumb-name" title="${item.filename || fileObj.name}">${item.filename || fileObj.name}</div>
            <div>Class: <strong>${item.top_class}</strong> (${(item.confidence * 100).toFixed(1)}%)</div>
            <div>Bin: <strong>${item.correct_bin_label}</strong></div>
            <div>Latency: ${item.inference_ms} ms</div>
            <span class="decision-tag decision-${item.decision}">${item.decision}</span>
          </div>
        `;
        grid.prepend(card);
      });

      el("btn-export-csv").disabled = state.uploadRows.length === 0;
      el("btn-clear-uploads").disabled = state.uploadRows.length === 0;
    } catch (err) {
      status.textContent = `Server error during upload: ${err.message}`;
    }
  }

  function downloadUploadCsv() {
    if (state.uploadRows.length === 0) return;
    const header = ["filename", "top_class", "confidence", "correct_bin", "decision", "inference_ms"];
    const lines = [header.join(",")];
    for (const r of state.uploadRows) {
      const row = [
        `"${String(r.filename).replace(/"/g, '""')}"`,
        r.top_class,
        r.confidence.toFixed(4),
        `"${r.correct_bin}"`,
        r.decision,
        r.inference_ms,
      ];
      lines.push(row.join(","));
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "ecobin_upload_results.csv";
    a.click();
    URL.revokeObjectURL(url);
  }

  // --- RESULTS TAB ---
  async function loadResultsTab() {
    const loading = el("results-loading");
    const content = el("results-content");
    try {
      const resp = await fetch("/api/results");
      if (!resp.ok) {
        loading.textContent = "Evaluation results not found yet. Run ml/evaluate.py to generate reports/results.json.";
        return;
      }
      const data = await resp.json();
      loading.classList.add("hidden");
      content.classList.remove("hidden");

      el("results-subtitle").textContent =
        `Selected int8 model: ${data.selected_model} | Tuned threshold: ${data.tuned_threshold} | TrashNet total: ${data.dataset.total_images} images`;
      el("budget-pill").textContent =
        `Budget: <= ${data.hardware_budget.max_model_size_kb} KB, <= ${data.hardware_budget.max_peak_activation_kb} KB RAM, int8`;

      const tbody = document.querySelector("#comparison-table tbody");
      tbody.innerHTML = "";
      for (const c of data.candidates) {
        const tm = c.test_metrics;
        const tr = document.createElement("tr");
        if (c.name === data.selected_model) tr.className = "selected-row";
        tr.innerHTML = `
          <td>${c.name}${c.name === data.selected_model ? " (Selected)" : ""}</td>
          <td>${c.int8_size_kb} KB</td>
          <td>${c.parameters.toLocaleString()}</td>
          <td>${c.macs.toLocaleString()}</td>
          <td>${c.estimated_peak_activation_kb} KB</td>
          <td>${(tm.accuracy * 100).toFixed(1)}%</td>
          <td>${(tm.macro_f1 * 100).toFixed(1)}%</td>
          <td>${(tm.raw_bin_accuracy * 100).toFixed(1)}%</td>
          <td>${(tm.thresholded.false_accept_rate * 100).toFixed(1)}%</td>
          <td>${(c.float_vs_int8_agreement * 100).toFixed(1)}%</td>
          <td>${c.laptop_latency.mean_ms} ms</td>
          <td>${c.budget_check.meets_all ? "PASS" : "OVER"}</td>
        `;
        tbody.appendChild(tr);
      }

      el("img-confusion").src = data.figures.confusion_matrix;
      el("img-threshold").src = data.figures.threshold_sweep;

      const ownBody = el("own-photos-body");
      if (data.own_photos.status === "evaluated" && data.own_photos.selected_model_metrics) {
        const om = data.own_photos.selected_model_metrics;
        ownBody.innerHTML = `
          <p>Evaluated on <strong>${data.own_photos.total_images}</strong> real-world user photos:</p>
          <ul>
            <li>Accuracy: <strong>${(om.accuracy * 100).toFixed(1)}%</strong></li>
            <li>Macro-F1: <strong>${(om.macro_f1 * 100).toFixed(1)}%</strong></li>
            <li>Bin-level accuracy (raw): <strong>${(om.raw_bin_accuracy * 100).toFixed(1)}%</strong></li>
            <li>False-accept rate @ ${om.threshold_used}: <strong>${(om.thresholded.false_accept_rate * 100).toFixed(1)}%</strong></li>
          </ul>
        `;
      } else {
        ownBody.innerHTML = `<p>${data.own_photos.note}</p>`;
      }
    } catch (err) {
      loading.textContent = `Could not load /api/results: ${err.message}`;
    }
  }

  function setupTabs() {
    const buttons = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");
    buttons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        buttons.forEach((b) => {
          const active = b.dataset.tab === target;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        panels.forEach((p) => {
          const active = p.id === `panel-${target}`;
          p.classList.toggle("active", active);
          p.hidden = !active;
        });
        if (target === "results") loadResultsTab();
      });
    });
  }

  async function init() {
    setupTabs();
    initProbBars();
    renderStats();

    try {
      const [healthResp, cfgResp] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/config"),
      ]);
      if (cfgResp.ok) {
        state.config = await cfgResp.json();
        initProbBars();
        if (Array.isArray(state.config.input_size) && state.config.input_size.length >= 2) {
          const [h, w] = state.config.input_size;
          const canvas = el("capture-canvas");
          if (canvas) {
            canvas.height = h;
            canvas.width = w;
          }
          const sizeLabel = el("capture-size-label");
          if (sizeLabel) sizeLabel.innerHTML = `${w}&times;${h}`;
        }
        const defT = Number(state.config.default_threshold || 0.6).toFixed(2);
        el("threshold-slider").value = defT;
        el("threshold-value").textContent = defT;
        if (state.config.live_smoothing) {
          el("smooth-n-input").value = state.config.live_smoothing.window_size_n || 5;
          el("smooth-n-value").textContent = el("smooth-n-input").value;
          el("stable-m-input").value = state.config.live_smoothing.stability_frames_m || 3;
          el("stable-m-value").textContent = el("stable-m-input").value;
        }
      }
      if (healthResp.ok) {
        const h = await healthResp.json();
        if (!h.model_loaded) showGlobalAlert(h.error || "TFLite model not loaded.");
      } else {
        showGlobalAlert("Backend health check failed.");
      }
    } catch (err) {
      showGlobalAlert(`Cannot reach EcoBin backend: ${err.message}`);
    }

    el("threshold-slider").addEventListener("input", (e) => {
      el("threshold-value").textContent = Number(e.target.value).toFixed(2);
      resetSmoother();
    });
    el("smooth-n-input").addEventListener("input", (e) => {
      el("smooth-n-value").textContent = e.target.value;
      resetSmoother();
    });
    el("stable-m-input").addEventListener("input", (e) => {
      el("stable-m-value").textContent = e.target.value;
      resetSmoother();
    });
    el("bin-mode-select").addEventListener("change", () => {
      resetSmoother();
      updateBinSimulator({ decision: "UNCERTAIN", correct_bin: null }, el("bin-mode-select").value);
    });

    el("btn-reset-stats").addEventListener("click", () => {
      state.stats = { total: 0, accept: 0, refuse: 0, uncertain: 0 };
      renderStats();
    });

    el("btn-start-cam").addEventListener("click", startCamera);
    el("btn-stop-cam").addEventListener("click", stopCamera);
    refreshCameraDevices();

    const dropzone = el("dropzone");
    const fileInput = el("file-input");
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
      handleFilesUpload(e.dataTransfer.files);
    });
    fileInput.addEventListener("change", (e) => handleFilesUpload(e.target.files));

    el("btn-export-csv").addEventListener("click", downloadUploadCsv);
    el("btn-clear-uploads").addEventListener("click", () => {
      state.uploadRows = [];
      el("upload-grid").innerHTML = "";
      el("upload-status").classList.add("hidden");
      el("btn-export-csv").disabled = true;
      el("btn-clear-uploads").disabled = true;
    });

    loadResultsTab();
    initHardwareBridge();
  }

  function renderHardwareStatus(hw) {
    state.hwConnected = Boolean(hw && hw.connected);
    const pill = el("hw-status-pill");
    const sel = el("hw-port-select");
    const btnConn = el("btn-hw-connect");
    const btnDisc = el("btn-hw-disconnect");

    if (sel && hw && Array.isArray(hw.available_ports)) {
      const prev = sel.value;
      sel.innerHTML = '<option value="">Auto-detect CH9102</option>';
      for (const p of hw.available_ports) {
        const opt = document.createElement("option");
        opt.value = p.device;
        opt.textContent = p.description ? `${p.device} — ${p.description}` : p.device;
        sel.appendChild(opt);
      }
      if (hw.port && hw.available_ports.some((p) => p.device === hw.port)) {
        sel.value = hw.port;
      } else if (prev && hw.available_ports.some((p) => p.device === prev)) {
        sel.value = prev;
      }
    }

    if (pill) {
      pill.classList.remove("hw-connected", "hw-disconnected");
      if (state.hwConnected) {
        pill.classList.add("hw-connected");
        pill.textContent = `ESP32: ${hw.port} Connected`;
      } else {
        pill.classList.add("hw-disconnected");
        pill.textContent = hw && hw.error ? `ESP32: ${hw.error}` : "ESP32: Not connected";
      }
    }
    if (btnConn) btnConn.disabled = state.hwConnected;
    if (btnDisc) btnDisc.disabled = !state.hwConnected;

    if (hw && hw.esp32_bin_mode) {
      const modeSel = el("bin-mode-select");
      if (modeSel && modeSel.value !== hw.esp32_bin_mode) {
        modeSel.value = hw.esp32_bin_mode;
        resetSmoother();
        updateBinSimulator({ decision: "UNCERTAIN", correct_bin: null }, modeSel.value);
      }
    }
  }

  async function initHardwareBridge() {
    el("btn-hw-connect").addEventListener("click", async () => {
      const form = new FormData();
      const port = el("hw-port-select").value;
      if (port) form.append("port", port);
      const resp = await fetch("/api/hardware/connect", { method: "POST", body: form });
      if (resp.ok) renderHardwareStatus(await resp.json());
    });

    el("btn-hw-disconnect").addEventListener("click", async () => {
      const resp = await fetch("/api/hardware/disconnect", { method: "POST" });
      if (resp.ok) renderHardwareStatus(await resp.json());
    });

    try {
      // Auto-connect to CH9102 / COM10 on startup if available.
      const resp = await fetch("/api/hardware/connect", { method: "POST" });
      if (resp.ok) renderHardwareStatus(await resp.json());
    } catch (_) {
      // Ignore if backend is offline.
    }
  }

  async function notifyHardware(res, force = false) {
    if (!state.hwConnected) return;
    const key = `${res.decision}|${res.top_class}|${res.correct_bin_label}`;
    if (!force && key === state.lastHwStateKey) return;
    state.lastHwStateKey = key;

    try {
      const form = new FormData();
      form.append("decision", res.decision || "UNCERTAIN");
      form.append("top_class", res.top_class || "-");
      form.append("confidence", String(res.confidence || 0));
      form.append("correct_bin_label", res.correct_bin_label || "Hold item closer");
      form.append("force", force ? "true" : "false");
      const resp = await fetch("/api/hardware/notify", { method: "POST", body: form });
      if (resp.ok) renderHardwareStatus(await resp.json());
    } catch (_) {
      // Keep live inference uninterrupted if serial write fails.
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
