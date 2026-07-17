/**
 * AlpaSim — Frontend logic
 * Vanilla JS, no build step, no dependencies.
 */

/**
 * Safe DOM construction helpers (Category L / req 2.12, design Property 6).
 *
 * `h(tag, props, ...children)` builds an element programmatically. Every dynamic
 * value is assigned through `textContent`, a typed DOM property, or
 * `setAttribute` — NEVER through an HTML-string sink — so dynamic or untrusted
 * data can never be parsed as markup. This removes the XSS sink entirely rather
 * than relying on manual escaping (per ARCC BSC1 Output Encoding: neutralize
 * untrusted data at the output sink; safe DOM construction is the strongest
 * form because the browser never interprets the value as HTML). For trusted
 * text the produced DOM is structurally identical to the previous HTML strings,
 * so rendering is preserved (req 3.12, design Property 6).
 *
 * Supported `props` keys:
 *   class   -> element.className
 *   text    -> element.textContent (dynamic text goes here)
 *   style   -> element.style.cssText
 *   dataset -> { camelCaseKey: value }  ->  data-* attributes
 *   on      -> { eventName: handler }   ->  addEventListener
 *   <other> -> setAttribute(key, value); a boolean `true` sets a valueless
 *              attribute; null/undefined/false are skipped.
 * `children` may be nodes, strings (appended as text nodes), nested arrays, or
 * null/false (skipped).
 */
function h(tag, props, ...children) {
  const node = document.createElement(tag);
  if (props) {
    for (const key of Object.keys(props)) {
      const val = props[key];
      if (val == null || val === false) continue;
      if (key === "class") {
        node.className = val;
      } else if (key === "text") {
        node.textContent = val;
      } else if (key === "style") {
        node.style.cssText = val;
      } else if (key === "dataset") {
        for (const dk of Object.keys(val)) {
          if (val[dk] != null) node.dataset[dk] = val[dk];
        }
      } else if (key === "on") {
        for (const evt of Object.keys(val)) node.addEventListener(evt, val[evt]);
      } else if (val === true) {
        node.setAttribute(key, "");
      } else {
        node.setAttribute(key, val);
      }
    }
  }
  for (const child of children) addChild(node, child);
  return node;
}

/** Append a node, a string (as a text node), or an array thereof; skip null/false. */
function addChild(node, child) {
  if (child == null || child === false) return;
  if (Array.isArray(child)) {
    for (const c of child) addChild(node, c);
  } else if (child instanceof Node) {
    node.appendChild(child);
  } else {
    node.appendChild(document.createTextNode(String(child)));
  }
}

class AlpaSimUI {
  constructor() {
    this.scenes = [];
    this.selectedScene = null;
    this.assets = [];
    this.ws = null;
    this.wsRetryTimeout = null;

    // Asset exclude/swap state
    this.excludedAssets = new Set();
    this.assetSwaps = new Map(); // source track_id -> target track_id
    this.swapSource = null; // track_id currently being swapped (swap-selection mode)

    // Bbox overlay state
    this.bboxData = null;
    this.bboxLoading = false;
    this.highlightedAsset = null;
    this.bboxAnimFrame = null;

    // Simulations dashboard state
    this.simSelectedRunId = null;
    this.simSpeedChart = null;

    // GPU monitoring state
    this.gpuPollTimer = null;
    this.gpuMetricsHistory = [];

    // Drive Suite state
    this.suiteSelectedScenes = new Set();
    this.suitePollTimer = null;

    this.els = {
      sceneList: document.getElementById("scene-list"),
      sceneDetail: document.getElementById("scene-detail"),
      noSceneSelected: document.getElementById("no-scene-selected"),
      sceneTitle: document.getElementById("scene-title"),
      sceneMeta: document.getElementById("scene-meta"),
      assetsGrid: document.getElementById("assets-grid"),
      swapBanner: document.getElementById("swap-banner"),
      swapBannerSource: document.getElementById("swap-banner-source"),
      policySelect: document.getElementById("policy-select"),
      navText: document.getElementById("nav-text"),
      liveNavCard: document.getElementById("live-nav-card"),
      liveNavText: document.getElementById("live-nav-text"),
      liveNavSend: document.getElementById("live-nav-send"),
      liveNavClear: document.getElementById("live-nav-clear"),
      liveNavStatus: document.getElementById("live-nav-status"),
      cfgWeight: document.getElementById("cfg-weight"),
      cfgValue: document.getElementById("cfg-value"),
      diffusionTemp: document.getElementById("diffusion-temp"),
      diffusionTempValue: document.getElementById("diffusion-temp-value"),
      trajOptimizer: document.getElementById("traj-optimizer"),
      trajOptimizerValue: document.getElementById("traj-optimizer-value"),
      controlHz: document.getElementById("control-hz"),
      simDuration: document.getElementById("sim-duration"),
      simDurationValue: document.getElementById("sim-duration-value"),
      cfgValue: document.getElementById("cfg-value"),
      fixerEnabled: document.getElementById("fixer-enabled"),
      fixerReplicasGroup: null,  // removed: only 1 replica supported
      fixerReplicas: null,
      manualDriveLink: document.getElementById("manual-drive-link"),
      manualDriveUrl: document.getElementById("manual-drive-url"),
      assetConfigSummary: document.getElementById("asset-config-summary"),
      resetAssetConfig: document.getElementById("reset-asset-config"),
      launchBtn: document.getElementById("launch-btn"),
      cancelBtn: document.getElementById("cancel-btn"),
      progressSection: document.getElementById("progress-section"),
      progressBar: document.getElementById("progress-bar"),
      progressText: document.getElementById("progress-text"),
      elapsedText: document.getElementById("elapsed-text"),
      statusBadge: document.getElementById("status-badge"),
      resultsList: document.getElementById("results-list"),
      logsStream: document.getElementById("logs-stream"),
      toggleLogs: document.getElementById("toggle-logs"),
      clearLogs: document.getElementById("clear-logs"),
      videoModal: document.getElementById("video-modal"),
      modalVideo: document.getElementById("modal-video"),
      closeModal: document.getElementById("close-modal"),
      viewerModal: document.getElementById("viewer-modal"),
      viewerIframe: document.getElementById("viewer-iframe"),
      closeViewer: document.getElementById("close-viewer"),
      previewVideo: null,
      // Simulations tab
      tabBtns: document.querySelectorAll(".tab-btn"),
      tabLaunch: document.getElementById("tab-launch"),
      tabSimulations: document.getElementById("tab-simulations"),
      // Drive Suite tab
      tabSuite: document.getElementById("tab-suite"),
      suiteSceneList: document.getElementById("suite-scene-list"),
      suiteSelectAll: document.getElementById("suite-select-all"),
      suiteDeselectAll: document.getElementById("suite-deselect-all"),
      suitePolicy: document.getElementById("suite-policy"),
      suiteStartBtn: document.getElementById("suite-start-btn"),
      suiteIdleContent: document.getElementById("suite-idle-content"),
      suiteRunningContent: document.getElementById("suite-running-content"),
      suiteDoneContent: document.getElementById("suite-done-content"),
      suiteProgressText: document.getElementById("suite-progress-text"),
      suiteProgressBar: document.getElementById("suite-progress-bar"),
      suiteCurrentScene: document.getElementById("suite-current-scene"),
      suiteManualLink: document.getElementById("suite-manual-link"),
      suiteManualUrl: document.getElementById("suite-manual-url"),
      suiteAdvanceBtn: document.getElementById("suite-advance-btn"),
      suiteStopBtn: document.getElementById("suite-stop-btn"),
      suiteResetBtn: document.getElementById("suite-reset-btn"),
      simRunList: document.getElementById("sim-run-list"),
      simPlaceholder: document.getElementById("sim-placeholder"),
      simDetailContent: document.getElementById("sim-detail-content"),
      simMetricsGrid: document.getElementById("sim-metrics-grid"),
      simConfigGrid: document.getElementById("sim-config-grid"),
      simSpeedCanvas: document.getElementById("sim-speed-chart"),
      simResultVideo: document.getElementById("sim-result-video"),
      simReasoningCard: document.getElementById("sim-reasoning-card"),
      simReasoningText: document.getElementById("sim-reasoning-text"),
      simGpuCard: document.getElementById("sim-gpu-card"),
      gpuChartCanvas: document.getElementById("gpu-chart-canvas"),
      gpuChartLegend: document.getElementById("gpu-chart-legend"),
    };

    this.init();
  }

  async init() {
    this.attachEventListeners();
    await this.loadScenes();
    await this.loadStatus();
    this.connectWebSocket();
  }

  attachEventListeners() {
    // Tab switching
    this.els.tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => this.switchTab(btn.dataset.tab));
    });

    this.els.cfgWeight.addEventListener("input", () => {
      const v = parseFloat(this.els.cfgWeight.value);
      this.els.cfgValue.textContent = v === 0 ? "OFF" : v.toFixed(1);
    });

    this.els.diffusionTemp.addEventListener("input", () => {
      const v = parseFloat(this.els.diffusionTemp.value);
      this.els.diffusionTempValue.textContent = v.toFixed(1);
    });

    this.els.trajOptimizer.addEventListener("change", () => {
      this.els.trajOptimizerValue.textContent = this.els.trajOptimizer.checked ? "ON" : "OFF";
    });

    this.els.simDuration.addEventListener("input", () => {
      this.els.simDurationValue.textContent = this.els.simDuration.value + "s";
    });

    this.els.fixerEnabled.addEventListener("change", () => {});

    this.els.launchBtn.addEventListener("click", () => this.launchSim());
    this.els.cancelBtn.addEventListener("click", () => this.cancelSim());
    this.els.resetAssetConfig.addEventListener("click", () => this.resetAssetConfig());

    this.els.toggleLogs.addEventListener("click", () => {
      const stream = this.els.logsStream;
      if (stream.style.display === "none") {
        stream.style.display = "block";
        this.els.toggleLogs.textContent = "Hide";
      } else {
        stream.style.display = "none";
        this.els.toggleLogs.textContent = "Show";
      }
    });

    this.els.clearLogs.addEventListener("click", () => {
      this.els.logsStream.replaceChildren();
    });

    this.els.closeModal.addEventListener("click", () => this.closeVideoModal());
    this.els.videoModal.addEventListener("click", (e) => {
      if (e.target === this.els.videoModal) this.closeVideoModal();
    });

    this.els.closeViewer.addEventListener("click", () => this.closeViewerModal());
    this.els.viewerModal.addEventListener("click", (e) => {
      if (e.target === this.els.viewerModal) this.closeViewerModal();
    });

    // Escape key cancels swap mode
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && this.swapSource !== null) {
        this.cancelSwapMode();
      }
    });

    // Live nav_text controls
    this.els.liveNavSend.addEventListener("click", () => this.sendLiveNavText());
    this.els.liveNavClear.addEventListener("click", () => this.clearLiveNavText());
    this.els.liveNavText.addEventListener("keydown", (e) => {
      if (e.key === "Enter") this.sendLiveNavText();
    });

    // Drive Suite controls
    if (this.els.suiteSelectAll) {
      this.els.suiteSelectAll.addEventListener("click", () => this.suiteToggleAll(true));
      this.els.suiteDeselectAll.addEventListener("click", () => this.suiteToggleAll(false));
      this.els.suiteStartBtn.addEventListener("click", () => this.startSuite());
      this.els.suiteAdvanceBtn.addEventListener("click", () => this.advanceSuite());
      this.els.suiteStopBtn.addEventListener("click", () => this.stopSuite());
      this.els.suiteResetBtn.addEventListener("click", () => this.resetSuiteUI());
    }

    // Sync button
    const syncBtn = document.getElementById("sync-scenes-btn");
    if (syncBtn) {
      syncBtn.addEventListener("click", () => this.syncScenes());
    }
  }

  // ─── Scenes ───────────────────────────────────────────────────────

  async loadScenes() {
    try {
      const resp = await fetch("/api/scenes");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      this.scenes = await resp.json();
      this.renderSceneList();
    } catch (err) {
      this.els.sceneList.replaceChildren(
        h("div", { class: "loading", text: `Failed to load scenes: ${err.message}` })
      );
    }
  }

  async syncScenes() {
    const btn = document.getElementById("sync-scenes-btn");
    const statusEl = document.getElementById("sync-status");
    if (!btn || !statusEl) return;

    btn.disabled = true;
    btn.textContent = "⟳ Syncing...";
    statusEl.classList.remove("hidden");
    statusEl.replaceChildren();

    try {
      const resp = await fetch("/api/scenes/sync", { method: "POST" });

      if (!resp.ok) {
        const err = await resp.json();
        statusEl.replaceChildren(h("div", { class: "sync-error", text: `✗ ${err.detail}` }));
        return;
      }

      // Read SSE stream
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split("\n");
        buffer = lines.pop(); // keep incomplete line

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const msg = line.slice(6);

          if (msg.startsWith("DONE:")) {
            const count = parseInt(msg.split(":")[1], 10);
            if (count > 0) {
              statusEl.replaceChildren(
                h("div", { class: "sync-success", text: `✓ ${count} new scene(s) synced` })
              );
              // Reload scenes list
              await this.loadScenes();
            } else {
              statusEl.replaceChildren(
                h("div", { class: "sync-info", text: "No new scenes to sync" })
              );
            }
          } else if (msg.startsWith("ERROR:")) {
            statusEl.appendChild(h("div", { class: "sync-error", text: msg }));
          } else {
            statusEl.appendChild(h("div", { class: "sync-line", text: msg }));
            // Auto-scroll
            statusEl.scrollTop = statusEl.scrollHeight;
          }
        }
      }
    } catch (err) {
      statusEl.replaceChildren(
        h("div", { class: "sync-error", text: `✗ Sync failed: ${err.message}` })
      );
    } finally {
      btn.disabled = false;
      btn.textContent = "⟳ Sync NuRec output";
      // Auto-hide status after 10s if successful
      setTimeout(() => {
        if (statusEl.querySelector(".sync-success, .sync-info")) {
          statusEl.classList.add("hidden");
        }
      }, 10000);
    }
  }

  renderSceneList() {
    if (this.scenes.length === 0) {
      this.els.sceneList.replaceChildren(
        h("div", {
          class: "loading",
          text: "No scenes found. Check ~/alpasim/data/nre-artifacts/all-usdzs/",
        })
      );
      return;
    }

    this.els.sceneList.replaceChildren(
      ...this.scenes.map((s) =>
        h("div", { class: "scene-item", dataset: { id: s.scene_id } }, [
          h("div", { class: "scene-name", text: s.scene_id }),
          h("div", {
            class: "scene-info",
            text: `${s.size_mb} MB · ${s.track_count} tracks`,
          }),
        ])
      )
    );

    this.els.sceneList.querySelectorAll(".scene-item").forEach((el) => {
      el.addEventListener("click", () => this.selectScene(el.dataset.id));
    });
  }

  async selectScene(sceneId) {
    this.selectedScene = sceneId;

    // Clear exclude/swap/bbox state on scene change
    this.excludedAssets.clear();
    this.assetSwaps.clear();
    this.swapSource = null;
    this.highlightedAsset = null;
    this.bboxData = null;
    this.els.swapBanner.classList.add("hidden");
    this.updateAssetSummary();

    // Update sidebar selection
    this.els.sceneList.querySelectorAll(".scene-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.id === sceneId);
    });

    // Show detail panel
    this.els.noSceneSelected.classList.add("hidden");
    this.els.sceneDetail.classList.remove("hidden");
    this.els.sceneTitle.textContent = sceneId;
    this.els.launchBtn.disabled = false;

    // Load meta
    try {
      const meta = await fetch(`/api/scenes/${sceneId}/meta`).then((r) => r.json());
      this.els.sceneMeta.textContent = `${meta.size_mb} MB · ${meta.track_count} tracks`;
    } catch {
      this.els.sceneMeta.textContent = "";
    }

    // Load preview video and bbox data in parallel
    this.loadPreview(sceneId);
    this.loadBboxData(sceneId);

    // Load assets
    this.loadAssets(sceneId);
  }

  async loadPreview(sceneId) {
    // Stop any existing bbox render loop
    if (this.bboxAnimFrame) {
      cancelAnimationFrame(this.bboxAnimFrame);
      this.bboxAnimFrame = null;
    }

    // Remove existing preview container
    const existing = document.getElementById("scene-preview-container");
    if (existing) existing.remove();

    try {
      const resp = await fetch(`/api/scenes/${sceneId}/preview`);
      if (!resp.ok) return;
      const data = await resp.json();
      if (data.url) {
        // Create container
        const container = document.createElement("div");
        container.id = "scene-preview-container";
        container.className = "scene-preview-container";

        // Video
        const video = document.createElement("video");
        video.id = "scene-preview-video";
        video.className = "scene-preview-video";
        video.src = data.url;
        video.autoplay = true;
        video.muted = true;
        video.loop = true;
        video.playsInline = true;
        container.appendChild(video);

        // Canvas overlay
        const canvas = document.createElement("canvas");
        canvas.id = "bbox-canvas";
        container.appendChild(canvas);

        // Video controls bar
        const controls = document.createElement("div");
        controls.className = "video-controls";
        controls.append(
          h("button", { class: "btn-play", id: "btn-play-pause", text: "\u25B6" }),
          h("div", { class: "video-progress-wrap", id: "video-progress-wrap" },
            h("div", { class: "video-progress-fill", id: "video-progress-fill" })
          ),
          h("span", { class: "video-time", id: "video-time", text: "0:00 / 0:00" })
        );
        container.appendChild(controls);

        // Insert after scene header
        const header = this.els.sceneTitle.parentElement;
        header.insertAdjacentElement("afterend", container);

        this.els.previewVideo = video;
        this._setupVideoControls(container, video);
        this._setupBboxCanvas(container, video, canvas);
      }
    } catch {
      // No preview available — that's fine
    }
  }

  _setupVideoControls(container, video) {
    const btnPlay = container.querySelector("#btn-play-pause");
    const progressWrap = container.querySelector("#video-progress-wrap");
    const progressFill = container.querySelector("#video-progress-fill");
    const timeDisplay = container.querySelector("#video-time");
    let hideTimer = null;

    const fmtTime = (s) => {
      if (!s || !isFinite(s)) return "0:00";
      const m = Math.floor(s / 60);
      const sec = Math.floor(s % 60);
      return `${m}:${sec.toString().padStart(2, "0")}`;
    };

    const updatePlayBtn = () => {
      btnPlay.textContent = video.paused ? "\u25B6" : "\u25AE\u25AE";
    };

    btnPlay.addEventListener("click", () => {
      if (video.paused) video.play(); else video.pause();
    });

    video.addEventListener("play", updatePlayBtn);
    video.addEventListener("pause", updatePlayBtn);

    video.addEventListener("timeupdate", () => {
      if (video.duration) {
        progressFill.style.width = `${(video.currentTime / video.duration) * 100}%`;
        timeDisplay.textContent = `${fmtTime(video.currentTime)} / ${fmtTime(video.duration)}`;
      }
    });

    progressWrap.addEventListener("click", (e) => {
      const rect = progressWrap.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      if (video.duration) video.currentTime = frac * video.duration;
    });

    // Auto-show/hide controls
    const showControls = () => {
      container.classList.add("controls-visible");
      clearTimeout(hideTimer);
      hideTimer = setTimeout(() => container.classList.remove("controls-visible"), 2000);
    };
    container.addEventListener("mouseenter", showControls);
    container.addEventListener("mousemove", showControls);
    container.addEventListener("mouseleave", () => {
      clearTimeout(hideTimer);
      container.classList.remove("controls-visible");
    });
  }

  _setupBboxCanvas(container, video, canvas) {
    // Resize canvas to match the video's displayed size
    const syncSize = () => {
      const rect = video.getBoundingClientRect();
      canvas.width = rect.width;
      canvas.height = rect.height;
      canvas.style.width = rect.width + "px";
      canvas.style.height = rect.height + "px";
    };

    video.addEventListener("loadedmetadata", syncSize);
    video.addEventListener("resize", syncSize);
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(syncSize).observe(video);
    }

    // Start render loop
    const renderLoop = () => {
      this._renderBboxFrame(video, canvas);
      this.bboxAnimFrame = requestAnimationFrame(renderLoop);
    };
    this.bboxAnimFrame = requestAnimationFrame(renderLoop);
  }

  async loadAssets(sceneId) {
    this.els.assetsGrid.replaceChildren(h("div", { class: "loading", text: "Loading assets..." }));

    try {
      const resp = await fetch(`/api/scenes/${sceneId}/assets`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      this.assets = await resp.json();
      this.renderAssets();
    } catch (err) {
      this.els.assetsGrid.replaceChildren(
        h("div", { class: "loading", text: `Failed to load assets: ${err.message}` })
      );
    }
  }

  renderAssets() {
    const CLASS_COLORS = {
      automobile: "#5A8FD4",
      heavy_truck: "#D4845A",
      trailer: "#8B5A8F",
      person: "#5AD48F",
      rider: "#D4D45A",
      bus: "#D45A5A",
    };
    const DEFAULT_COLOR = "#9090A0";

    if (this.assets.length === 0) {
      this.els.assetsGrid.replaceChildren(
        h("div", { class: "loading", text: "No assets found for this scene" })
      );
      return;
    }

    const inSwapMode = this.swapSource !== null;

    const cards = this.assets.map((a) => {
      const tid = String(a.track_id);
      const color = CLASS_COLORS[a.class_label] || DEFAULT_COLOR;
      const isExcluded = this.excludedAssets.has(tid);
      const isSwapSource = this.swapSource === tid;

      // Find if this asset is part of a swap (as source or target)
      const swapTarget = this.assetSwaps.get(tid);
      let swapSourceOf = null;
      for (const [src, tgt] of this.assetSwaps) {
        if (tgt === tid) { swapSourceOf = src; break; }
      }
      let swapBadge = null;
      if (swapTarget) {
        swapBadge = h("div", { class: "swap-badge", dataset: { clear: tid } }, [
          `\u21C4 Asset #${swapTarget} `,
          h("span", { class: "swap-clear", text: "\u00D7" }),
        ]);
      } else if (swapSourceOf) {
        swapBadge = h("div", { class: "swap-badge", dataset: { clear: swapSourceOf } }, [
          `\u21C4 Asset #${swapSourceOf} `,
          h("span", { class: "swap-clear", text: "\u00D7" }),
        ]);
      }

      const dims = a.dimensions_m
        ? h("div", {
            class: "asset-dims",
            text: `${a.dimensions_m.length} x ${a.dimensions_m.width} x ${a.dimensions_m.height} m`,
          })
        : null;

      // Card classes
      const cardClasses = ["asset-card"];
      if (isExcluded) cardClasses.push("asset-excluded");
      if (isSwapSource) cardClasses.push("asset-swap-source");
      if (inSwapMode && !isSwapSource) cardClasses.push("asset-swap-target");

      // Swap mode overlay
      const swapOverlay = (inSwapMode && !isSwapSource)
        ? h("div", { class: "swap-select-overlay", dataset: { swapTarget: tid }, text: "Select" })
        : null;

      // Excluded overlay
      const excludedOverlay = isExcluded
        ? h("div", { class: "excluded-overlay", text: "EXCLUDED" })
        : null;

      const canSwap = a.swappable !== false;
      const canExclude = a.swappable !== false;  // Same condition: static assets can't be excluded either
      const swapBtnClass = canSwap ? "btn-swap" : "btn-swap btn-swap-disabled";
      const staticHint = canSwap
        ? null
        : h("div", { class: "static-asset-hint", text: "Static asset — cannot be removed or swapped" });

      // Thumbnail image — preserve the inline onerror behavior via addEventListener.
      const thumb = h("img", {
        src: `/api/scenes/${a.scene_id}/assets/${a.track_id}/thumbnail`,
        alt: `${a.class_label} #${a.track_id}`,
        loading: "lazy",
        on: { error: function () { this.parentElement.classList.add("no-thumb"); } },
      });

      return h("div", { class: cardClasses.join(" "), dataset: { track: tid } }, [
        h("div", { class: "asset-thumbnail" }, thumb),
        h("div", { class: "asset-card-header" }, [
          h("span", { class: "class-badge", style: `background:${color}`, text: a.class_label }),
          h("button", {
            class: `btn-exclude${isExcluded ? " active" : ""}`,
            dataset: { exclude: tid },
            disabled: canExclude ? null : true,
            title: canExclude
              ? (isExcluded ? "Include" : "Exclude") + " this asset"
              : "Static asset \u2014 cannot be removed",
            text: isExcluded ? "\u2713" : "\u2715",
          }),
        ]),
        h("div", { class: "track-id", text: `Asset #${a.track_id}` }),
        dims,
        h("div", {
          class: "ply-count",
          text: `${a.ply_count} PLY file${a.ply_count !== 1 ? "s" : ""}`,
        }),
        swapBadge,
        staticHint,
        h("div", { class: "asset-card-actions" }, [
          h("button", {
            class: "btn-viewer",
            dataset: { scene: a.scene_id, track: a.track_id },
            text: "3D View",
          }),
          h("button", {
            class: swapBtnClass,
            dataset: { swap: tid },
            disabled: canSwap ? null : true,
            title: canSwap ? "Swap this asset" : "Static asset — cannot be swapped",
            text: "Swap",
          }),
        ]),
        swapOverlay,
        excludedOverlay,
      ]);
    });

    this.els.assetsGrid.replaceChildren(...cards);

    // Attach event handlers
    this.els.assetsGrid.querySelectorAll(".btn-viewer").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        this.openViewerModal(btn.dataset.scene, btn.dataset.track);
      });
    });

    this.els.assetsGrid.querySelectorAll(".btn-exclude").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        this.toggleExclude(btn.dataset.exclude);
      });
    });

    this.els.assetsGrid.querySelectorAll(".btn-swap").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        this.startSwapMode(btn.dataset.swap);
      });
    });

    this.els.assetsGrid.querySelectorAll(".swap-select-overlay").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.stopPropagation();
        this.completeSwap(el.dataset.swapTarget);
      });
    });

    this.els.assetsGrid.querySelectorAll(".swap-badge").forEach((el) => {
      const clearBtn = el.querySelector(".swap-clear");
      if (clearBtn) {
        clearBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          this.clearSwap(el.dataset.clear);
        });
      }
    });

    // Asset card click -> highlight for bbox overlay
    this.els.assetsGrid.querySelectorAll(".asset-card").forEach((card) => {
      card.addEventListener("click", () => {
        const tid = card.dataset.track;
        if (this.swapSource !== null) return; // don't interfere with swap mode
        this.highlightedAsset = this.highlightedAsset === tid ? null : tid;
        // Update visual highlight
        this.els.assetsGrid.querySelectorAll(".asset-card").forEach((c) => {
          c.style.outline = c.dataset.track === this.highlightedAsset ? "2px solid var(--accent)" : "";
        });
      });
    });
  }

  // ─── Exclude ────────────────────────────────────────────────────────

  toggleExclude(trackId) {
    // Skip non-excludable (static) assets
    const asset = this.sceneAssets?.find((a) => String(a.track_id) === String(trackId));
    if (asset && asset.swappable === false) return;

    if (this.excludedAssets.has(trackId)) {
      this.excludedAssets.delete(trackId);
    } else {
      this.excludedAssets.add(trackId);
    }
    this.renderAssets();
    this.updateAssetSummary();
  }

  // ─── Swap ───────────────────────────────────────────────────────────

  startSwapMode(trackId) {
    // Skip non-swappable assets
    const asset = this.assets.find((a) => String(a.track_id) === trackId);
    if (asset && asset.swappable === false) return;

    // If clicking swap on the same source, cancel
    if (this.swapSource === trackId) {
      this.cancelSwapMode();
      return;
    }
    this.swapSource = trackId;
    this.els.swapBanner.classList.remove("hidden");
    this.els.swapBannerSource.textContent = `Asset #${trackId}`;
    this.renderAssets();
  }

  completeSwap(targetTrackId) {
    if (!this.swapSource || targetTrackId === this.swapSource) {
      this.cancelSwapMode();
      return;
    }

    // Remove any existing swaps involving either asset
    this.removeSwapsInvolving(this.swapSource);
    this.removeSwapsInvolving(targetTrackId);

    // Store the swap
    this.assetSwaps.set(this.swapSource, targetTrackId);

    this.swapSource = null;
    this.els.swapBanner.classList.add("hidden");
    this.renderAssets();
    this.updateAssetSummary();
  }

  cancelSwapMode() {
    this.swapSource = null;
    this.els.swapBanner.classList.add("hidden");
    this.renderAssets();
  }

  clearSwap(sourceTrackId) {
    this.assetSwaps.delete(sourceTrackId);
    this.renderAssets();
    this.updateAssetSummary();
  }

  removeSwapsInvolving(trackId) {
    // Remove as source
    this.assetSwaps.delete(trackId);
    // Remove as target
    for (const [src, tgt] of this.assetSwaps) {
      if (tgt === trackId) {
        this.assetSwaps.delete(src);
        break;
      }
    }
  }

  // ─── Asset Config Summary & Reset ───────────────────────────────────

  updateAssetSummary() {
    const numExcluded = this.excludedAssets.size;
    const numSwaps = this.assetSwaps.size;
    const hasConfig = numExcluded > 0 || numSwaps > 0;

    if (hasConfig) {
      const parts = [];
      if (numExcluded > 0) parts.push(`${numExcluded} asset${numExcluded > 1 ? "s" : ""} excluded`);
      if (numSwaps > 0) parts.push(`${numSwaps} swap${numSwaps > 1 ? "s" : ""} configured`);
      this.els.assetConfigSummary.textContent = parts.join(", ");
      this.els.assetConfigSummary.classList.remove("hidden");
      this.els.resetAssetConfig.classList.remove("hidden");
    } else {
      this.els.assetConfigSummary.classList.add("hidden");
      this.els.resetAssetConfig.classList.add("hidden");
    }
  }

  resetAssetConfig() {
    this.excludedAssets.clear();
    this.assetSwaps.clear();
    this.swapSource = null;
    this.els.swapBanner.classList.add("hidden");
    this.updateAssetSummary();
    this.renderAssets();
  }

  openViewerModal(sceneId, trackId) {
    this.els.viewerIframe.src = `/api/scenes/${sceneId}/assets/${trackId}/viewer`;
    this.els.viewerModal.classList.remove("hidden");
  }

  closeViewerModal() {
    this.els.viewerModal.classList.add("hidden");
    this.els.viewerIframe.src = "";
  }

  // ─── Bbox Overlay ────────────────────────────────────────────────

  async loadBboxData(sceneId) {
    this.bboxData = null;
    this.bboxLoading = true;

    // Show loading indicator
    const container = document.getElementById("scene-preview-container");
    if (container) {
      const ind = document.createElement("div");
      ind.className = "bbox-loading";
      ind.id = "bbox-loading-indicator";
      ind.textContent = "Loading bboxes...";
      container.appendChild(ind);
    }

    try {
      const resp = await fetch(`/api/scenes/${sceneId}/bboxes`);
      if (resp.ok) {
        this.bboxData = await resp.json();
      }
    } catch {
      // bbox data unavailable — overlay just won't show
    } finally {
      this.bboxLoading = false;
      const ind = document.getElementById("bbox-loading-indicator");
      if (ind) ind.remove();
    }
  }

  _renderBboxFrame(video, canvas) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!this.bboxData || !this.bboxData.frames || this.bboxData.frames.length === 0) return;
    if (!video.duration) return;

    const fps = this.bboxData.fps || 30;
    const frameIdx = Math.min(
      Math.floor(video.currentTime * fps),
      this.bboxData.frames.length - 1
    );
    if (frameIdx < 0) return;

    const frame = this.bboxData.frames[frameIdx];
    if (!frame || !frame.bboxes) return;

    const cw = canvas.width;
    const ch = canvas.height;

    // Compute video letterbox offset (object-fit: contain)
    const vidRatio = video.videoWidth / video.videoHeight;
    const canRatio = cw / ch;
    let drawW, drawH, offsetX, offsetY;
    if (vidRatio > canRatio) {
      drawW = cw;
      drawH = cw / vidRatio;
      offsetX = 0;
      offsetY = (ch - drawH) / 2;
    } else {
      drawH = ch;
      drawW = ch * vidRatio;
      offsetX = (cw - drawW) / 2;
      offsetY = 0;
    }

    const CLASS_COLORS = {
      automobile: "#5A8FD4",
      heavy_truck: "#D4845A",
      trailer: "#8B5A8F",
      person: "#5AD48F",
      rider: "#D4D45A",
      bus: "#D45A5A",
    };

    for (const [tid, bbox] of Object.entries(frame.bboxes)) {
      // Determine if this track should be drawn
      let color = null;
      let label = "";
      let fillAlpha = 0;

      const isHighlighted = this.highlightedAsset === tid;
      const isExcluded = this.excludedAssets.has(tid);
      const swapTarget = this.assetSwaps.get(tid);
      let isSwapSource = false;
      for (const [src, tgt] of this.assetSwaps) {
        if (tgt === tid) { isSwapSource = true; break; }
      }
      const isSwapped = !!swapTarget || isSwapSource;

      if (!isHighlighted && !isExcluded && !isSwapped) continue;

      const trackInfo = this.bboxData.tracks?.[tid];
      const classLabel = trackInfo?.class || "";

      if (isExcluded) {
        color = "#E74C3C";
        label = `#${tid} EXCLUDED`;
        fillAlpha = 0.15;
      } else if (isSwapped) {
        color = "#E6A817";
        if (swapTarget) {
          label = `#${tid} SWAPPED -> #${swapTarget}`;
        } else {
          label = `#${tid} ${classLabel}`;
        }
      } else if (isHighlighted) {
        color = "#9F65F8";
        label = `#${tid} ${classLabel}`;
      }

      // Bbox coords are normalized [0,1]
      const x1 = offsetX + bbox[0] * drawW;
      const y1 = offsetY + bbox[1] * drawH;
      const x2 = offsetX + bbox[2] * drawW;
      const y2 = offsetY + bbox[3] * drawH;
      const bw = x2 - x1;
      const bh = y2 - y1;

      // Fill
      if (fillAlpha > 0) {
        ctx.fillStyle = color + Math.round(fillAlpha * 255).toString(16).padStart(2, "0");
        ctx.fillRect(x1, y1, bw, bh);
      }

      // Border
      ctx.strokeStyle = color;
      ctx.lineWidth = isHighlighted ? 2 : 1.5;
      ctx.strokeRect(x1, y1, bw, bh);

      // Label background + text
      if (label) {
        ctx.font = "bold 10px system-ui, sans-serif";
        const tw = ctx.measureText(label).width;
        const lh = 14;
        const ly = y1 - lh - 2;
        ctx.fillStyle = "rgba(22, 29, 38, 0.8)";
        ctx.fillRect(x1, ly, tw + 6, lh);
        ctx.fillStyle = color;
        ctx.fillText(label, x1 + 3, ly + 10);
      }
    }
  }

  // ─── Simulation ───────────────────────────────────────────────────

  async launchSim() {
    if (!this.selectedScene) return;

    const config = {
      scene_id: this.selectedScene,
      policy: this.els.policySelect.value,
      cfg_enabled: parseFloat(this.els.cfgWeight.value) > 0,
      cfg_weight: parseFloat(this.els.cfgWeight.value),
      diffusion_temperature: parseFloat(this.els.diffusionTemp.value),
      traj_optimizer: this.els.trajOptimizer.checked,
      control_hz: parseInt(this.els.controlHz.value),
      sim_duration: parseInt(this.els.simDuration.value),
      fixer_enabled: this.els.fixerEnabled.checked,
      fixer_replicas: 1,  // hardcoded: only 1 replica supported
    };

    // Manual drive: infinite duration + exclude all actors (clean scene)
    if (config.policy === "manual") {
      config.sim_duration = -1;
      if (this.assets && this.assets.length > 0) {
        const allIds = this.assets.map(a => a.track_id).filter(Boolean).join(",");
        if (allIds) config.exclude_objects = allIds;
      }
    }

    // Nav text (NVIDIA's helper.create_message nav_text param)
    if (this.els.navText.value.trim()) {
      config.nav_text = this.els.navText.value.trim();
    }

    // Warn if CFG is on but no nav text (CFG requires nav text for remove_nav_text())
    if (config.cfg_enabled && !config.nav_text) {
      if (!confirm("CFG is enabled but no nav text is set. CFG will be ignored and standard inference will be used. Continue?")) {
        return;
      }
    }

    // Add exclude_objects if any
    if (this.excludedAssets.size > 0) {
      config.exclude_objects = Array.from(this.excludedAssets).join(",");
    }

    // Add swap_assets if any
    if (this.assetSwaps.size > 0) {
      config.swap_assets = Array.from(this.assetSwaps)
        .map(([src, tgt]) => `${src}:${tgt}`)
        .join(",");
    }

    this.els.launchBtn.disabled = true;
    this.els.cancelBtn.classList.remove("hidden");
    this.els.progressSection.classList.remove("hidden");
    this.setProgress(0, "Launching...");
    this.setStatus("running");
    this.els.logsStream.replaceChildren();

    try {
      const resp = await fetch("/api/sim/launch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });

      if (!resp.ok) {
        const err = await resp.json();
        throw new Error(err.detail || `HTTP ${resp.status}`);
      }

      const run = await resp.json();
      this.appendLog(`Simulation started: ${run.run_id}`, "log-progress");

      // Show live nav control for AR1 runs
      if (config.policy === "ar1") {
        this.els.liveNavCard.classList.remove("hidden");
        this.els.liveNavText.value = config.nav_text || "";
        this.els.liveNavStatus.textContent = config.nav_text
          ? `Override: "${config.nav_text}"`
          : "Mode: auto (route-derived)";
      }

      // Show manual drive link
      if (config.policy === "manual") {
        const manualUrl = `${location.protocol}//${location.hostname}:8081`;
        this.els.manualDriveUrl.href = manualUrl;
        this.els.manualDriveLink.classList.remove("hidden");
        this.appendLog(`Manual Drive UI: ${manualUrl}`, "log-progress");
      }
    } catch (err) {
      this.appendLog(`Launch failed: ${err.message}`, "log-error");
      this.setStatus("failed");
      this.els.launchBtn.disabled = false;
      this.els.cancelBtn.classList.add("hidden");
    }
  }

  async cancelSim() {
    try {
      await fetch("/api/sim/cancel", { method: "POST" });
      this.appendLog("Cancellation requested", "log-error");
    } catch {
      // ignore
    }
  }

  async sendLiveNavText() {
    const text = this.els.liveNavText.value.trim();
    if (!text) return;
    try {
      const resp = await fetch("/api/sim/nav_text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nav_text: text }),
      });
      const data = await resp.json();
      if (data.ok) {
        this.els.liveNavStatus.textContent = `Override: "${text}"`;
        this.els.liveNavStatus.style.color = "#f0a";
        this.appendLog(`Nav text updated: ${text}`, "log-info");
      } else {
        this.els.liveNavStatus.textContent = data.error || "Failed";
      }
    } catch (e) {
      this.els.liveNavStatus.textContent = "Error: " + e.message;
    }
  }

  async clearLiveNavText() {
    try {
      const resp = await fetch("/api/sim/nav_text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ nav_text: "auto" }),
      });
      const data = await resp.json();
      if (data.ok) {
        this.els.liveNavText.value = "";
        this.els.liveNavStatus.textContent = "Mode: auto (route-derived)";
        this.els.liveNavStatus.style.color = "#888";
        this.appendLog("Nav text cleared → auto-derive from route", "log-info");
      }
    } catch (e) {
      this.els.liveNavStatus.textContent = "Error: " + e.message;
    }
  }

  // ─── Status & Progress ────────────────────────────────────────────

  async loadStatus() {
    try {
      const resp = await fetch("/api/sim/status");
      if (!resp.ok) return;
      const status = await resp.json();

      if (status.current_run) {
        this.setStatus("running");
        this.els.cancelBtn.classList.remove("hidden");
        this.els.progressSection.classList.remove("hidden");
        this.els.launchBtn.disabled = true;
        this.setProgress(
          status.current_run.progress_percent,
          `${status.current_run.progress_percent}%`
        );
        this.els.elapsedText.textContent =
          `Elapsed: ${this.formatTime(status.current_run.elapsed_sec)}`;

        // Replay buffered log lines on page refresh
        try {
          const logResp = await fetch("/api/sim/logs");
          if (logResp.ok) {
            const logData = await logResp.json();
            (logData.lines || []).slice(-200).forEach((line) => {
              this.appendLog(line, "");
            });
          }
        } catch {
          // ignore log replay failure
        }
      }

      this.renderPastRuns(status.past_runs || []);
    } catch {
      // ignore
    }
  }

  setProgress(percent, text) {
    this.els.progressBar.style.width = `${percent}%`;
    this.els.progressText.textContent = text || `${Math.round(percent)}%`;
  }

  setStatus(status) {
    const badge = this.els.statusBadge;
    badge.className = `badge badge-${status}`;
    badge.textContent = status.charAt(0).toUpperCase() + status.slice(1);
  }

  renderPastRuns(runs) {
    if (runs.length === 0) {
      this.els.resultsList.replaceChildren(
        h("div", { class: "loading", text: "No past runs" })
      );
      return;
    }

    this.els.resultsList.replaceChildren(
      ...runs.map((r) =>
        h("div", {
          class: "result-item",
          dataset: { runId: r.run_id, video: `/api/sim/${r.run_id}/video` },
        }, [
          h("span", { class: "run-id", text: r.run_id }),
          h("span", { class: `run-status ${r.status}`, text: r.status }),
        ])
      )
    );

    this.els.resultsList.querySelectorAll(".result-item").forEach((el) => {
      el.addEventListener("click", () => {
        const videoUrl = el.dataset.video;
        if (videoUrl) {
          this.showVideoModal(videoUrl);
        } else {
          this.loadRunResult(el.dataset.runId);
        }
      });
    });
  }

  async loadRunResult(runId) {
    this.showVideoModal(`/api/sim/${runId}/video`);
  }

  // ─── Video Modal ──────────────────────────────────────────────────

  showVideoModal(url) {
    this.els.modalVideo.src = url;
    this.els.videoModal.classList.remove("hidden");
  }

  closeVideoModal() {
    this.els.videoModal.classList.add("hidden");
    this.els.modalVideo.pause();
    this.els.modalVideo.src = "";
  }

  // ─── WebSocket ────────────────────────────────────────────────────

  connectWebSocket() {
    if (this.ws) {
      try { this.ws.close(); } catch {}
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    this.ws = new WebSocket(`${proto}//${window.location.host}/ws/sim/logs`);

    this.ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        this.handleWsMessage(msg);
      } catch {
        // ignore malformed messages
      }
    };

    this.ws.onclose = () => {
      // Reconnect after 3 seconds
      if (this.wsRetryTimeout) clearTimeout(this.wsRetryTimeout);
      this.wsRetryTimeout = setTimeout(() => this.connectWebSocket(), 3000);
    };

    this.ws.onerror = () => {
      // onclose will fire after this
    };
  }

  handleWsMessage(msg) {
    switch (msg.type) {
      case "log":
        this.appendLog(msg.text, "log-line");
        break;

      case "progress":
        this.setProgress(msg.progress_percent, `${msg.progress_percent}%`);
        this.els.elapsedText.textContent =
          `Elapsed: ${this.formatTime(msg.elapsed_sec)}`;
        break;

      case "error":
        this.appendLog(msg.text, "log-error");
        break;

      case "status":
        if (msg.status === "completed" || msg.status === "failed" || msg.status === "cancelled") {
          this.setStatus(msg.status);
          this.els.launchBtn.disabled = !this.selectedScene;
          this.els.cancelBtn.classList.add("hidden");
          this.els.liveNavCard.classList.add("hidden");
          this.els.manualDriveLink.classList.add("hidden");

          if (msg.status === "completed") {
            this.setProgress(100, "Complete!");
            this.appendLog(
              `Simulation completed in ${this.formatTime(msg.elapsed_sec)}`,
              "log-progress"
            );
            if (msg.video_url) {
              this.appendLog("Result video ready — click Past Results to view", "log-progress");
            }
          }

          // Refresh past runs
          this.loadStatus();
        }
        break;

      case "ping":
        // Keepalive, ignore
        break;
    }
  }

  // ─── Logs ─────────────────────────────────────────────────────────

  appendLog(text, cssClass) {
    const stream = this.els.logsStream;
    const line = document.createElement("div");
    line.className = cssClass || "log-line";
    line.textContent = text;
    stream.appendChild(line);

    // Auto-scroll to bottom
    stream.scrollTop = stream.scrollHeight;

    // Keep max 2000 lines
    while (stream.children.length > 2000) {
      stream.removeChild(stream.firstChild);
    }
  }

  // ─── Helpers ──────────────────────────────────────────────────────

  formatTime(seconds) {
    if (!seconds || seconds < 0) return "0s";
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return m > 0 ? `${m}m ${s}s` : `${s}s`;
  }

  // ─── Tab Navigation ──────────────────────────────────────────────

  switchTab(tab) {
    this.els.tabBtns.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tab);
    });
    this.els.tabLaunch.style.display = tab === "launch" ? "" : "none";
    this.els.tabSimulations.style.display = tab === "simulations" ? "" : "none";
    if (this.els.tabSuite) this.els.tabSuite.style.display = tab === "suite" ? "" : "none";

    if (tab === "simulations") {
      this.loadSimRunList();
    }
    if (tab === "suite") {
      this.loadSuiteSceneList();
      this.pollSuiteStatus();
    } else {
      this.stopSuitePoll();
    }
  }

  // ─── Simulations Dashboard ──────────────────────────────────────

  async loadSimRunList() {
    try {
      const resp = await fetch("/api/sim/status");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      this.renderSimRunList(data.past_runs || []);
    } catch (err) {
      this.els.simRunList.replaceChildren(
        h("div", { class: "loading", text: `Failed to load runs: ${err.message}` })
      );
    }
  }

  renderSimRunList(runs) {
    if (runs.length === 0) {
      this.els.simRunList.replaceChildren(h("div", { class: "loading", text: "No past runs" }));
      return;
    }

    this.els.simRunList.replaceChildren(
      ...runs.map((r) => {
        const parsed = this.parseRunId(r.run_id);
        const isActive = r.run_id === this.simSelectedRunId;
        return h("div", {
          class: `sim-run-item${isActive ? " active" : ""}`,
          dataset: { runId: r.run_id },
        }, [
          h("div", { class: "sim-run-top" }, [
            h("span", {
              class: "sim-run-id",
              text: r.run_id.length > 28 ? r.run_id.slice(0, 28) + "..." : r.run_id,
            }),
            h("span", { class: `sim-run-badge ${r.status}`, text: r.status }),
          ]),
          h("div", { class: "sim-run-bottom" }, [
            h("span", { text: parsed.scene || r.scene_id || "—" }),
            h("span", { text: parsed.policy || r.policy || "—" }),
            h("span", { text: parsed.date || "" }),
          ]),
        ]);
      })
    );

    this.els.simRunList.querySelectorAll(".sim-run-item").forEach((el) => {
      el.addEventListener("click", () => this.selectSimRun(el.dataset.runId));
    });
  }

  parseRunId(runId) {
    // Format: YYYYMMDD_HHMMSS_policy_scene
    const parts = runId.split("_", 4);
    if (parts.length < 4) return { date: "", policy: "", scene: runId };
    const dateStr = parts[0];
    const timeStr = parts[1];
    const date = `${dateStr.slice(0, 4)}-${dateStr.slice(4, 6)}-${dateStr.slice(6, 8)} ${timeStr.slice(0, 2)}:${timeStr.slice(2, 4)}`;
    return { date, policy: parts[2], scene: parts[3] };
  }

  async selectSimRun(runId) {
    this.simSelectedRunId = runId;
    this.stopGpuPolling();

    // Update active state in sidebar
    this.els.simRunList.querySelectorAll(".sim-run-item").forEach((el) => {
      el.classList.toggle("active", el.dataset.runId === runId);
    });

    this.els.simPlaceholder.classList.add("hidden");
    this.els.simDetailContent.classList.remove("hidden");

    // Load metrics and trajectory in parallel
    const [metricsResp, trajResp, statusResp] = await Promise.allSettled([
      fetch(`/api/sim/${runId}/metrics`).then((r) => r.ok ? r.json() : null),
      fetch(`/api/sim/${runId}/trajectory`).then((r) => r.ok ? r.json() : null),
      fetch("/api/sim/status").then((r) => r.ok ? r.json() : null),
    ]);

    const metrics = metricsResp.status === "fulfilled" ? metricsResp.value : null;
    const traj = trajResp.status === "fulfilled" ? trajResp.value : null;
    const status = statusResp.status === "fulfilled" ? statusResp.value : null;
    const isRunning = status?.current_run?.run_id === runId && status?.current_run?.status === "running";

    this.renderSimMetrics(metrics);
    this.renderSimConfig(metrics?.config);
    this.renderSimSpeedChart(traj);
    this.renderSimVideo(runId);
    this.renderSimReasoning(metrics?.chain_of_causation);
    this.loadGpuMetrics(runId, isRunning);
  }

  renderSimMetrics(metrics) {
    if (!metrics) {
      this.els.simMetricsGrid.replaceChildren(
        h("div", { class: "loading", text: "No metrics available" })
      );
      return;
    }

    const items = [
      { label: "Progress", value: metrics.progress_pct != null ? `${(metrics.progress_pct * 100).toFixed(0)}%` : "—" },
      { label: "Distance", value: metrics.dist_traveled_m != null ? `${metrics.dist_traveled_m} m` : "—" },
      { label: "Duration Frac", value: metrics.duration_frac != null ? metrics.duration_frac.toFixed(2) : "—" },
      { label: "Collision", value: metrics.collision_type || "—" },
      { label: "Max Dist to GT", value: metrics.max_dist_to_gt != null ? `${metrics.max_dist_to_gt} m` : "—" },
      { label: "Mean Plan Dev", value: metrics.mean_plan_deviation != null ? metrics.mean_plan_deviation.toFixed(3) : "—" },
      { label: "Safety Monitor", value: metrics.safety_monitor ? "Triggered" : "No" },
    ];

    this.els.simMetricsGrid.replaceChildren(
      ...items.map((i) =>
        h("div", { class: "sim-metric-item" }, [
          h("div", { class: "sim-metric-label", text: i.label }),
          h("div", { class: "sim-metric-value", text: i.value }),
        ])
      )
    );
  }

  renderSimConfig(config) {
    if (!config) {
      this.els.simConfigGrid.replaceChildren(
        h("div", { class: "loading", text: "No config available" })
      );
      return;
    }

    const items = [
      { label: "Scene ID", value: config.scene_id || "—" },
      { label: "Policy", value: config.policy || "—" },
      { label: "Nav Text", value: config.nav_text || "—" },
      { label: "CFG", value: config.cfg_enabled ? `ON (${config.cfg_weight != null ? config.cfg_weight : "1.5"})` : "OFF" },
      { label: "Diff Temp", value: config.diffusion_temperature != null ? config.diffusion_temperature : "0.6" },
      { label: "Traj Optimizer", value: config.traj_optimizer !== false ? "ON" : "OFF" },
      { label: "Fixer", value: config.fixer_enabled ? "Enabled" : "Disabled" },
      { label: "Swaps", value: config.swaps?.length ? config.swaps.map(s => `${s.from} → ${s.to}`).join(", ") : "None" },
      { label: "Excludes", value: config.excludes?.length ? config.excludes.join(", ") : "None" },
    ];

    this.els.simConfigGrid.replaceChildren(
      ...items.map((i) =>
        h("div", { class: "sim-config-item" }, [
          h("span", { class: "sim-config-label", text: i.label }),
          h("span", { class: "sim-config-value", text: i.value }),
        ])
      )
    );
  }
  renderSimSpeedChart(traj) {
    if (this.simSpeedChart) {
      this.simSpeedChart.destroy();
      this.simSpeedChart = null;
    }

    if (!traj || !traj.ego || traj.ego.length === 0 || typeof Chart === "undefined") {
      return;
    }

    const ego = traj.ego;
    const labels = ego.map((p) => p.t);
    const speeds = ego.map((p) => p.speed);
    const steerings = ego.map((p) => p.steering);

    this.simSpeedChart = new Chart(this.els.simSpeedCanvas, {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Speed (m/s)",
            data: speeds,
            borderColor: "#9F65F8",
            backgroundColor: "rgba(159,101,248,0.1)",
            borderWidth: 1.5,
            pointRadius: 0,
            yAxisID: "y",
            fill: true,
          },
          {
            label: "Steering (rad)",
            data: steerings,
            borderColor: "#5AD48F",
            borderWidth: 1.5,
            pointRadius: 0,
            yAxisID: "y1",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { labels: { color: "#C0C0CC", font: { size: 11 } } },
        },
        scales: {
          x: {
            title: { display: true, text: "Time (s)", color: "#9090A0" },
            ticks: { color: "#9090A0", maxTicksLimit: 12 },
            grid: { color: "rgba(255,255,255,0.06)" },
          },
          y: {
            type: "linear",
            position: "left",
            title: { display: true, text: "Speed (m/s)", color: "#9F65F8" },
            ticks: { color: "#9F65F8" },
            grid: { color: "rgba(255,255,255,0.06)" },
          },
          y1: {
            type: "linear",
            position: "right",
            title: { display: true, text: "Steering (rad)", color: "#5AD48F" },
            ticks: { color: "#5AD48F" },
            grid: { drawOnChartArea: false },
          },
        },
      },
    });
  }

  renderSimVideo(runId) {
    this.els.simResultVideo.src = `/api/sim/${runId}/video`;
    this.els.simResultVideo.load();
  }

  renderSimReasoning(text) {
    if (text) {
      this.els.simReasoningCard.classList.remove("hidden");
      this.els.simReasoningText.textContent = text;
    } else {
      this.els.simReasoningCard.classList.add("hidden");
      this.els.simReasoningText.textContent = "";
    }
  }

  // ─── GPU Monitoring ──────────────────────────────────────────────

  stopGpuPolling() {
    if (this.gpuPollTimer) {
      clearInterval(this.gpuPollTimer);
      this.gpuPollTimer = null;
    }
  }

  async loadGpuMetrics(runId, isRunning) {
    this.stopGpuPolling();
    this.gpuMetricsHistory = [];

    // Load history (works for both running and completed runs)
    try {
      const resp = await fetch(`/api/sim/${runId}/gpu-history`);
      if (resp.ok) {
        const data = await resp.json();
        if (data.metrics && data.metrics.length > 0) {
          this.gpuMetricsHistory = data.metrics;
        }
      }
    } catch (e) { /* ignore */ }

    if (this.gpuMetricsHistory.length > 0) {
      this.els.simGpuCard.classList.remove("hidden");
      this.renderGpuChart();
    } else if (isRunning) {
      this.els.simGpuCard.classList.remove("hidden");
    } else {
      this.els.simGpuCard.classList.add("hidden");
      return;
    }

    // Poll if running
    if (isRunning) {
      this.gpuPollTimer = setInterval(async () => {
        try {
          const resp = await fetch(`/api/sim/${runId}/gpu-metrics`);
          if (!resp.ok) return;
          const snap = await resp.json();
          if (snap && snap.gpus) {
            this.gpuMetricsHistory.push(snap);
            this.renderGpuChart();
          }
        } catch (e) { /* ignore */ }
      }, 5000);
    }
  }

  renderGpuChart() {
    const canvas = this.els.gpuChartCanvas;
    if (!canvas || this.gpuMetricsHistory.length === 0) return;

    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    const W = rect.width;
    const H = 260;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width = W + "px";
    canvas.style.height = H + "px";
    ctx.scale(dpr, dpr);

    const pad = { top: 20, right: 60, bottom: 40, left: 55 };
    const cw = W - pad.left - pad.right;
    const ch = H - pad.top - pad.bottom;

    // Colors per GPU
    const colors = ["#4CAF50", "#2196F3", "#FF9800", "#f44336", "#9C27B0", "#00BCD4", "#FF5722", "#8BC34A"];

    // Determine time range
    const t0 = this.gpuMetricsHistory[0].timestamp_ms;
    const times = this.gpuMetricsHistory.map(s => (s.timestamp_ms - t0) / 1000);
    const maxT = Math.max(times[times.length - 1], 1);

    // Determine GPU count
    const gpuCount = this.gpuMetricsHistory[0].gpus.length;

    // Find max VRAM
    let maxVram = 0;
    for (const snap of this.gpuMetricsHistory) {
      for (const g of snap.gpus) {
        if (g.memory_total_mb > maxVram) maxVram = g.memory_total_mb;
      }
    }
    const maxVramGb = Math.ceil(maxVram / 1024);

    // Clear
    ctx.fillStyle = "#1e1e2e";
    ctx.fillRect(0, 0, W, H);

    // Grid lines
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + (ch * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + cw, y);
      ctx.stroke();
    }

    // X axis labels
    ctx.fillStyle = "#9090A0";
    ctx.font = "10px system-ui, sans-serif";
    ctx.textAlign = "center";
    const xTicks = Math.min(8, Math.max(2, Math.floor(cw / 60)));
    for (let i = 0; i <= xTicks; i++) {
      const tVal = (maxT * i) / xTicks;
      const x = pad.left + (cw * i) / xTicks;
      ctx.fillText(tVal.toFixed(0) + "s", x, H - pad.bottom + 16);
    }

    // Y axis left: Utilization %
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + ch - (ch * i) / 4;
      ctx.fillText((25 * i) + "%", pad.left - 6, y + 3);
    }

    // Y axis right: VRAM (GB)
    ctx.textAlign = "left";
    for (let i = 0; i <= 4; i++) {
      const y = pad.top + ch - (ch * i) / 4;
      const vramVal = (maxVramGb * i) / 4;
      ctx.fillText(vramVal.toFixed(0) + " GB", pad.left + cw + 6, y + 3);
    }

    // Axis labels
    ctx.save();
    ctx.fillStyle = "#cdd6f4";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Time", pad.left + cw / 2, H - 2);

    ctx.translate(12, pad.top + ch / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Utilization %", 0, 0);
    ctx.restore();

    ctx.save();
    ctx.fillStyle = "#cdd6f4";
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.translate(W - 8, pad.top + ch / 2);
    ctx.rotate(Math.PI / 2);
    ctx.fillText("VRAM (GB)", 0, 0);
    ctx.restore();

    // Draw lines per GPU
    for (let gi = 0; gi < gpuCount; gi++) {
      const color = colors[gi % colors.length];

      // Utilization line (solid)
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash([]);
      ctx.beginPath();
      for (let i = 0; i < this.gpuMetricsHistory.length; i++) {
        const snap = this.gpuMetricsHistory[i];
        const gpu = snap.gpus[gi];
        if (!gpu) continue;
        const x = pad.left + (times[i] / maxT) * cw;
        const y = pad.top + ch - (gpu.utilization_pct / 100) * ch;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      // VRAM line (dashed)
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 3]);
      ctx.beginPath();
      for (let i = 0; i < this.gpuMetricsHistory.length; i++) {
        const snap = this.gpuMetricsHistory[i];
        const gpu = snap.gpus[gi];
        if (!gpu) continue;
        const x = pad.left + (times[i] / maxT) * cw;
        const vramGb = gpu.memory_used_mb / 1024;
        const y = pad.top + ch - (vramGb / maxVramGb) * ch;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Legend
    const legendItems = [];
    for (let gi = 0; gi < gpuCount; gi++) {
      const color = colors[gi % colors.length];
      legendItems.push(
        h("span", { class: "gpu-legend-item" }, [
          h("span", { class: "gpu-legend-line", style: `background:${color}` }),
          ` GPU ${gi} Util`,
        ])
      );
      legendItems.push(
        h("span", { class: "gpu-legend-item" }, [
          h("span", { class: "gpu-legend-line gpu-legend-dashed", style: `border-color:${color}` }),
          ` GPU ${gi} VRAM`,
        ])
      );
    }
    this.els.gpuChartLegend.replaceChildren(...legendItems);
  }

  // ─── Drive Suite ────────────────────────────────────────────────

  async loadSuiteSceneList() {
    if (!this.scenes.length) {
      try {
        const resp = await fetch("/api/scenes");
        if (resp.ok) this.scenes = await resp.json();
      } catch (e) {}
    }
    if (!this.scenes.length) {
      this.els.suiteSceneList.replaceChildren(
        h("div", { class: "loading", text: "No scenes available" })
      );
      return;
    }
    this.els.suiteSceneList.replaceChildren(
      ...this.scenes.map((s) =>
        h("label", { class: "suite-scene-item", dataset: { scene: s.scene_id } }, [
          h("input", {
            type: "checkbox",
            value: s.scene_id,
            checked: this.suiteSelectedScenes.has(s.scene_id) ? true : null,
          }),
          h("span", { class: "suite-scene-name", text: s.scene_id }),
        ])
      )
    );

    this.els.suiteSceneList.querySelectorAll("input[type=checkbox]").forEach(cb => {
      cb.addEventListener("change", () => {
        if (cb.checked) this.suiteSelectedScenes.add(cb.value);
        else this.suiteSelectedScenes.delete(cb.value);
        this.updateSuiteStartBtn();
      });
    });
    this.updateSuiteStartBtn();
  }

  suiteToggleAll(select) {
    this.els.suiteSceneList.querySelectorAll("input[type=checkbox]").forEach(cb => {
      cb.checked = select;
      if (select) this.suiteSelectedScenes.add(cb.value);
      else this.suiteSelectedScenes.delete(cb.value);
    });
    this.updateSuiteStartBtn();
  }

  updateSuiteStartBtn() {
    if (this.els.suiteStartBtn) {
      this.els.suiteStartBtn.disabled = this.suiteSelectedScenes.size === 0;
      this.els.suiteStartBtn.textContent = this.suiteSelectedScenes.size > 0
        ? `Start Suite (${this.suiteSelectedScenes.size} scenes)`
        : "Start Suite";
    }
  }

  async startSuite() {
    const sceneIds = [...this.suiteSelectedScenes];
    const policy = this.els.suitePolicy ? this.els.suitePolicy.value : "manual";

    this.els.suiteStartBtn.disabled = true;
    this.els.suiteStartBtn.textContent = "Starting...";

    try {
      const resp = await fetch("/api/suite/launch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scene_ids: sceneIds, policy }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${resp.status}`);
      }
      this.showSuiteRunning();
      this.startSuitePoll();
    } catch (e) {
      alert("Failed to start suite: " + e.message);
      this.els.suiteStartBtn.disabled = false;
      this.updateSuiteStartBtn();
    }
  }

  // advanceSuite: rotate to the next scene in the sliding window
  async advanceSuite() {
    this.els.suiteAdvanceBtn.disabled = true;
    this.els.suiteAdvanceBtn.textContent = "Switching...";
    try {
      const resp = await fetch("/api/suite/advance", { method: "POST" });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || err.error || `HTTP ${resp.status}`);
      }
      // Immediate poll to refresh UI
      await this.pollSuiteStatus();
    } catch (e) {
      alert("Failed to advance: " + e.message);
    } finally {
      this.els.suiteAdvanceBtn.disabled = false;
      this.els.suiteAdvanceBtn.textContent = "Next Scene \u25b6";
    }
  }

  async stopSuite() {
    this.els.suiteStopBtn.disabled = true;
    try {
      await fetch("/api/suite/stop", { method: "POST" });
    } catch (e) {}
    this.resetSuiteUI();
  }

  showSuiteRunning() {
    this.els.suiteIdleContent.classList.add("hidden");
    this.els.suiteDoneContent.classList.add("hidden");
    this.els.suiteRunningContent.classList.remove("hidden");

    // Show advance button for sliding window
    if (this.els.suiteAdvanceBtn) this.els.suiteAdvanceBtn.classList.remove("hidden");
  }

  resetSuiteUI() {
    this.stopSuitePoll();
    this.els.suiteIdleContent.classList.remove("hidden");
    this.els.suiteRunningContent.classList.add("hidden");
    this.els.suiteDoneContent.classList.add("hidden");
    this.els.suiteStopBtn.disabled = false;
    this.els.suiteAdvanceBtn.disabled = false;
    this.els.suiteAdvanceBtn.textContent = "Next Scene";
    this.updateSuiteStartBtn();
  }

  startSuitePoll() {
    this.stopSuitePoll();
    this.suitePollTimer = setInterval(() => this.pollSuiteStatus(), 2000);
  }

  stopSuitePoll() {
    if (this.suitePollTimer) {
      clearInterval(this.suitePollTimer);
      this.suitePollTimer = null;
    }
  }

  async pollSuiteStatus() {
    try {
      const resp = await fetch("/api/suite/status");
      if (!resp.ok) return;
      const data = await resp.json();

      if (data.status === "idle") {
        return;
      }

      const isActive = ["warming_a", "warming_b", "warming_both", "running"].includes(data.status);
      if (isActive) {
        this.showSuiteRunning();
        const host = window.location.hostname || "localhost";
        const stacks = data.stacks || [];
        const readyCount = stacks.filter(s => s.ready).length;
        const total = stacks.length;

        const totalScenes = data.total_scenes || data.total || 0;
        const scenesDriven = data.scenes_driven || 0;
        const queueRemaining = data.queue_remaining || 0;
        const activeIndex = data.active_index || 0;

        // Status text
        let statusLabel = data.status.replace(/_/g, " ");
        if (data.status === "running") {
          statusLabel = `Scene ${scenesDriven + 1}/${totalScenes} — ${readyCount}/${total} stacks ready`;
          if (queueRemaining > 0) statusLabel += ` (${queueRemaining} queued)`;
        }
        this.els.suiteProgressText.textContent = statusLabel;
        this.els.suiteProgressBar.style.width = Math.round((scenesDriven / Math.max(totalScenes, 1)) * 100) + "%";

        // Current active port info
        const activeStack = stacks[activeIndex];
        if (activeStack) {
          this.els.suiteCurrentScene.textContent = `Active: Stack ${activeStack.label.toUpperCase()} (port ${activeStack.port}) — ${activeStack.scene_id || "loading"}${activeStack.ready ? " ✅" : " ⏳"}`;
        }

        // Show per-stack links
        const linkNodes = stacks.map((s, idx) => {
          const url = `${location.protocol}//${host}:${s.port}`;
          const status = s.finished ? `exited (${s.exit_code})` : s.ready ? "✅ ready" : "⏳ warming";
          const scene = s.scene_id ? s.scene_id.substring(0, 16) : "";
          const isActiveStack = idx === activeIndex;
          return h(
            "div",
            {
              class: "suite-stack-link",
              style: isActiveStack
                ? "background:rgba(33,150,243,0.15);border-left:3px solid #2196f3;padding-left:8px"
                : null,
            },
            [
              h("strong", { text: `Stack ${s.label.toUpperCase()}` }),
              `${isActiveStack ? " 🎯" : ""} (${scene}…) — `,
              h("a", { href: url, target: "_blank", text: `:${s.port}` }),
              ` — ${status}`,
            ]
          );
        });
        if (this.els.suiteManualLink) {
          this.els.suiteManualLink.replaceChildren(...linkNodes);
          this.els.suiteManualLink.classList.remove("hidden");
        }

        // Advance button: hide on last scene
        if (scenesDriven + 1 >= totalScenes) {
          this.els.suiteAdvanceBtn.style.display = "none";
        } else {
          this.els.suiteAdvanceBtn.style.display = "";
        }

        // Highlight active scenes in checklist
        const activeScenes = new Set(stacks.map(s => s.scene_id));
        this.els.suiteSceneList.querySelectorAll(".suite-scene-item").forEach(el => {
          el.classList.toggle("suite-active", activeScenes.has(el.dataset.scene));
        });
      }

      if (["completed", "cancelled", "failed"].includes(data.status)) {
        this.stopSuitePoll();
        this.els.suiteRunningContent.classList.add("hidden");
        this.els.suiteDoneContent.classList.remove("hidden");
        this.els.suiteDoneContent.querySelector("p").textContent =
          data.status === "completed" ? "Suite completed!" :
          data.status === "cancelled" ? "Suite cancelled." : "Suite failed.";
        this.els.suiteDoneContent.querySelector("p").style.color =
          data.status === "completed" ? "#4caf50" : "#f44336";
      }
    } catch (e) {}
  }
}

// Boot
const ui = new AlpaSimUI();
