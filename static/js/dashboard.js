/**
 * Monitoring Dashboard controller — strictly offline recorded cycle replay.
 * Zero random values, zero fake telemetry.
 */

(function () {
  let currentCycleId = 0;
  let replayList = [];
  let replayPos = 0;
  let replayTimer = null;
  let lastPayload = null;

  const btnPrev = document.getElementById("btnPrev");
  const btnNext = document.getElementById("btnNext");
  const btnPlay = document.getElementById("btnPlay");
  const btnGo = document.getElementById("btnGo");
  const cycleInput = document.getElementById("cycleInput");
  const filterMode = document.getElementById("filterMode");
  const replaySpeed = document.getElementById("replaySpeed");
  const toggleGT = document.getElementById("toggleGT");

  async function initReplayList() {
    const mode = filterMode.value;
    if (mode === "all") {
      const res = await fetch("/api/overview");
      const data = await res.json();
      replayList = Array.from({ length: data.n_cycles }, (_, i) => i);
    } else {
      const res = await fetch(`/api/cycles?split=${encodeURIComponent(mode)}&limit=2205`);
      const data = await res.json();
      replayList = data.cycles.map((c) => c.cycle_id);
    }
    const idx = replayList.indexOf(currentCycleId);
    replayPos = idx >= 0 ? idx : 0;
  }

  function formatStatusBadge(sev) {
    if (sev === "optimal") return `<span class="badge badge-optimal">Optimal</span>`;
    if (sev === "warning") return `<span class="badge badge-warning">Warning</span>`;
    return `<span class="badge badge-critical">Critical</span>`;
  }

  function renderComponents(payload) {
    const showGT = toggleGT.checked;
    const grid = document.getElementById("componentGrid");
    const order = ["cooler", "valve", "pump", "accumulator"];

    grid.innerHTML = order
      .map((key) => {
        const comp = payload.model_prediction.components[key];
        const gt = payload.validation_ground_truth[key];

        const probHtml = comp.probabilities
          .map(
            (pr) => `
            <div class="prob-row">
              <span>Class ${pr.class}</span>
              <div class="prob-track">
                <div class="prob-fill ${pr.severity}" style="width:${Math.max(0, pr.probability * 100).toFixed(1)}%"></div>
              </div>
              <span class="prob-val">${(pr.probability * 100).toFixed(1)}%</span>
            </div>`
          )
          .join("");

        const evHtml = comp.evidence_features
          .slice(0, 3)
          .map((ev) => {
            const zCls =
              ev.status === "significant_deviation"
                ? "z-high"
                : ev.status === "moderate_deviation"
                ? "z-med"
                : "z-low";
            const sign = ev.z_score >= 0 ? "+" : "";
            return `
              <div class="evidence-item">
                <span title="${ev.label}">${ev.label}</span>
                <span class="${zCls}">${ev.value} ${ev.unit} (${sign}${ev.z_score}σ)</span>
              </div>`;
          })
          .join("");

        const gtHtml = showGT
          ? `<div class="gt-box">
               <span><b>profile.txt:</b> ${gt.class} ${gt.in_held_out_test_set ? '<span class="badge badge-validation">Test Set</span>' : '<span class="badge badge-physical">Train Set</span>'}</span>
               <span>${gt.matches_prediction ? '<b style="color:#0f766e;">✓ Match</b>' : '<b style="color:#b91c1c;">✗ Mismatch</b>'}</span>
             </div>`
          : "";

        return `
          <div class="card comp-card sev-${comp.severity}">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px;">
              <div>
                <div style="font-size:11.5px;color:#64748b;font-weight:700;text-transform:uppercase;letter-spacing:0.03em;">${comp.name}</div>
                <div class="comp-status-text">${comp.predicted_label}</div>
              </div>
              ${formatStatusBadge(comp.severity)}
            </div>
            <div class="comp-meta">
              <span>${comp.model_name} &middot; Cal. Conf: <b>${(comp.confidence * 100).toFixed(1)}%</b></span>
              <span title="Held-out test multi-class Brier score">Brier: ${comp.test_brier_score}</span>
            </div>
            <div class="prob-list">${probHtml}</div>
            <div class="evidence-box">
              <div style="font-size:10.5px;font-weight:700;color:#475569;text-transform:uppercase;margin-bottom:4px;">Top Physical Evidence (vs. Optimal Baseline)</div>
              ${evHtml}
            </div>
            ${gtHtml}
          </div>`;
      })
      .join("");
  }

  function renderAlerts(payload) {
    const container = document.getElementById("alertsContainer");
    const alerts = payload.evidence_based_alerts;

    if (!alerts.length) {
      container.className = "notice notice-ok";
      container.style.marginTop = "0";
      container.innerHTML =
        `<strong>No active degradation alerts for Cycle #${payload.cycle_id}.</strong> ` +
        `All four hydraulic components are predicted optimal by the calibrated 14-physical-sensor models. ` +
        `Continue routine condition monitoring.`;
      return;
    }

    container.className = "grid-2";
    container.innerHTML = alerts
      .map((a) => {
        const evList = a.supporting_evidence.map((e) => `<li>${e}</li>`).join("");
        return `
          <div class="alert-card ${a.severity}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
              <span class="badge badge-${a.severity}">${a.severity} &middot; ${a.component}</span>
              <span style="font-size:11.5px;color:#475569;">Calibrated confidence: <b>${(a.calibrated_confidence * 100).toFixed(1)}%</b></span>
            </div>
            <div class="alert-title">${a.title}</div>
            <div style="font-size:11.5px;color:#475569;">Basis (Model Prediction): ${a.predicted_basis}</div>
            <ul class="alert-evidence">${evList}</ul>
            <div class="alert-action"><strong>Recommended Action:</strong> ${a.recommendation}</div>
          </div>`;
      })
      .join("");
  }

  function renderSensorTiles(payload) {
    const sensors = payload.measured.sensors;
    const physWrap = document.getElementById("physicalSensorGrid");
    const virtWrap = document.getElementById("virtualSensorGrid");

    const buildTile = (s) => {
      const cls = s.type === "virtual" ? "virtual" : s.is_inactive ? "inactive" : "";
      const tag = s.is_inactive
        ? `<span class="badge badge-critical">Zero</span>`
        : s.type === "virtual"
        ? `<span class="badge badge-virtual">Virtual</span>`
        : `<span style="color:#64748b;">${s.hz} Hz</span>`;
      return `
        <div class="sensor-tile ${cls}">
          <div class="sensor-top"><span>${s.sensor} &middot; ${s.quantity}</span>${tag}</div>
          <div class="sensor-val">${s.mean}<span class="sensor-unit">${s.unit}</span></div>
          <div class="sensor-range">min ${s.min} &middot; max ${s.max} &middot; std ${s.std}</div>
        </div>`;
    };

    const allList = Object.values(sensors);
    physWrap.innerHTML = allList.filter((s) => s.type === "physical").map(buildTile).join("");
    virtWrap.innerHTML = allList.filter((s) => s.type === "virtual").map(buildTile).join("");
  }

  function renderWaveforms(payload) {
    const wf = payload.measured.waveforms_1hz;
    const opt = payload.reference_optimal_waveforms_1hz;
    const secs = Array.from({ length: 60 }, (_, i) => i);
    const common = { x: secs, xLabel: "Second (0–59)", xTooltipPrefix: "t=", xTooltipSuffix: "s" };

    WMFCharts.drawLineChart(document.getElementById("wfTemp"), {
      ...common,
      yUnit: "°C",
      series: [
        { label: "TS1", y: wf.TS1, color: "#1d5fa7" },
        { label: "TS2", y: wf.TS2, color: "#0f766e" },
        { label: "TS3", y: wf.TS3, color: "#b45309" },
        { label: "TS4", y: wf.TS4, color: "#b91c1c" },
      ],
    });
    WMFCharts.drawLineChart(document.getElementById("wfPressure"), {
      ...common,
      yUnit: "bar",
      series: [
        { label: "PS1", y: wf.PS1, color: "#14213d" },
        { label: "PS2", y: wf.PS2, color: "#1d5fa7" },
        { label: "Opt PS1", y: opt.PS1.mean, color: "#0f766e", dashed: true, width: 1.4 },
      ],
    });
    WMFCharts.drawLineChart(document.getElementById("wfFlow"), {
      ...common,
      yUnit: "l/min",
      series: [
        { label: "FS1", y: wf.FS1, color: "#1d5fa7" },
        { label: "FS2", y: wf.FS2, color: "#0f766e" },
        { label: "Opt FS1", y: opt.FS1.mean, color: "#64748b", dashed: true, width: 1.4 },
      ],
    });
    WMFCharts.drawLineChart(document.getElementById("wfVib"), {
      ...common,
      yUnit: "mm/s",
      series: [
        { label: "VS1", y: wf.VS1, color: "#7c2d12" },
        { label: "Opt VS1", y: opt.VS1.mean, color: "#0f766e", dashed: true, width: 1.4 },
      ],
    });
  }

  async function loadCycle(cycleId) {
    const res = await fetch(`/api/cycle/${cycleId}`);
    if (!res.ok) return;
    const payload = await res.json();
    lastPayload = payload;
    currentCycleId = payload.cycle_id;
    cycleInput.value = currentCycleId;

    document.getElementById("activeCycleTitle").textContent = `Recorded Cycle #${payload.cycle_id}`;

    const ov = payload.model_prediction.overall_status;
    const bOv = document.getElementById("badgeOverall");
    bOv.className = `badge badge-${ov}`;
    bOv.textContent = `Overall: ${ov}`;

    const st = payload.measured.stable_flag;
    const bSt = document.getElementById("badgeStability");
    bSt.className = st === 0 ? "badge badge-optimal" : "badge badge-warning";
    bSt.textContent = st === 0 ? "Stable (flag=0)" : "Transitional (flag=1)";

    document.getElementById("badgeBlock").textContent = `Block #${payload.measured.block_id}`;

    const warnWrap = document.getElementById("channelWarnings");
    warnWrap.innerHTML = (payload.channel_warnings || [])
      .map((w) => `<div class="notice notice-warn" style="margin-top:8px;"><strong>Channel Quality Flag:</strong> ${w}</div>`)
      .join("");

    renderComponents(payload);
    renderAlerts(payload);
    renderSensorTiles(payload);
    renderWaveforms(payload);
  }

  function stepReplay(dir) {
    if (!replayList.length) return;
    replayPos = (replayPos + dir + replayList.length) % replayList.length;
    loadCycle(replayList[replayPos]);
  }

  function stopReplay() {
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = null;
      btnPlay.textContent = "▶ Play Replay";
    }
  }

  btnPrev.addEventListener("click", () => { stopReplay(); stepReplay(-1); });
  btnNext.addEventListener("click", () => { stopReplay(); stepReplay(1); });
  btnGo.addEventListener("click", () => {
    stopReplay();
    const cid = parseInt(cycleInput.value, 10);
    if (!Number.isNaN(cid)) {
      const idx = replayList.indexOf(cid);
      if (idx >= 0) replayPos = idx;
      loadCycle(cid);
    }
  });
  btnPlay.addEventListener("click", () => {
    if (replayTimer) {
      stopReplay();
    } else {
      btnPlay.textContent = "⏸ Pause Replay";
      const ms = parseInt(replaySpeed.value, 10) || 1200;
      replayTimer = setInterval(() => stepReplay(1), ms);
    }
  });
  filterMode.addEventListener("change", async () => {
    stopReplay();
    await initReplayList();
    loadCycle(replayList[0]);
  });
  replaySpeed.addEventListener("change", () => {
    if (replayTimer) {
      stopReplay();
      btnPlay.click();
    }
  });
  toggleGT.addEventListener("change", () => {
    if (lastPayload) renderComponents(lastPayload);
  });
  window.addEventListener("resize", () => {
    if (lastPayload) renderWaveforms(lastPayload);
  });

  (async function boot() {
    const ovRes = await fetch("/api/overview");
    const ov = await ovRes.json();
    const urlParams = new URLSearchParams(window.location.search);
    const requested = urlParams.get("cycle");
    currentCycleId = requested !== null ? parseInt(requested, 10) : ov.default_cycle_id;
    if (requested !== null) filterMode.value = "all";
    await initReplayList();
    loadCycle(currentCycleId);
  })();
})();
