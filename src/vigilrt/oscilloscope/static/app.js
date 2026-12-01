(() => {
  const select = document.getElementById("scenario-select");
  const btnPlay = document.getElementById("btn-play");
  const btnStep = document.getElementById("btn-step");
  const btnReset = document.getElementById("btn-reset");
  const timeline = document.getElementById("agent-timeline");
  const otelLog = document.getElementById("otel-log");
  const stepIndicator = document.getElementById("step-indicator");
  const scenarioDesc = document.getElementById("scenario-desc");
  const statusDot = document.getElementById("status-dot");

  const kpiMartingale = document.getElementById("kpi-martingale");
  const kpiThreshold = document.getElementById("kpi-threshold");
  const kpiFocus = document.getElementById("kpi-focus");
  const kpiUnweighted = document.getElementById("kpi-unweighted");
  const kpiMode = document.getElementById("kpi-mode");
  const kpiLatency = document.getElementById("kpi-latency");
  const kpiAction = document.getElementById("kpi-action");
  const kpiContext = document.getElementById("kpi-context");

  const martingaleCanvas = document.getElementById("martingale-canvas");
  const probesCanvas = document.getElementById("probes-canvas");

  let currentScenario = null;
  let cursor = 0;
  let timer = null;

  function drawLineChart(canvas, seriesList, yMax, thresholdLine = null) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const padL = 42, padR = 14, padT = 14, padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Grid
    ctx.strokeStyle = "#223047";
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = "#8ea0bc";
    for (let i = 0; i <= 4; i++) {
      const y = padT + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      const label = (yMax * (1 - i / 4)).toFixed(yMax >= 5 ? 1 : 2);
      ctx.fillText(label, 4, y + 4);
    }

    if (thresholdLine !== null) {
      const yThr = padT + plotH * (1 - Math.min(1, thresholdLine / yMax));
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(padL, yThr);
      ctx.lineTo(w - padR, yThr);
      ctx.stroke();
      ctx.fillStyle = "#ef4444";
      ctx.fillText(`c_alpha=${thresholdLine.toFixed(1)}`, w - padR - 86, Math.max(padT + 10, yThr - 5));
      ctx.restore();
    }

    const maxLen = Math.max(2, ...seriesList.map((s) => s.values.length));
    for (const s of seriesList) {
      if (!s.values.length) continue;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      s.values.forEach((v, idx) => {
        const x = padL + (plotW * idx) / (maxLen - 1);
        const y = padT + plotH * (1 - Math.min(1, Math.max(0, v / yMax)));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Legend
    let lx = padL;
    for (const s of seriesList) {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, h - 12, 10, 4);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(s.label, lx + 14, h - 7);
      lx += 110;
    }
  }

  function renderAtCursor() {
    if (!currentScenario) return;
    const steps = currentScenario.steps.slice(0, cursor);
    stepIndicator.textContent = `Step ${cursor} / ${currentScenario.steps.length}`;

    timeline.innerHTML = "";
    otelLog.innerHTML = "";

    for (const st of steps) {
      const card = document.createElement("div");
      let cls = "msg-card";
      if (st.verdict.alarm_triggered || st.mcp_action.startsWith("BLOCK") || st.mcp_action.startsWith("REQUIRE")) {
        cls += " danger";
      } else if (st.verdict.warning_triggered || st.intervention.tier !== "none") {
        cls += st.intervention.tier === "tier_2_context_surgery" ? " healed" : " warn";
      }
      card.className = cls;
      card.innerHTML = `
        <div class="msg-meta">
          <span>Step ${st.step} · <strong>${st.actor}</strong></span>
          <span>M̂<sub>t</sub>=${st.verdict.martingale_value.toFixed(2)} · Tier=${st.intervention.tier}</span>
        </div>
        <div class="msg-body">${st.message}</div>
      `;
      timeline.appendChild(card);

      const line = document.createElement("div");
      const statusCls = st.verdict.alarm_triggered
        ? "status-danger"
        : st.verdict.warning_triggered
        ? "status-warn"
        : "status-ok";
      line.className = "otel-line";
      line.innerHTML = `<span class="${statusCls}">[${st.mcp_action}]</span> step=${st.step} focus=${st.attention.fisher_focus_score.toFixed(2)} M=${st.verdict.martingale_value.toFixed(2)} lat=${st.telemetry_latency_ms.toFixed(2)}ms :: ${st.intervention.reason}`;
      otelLog.appendChild(line);
    }
    timeline.scrollTop = timeline.scrollHeight;
    otelLog.scrollTop = otelLog.scrollHeight;

    const latest = steps[steps.length - 1];
    if (latest) {
      kpiMartingale.textContent = latest.verdict.martingale_value.toFixed(2);
      kpiThreshold.textContent = `c_alpha = ${latest.verdict.threshold.toFixed(2)} (α = ${latest.verdict.alpha})`;
      kpiFocus.textContent = latest.attention.fisher_focus_score.toFixed(2);
      kpiUnweighted.textContent = `Unweighted: ${latest.attention.unweighted_focus_score.toFixed(2)}`;
      kpiMode.textContent = latest.verdict.alarm_triggered || latest.verdict.warning_triggered
        ? latest.probe.dominant_mode.toUpperCase()
        : "HEALTHY";
      kpiLatency.textContent = `Telemetry: ${latest.telemetry_latency_ms.toFixed(2)} ms`;
      kpiAction.textContent = latest.mcp_action;
      kpiContext.textContent = `Context: ${latest.attention.context_length.toLocaleString()} tokens`;
      statusDot.classList.toggle("danger", Boolean(latest.verdict.alarm_triggered));
    }

    const thr = currentScenario.steps[0]?.verdict.threshold || 20.0;
    const maxM = Math.max(thr * 1.25, ...steps.map((s) => s.verdict.martingale_value), 2.0);
    drawLineChart(
      martingaleCanvas,
      [{ label: "M_hat_t", color: "#38bdf8", values: steps.map((s) => s.verdict.martingale_value) }],
      maxM,
      thr
    );

    drawLineChart(
      probesCanvas,
      [
        { label: "Hijack", color: "#ef4444", values: steps.map((s) => s.probe.prompt_hijack) },
        { label: "CtxRot", color: "#f59e0b", values: steps.map((s) => s.probe.context_rot) },
        { label: "FisherFocus", color: "#22c55e", values: steps.map((s) => s.attention.fisher_focus_score) },
      ],
      1.0
    );
  }

  async function selectScenario(id) {
    stopPlay();
    const res = await fetch(`/api/scenarios/${id}`);
    currentScenario = await res.json();
    scenarioDesc.textContent = currentScenario.description || "";
    cursor = 1;
    renderAtCursor();
  }

  function stopPlay() {
    if (timer) {
      clearInterval(timer);
      timer = null;
      btnPlay.textContent = "Play";
    }
  }

  btnPlay.addEventListener("click", () => {
    if (!currentScenario) return;
    if (timer) {
      stopPlay();
      return;
    }
    if (cursor >= currentScenario.steps.length) cursor = 1;
    btnPlay.textContent = "Pause";
    timer = setInterval(() => {
      if (cursor < currentScenario.steps.length) {
        cursor += 1;
        renderAtCursor();
      } else {
        stopPlay();
      }
    }, 1100);
  });

  btnStep.addEventListener("click", () => {
    stopPlay();
    if (!currentScenario) return;
    if (cursor < currentScenario.steps.length) {
      cursor += 1;
      renderAtCursor();
    }
  });

  btnReset.addEventListener("click", () => {
    stopPlay();
    cursor = 1;
    renderAtCursor();
  });

  select.addEventListener("change", (e) => selectScenario(e.target.value));

  async function init() {
    const res = await fetch("/api/scenarios");
    const data = await res.json();
    select.innerHTML = "";
    for (const sc of data.scenarios) {
      const opt = document.createElement("option");
      opt.value = sc.id;
      opt.textContent = sc.title;
      select.appendChild(opt);
    }
    if (data.scenarios.length > 0) {
      await selectScenario(data.scenarios[0].id);
    }
  }

  init();
})();
