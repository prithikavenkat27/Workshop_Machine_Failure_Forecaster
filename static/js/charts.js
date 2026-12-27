/**
 * Pure offline HTML5 Canvas line-chart renderer (zero external CDN dependencies).
 * Renders crisp HiDPI multi-series sensor charts strictly from real API arrays,
 * supporting legends, vertical regime transition lines, dashed baselines, and hover tooltips.
 */

const WMFCharts = (function () {
  function drawLineChart(canvas, config) {
    if (!canvas) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    const width = Math.max(260, Math.floor(rect.width));
    const height = Math.max(180, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;

    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pad = { top: 26, right: 16, bottom: 30, left: 52 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const xValues = config.x || [];
    const series = (config.series || []).filter((s) => s.y && s.y.length > 0);
    if (!xValues.length || !series.length) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No recorded data in selected range.", width / 2, height / 2);
      return;
    }

    // Compute bounds from actual data
    let yMin = Infinity;
    let yMax = -Infinity;
    for (const s of series) {
      for (const v of s.y) {
        if (Number.isFinite(v)) {
          if (v < yMin) yMin = v;
          if (v > yMax) yMax = v;
        }
      }
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) return;
    if (Math.abs(yMax - yMin) < 1e-6) {
      yMin -= 1;
      yMax += 1;
    } else {
      const margin = (yMax - yMin) * 0.08;
      yMin -= margin;
      yMax += margin;
    }

    const xMin = xValues[0];
    const xMax = xValues[xValues.length - 1] === xMin ? xMin + 1 : xValues[xValues.length - 1];
    const toX = (xv) => pad.left + ((xv - xMin) / (xMax - xMin)) * plotW;
    const toY = (yv) => pad.top + (1 - (yv - yMin) / (yMax - yMin)) * plotH;

    // Clear & plot background
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(pad.left, pad.top, plotW, plotH);

    // Optional shaded inactive windows (e.g., PS4 zero-reading zones)
    if (config.shadedRanges && config.shadedRanges.length) {
      ctx.fillStyle = "rgba(239, 68, 68, 0.09)";
      for (const [rs, re] of config.shadedRanges) {
        const sx = toX(rs);
        const ex = toX(re);
        ctx.fillRect(sx, pad.top, Math.max(1, ex - sx), plotH);
      }
    }

    // Horizontal grid + Y ticks
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "10.5px sans-serif";
    ctx.fillStyle = "#475569";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + ((yMax - yMin) * i) / yTicks;
      const py = toY(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(pad.left + plotW, py);
      ctx.stroke();
      const label = Math.abs(val) >= 100 ? val.toFixed(0) : Math.abs(val) >= 10 ? val.toFixed(1) : val.toFixed(2);
      ctx.fillText(label, pad.left - 6, py);
    }

    // Vertical X ticks
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xTicks = Math.min(5, xValues.length - 1);
    for (let i = 0; i <= xTicks; i++) {
      const xv = xMin + ((xMax - xMin) * i) / Math.max(1, xTicks);
      const px = toX(xv);
      ctx.strokeStyle = "#e2e8f0";
      ctx.beginPath();
      ctx.moveTo(px, pad.top);
      ctx.lineTo(px, pad.top + plotH);
      ctx.stroke();
      ctx.fillText(String(Math.round(xv)), px, pad.top + plotH + 5);
    }

    // Vertical transition markers (dashed)
    if (config.vLines && config.vLines.length) {
      ctx.save();
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      for (const vx of config.vLines) {
        if (vx >= xMin && vx <= xMax) {
          const px = toX(vx);
          ctx.beginPath();
          ctx.moveTo(px, pad.top);
          ctx.lineTo(px, pad.top + plotH);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Plot border
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.left, pad.top, plotW, plotH);

    // Draw series lines
    for (const s of series) {
      ctx.save();
      ctx.strokeStyle = s.color || "#1d5fa7";
      ctx.lineWidth = s.width || 1.7;
      if (s.dashed) ctx.setLineDash([5, 3]);
      ctx.beginPath();
      for (let i = 0; i < xValues.length; i++) {
        const px = toX(xValues[i]);
        const py = toY(s.y[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Axis labels
    if (config.xLabel) {
      ctx.fillStyle = "#64748b";
      ctx.font = "10px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(config.xLabel, pad.left + plotW, height - 3);
    }
    if (config.yUnit) {
      ctx.fillStyle = "#64748b";
      ctx.font = "10px sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(config.yUnit, pad.left + 4, pad.top + 3);
    }

    // Top inline legend
    let lx = pad.left;
    const ly = 11;
    ctx.font = "600 10.5px sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (const s of series) {
      ctx.save();
      ctx.strokeStyle = s.color || "#1d5fa7";
      ctx.lineWidth = s.width || 2;
      if (s.dashed) ctx.setLineDash([4, 2]);
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(lx + 16, ly);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = "#1e293b";
      ctx.fillText(s.label, lx + 20, ly);
      lx += ctx.measureText(s.label).width + 34;
    }

    // Save state for hover interaction
    canvas._chartData = { config, pad, plotW, plotH, xMin, xMax, yMin, yMax };
    if (!canvas._hoverBound) {
      canvas._hoverBound = true;
      canvas.addEventListener("mousemove", function (evt) {
        const st = canvas._chartData;
        if (!st) return;
        const r = canvas.getBoundingClientRect();
        const mx = evt.clientX - r.left;
        if (mx < st.pad.left || mx > st.pad.left + st.plotW) {
          hideTip(canvas);
          return;
        }
        const frac = (mx - st.pad.left) / st.plotW;
        const xs = st.config.x;
        const targetX = st.xMin + frac * (st.xMax - st.xMin);
        // Binary/linear nearest index
        let bestIdx = 0;
        let bestDist = Infinity;
        for (let i = 0; i < xs.length; i++) {
          const d = Math.abs(xs[i] - targetX);
          if (d < bestDist) { bestDist = d; bestIdx = i; }
        }
        const rows = st.config.series
          .filter((s) => s.y && s.y.length > bestIdx)
          .map((s) => `<span style="color:${s.color};font-weight:700">●</span> ${s.label}: <b>${Number(s.y[bestIdx]).toFixed(3)}</b>`)
          .join("<br>");
        const tipTitle = (st.config.xTooltipPrefix || "x=") + xs[bestIdx] + (st.config.xTooltipSuffix || "");
        showTip(canvas, mx, Math.max(8, evt.clientY - r.top - 12), `<b>${tipTitle}</b><br>${rows}`);
      });
      canvas.addEventListener("mouseleave", function () {
        hideTip(canvas);
      });
    }
  }

  function showTip(canvas, mx, my, html) {
    let tip = canvas.parentElement.querySelector(".chart-tooltip");
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-tooltip";
      tip.style.cssText =
        "position:absolute;pointer-events:none;background:rgba(15,23,42,0.93);color:#f8fafc;" +
        "font-size:11px;padding:6px 9px;border-radius:5px;z-index:20;white-space:nowrap;" +
        "box-shadow:0 3px 10px rgba(0,0,0,0.2);line-height:1.45;";
      canvas.parentElement.appendChild(tip);
    }
    tip.innerHTML = html;
    tip.style.display = "block";
    const maxLeft = Math.max(0, canvas.parentElement.clientWidth - tip.offsetWidth - 6);
    tip.style.left = Math.min(maxLeft, Math.max(6, mx + 12)) + "px";
    tip.style.top = Math.max(6, my - tip.offsetHeight) + "px";
  }

  function hideTip(canvas) {
    const tip = canvas.parentElement.querySelector(".chart-tooltip");
    if (tip) tip.style.display = "none";
  }

  return { drawLineChart };
})();
