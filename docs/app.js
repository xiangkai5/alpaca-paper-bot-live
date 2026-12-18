/* Live Paper-Trading Public Dashboard & Audit Log Viewer */
(function () {
  "use strict";

  const REFRESH_SECONDS = 30;
  let currentData = null;
  let activePeriod = "daily";
  let activeChartMode = "equity";
  let activeTradeFilter = "ALL";
  let tradeSearchQuery = "";
  let activeAuditFilter = "ALL";
  let auditSearchQuery = "";
  let tzMode = "LOCAL";
  let expandedTxKeys = new Set();
  let countdown = REFRESH_SECONDS;

  const els = {
    sessionBadge: document.getElementById("session-badge"),
    guardBadge: document.getElementById("guard-badge"),
    strategyMeta: document.getElementById("strategy-meta"),
    updatedAt: document.getElementById("updated-at"),
    countdown: document.getElementById("refresh-countdown"),
    refreshBtn: document.getElementById("refresh-btn"),
    tzBtns: document.querySelectorAll(".tz-btn"),

    kpiEquity: document.getElementById("kpi-equity"),
    kpiCashSub: document.getElementById("kpi-cash-sub"),
    kpiDayTag: document.getElementById("kpi-day-tag"),
    kpiDayPnl: document.getElementById("kpi-day-pnl"),
    kpiDaySub: document.getElementById("kpi-day-sub"),
    kpiMonthTag: document.getElementById("kpi-month-tag"),
    kpiMonthPnl: document.getElementById("kpi-month-pnl"),
    kpiMonthSub: document.getElementById("kpi-month-sub"),
    kpiYearTag: document.getElementById("kpi-year-tag"),
    kpiYearPnl: document.getElementById("kpi-year-pnl"),
    kpiYearSub: document.getElementById("kpi-year-sub"),
    kpiUnrealized: document.getElementById("kpi-unrealized"),
    kpiOpenCount: document.getElementById("kpi-open-count"),

    periodTabs: document.querySelectorAll("#period-tabs .filter-btn"),
    periodChartContainer: document.getElementById("period-chart-container"),
    periodThead: document.getElementById("period-thead"),
    periodTbody: document.getElementById("period-tbody"),
    breakdownCaption: document.getElementById("breakdown-caption"),

    statWinRate: document.getElementById("stat-winrate"),
    statPf: document.getElementById("stat-pf"),
    statAvgWin: document.getElementById("stat-avg-win"),
    statAvgLoss: document.getElementById("stat-avg-loss"),
    statAvgTrade: document.getElementById("stat-avg-trade"),
    statBest: document.getElementById("stat-best"),
    statWorst: document.getElementById("stat-worst"),
    statVolume: document.getElementById("stat-volume"),

    chartTabs: document.querySelectorAll("#chart-mode-tabs .filter-btn"),
    chartHeading: document.getElementById("chart-heading"),
    chartCaption: document.getElementById("chart-caption"),
    chartContainer: document.getElementById("equity-chart-container"),
    tooltip: document.getElementById("chart-tooltip"),

    positionsBody: document.getElementById("positions-body"),
    positionsCaption: document.getElementById("positions-caption"),
    positionsExposureCaption: document.getElementById("positions-exposure-caption"),
    openOrdersSection: document.getElementById("open-orders-section"),
    ordersCaption: document.getElementById("orders-caption"),
    ordersBody: document.getElementById("orders-body"),

    thTimeCol: document.getElementById("th-time-col"),
    tradesBody: document.getElementById("trades-body"),
    tradesCaption: document.getElementById("trades-caption"),
    tradeFilterBtns: document.querySelectorAll("#trade-filter-tabs .filter-btn"),
    tradeSearchInput: document.getElementById("trade-search"),

    auditList: document.getElementById("audit-list"),
    auditCaption: document.getElementById("audit-caption"),
    auditFilterBtns: document.querySelectorAll("#audit-filter-tabs .filter-btn"),
    auditSearchInput: document.getElementById("audit-search"),
  };

  function parseNumeric(val) {
    if (val === null || val === undefined || val === "") return null;
    const cleaned = String(val).replace(/[$,+%]/g, "").trim();
    if (!cleaned) return null;
    const n = Number(cleaned);
    return Number.isNaN(n) ? null : n;
  }

  function fmtMoney(val, showSign = false) {
    const num = parseNumeric(val);
    if (num === null) return "—";
    const sign = showSign ? (num > 0 ? "+" : num < 0 ? "-" : "") : num < 0 ? "-" : "";
    return `${sign}$${Math.abs(num).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })}`;
  }

  function fmtPct(val, showSign = true) {
    const num = parseNumeric(val);
    if (num === null) return "—";
    const sign = showSign && num > 0 ? "+" : "";
    return `${sign}${num.toFixed(2)}%`;
  }

  function pnlClass(val) {
    const num = parseNumeric(val);
    if (num === null || num === 0) return "";
    return num > 0 ? "num-pos" : "num-neg";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatTimestamp(raw) {
    if (!raw) return "—";
    const s = String(raw).trim();
    const iso = s.includes("T") ? (s.endsWith("Z") || s.includes("+") ? s : `${s}Z`) : `${s.replace(" ", "T")}Z`;
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return s;
    if (tzMode === "UTC") {
      return dt.toISOString().replace("T", " ").slice(0, 19);
    }
    const pad = (n) => String(n).padStart(2, "0");
    return `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())} ${pad(
      dt.getHours()
    )}:${pad(dt.getMinutes())}:${pad(dt.getSeconds())}`;
  }

  function getTzShortLabel() {
    if (tzMode === "UTC") return "UTC";
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
      const offsetMin = -new Date().getTimezoneOffset();
      const sign = offsetMin >= 0 ? "+" : "-";
      const hrs = Math.floor(Math.abs(offsetMin) / 60);
      return tz ? `UTC${sign}${hrs}` : "Local";
    } catch {
      return "Local";
    }
  }

  function showTooltip(event, html) {
    if (!els.tooltip) return;
    els.tooltip.innerHTML = html;
    els.tooltip.hidden = false;
    const pad = 14;
    const rect = els.tooltip.getBoundingClientRect();
    let x = event.clientX + pad;
    let y = event.clientY - rect.height - 10;
    if (x + rect.width > window.innerWidth - 10) {
      x = event.clientX - rect.width - pad;
    }
    if (y < 10) {
      y = event.clientY + pad;
    }
    els.tooltip.style.left = `${Math.max(8, x)}px`;
    els.tooltip.style.top = `${Math.max(8, y)}px`;
  }

  function hideTooltip() {
    if (els.tooltip) els.tooltip.hidden = true;
  }

  /* ---------- Period P&L Breakdown (Day / Month / Year / Week / Ticker) ---------- */

  function renderPeriodChart(rows, isSymbolMode) {
    if (!rows || !rows.length) {
      els.periodChartContainer.innerHTML =
        '<div class="empty-row">No period performance data yet.</div>';
      return;
    }

    const displayRows = isSymbolMode ? rows.slice(0, 14) : rows.slice(-14);
    const vals = displayRows.map((r) => Number(isSymbolMode ? r.net_pnl : r.total_pnl) || 0);
    const maxAbs = Math.max(...vals.map((v) => Math.abs(v)), 25);

    const width = 960;
    const height = 156;
    const pad = { top: 20, right: 20, bottom: 28, left: 74 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const hasPos = vals.some((v) => v > 0);
    const hasNeg = vals.some((v) => v < 0);
    const yMax = hasPos ? maxAbs * 1.15 : maxAbs * 0.25;
    const yMin = hasNeg ? -maxAbs * 1.15 : -maxAbs * 0.15;
    const zeroY = pad.top + ((yMax - 0) / (yMax - yMin)) * plotH;

    const slotW = plotW / Math.max(displayRows.length, 1);
    const barW = Math.min(54, Math.max(14, slotW * 0.56));

    const yTicks = [yMax, 0, yMin].filter((v, idx, arr) => idx === arr.indexOf(v));
    const grid = yTicks
      .map((tv) => {
        const y = pad.top + ((yMax - tv) / (yMax - yMin)) * plotH;
        const stroke = tv === 0 ? "#cfc8b6" : "#ece9df";
        const sw = tv === 0 ? "1.3" : "1";
        return `
          <line x1="${pad.left}" y1="${y.toFixed(1)}" x2="${width - pad.right}" y2="${y.toFixed(
          1
        )}" stroke="${stroke}" stroke-width="${sw}" />
          <text x="${pad.left - 8}" y="${(y + 4).toFixed(
          1
        )}" text-anchor="end" class="chart-axis-label">${fmtMoney(tv, tv !== 0)}</text>
        `;
      })
      .join("");

    const bars = displayRows
      .map((row, i) => {
        const val = Number(isSymbolMode ? row.net_pnl : row.total_pnl) || 0;
        const cx = pad.left + i * slotW + slotW / 2;
        const x = cx - barW / 2;
        const valY = pad.top + ((yMax - val) / (yMax - yMin)) * plotH;
        const rectY = Math.min(zeroY, valY);
        const rectH = Math.max(3, Math.abs(valY - zeroY));
        const fill = val >= 0 ? "#0a7c51" : "#c42b2b";
        const label = isSymbolMode ? row.symbol : row.label || row.period;
        const valTextY = val >= 0 ? rectY - 5 : rectY + rectH + 12;

        return `
          <g class="bar-group" data-idx="${i}">
            <rect class="bar-rect" x="${x.toFixed(1)}" y="${rectY.toFixed(
          1
        )}" width="${barW.toFixed(1)}" height="${rectH.toFixed(1)}" rx="3" fill="${fill}" />
            <text x="${cx.toFixed(1)}" y="${Math.max(12, Math.min(height - 30, valTextY)).toFixed(
          1
        )}" text-anchor="middle" class="chart-axis-label" style="fill:${fill};font-weight:600">${fmtMoney(
          val,
          true
        )}</text>
            <text x="${cx.toFixed(1)}" y="${height - 8}" text-anchor="middle" class="chart-axis-label">${escapeHtml(
          label
        )}</text>
          </g>
        `;
      })
      .join("");

    els.periodChartContainer.innerHTML = `
      <svg class="period-bar-svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Profit Breakdown Bar Chart">
        ${grid}
        ${bars}
      </svg>
    `;

    els.periodChartContainer.querySelectorAll(".bar-group").forEach((g) => {
      const idx = Number(g.dataset.idx);
      const row = displayRows[idx];
      g.addEventListener("mousemove", (ev) => {
        if (isSymbolMode) {
          const netCls = row.net_pnl >= 0 ? "tt-pos" : "tt-neg";
          showTooltip(
            ev,
            `<div class="tt-title">${escapeHtml(row.symbol)}</div>` +
              `<div>Net P&amp;L: <span class="${netCls}">${fmtMoney(row.net_pnl, true)}</span></div>` +
              `<div>Realized: ${fmtMoney(row.realized_pnl, true)} (${row.closed_trades} closed)</div>` +
              `<div>Open Unrealized: ${fmtMoney(row.unrealized_pnl, true)}</div>`
          );
        } else {
          const totCls = row.total_pnl >= 0 ? "tt-pos" : "tt-neg";
          showTooltip(
            ev,
            `<div class="tt-title">${escapeHtml(row.label || row.period)}${
              row.is_current ? " (Current)" : ""
            }</div>` +
              `<div>Total P&amp;L: <span class="${totCls}">${fmtMoney(row.total_pnl, true)}</span></div>` +
              `<div>Realized: ${fmtMoney(row.realized_pnl, true)} · Unrealized: ${fmtMoney(
                row.unrealized_pnl,
                true
              )}</div>` +
              `<div>Trades: ${row.trades} (${row.wins}W / ${row.losses}L · ${row.win_rate_pct}%)</div>`
          );
        }
      });
      g.addEventListener("mouseleave", hideTooltip);
    });
  }

  function renderPeriodBreakdown(breakdown) {
    const bd = breakdown || {};
    const isSym = activePeriod === "by_symbol";
    const rows = bd[activePeriod] || [];

    const captions = {
      daily: "Profit by trading day (Realized + today's live open P&L)",
      monthly: "Profit by calendar month (MTD includes current open P&L)",
      yearly: "Profit by calendar year (YTD includes current open P&L)",
      weekly: "Profit by ISO calendar week",
      by_symbol: "Net realized + open unrealized P&L grouped by ticker symbol",
    };
    els.breakdownCaption.textContent = captions[activePeriod] || "";

    renderPeriodChart(rows, isSym);

    if (isSym) {
      els.periodThead.innerHTML = `
        <tr>
          <th>Symbol</th>
          <th class="num">Closed Trades</th>
          <th class="num">W / L</th>
          <th class="num">Win Rate</th>
          <th class="num">Avg Entry</th>
          <th class="num">Avg Exit</th>
          <th class="num">Open Qty</th>
          <th class="num">Realized P&amp;L</th>
          <th class="num">Open Unrealized</th>
          <th class="num">Net Ticker P&amp;L</th>
        </tr>
      `;
      if (!rows.length) {
        els.periodTbody.innerHTML =
          '<tr><td colspan="10" class="empty-row">No ticker activity yet.</td></tr>';
        return;
      }
      els.periodTbody.innerHTML = rows
        .map((r) => {
          const rCls = pnlClass(r.realized_pnl);
          const uCls = pnlClass(r.unrealized_pnl);
          const nCls = pnlClass(r.net_pnl);
          return `
            <tr>
              <td class="sym-cell">${escapeHtml(r.symbol)}</td>
              <td class="num">${r.closed_trades}</td>
              <td class="num">${r.wins}W / ${r.losses}L</td>
              <td class="num">${r.closed_trades > 0 ? `${r.win_rate_pct}%` : "—"}</td>
              <td class="num">${r.avg_entry_price ? fmtMoney(r.avg_entry_price) : "—"}</td>
              <td class="num">${r.avg_exit_price ? fmtMoney(r.avg_exit_price) : "—"}</td>
              <td class="num">${r.open_qty > 0 ? escapeHtml(r.open_qty) : "—"}</td>
              <td class="num ${rCls}">${fmtMoney(r.realized_pnl, true)}</td>
              <td class="num ${uCls}">${r.open_qty > 0 ? fmtMoney(r.unrealized_pnl, true) : "—"}</td>
              <td class="num ${nCls}"><strong>${fmtMoney(r.net_pnl, true)}</strong></td>
            </tr>
          `;
        })
        .join("");
      return;
    }

    els.periodThead.innerHTML = `
      <tr>
        <th>Period</th>
        <th class="num">Closed Trades</th>
        <th class="num">W / L</th>
        <th class="num">Win Rate</th>
        <th class="num">Best Trade</th>
        <th class="num">Worst Trade</th>
        <th class="num">Realized P&amp;L</th>
        <th class="num">Open Unrealized</th>
        <th class="num">Total Period P&amp;L</th>
        <th class="num">Cumulative Realized</th>
      </tr>
    `;

    if (!rows.length) {
      els.periodTbody.innerHTML =
        '<tr><td colspan="10" class="empty-row">No completed periods recorded yet.</td></tr>';
      return;
    }

    // Show newest period at top of the table
    const tableRows = [...rows].reverse();
    els.periodTbody.innerHTML = tableRows
      .map((r) => {
        const realCls = pnlClass(r.realized_pnl);
        const unCls = pnlClass(r.unrealized_pnl);
        const totCls = pnlClass(r.total_pnl);
        const cumCls = pnlClass(r.cumulative_realized_pnl);
        return `
          <tr class="${r.is_current ? "row-current" : ""}">
            <td class="sym-cell">${escapeHtml(r.label || r.period)}${
          r.is_current ? ' <span class="kpi-period-tag">Current</span>' : ""
        }</td>
            <td class="num">${r.trades}</td>
            <td class="num">${r.wins}W / ${r.losses}L</td>
            <td class="num">${r.trades > 0 ? `${r.win_rate_pct}%` : "—"}</td>
            <td class="num ${pnlClass(r.best_trade_pnl)}">${
          r.best_trade_pnl !== null && r.best_trade_pnl !== undefined
            ? fmtMoney(r.best_trade_pnl, true)
            : "—"
        }</td>
            <td class="num ${pnlClass(r.worst_trade_pnl)}">${
          r.worst_trade_pnl !== null && r.worst_trade_pnl !== undefined
            ? fmtMoney(r.worst_trade_pnl, true)
            : "—"
        }</td>
            <td class="num ${realCls}">${fmtMoney(r.realized_pnl, true)}</td>
            <td class="num ${unCls}">${r.is_current ? fmtMoney(r.unrealized_pnl, true) : "—"}</td>
            <td class="num ${totCls}"><strong>${fmtMoney(r.total_pnl, true)}</strong></td>
            <td class="num ${cumCls}"><span class="cum-pill ${cumCls}">${fmtMoney(
          r.cumulative_realized_pnl,
          true
        )}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  /* ---------- Interactive Line Chart (Equity Curve / Cumulative Profit per Trade) ---------- */

  function renderInteractiveChart(data) {
    const isProfit = activeChartMode === "profit";
    els.chartHeading.textContent = isProfit
      ? "Cumulative Realized Profit After Each Transaction"
      : "Paper Account Equity Curve";
    els.chartCaption.textContent = isProfit
      ? "Running realized profit step-by-step across closed trades · Hover to inspect each trade"
      : "Live account equity snapshots · Hover over any point to inspect exact timestamp and balance";

    const series = isProfit
      ? (data.pnl_breakdown && data.pnl_breakdown.profit_curve) || []
      : data.equity_history || [];

    if (!series || series.length < 2) {
      els.chartContainer.innerHTML = `<div class="empty-row">${
        isProfit
          ? "Complete at least 1 closed transaction to draw the cumulative profit curve."
          : "Waiting for more equity snapshots to draw the equity curve…"
      }</div>`;
      return;
    }

    const width = 960;
    const height = 205;
    const pad = { top: 20, right: 24, bottom: 28, left: 78 };
    const values = series.map((p) => Number(isProfit ? p.cumulative_pnl : p.equity));
    const minVal = Math.min(...values);
    const maxVal = Math.max(...values);
    const span = Math.max(maxVal - minVal, isProfit ? 20 : 50);
    const yMin = minVal - span * 0.14;
    const yMax = maxVal + span * 0.14;

    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const coords = series.map((p, idx) => {
      const x = pad.left + (idx / Math.max(series.length - 1, 1)) * plotW;
      const val = Number(isProfit ? p.cumulative_pnl : p.equity);
      const y = pad.top + ((yMax - val) / (yMax - yMin)) * plotH;
      return { x, y, val, raw: p };
    });

    const lineD = coords
      .map((c, i) => `${i === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
      .join(" ");
    const baseY = isProfit
      ? Math.max(pad.top, Math.min(height - pad.bottom, pad.top + ((yMax - 0) / (yMax - yMin)) * plotH))
      : height - pad.bottom;
    const areaD = `${lineD} L ${coords[coords.length - 1].x.toFixed(1)} ${baseY.toFixed(
      1
    )} L ${coords[0].x.toFixed(1)} ${baseY.toFixed(1)} Z`;

    const isUp = values[values.length - 1] >= values[0];
    const strokeColor = isUp ? "#0a7c51" : "#c42b2b";
    const fillColor = isUp ? "rgba(10, 124, 81, 0.10)" : "rgba(196, 43, 43, 0.10)";

    const ticks = [yMax, (yMax + yMin) / 2, yMin];
    const gridLines = ticks
      .map((tv) => {
        const ty = pad.top + ((yMax - tv) / (yMax - yMin)) * plotH;
        return `
          <line x1="${pad.left}" y1="${ty.toFixed(1)}" x2="${width - pad.right}" y2="${ty.toFixed(
          1
        )}" stroke="#eceae2" stroke-width="1" />
          <text x="${pad.left - 8}" y="${(ty + 4).toFixed(
          1
        )}" text-anchor="end" class="chart-axis-label">${fmtMoney(tv, isProfit)}</text>
        `;
      })
      .join("");

    const zeroLine =
      isProfit && yMin < 0 && yMax > 0
        ? `<line x1="${pad.left}" y1="${baseY.toFixed(1)}" x2="${width - pad.right}" y2="${baseY.toFixed(
            1
          )}" stroke="#c7c1b0" stroke-dasharray="4 3" stroke-width="1.2" />`
        : "";

    const dots = isProfit
      ? coords
          .map(
            (c, i) =>
              `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="${
                i === coords.length - 1 ? 4.5 : 3.2
              }" fill="${c.val >= 0 ? "#0a7c51" : "#c42b2b"}" stroke="#ffffff" stroke-width="1.6" />`
          )
          .join("")
      : `<circle cx="${coords[coords.length - 1].x.toFixed(1)}" cy="${coords[
          coords.length - 1
        ].y.toFixed(1)}" r="4.5" fill="${strokeColor}" stroke="#ffffff" stroke-width="2" />`;

    const firstLabel = isProfit
      ? "Start"
      : `${formatTimestamp(series[0].t).slice(5, 16)} ${getTzShortLabel()}`;
    const lastLabel = isProfit
      ? `Tx #${series[series.length - 1].tx}`
      : `${formatTimestamp(series[series.length - 1].t).slice(5, 16)} ${getTzShortLabel()}`;

    els.chartContainer.innerHTML = `
      <svg class="equity-svg" id="interactive-line-svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" role="img" aria-label="${escapeHtml(
      els.chartHeading.textContent
    )}">
        ${gridLines}
        ${zeroLine}
        <path d="${areaD}" fill="${fillColor}" />
        <path d="${lineD}" fill="none" stroke="${strokeColor}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" />
        ${dots}
        <line id="chart-crosshair" x1="0" y1="${pad.top}" x2="0" y2="${
      height - pad.bottom
    }" stroke="#7b8089" stroke-dasharray="3 3" stroke-width="1" visibility="hidden" />
        <circle id="chart-hover-dot" cx="0" cy="0" r="5" fill="${strokeColor}" stroke="#ffffff" stroke-width="2" visibility="hidden" />
        <text x="${pad.left}" y="${height - 6}" class="chart-axis-label">${escapeHtml(firstLabel)}</text>
        <text x="${width - pad.right}" y="${height - 6}" text-anchor="end" class="chart-axis-label">${escapeHtml(lastLabel)}</text>
      </svg>
    `;

    const svg = document.getElementById("interactive-line-svg");
    const crosshair = document.getElementById("chart-crosshair");
    const hoverDot = document.getElementById("chart-hover-dot");

    svg.addEventListener("mousemove", (ev) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((ev.clientX - rect.left) / rect.width) * width;
      let nearest = coords[0];
      let bestDist = Infinity;
      for (const c of coords) {
        const d = Math.abs(c.x - relX);
        if (d < bestDist) {
          bestDist = d;
          nearest = c;
        }
      }
      crosshair.setAttribute("x1", nearest.x.toFixed(1));
      crosshair.setAttribute("x2", nearest.x.toFixed(1));
      crosshair.setAttribute("visibility", "visible");
      hoverDot.setAttribute("cx", nearest.x.toFixed(1));
      hoverDot.setAttribute("cy", nearest.y.toFixed(1));
      hoverDot.setAttribute("visibility", "visible");

      if (isProfit) {
        const r = nearest.raw;
        const pCls = r.trade_pnl >= 0 ? "tt-pos" : "tt-neg";
        const cCls = r.cumulative_pnl >= 0 ? "tt-pos" : "tt-neg";
        showTooltip(
          ev,
          r.tx === 0
            ? `<div class="tt-title">Baseline (Before Trades)</div><div>Cumulative Profit: $0.00</div>`
            : `<div class="tt-title">Tx #${r.tx} · ${escapeHtml(r.symbol)}</div>` +
                `<div>${escapeHtml(formatTimestamp(r.t))} ${getTzShortLabel()}</div>` +
                `<div>Entry ${fmtMoney(r.entry_price)} → Exit ${fmtMoney(r.exit_price)} (${r.qty} sh)</div>` +
                `<div>Trade P&amp;L: <span class="${pCls}">${fmtMoney(r.trade_pnl, true)} (${fmtPct(
                  r.pnl_pct
                )})</span></div>` +
                `<div>Profit After Tx: <span class="${cCls}">${fmtMoney(
                  r.cumulative_pnl,
                  true
                )}</span></div>`
        );
      } else {
        const delta = nearest.val - values[0];
        const dCls = delta >= 0 ? "tt-pos" : "tt-neg";
        showTooltip(
          ev,
          `<div class="tt-title">${escapeHtml(formatTimestamp(nearest.raw.t))} ${getTzShortLabel()}</div>` +
            `<div>Equity: <strong>${fmtMoney(nearest.val)}</strong></div>` +
            `<div>vs Window Start: <span class="${dCls}">${fmtMoney(delta, true)}</span></div>`
        );
      }
    });

    svg.addEventListener("mouseleave", () => {
      crosshair.setAttribute("visibility", "hidden");
      hoverDot.setAttribute("visibility", "hidden");
      hideTooltip();
    });
  }

  /* ---------- Active Positions & Open Orders ---------- */

  function renderPositions(positions, openOrders) {
    const list = positions || [];
    const totalValue = list.reduce((acc, p) => acc + (Number(p.market_value) || 0), 0);
    els.positionsCaption.textContent = `${list.length} active position${list.length === 1 ? "" : "s"}`;
    els.positionsExposureCaption.textContent = `Total Market Value: ${fmtMoney(totalValue)}`;

    if (!list.length) {
      els.positionsBody.innerHTML =
        '<tr><td colspan="11" class="empty-row">No open paper positions right now.</td></tr>';
    } else {
      els.positionsBody.innerHTML = list
        .map((p) => {
          const cls = pnlClass(p.unrealized_pnl);
          const move =
            p.price_move !== undefined && p.price_move !== null
              ? p.price_move
              : Number(p.current_price) - Number(p.entry_price);
          const cost =
            p.cost_basis !== undefined && p.cost_basis !== null
              ? p.cost_basis
              : Number(p.entry_price) * Number(p.qty);

          let rangeHtml = "—";
          if (p.stop_loss && p.take_profit && p.take_profit > p.stop_loss) {
            const span = p.take_profit - p.stop_loss;
            const curPct = Math.max(0, Math.min(100, ((p.current_price - p.stop_loss) / span) * 100));
            const entPct = Math.max(0, Math.min(100, ((p.entry_price - p.stop_loss) / span) * 100));
            rangeHtml = `
              <div class="range-track" title="SL ${fmtMoney(p.stop_loss)} · Entry ${fmtMoney(
              p.entry_price
            )} · Current ${fmtMoney(p.current_price)} · TP ${fmtMoney(p.take_profit)}">
                <div class="range-fill" style="width:${curPct.toFixed(1)}%"></div>
                <div class="range-entry-tick" style="left:${entPct.toFixed(1)}%"></div>
                <div class="range-marker" style="left:${curPct.toFixed(1)}%"></div>
              </div>
              <div class="range-labels">
                <span>${fmtMoney(p.stop_loss)}</span>
                <span>${fmtMoney(p.take_profit)}</span>
              </div>
            `;
          }

          return `
            <tr>
              <td class="sym-cell">${escapeHtml(p.symbol)}</td>
              <td class="num">${escapeHtml(p.qty)}</td>
              <td class="num">${fmtMoney(p.entry_price)}</td>
              <td class="num"><strong>${fmtMoney(p.current_price)}</strong></td>
              <td class="num ${cls}">${fmtMoney(move, true)}</td>
              <td class="num">${fmtMoney(cost)} <span class="sub-val">→ ${fmtMoney(
            p.market_value
          )}</span></td>
              <td class="num">${p.stop_loss ? fmtMoney(p.stop_loss) : "—"}</td>
              <td class="num">${p.take_profit ? fmtMoney(p.take_profit) : "—"}</td>
              <td class="range-cell">${rangeHtml}</td>
              <td class="num">${escapeHtml(p.hold_duration || "—")}</td>
              <td class="num ${cls}"><strong>${fmtMoney(p.unrealized_pnl, true)}</strong><span class="sub-val">${fmtPct(
            p.unrealized_pnl_pct
          )}</span></td>
            </tr>
          `;
        })
        .join("");
    }

    const orders = openOrders || [];
    if (orders.length > 0) {
      els.openOrdersSection.hidden = false;
      els.ordersCaption.textContent = `${orders.length} open order${orders.length === 1 ? "" : "s"}`;
      els.ordersBody.innerHTML = orders
        .map((o) => {
          const sideBadge = o.side === "BUY" ? "badge-buy" : "badge-sell";
          return `
            <tr>
              <td class="num" style="text-align:left;color:var(--text-muted)">${escapeHtml(o.order_id)}</td>
              <td class="sym-cell">${escapeHtml(o.symbol)}</td>
              <td><span class="badge ${sideBadge}">${escapeHtml(o.side)}</span></td>
              <td class="num">${escapeHtml(o.qty)}</td>
              <td>${escapeHtml(o.type)}</td>
              <td class="num">${o.limit_price ? fmtMoney(o.limit_price) : "—"}</td>
              <td class="num">${o.stop_price ? fmtMoney(o.stop_price) : "—"}</td>
              <td><span class="badge badge-neutral">${escapeHtml(o.status)}</span></td>
            </tr>
          `;
        })
        .join("");
    } else {
      els.openOrdersSection.hidden = true;
    }
  }

  /* ---------- Detailed Transaction Ledger ("Profit After Each Transaction") ---------- */

  function renderTrades(trades) {
    if (els.thTimeCol) {
      els.thTimeCol.textContent = `Time (${getTzShortLabel()})`;
    }

    const list = trades || [];
    const filtered = list.filter((t) => {
      const status = (t.Status || "").toUpperCase();
      const pnlVal = parseNumeric(t["Profit/Loss ($)"]);
      if (activeTradeFilter === "OPEN" && status !== "OPEN") return false;
      if (activeTradeFilter === "CLOSED" && status !== "CLOSED") return false;
      if (activeTradeFilter === "WINS" && !(status === "CLOSED" && pnlVal !== null && pnlVal > 0)) {
        return false;
      }
      if (activeTradeFilter === "LOSSES" && !(status === "CLOSED" && pnlVal !== null && pnlVal < 0)) {
        return false;
      }
      if (tradeSearchQuery) {
        const hay = `${t.Symbol || ""} ${t.Reason || ""} ${t["Order ID"] || ""} ${t.Action || ""}`.toLowerCase();
        if (!hay.includes(tradeSearchQuery)) return false;
      }
      return true;
    });

    els.tradesCaption.textContent = `Showing ${filtered.length} of ${list.length} transactions · Click any row for full execution details`;

    if (!filtered.length) {
      els.tradesBody.innerHTML =
        '<tr><td colspan="13" class="empty-row">No matching transactions recorded yet.</td></tr>';
      return;
    }

    const htmlParts = [];
    for (const t of filtered) {
      const txKey = `${t.tx_number || ""}-${t["Order ID"] || ""}-${t["Time (UTC)"] || ""}`;
      const isExpanded = expandedTxKeys.has(txKey);
      const action = (t.Action || "").toUpperCase();
      const status = (t.Status || "").toUpperCase();
      const actionBadge = action === "BUY" ? "badge-buy" : "badge-sell";
      const statusBadge =
        status === "OPEN" ? "badge-open" : status === "CLOSED" ? "badge-closed" : "badge-filled";

      const pCls = pnlClass(t["Profit/Loss ($)"]);
      const cCls = pnlClass(t["Cumulative P&L ($)"]);
      const mCls = pnlClass(t["Price Move ($)"]);

      const entryNum = parseNumeric(t["Entry Price"]);
      const exitNum = parseNumeric(t["Exit Price"]);
      const currNum = parseNumeric(t["Current Price"]);
      const qtyNum = parseNumeric(t.Qty);
      const dispPrice = status === "CLOSED" && exitNum !== null ? exitNum : currNum;
      const notional =
        parseNumeric(t["Notional ($)"]) ?? (entryNum !== null && qtyNum !== null ? entryNum * qtyNum : null);
      const proceeds =
        status === "CLOSED" && exitNum !== null && qtyNum !== null ? exitNum * qtyNum : null;

      htmlParts.push(`
        <tr class="tx-row ${isExpanded ? "expanded" : ""}" data-tx-key="${escapeHtml(txKey)}">
          <td class="num" style="color:var(--text-muted)">${escapeHtml(t.tx_number || "—")}</td>
          <td class="num" style="text-align:left;color:var(--text-secondary)">${escapeHtml(
            formatTimestamp(t["Time (UTC)"])
          )}</td>
          <td class="sym-cell">${escapeHtml(t.Symbol)}</td>
          <td><span class="badge ${actionBadge}">${escapeHtml(action)}</span></td>
          <td class="num">${escapeHtml(t.Qty)}</td>
          <td class="num">${fmtMoney(entryNum)}</td>
          <td class="num"><strong>${fmtMoney(dispPrice)}</strong></td>
          <td class="num ${mCls}">${
        t["Price Move ($)"] ? fmtMoney(t["Price Move ($)"], true) : "—"
      }</td>
          <td class="num">${fmtMoney(notional)}</td>
          <td class="num ${pCls}"><strong>${fmtMoney(
        t["Profit/Loss ($)"],
        true
      )}</strong><span class="sub-val">${fmtPct(t["Profit/Loss (%)"])}</span></td>
          <td class="num"><span class="cum-pill ${cCls}">${fmtMoney(
        t["Cumulative P&L ($)"],
        true
      )}</span></td>
          <td class="num">${escapeHtml(t["Hold Duration"] || "—")}</td>
          <td><span class="badge ${statusBadge}">${escapeHtml(status)}</span></td>
        </tr>
      `);

      if (isExpanded) {
        htmlParts.push(`
          <tr class="tx-detail-row">
            <td colspan="13">
              <div class="tx-detail-panel">
                <div class="tx-detail-grid">
                  <div class="tx-detail-item"><span class="tx-detail-k">Entry Price</span><span class="tx-detail-v">${fmtMoney(
                    entryNum
                  )}</span></div>
                  <div class="tx-detail-item"><span class="tx-detail-k">${
                    status === "CLOSED" ? "Exit Price" : "Current Price"
                  }</span><span class="tx-detail-v">${fmtMoney(dispPrice)}</span></div>
                  <div class="tx-detail-item"><span class="tx-detail-k">Cost Basis</span><span class="tx-detail-v">${fmtMoney(
                    notional
                  )}</span></div>
                  <div class="tx-detail-item"><span class="tx-detail-k">${
                    status === "CLOSED" ? "Exit Proceeds" : "Stop Loss / Take Profit"
                  }</span><span class="tx-detail-v">${
          status === "CLOSED"
            ? fmtMoney(proceeds)
            : `${fmtMoney(t["Stop Loss"])} / ${fmtMoney(t["Take Profit"])}`
        }</span></div>
                  <div class="tx-detail-item"><span class="tx-detail-k">Profit After Tx</span><span class="tx-detail-v ${cCls}">${fmtMoney(
          t["Cumulative P&L ($)"],
          true
        )}</span></div>
                  <div class="tx-detail-item"><span class="tx-detail-k">Order ID · Session</span><span class="tx-detail-v">${escapeHtml(
                    t["Order ID"] || "—"
                  )} · ${escapeHtml(t.Session || "—")}</span></div>
                </div>
                <div class="tx-reason-box"><strong>Reason / Execution Notes:</strong> ${escapeHtml(
                  t.Reason || "No additional notes recorded."
                )}</div>
              </div>
            </td>
          </tr>
        `);
      }
    }

    els.tradesBody.innerHTML = htmlParts.join("");
    els.tradesBody.querySelectorAll("tr.tx-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        const key = tr.dataset.txKey;
        if (expandedTxKeys.has(key)) {
          expandedTxKeys.delete(key);
        } else {
          expandedTxKeys.add(key);
        }
        renderTrades(currentData ? currentData.trades || [] : []);
      });
    });
  }

  /* ---------- Live Detailed Audit Log Viewer ---------- */

  function renderAuditLog(events) {
    const list = events || [];
    const filtered = list.filter((ev) => {
      const cat = (ev.category || "SYSTEM").toUpperCase();
      if (activeAuditFilter === "TRADES" && cat !== "FILL" && cat !== "ORDER") return false;
      if (activeAuditFilter === "PNL" && cat !== "PNL") return false;
      if (activeAuditFilter === "DECISIONS" && cat !== "STRATEGY" && cat !== "RISK") return false;
      if (activeAuditFilter === "SYSTEM" && cat !== "SYSTEM" && cat !== "CYCLE" && cat !== "BREAKER") {
        return false;
      }
      if (auditSearchQuery) {
        const hay = `${ev.event_type} ${ev.symbol} ${ev.summary} ${JSON.stringify(
          ev.fields || {}
        )}`.toLowerCase();
        if (!hay.includes(auditSearchQuery)) return false;
      }
      return true;
    });

    els.auditCaption.textContent = `Showing ${filtered.length} of ${list.length} recent audit events (${getTzShortLabel()})`;

    if (!filtered.length) {
      els.auditList.innerHTML =
        '<div class="empty-row">No matching audit log events yet.</div>';
      return;
    }

    const badgeClassMap = {
      FILL: "badge-fill",
      ORDER: "badge-order",
      PNL: "badge-pnl",
      BREAKER: "badge-breaker",
      STRATEGY: "badge-neutral",
      RISK: "badge-neutral",
      CYCLE: "badge-neutral",
      SYSTEM: "badge-neutral",
    };

    const highlightKeys = [
      "side",
      "qty",
      "entry_price",
      "exit_price",
      "fill_price",
      "price_move",
      "notional",
      "realized_pnl",
      "pnl_pct",
      "profit_after_tx",
      "day_pnl",
      "month_pnl",
      "year_pnl",
      "equity",
      "open_unrealized",
      "win_rate",
      "sl",
      "tp",
      "rr",
      "hold",
      "verdict",
      "size_mult",
      "ml_prob",
      "news_sent",
      "combined",
      "provider",
    ];

    els.auditList.innerHTML = filtered
      .map((ev) => {
        const badgeCls = badgeClassMap[ev.category] || "badge-neutral";
        const fields = ev.fields || {};
        const chips = highlightKeys
          .filter((k) => fields[k] !== undefined && fields[k] !== "" && fields[k] !== "—")
          .map((k) => {
            const val = fields[k];
            const valCls =
              k.includes("pnl") || k === "profit_after_tx" || k === "price_move" || k === "news_sent"
                ? pnlClass(val)
                : "";
            return `<span class="audit-chip"><span class="audit-chip-k">${escapeHtml(
              k
            )}:</span> <span class="${valCls}">${escapeHtml(val)}</span></span>`;
          })
          .join("");

        return `
          <div class="audit-row">
            <div class="audit-ts">${escapeHtml(formatTimestamp(ev.timestamp))}</div>
            <div><span class="badge ${badgeCls}">${escapeHtml(ev.event_type)}</span></div>
            <div class="audit-sym">${escapeHtml(ev.symbol || "—")}</div>
            <div class="audit-body">
              ${chips ? `<div class="audit-chips">${chips}</div>` : ""}
              <div class="audit-summary">${escapeHtml(ev.summary)}</div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  /* ---------- Hybrid AI Gatekeeper Renderer ---------- */

  function renderAIEngine(ai) {
    const section = document.getElementById("ai-section");
    if (!section) return;
    if (!ai) {
      section.hidden = true;
      return;
    }
    section.hidden = false;

    const badge = document.getElementById("ai-status-badge");
    const caption = document.getElementById("ai-caption");
    const mlStatus = document.getElementById("ai-ml-status");
    const mlAcc = document.getElementById("ai-ml-acc");
    const mlAuc = document.getElementById("ai-ml-auc");
    const mlSamples = document.getElementById("ai-ml-samples");
    const llmProv = document.getElementById("ai-llm-provider");
    const sizeRange = document.getElementById("ai-size-range");
    const approvedEl = document.getElementById("ai-approved-count");
    const vetoedEl = document.getElementById("ai-vetoed-count");
    const tbody = document.getElementById("ai-decisions-body");

    const ml = ai.ml || {};
    const llm = ai.llm || {};
    const stats = ai.stats || {};
    const sizing = ai.sizing || {};

    if (badge) {
      if (!ai.enabled) {
        badge.textContent = "AI Disabled";
        badge.className = "tag tag-session";
      } else if (llm.api_key_configured) {
        badge.textContent = `Hybrid AI Active (${String(llm.provider || "").toUpperCase()} + Local ML)`;
        badge.className = "tag tag-active";
      } else {
        badge.textContent = "Hybrid AI Active (Local ML + News Lexicon)";
        badge.className = "tag tag-active";
      }
    }

    if (caption) {
      caption.textContent = llm.api_key_configured
        ? `Local ML (0 tokens) + ${String(llm.provider || "").toUpperCase()} (${llm.model}) on BUY triggers · ${
            ml.trained_at ? `ML trained ${formatTimestamp(ml.trained_at)}` : "ML warming up"
          }`
        : `Local ML (0 tokens) + Alpaca News Lexicon (set GEMINI_API_KEY or OPENAI_API_KEY to activate LLM)`;
    }

    if (mlStatus) {
      mlStatus.textContent = ml.ready
        ? `${ml.model_type || "Ensemble"} (${ml.feature_count || 22}f)`
        : "Warming up";
    }
    if (mlAcc) mlAcc.textContent = ml.ready ? `${Number(ml.val_accuracy_pct || 0).toFixed(1)}%` : "—";
    if (mlAuc) mlAuc.textContent = ml.ready ? Number(ml.val_auc || 0).toFixed(3) : "—";
    if (mlSamples) {
      mlSamples.textContent = ml.ready
        ? `${Number(ml.samples_total || 0).toLocaleString()} (${ml.symbols_used || 0} sym)`
        : "—";
    }
    if (llmProv) {
      llmProv.textContent = llm.api_key_configured
        ? `${llm.provider} / ${llm.model}`
        : `${llm.provider || "lexicon_fallback"}`;
    }
    if (sizeRange) {
      sizeRange.textContent = `${Number(sizing.min_multiplier ?? 0.5).toFixed(2)}x – ${Number(
        sizing.max_multiplier ?? 1.35
      ).toFixed(2)}x`;
    }
    if (approvedEl) approvedEl.textContent = String(stats.approvals ?? 0);
    if (vetoedEl) vetoedEl.textContent = String(stats.vetoes ?? 0);

    const decisions = ai.recent_decisions || [];
    if (!tbody) return;
    if (!decisions.length) {
      tbody.innerHTML =
        '<tr><td colspan="9" class="empty-row">AI Gatekeeper armed — decisions appear here whenever a BUY signal triggers.</td></tr>';
      return;
    }

    tbody.innerHTML = decisions
      .map((d) => {
        const verdictBadge = d.approved ? "badge-buy" : "badge-sell";
        const mlTxt =
          d.ml_probability !== null && d.ml_probability !== undefined
            ? `${(Number(d.ml_probability) * 100).toFixed(1)}%`
            : "—";
        const sentNum =
          d.sentiment_score !== null && d.sentiment_score !== undefined
            ? Number(d.sentiment_score)
            : null;
        const sentTxt = sentNum !== null ? `${sentNum >= 0 ? "+" : ""}${sentNum.toFixed(2)}` : "—";
        const sentCls = sentNum !== null ? pnlClass(sentNum) : "";
        const combTxt = `${(Number(d.combined_score || 0) * 100).toFixed(1)}%`;
        const multTxt = d.approved ? `${Number(d.size_multiplier || 1).toFixed(2)}x` : "0.00x";
        return `
          <tr>
            <td class="num" style="text-align:left;color:var(--text-secondary)">${escapeHtml(
              formatTimestamp(d.timestamp)
            )}</td>
            <td class="sym-cell">${escapeHtml(d.symbol)}</td>
            <td><span class="badge ${verdictBadge}">${escapeHtml(d.verdict)}</span></td>
            <td class="num">${mlTxt}</td>
            <td class="num ${sentCls}">${sentTxt}</td>
            <td class="num"><strong>${combTxt}</strong></td>
            <td class="num">${multTxt}</td>
            <td><span class="badge badge-neutral">${escapeHtml(d.llm_provider || "—")}</span></td>
            <td style="max-width:340px;white-space:normal;font-size:12px;color:var(--text-secondary)">${escapeHtml(
              d.news_summary || d.reason || ""
            )}</td>
          </tr>
        `;
      })
      .join("");
  }

  /* ---------- Main Render Orchestrator ---------- */

  function renderAll(data) {
    currentData = data;
    const acct = data.account || {};
    const stats = data.stats || {};
    const bd = data.pnl_breakdown || {};
    const ps = bd.summary || {};

    els.sessionBadge.textContent = data.session || "PAPER";
    els.guardBadge.className = acct.circuit_breaker_triggered
      ? "tag tag-halted"
      : "tag tag-active";
    els.guardBadge.textContent = acct.circuit_breaker_triggered
      ? "3% Breaker Halted"
      : "Guardrails Active";

    els.strategyMeta.textContent = `${data.strategy || "Active Bot"} · ${
      data.timeframe || "5Min"
    } bars · ${data.watchlist_count || 0} tickers`;
    els.updatedAt.textContent = `Updated ${formatTimestamp(data.updated_at)} ${getTzShortLabel()}`;

    // KPI 1: Equity
    els.kpiEquity.textContent = fmtMoney(acct.equity);
    els.kpiCashSub.textContent = `Cash ${fmtMoney(acct.cash)} · BP ${fmtMoney(acct.buying_power)}`;

    // KPI 2: Day
    const dayTotal = ps.today_total_pnl !== undefined ? ps.today_total_pnl : acct.daily_pnl;
    els.kpiDayTag.textContent = ps.today_date || "Day";
    els.kpiDayPnl.className = `kpi-value ${pnlClass(dayTotal)}`;
    els.kpiDayPnl.textContent = fmtMoney(dayTotal, true);
    els.kpiDaySub.textContent = `Realized ${fmtMoney(
      ps.today_realized_pnl ?? 0,
      true
    )} · Open ${fmtMoney(ps.today_unrealized_pnl ?? acct.unrealized_pnl, true)}`;

    // KPI 3: Month (MTD)
    const mtdTotal = ps.mtd_total_pnl ?? acct.realized_pnl ?? 0;
    els.kpiMonthTag.textContent = ps.mtd_label || ps.mtd_key || "MTD";
    els.kpiMonthPnl.className = `kpi-value ${pnlClass(mtdTotal)}`;
    els.kpiMonthPnl.textContent = fmtMoney(mtdTotal, true);
    els.kpiMonthSub.textContent = `Realized ${fmtMoney(ps.mtd_realized_pnl ?? 0, true)} · ${
      ps.mtd_trades ?? 0
    } closed (${ps.mtd_wins ?? 0}W/${ps.mtd_losses ?? 0}L)`;

    // KPI 4: Year (YTD) & All-Time
    const ytdTotal = ps.ytd_total_pnl ?? acct.realized_pnl ?? 0;
    els.kpiYearTag.textContent = ps.ytd_key || "YTD";
    els.kpiYearPnl.className = `kpi-value ${pnlClass(ytdTotal)}`;
    els.kpiYearPnl.textContent = fmtMoney(ytdTotal, true);
    els.kpiYearSub.textContent = `All-Time Realized ${fmtMoney(
      ps.all_time_realized_pnl ?? acct.realized_pnl ?? 0,
      true
    )} · ${stats.closed_trades || 0} trades`;

    // KPI 5: Open Unrealized
    els.kpiUnrealized.className = `kpi-value ${pnlClass(acct.unrealized_pnl)}`;
    els.kpiUnrealized.textContent = fmtMoney(acct.unrealized_pnl, true);
    els.kpiOpenCount.textContent = `${(data.open_positions || []).length} / ${
      acct.max_concurrent_positions || 5
    } open slots · ${stats.win_rate_pct || 0}% win rate`;

    // Quality Metrics Strip
    els.statWinRate.textContent = `${stats.win_rate_pct || 0}% (${stats.wins || 0}W/${
      stats.losses || 0
    }L)`;
    els.statPf.textContent =
      ps.profit_factor === null || ps.profit_factor === undefined
        ? "—"
        : ps.profit_factor >= 999
        ? "∞"
        : `${ps.profit_factor}x`;
    els.statAvgWin.textContent = ps.wins > 0 ? fmtMoney(ps.avg_win, true) : "—";
    els.statAvgLoss.textContent = ps.losses > 0 ? fmtMoney(ps.avg_loss, true) : "—";
    els.statAvgTrade.className = `metric-v ${pnlClass(ps.avg_trade_pnl)}`;
    els.statAvgTrade.textContent = ps.closed_trades > 0 ? fmtMoney(ps.avg_trade_pnl, true) : "—";
    els.statBest.textContent = ps.best_trade
      ? `${ps.best_trade.symbol} ${fmtMoney(ps.best_trade.pnl, true)}`
      : "—";
    els.statWorst.textContent = ps.worst_trade
      ? `${ps.worst_trade.symbol} ${fmtMoney(ps.worst_trade.pnl, true)}`
      : "—";
    els.statVolume.textContent = fmtMoney(ps.total_notional_traded ?? 0);

  function renderBreakoutRadar(radar) {
    const section = document.getElementById("radar-section");
    if (!section) return;
    if (!radar || !radar.enabled) {
      section.hidden = true;
      return;
    }
    section.hidden = false;

    const badge = document.getElementById("radar-mode-badge");
    const caption = document.getElementById("radar-caption");
    const totalEl = document.getElementById("radar-total");
    const greenEl = document.getElementById("radar-green-rate");
    const hitsEl = document.getElementById("radar-hits");
    const avgEl = document.getElementById("radar-avg-ret");
    const pnlEl = document.getElementById("radar-sim-pnl");
    const bestEl = document.getElementById("radar-best");
    const scanEl = document.getElementById("radar-scanned");
    const tbody = document.getElementById("radar-signals-body");

    const sum = radar.summary || {};
    const signals = radar.signals || [];
    const stake = Number(radar.sim_stake || 1000);

    if (badge) {
      badge.textContent = radar.signal_only_mode
        ? "Signal-Only Radar (Auto-Buy Paused)"
        : "Breakout Radar Active";
      badge.className = "tag tag-active";
    }
    if (caption) {
      caption.textContent = `Market-wide breaking news (${radar.news_tickers_count || 0} tickers) + top movers (${
        radar.scanned_candidates || 0
      } scanned) · Live simulated profit on $${stake.toLocaleString()} per suggested buy`;
    }

    if (totalEl) totalEl.textContent = `${sum.total_signals || 0} (${sum.tracking_count || 0} live)`;
    if (greenEl) {
      greenEl.textContent =
        sum.total_signals > 0
          ? `${Number(sum.green_rate_pct || 0).toFixed(1)}% (${sum.green_count || 0}/${sum.total_signals})`
          : "—";
    }
    if (hitsEl) hitsEl.textContent = `${sum.hit_target_count || 0} TP / ${sum.hit_stop_count || 0} SL`;
    if (avgEl) {
      avgEl.className = `metric-v ${pnlClass(sum.avg_return_pct)}`;
      avgEl.textContent = sum.total_signals > 0 ? fmtPct(sum.avg_return_pct) : "—";
    }
    if (pnlEl) {
      pnlEl.className = `metric-v ${pnlClass(sum.total_sim_pnl_usd)}`;
      pnlEl.textContent = sum.total_signals > 0 ? fmtMoney(sum.total_sim_pnl_usd, true) : "—";
    }
    if (bestEl) {
      bestEl.textContent = sum.best_signal
        ? `${sum.best_signal.symbol} +${Number(sum.best_signal.max_gain_pct || 0).toFixed(2)}%`
        : "—";
    }
    if (scanEl) {
      scanEl.textContent = `${radar.scanned_candidates || 0} tickers (${radar.news_tickers_count || 0} news)`;
    }

    if (!tbody) return;
    if (!signals.length) {
      tbody.innerHTML =
        '<tr><td colspan="11" class="empty-row">Radar armed — waiting for the next sudden high-volume early breakout across the US stock market.</td></tr>';
      return;
    }

    tbody.innerHTML = signals
      .map((s) => {
        const pCls = pnlClass(s.sim_pnl_usd);
        const statusCls =
          s.status === "HIT_TARGET"
            ? "badge-buy"
            : s.status === "HIT_STOP"
            ? "badge-sell"
            : "badge-open";
        const srcCls = s.source_tag === "NEWS+VOLUME" ? "badge-order" : "badge-neutral";
        const catalyst = s.catalyst_headline
          ? `<strong>${escapeHtml(s.catalyst_headline)}</strong>${
              s.ai_summary ? `<div style="margin-top:2px;color:var(--text-muted)">${escapeHtml(s.ai_summary)}</div>` : ""
            }`
          : escapeHtml(s.ai_summary || "High-volume early breakout");
        return `
          <tr>
            <td class="num" style="text-align:left;color:var(--text-secondary)">${escapeHtml(
              formatTimestamp(s.detected_at)
            )}</td>
            <td class="sym-cell">${escapeHtml(s.symbol)}</td>
            <td><span class="badge ${srcCls}">${escapeHtml(s.source_tag)}</span></td>
            <td class="num"><strong>${Number(s.volume_ratio || 0).toFixed(1)}x</strong></td>
            <td class="num"><strong>${fmtMoney(s.suggested_buy_price)}</strong></td>
            <td class="num">${fmtMoney(s.current_price)}</td>
            <td class="num num-pos">${fmtMoney(s.peak_price)}<span class="sub-val">+${Number(
          s.max_gain_pct || 0
        ).toFixed(2)}%</span></td>
            <td class="num">${fmtMoney(s.stop_loss)}<span class="sub-val">${fmtMoney(s.take_profit)}</span></td>
            <td class="num ${pCls}"><strong>${fmtMoney(s.sim_pnl_usd, true)}</strong><span class="sub-val">${fmtPct(
          s.sim_pnl_pct
        )}</span></td>
            <td><span class="badge ${statusCls}">${escapeHtml(s.status)}</span></td>
            <td style="max-width:340px;white-space:normal;font-size:12px;color:var(--text-secondary)">${catalyst}</td>
          </tr>
        `;
      })
      .join("");
  }

    renderPeriodBreakdown(bd);
    renderInteractiveChart(data);
    renderPositions(data.open_positions || [], data.open_orders || []);
    renderTrades(data.trades || []);
    renderBreakoutRadar(data.breakout_radar || null);
    renderAIEngine(data.ai_engine || null);
    renderAuditLog(data.audit_events || []);
  }

  async function loadData() {
    if (window.__INITIAL_STATUS_DATA__ && !window.__LIVE_FETCH_ENABLED__) {
      renderAll(window.__INITIAL_STATUS_DATA__);
      return;
    }
    try {
      const resp = await fetch(`./status.json?ts=${Date.now()}`, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const json = await resp.json();
      renderAll(json);
    } catch (err) {
      if (window.__INITIAL_STATUS_DATA__ && !currentData) {
        renderAll(window.__INITIAL_STATUS_DATA__);
      } else if (!currentData) {
        els.updatedAt.textContent = `Load error: ${err.message}`;
      }
    } finally {
      countdown = REFRESH_SECONDS;
    }
  }

  /* ---------- Event Listeners ---------- */

  els.tzBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      els.tzBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      tzMode = btn.dataset.tz || "LOCAL";
      if (currentData) renderAll(currentData);
    });
  });

  els.periodTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      els.periodTabs.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      activePeriod = btn.dataset.period || "daily";
      if (currentData) renderPeriodBreakdown(currentData.pnl_breakdown || {});
    });
  });

  els.chartTabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      els.chartTabs.forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      activeChartMode = btn.dataset.chart || "equity";
      if (currentData) renderInteractiveChart(currentData);
    });
  });

  els.tradeFilterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      els.tradeFilterBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeTradeFilter = btn.dataset.filter || "ALL";
      if (currentData) renderTrades(currentData.trades || []);
    });
  });

  if (els.tradeSearchInput) {
    els.tradeSearchInput.addEventListener("input", (e) => {
      tradeSearchQuery = (e.target.value || "").trim().toLowerCase();
      if (currentData) renderTrades(currentData.trades || []);
    });
  }

  els.auditFilterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      els.auditFilterBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeAuditFilter = btn.dataset.audit || "ALL";
      if (currentData) renderAuditLog(currentData.audit_events || []);
    });
  });

  if (els.auditSearchInput) {
    els.auditSearchInput.addEventListener("input", (e) => {
      auditSearchQuery = (e.target.value || "").trim().toLowerCase();
      if (currentData) renderAuditLog(currentData.audit_events || []);
    });
  }

  if (els.refreshBtn) {
    els.refreshBtn.addEventListener("click", () => {
      loadData();
    });
  }

  window.__LIVE_FETCH_ENABLED__ = !window.__EMBEDDED_SNAPSHOT_ONLY__;
  loadData();

  if (window.__LIVE_FETCH_ENABLED__) {
    setInterval(() => {
      countdown -= 1;
      if (countdown <= 0) {
        loadData();
      }
      if (els.countdown) {
        els.countdown.textContent = `Auto ${countdown}s`;
      }
    }, 1000);
  } else if (els.countdown) {
    els.countdown.textContent = "Live Snapshot";
  }
})();
