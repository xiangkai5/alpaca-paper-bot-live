/* Live Paper-Trading Public Dashboard Logic */
(function () {
  "use strict";

  const REFRESH_SECONDS = 30;
  let currentData = null;
  let activeFilter = "ALL";
  let searchQuery = "";
  let countdown = REFRESH_SECONDS;

  const els = {
    sessionBadge: document.getElementById("session-badge"),
    strategyMeta: document.getElementById("strategy-meta"),
    updatedAt: document.getElementById("updated-at"),
    countdown: document.getElementById("refresh-countdown"),
    refreshBtn: document.getElementById("refresh-btn"),
    kpiEquity: document.getElementById("kpi-equity"),
    kpiDailySub: document.getElementById("kpi-daily-sub"),
    kpiUnrealized: document.getElementById("kpi-unrealized"),
    kpiOpenCount: document.getElementById("kpi-open-count"),
    kpiRealized: document.getElementById("kpi-realized"),
    kpiWinRate: document.getElementById("kpi-winrate"),
    kpiBuyingPower: document.getElementById("kpi-buying-power"),
    kpiGuardStatus: document.getElementById("kpi-guard-status"),
    chartContainer: document.getElementById("equity-chart-container"),
    positionsBody: document.getElementById("positions-body"),
    positionsCaption: document.getElementById("positions-caption"),
    tradesBody: document.getElementById("trades-body"),
    tradesCaption: document.getElementById("trades-caption"),
    searchInput: document.getElementById("trade-search"),
    filterBtns: document.querySelectorAll(".filter-btn"),
  };

  function fmtMoney(val, showSign = false) {
    if (val === null || val === undefined || val === "") return "—";
    const num = Number(val);
    if (Number.isNaN(num)) return String(val);
    const sign = showSign ? (num > 0 ? "+" : num < 0 ? "-" : "") : num < 0 ? "-" : "";
    return `${sign}$${Math.abs(num).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })}`;
  }

  function fmtPct(val, showSign = true) {
    if (val === null || val === undefined || val === "") return "—";
    const num = Number(String(val).replace("%", ""));
    if (Number.isNaN(num)) return String(val);
    const sign = showSign && num > 0 ? "+" : "";
    return `${sign}${num.toFixed(2)}%`;
  }

  function pnlClass(val) {
    const num = Number(String(val ?? "").replace(/[$,+%]/g, ""));
    if (Number.isNaN(num) || num === 0) return "";
    return num > 0 ? "num-pos" : "num-neg";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderEquityChart(history) {
    if (!history || history.length < 2) {
      els.chartContainer.innerHTML =
        '<div class="empty-row">Waiting for more equity snapshots to draw the curve…</div>';
      return;
    }

    const width = 920;
    const height = 180;
    const pad = { top: 18, right: 20, bottom: 26, left: 72 };
    const values = history.map((p) => Number(p.equity));
    const minVal = Math.min(...values);
    const maxVal = Math.max(...values);
    const span = Math.max(maxVal - minVal, 50);
    const yMin = minVal - span * 0.12;
    const yMax = maxVal + span * 0.12;

    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const coords = history.map((p, idx) => {
      const x = pad.left + (idx / Math.max(history.length - 1, 1)) * plotW;
      const y = pad.top + ((yMax - Number(p.equity)) / (yMax - yMin)) * plotH;
      return { x, y, eq: Number(p.equity), t: p.t };
    });

    const lineD = coords
      .map((c, i) => `${i === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
      .join(" ");
    const areaD = `${lineD} L ${coords[coords.length - 1].x.toFixed(1)} ${(
      height - pad.bottom
    ).toFixed(1)} L ${coords[0].x.toFixed(1)} ${(height - pad.bottom).toFixed(1)} Z`;

    const isUp = values[values.length - 1] >= values[0];
    const strokeColor = isUp ? "#0d7a4f" : "#be2b2b";
    const fillColor = isUp ? "rgba(13, 122, 79, 0.09)" : "rgba(190, 43, 43, 0.09)";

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
        )}" text-anchor="end" class="chart-axis-label">${fmtMoney(tv)}</text>
        `;
      })
      .join("");

    const firstLabel = (history[0].t || "").replace("T", " ").slice(5, 16);
    const lastLabel = (history[history.length - 1].t || "").replace("T", " ").slice(5, 16);
    const lastPt = coords[coords.length - 1];

    els.chartContainer.innerHTML = `
      <svg class="equity-svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" role="img" aria-label="Paper Account Equity Curve">
        ${gridLines}
        <path d="${areaD}" fill="${fillColor}" />
        <path d="${lineD}" fill="none" stroke="${strokeColor}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" />
        <circle cx="${lastPt.x.toFixed(1)}" cy="${lastPt.y.toFixed(1)}" r="4" fill="${strokeColor}" stroke="#ffffff" stroke-width="2" />
        <text x="${pad.left}" y="${height - 6}" class="chart-axis-label">${escapeHtml(firstLabel)} UTC</text>
        <text x="${width - pad.right}" y="${height - 6}" text-anchor="end" class="chart-axis-label">${escapeHtml(lastLabel)} UTC</text>
      </svg>
    `;
  }

  function renderPositions(positions) {
    els.positionsCaption.textContent = `${positions.length} active position${
      positions.length === 1 ? "" : "s"
    }`;

    if (!positions.length) {
      els.positionsBody.innerHTML =
        '<tr><td colspan="9" class="empty-row">No open paper positions right now.</td></tr>';
      return;
    }

    els.positionsBody.innerHTML = positions
      .map((p) => {
        const cls = pnlClass(p.unrealized_pnl);
        let rangeHtml = "—";
        if (p.stop_loss && p.take_profit && p.take_profit > p.stop_loss) {
          const pct = Math.max(
            0,
            Math.min(100, ((p.current_price - p.stop_loss) / (p.take_profit - p.stop_loss)) * 100)
          );
          rangeHtml = `
            <div class="range-track" title="SL ${fmtMoney(p.stop_loss)} → Current ${fmtMoney(
            p.current_price
          )} → TP ${fmtMoney(p.take_profit)}">
              <div class="range-fill" style="width:${pct.toFixed(1)}%"></div>
              <div class="range-marker" style="left:${pct.toFixed(1)}%"></div>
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
            <td class="num">${fmtMoney(p.market_value)}</td>
            <td class="num">${p.stop_loss ? fmtMoney(p.stop_loss) : "—"}</td>
            <td class="num">${p.take_profit ? fmtMoney(p.take_profit) : "—"}</td>
            <td class="range-cell">${rangeHtml}</td>
            <td class="num ${cls}"><strong>${fmtMoney(p.unrealized_pnl, true)}</strong> (${fmtPct(
          p.unrealized_pnl_pct
        )})</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderTrades(trades) {
    const filtered = (trades || []).filter((t) => {
      const status = (t.Status || "").toUpperCase();
      if (activeFilter === "OPEN" && status !== "OPEN") return false;
      if (activeFilter === "CLOSED" && status !== "CLOSED") return false;
      if (searchQuery) {
        const sym = (t.Symbol || "").toLowerCase();
        const reason = (t.Reason || "").toLowerCase();
        if (!sym.includes(searchQuery) && !reason.includes(searchQuery)) return false;
      }
      return true;
    });

    els.tradesCaption.textContent = `Showing ${filtered.length} of ${(trades || []).length} rows`;

    if (!filtered.length) {
      els.tradesBody.innerHTML =
        '<tr><td colspan="12" class="empty-row">No matching trades recorded yet.</td></tr>';
      return;
    }

    els.tradesBody.innerHTML = filtered
      .map((t) => {
        const action = (t.Action || "").toUpperCase();
        const status = (t.Status || "").toUpperCase();
        const actionBadge = action === "BUY" ? "badge-buy" : "badge-sell";
        const statusBadge =
          status === "OPEN" ? "badge-open" : status === "CLOSED" ? "badge-closed" : "badge-filled";
        const pCls = pnlClass(t["Profit/Loss ($)"]);
        const cCls = pnlClass(t["Cumulative P&L ($)"]);

        const fmtCellMoney = (raw) => (raw && raw.trim() !== "" ? fmtMoney(raw) : "—");
        const pnlRaw = (t["Profit/Loss ($)"] || "").trim();
        const pnlPctRaw = (t["Profit/Loss (%)"] || "").trim();
        const cumRaw = (t["Cumulative P&L ($)"] || "").trim();

        return `
          <tr>
            <td class="num" style="text-align:left;color:var(--text-secondary)">${escapeHtml(
              t["Time (UTC)"]
            )}</td>
            <td class="sym-cell">${escapeHtml(t.Symbol)}</td>
            <td><span class="badge ${actionBadge}">${escapeHtml(action)}</span></td>
            <td class="num">${escapeHtml(t.Qty)}</td>
            <td class="num">${fmtCellMoney(t["Entry Price"])}</td>
            <td class="num"><strong>${fmtCellMoney(t["Current Price"])}</strong></td>
            <td class="num">${fmtCellMoney(t["Exit Price"])}</td>
            <td class="num ${pCls}">${pnlRaw ? escapeHtml(pnlRaw) : "—"}</td>
            <td class="num ${pCls}">${pnlPctRaw ? escapeHtml(pnlPctRaw) : "—"}</td>
            <td class="num ${cCls}">${cumRaw ? fmtMoney(cumRaw, true) : "—"}</td>
            <td><span class="badge ${statusBadge}">${escapeHtml(status)}</span></td>
            <td class="reason-cell" title="${escapeHtml(t.Reason)}">${escapeHtml(t.Reason)}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderAll(data) {
    currentData = data;
    const acct = data.account || {};
    const stats = data.stats || {};

    els.sessionBadge.textContent = data.session || "PAPER";
    els.strategyMeta.textContent = `${data.strategy || "Active Bot"} · ${
      data.timeframe || "5Min"
    } bars · ${data.watchlist_count || 0} tickers`;
    els.updatedAt.textContent = `Updated ${(data.updated_at || "")
      .replace("T", " ")
      .replace("Z", " UTC")}`;

    els.kpiEquity.textContent = fmtMoney(acct.equity);
    els.kpiDailySub.className = `kpi-sub ${pnlClass(acct.daily_pnl)}`;
    els.kpiDailySub.textContent = `Daily: ${fmtMoney(acct.daily_pnl, true)} (${fmtPct(
      acct.daily_pnl_pct
    )})`;

    els.kpiUnrealized.className = `kpi-value ${pnlClass(acct.unrealized_pnl)}`;
    els.kpiUnrealized.textContent = fmtMoney(acct.unrealized_pnl, true);
    els.kpiOpenCount.textContent = `${(data.open_positions || []).length} / ${
      acct.max_concurrent_positions || 5
    } open slots`;

    els.kpiRealized.className = `kpi-value ${pnlClass(acct.realized_pnl)}`;
    els.kpiRealized.textContent = fmtMoney(acct.realized_pnl, true);
    els.kpiWinRate.textContent = `${stats.closed_trades || 0} closed · ${
      stats.wins || 0
    }W / ${stats.losses || 0}L (${stats.win_rate_pct || 0}%)`;

    els.kpiBuyingPower.textContent = fmtMoney(acct.buying_power);
    els.kpiGuardStatus.innerHTML = acct.circuit_breaker_triggered
      ? '<span class="tag tag-halted">3% Breaker Halted</span>'
      : '<span class="tag tag-active">Guardrails Active</span>';

    renderEquityChart(data.equity_history || []);
    renderPositions(data.open_positions || []);
    renderTrades(data.trades || []);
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
      if (window.__INITIAL_STATUS_DATA__) {
        renderAll(window.__INITIAL_STATUS_DATA__);
      } else {
        els.updatedAt.textContent = `Load error: ${err.message}`;
      }
    } finally {
      countdown = REFRESH_SECONDS;
    }
  }

  els.filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      els.filterBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      activeFilter = btn.dataset.filter || "ALL";
      if (currentData) renderTrades(currentData.trades || []);
    });
  });

  if (els.searchInput) {
    els.searchInput.addEventListener("input", (e) => {
      searchQuery = (e.target.value || "").trim().toLowerCase();
      if (currentData) renderTrades(currentData.trades || []);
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
        els.countdown.textContent = `Auto-refresh ${countdown}s`;
      }
    }, 1000);
  } else if (els.countdown) {
    els.countdown.textContent = "Live Snapshot Preview";
  }
})();
