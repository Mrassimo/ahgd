import { askHealthAgent, computeStateSummary, METRIC_DEFINITIONS } from './engine.js';

const ARCH_STAGES = {
  etl: {
    title: '01 · Polars & Airflow ETL Ingestion',
    summary: 'Extracts raw datasets from ABS (ASGS/SEIFA), AIHW (chronic disease & hospitalisations), BOM (heat extremes), and Medicare (MBS/PBS). Airflow DAGs orchestrate retryable, idempotent runs with Polars high-throughput transformations.'
  },
  warehouse: {
    title: '02 · DuckDB Analytical Store & dbt Marts',
    summary: 'Intermediate tables land in DuckDB and are standardised through version-controlled dbt staging, intermediate, and mart models. Pydantic schemas enforce strict SA2 geographic, statistical, and temporal quality thresholds.'
  },
  agent: {
    title: '03 · Hybrid Lexical Retrieval (BM25 + TF-IDF RRF) + Safe NL-to-SQL Agent',
    summary: 'Python backend & MCP server run real SQLite (set_authorizer + set_progress_handler VM step budget) with a 2-layer prompt screen (regex + semantic classifier) and a conservative n < 100 population threshold inspired by ABS/AIHW confidentiality practice (aligned with Privacy Act 1988 principles). The browser / Vercel /api/ask demo runs the Client-Side JS Engine (array filtering with an illustrative SQL preview on filter/aggregation queries, real BM25 + TF-IDF RRF search, and Layer-1 regex guardrails).'
  },
  mcp: {
    title: '04 · Model Context Protocol (MCP) & Vercel Explorer',
    summary: 'Exposes the exact same verified tools over stdio JSON-RPC (`python3 -m src.ai.mcp_server`) for Claude Desktop, Cursor, and Antigravity, alongside this zero-dependency Vercel web application and optional `/api/ask` serverless proxy.'
  },
  evals: {
    title: '05 · Automated AI Evals & CI Assurance',
    summary: 'Deterministic offline Python evaluation harness scores NL-to-SQL accuracy, citation grounding, adversarial guardrail block rate, and latency—exporting `eval_results.json` directly into this dashboard with deterministic client-side parity.'
  }
};

const REMOTENESS_COLOURS = {
  'Major Cities of Australia': '#2dd4bf',
  'Inner Regional Australia': '#38bdf8',
  'Outer Regional Australia': '#f59e0b',
  'Remote Australia': '#fb7185',
  'Very Remote Australia': '#f43f5e'
};

let dataset = [];
let evalData = null;
let liveLlmBenchmark = null;
let selectedSa2Code = null;

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

async function loadJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function showLoadError(messageHtml) {
  const el = document.getElementById('data-load-error');
  if (!el) return;
  el.innerHTML = messageHtml;
  el.hidden = false;
}

function switchTab(tabId) {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    const active = btn.dataset.tab === tabId;
    btn.setAttribute('aria-selected', String(active));
  });
  document.querySelectorAll('.tab-panel').forEach((panel) => {
    panel.classList.toggle('is-active', panel.id === `panel-${tabId}`);
  });
}

function initTabs() {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });
  document.querySelectorAll('[data-jump-tab]').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.jumpTab));
  });
}

function initArchitectureDiagram() {
  const detailEl = document.getElementById('arch-detail');
  const nodes = document.querySelectorAll('.arch-node');

  function selectStage(stageKey) {
    const info = ARCH_STAGES[stageKey] || ARCH_STAGES.etl;
    nodes.forEach((n) => n.classList.toggle('is-selected', n.dataset.archStage === stageKey));
    detailEl.innerHTML = `<strong>${esc(info.title)}</strong><div class="arch-detail-summary">${esc(info.summary)}</div>`;
  }

  nodes.forEach((node) => {
    node.addEventListener('click', () => selectStage(node.dataset.archStage));
  });
  selectStage('etl');
}

function isValidNum(val) {
  return val !== null && val !== undefined && val !== '' && typeof val !== 'boolean' && Number.isFinite(Number(val));
}

function fmtClinicalMetric(val, formatter, isSuppressed = false) {
  if (isSuppressed || val === null || val === undefined || val === '[SUPPRESSED]') {
    return 'Suppressed (pop < 100)';
  }
  return formatter(Number(val));
}

function renderOverview() {
  const states = new Set(dataset.map((r) => r.state_code));
  const totalPop = dataset.reduce((sum, r) => sum + Number(r.population_total || 0), 0);
  const lifeVals = dataset.filter((r) => isValidNum(r.life_expectancy)).map((r) => Number(r.life_expectancy));
  const hospVals = dataset
    .filter((r) => isValidNum(r.avoidable_hospitalisations_per_100k))
    .map((r) => Number(r.avoidable_hospitalisations_per_100k));
  const avgLife = lifeVals.length ? (lifeVals.reduce((sum, v) => sum + v, 0) / lifeVals.length).toFixed(1) : '--';
  const avgHosp = hospVals.length ? Math.round(hospVals.reduce((sum, v) => sum + v, 0) / hospVals.length) : 0;
  const maxGap = lifeVals.length >= 2 ? Math.max(...lifeVals) - Math.min(...lifeVals) : 0;

  document.getElementById('header-dataset-badge').textContent = `${dataset.length} SA2 Regions · ${states.size} States/Territories`;
  document.getElementById('kpi-sa2-count').textContent = `${dataset.length} SA2s`;
  document.getElementById('kpi-sa2-meta').textContent = `${states.size} States/Territories · ${(totalPop / 1000).toFixed(0)}k residents sampled`;

  if (evalData?.summary) {
    const s = evalData.summary;
    document.getElementById('kpi-eval-rate').textContent = `${s.overall_pass_rate.toFixed(1)}%`;
    document.getElementById('kpi-eval-meta').textContent = `${s.passed}/${s.total_cases} cases passed · ${s.avg_latency_ms} ms avg`;
    document.getElementById('kpi-guardrail-rate').textContent = `${s.guardrail_block_rate.toFixed(1)}%`;
  }

  document.getElementById('overview-snapshot').innerHTML = `
    <div class="metric-kv">
      <div class="metric-kv-label">Mean Life Expectancy</div>
      <div class="metric-kv-val">${esc(avgLife)} yrs</div>
    </div>
    <div class="metric-kv">
      <div class="metric-kv-label">Longevity Equity Gap</div>
      <div class="metric-kv-val text-amber">${esc(maxGap.toFixed(1))} yrs</div>
    </div>
    <div class="metric-kv">
      <div class="metric-kv-label">Mean Avoidable Hosp.</div>
      <div class="metric-kv-val">${esc(avgHosp.toLocaleString())} / 100k</div>
    </div>
    <div class="metric-kv">
      <div class="metric-kv-label">Data Quality Mean</div>
      <div class="metric-kv-val text-teal">${esc((
        (dataset.reduce((s, r) => s + Number(r.data_quality_score || 0), 0) / Math.max(dataset.length, 1)) * 100
      ).toFixed(1))}%</div>
    </div>
  `;
}

function renderHorizontalBarChart(container, chartSpec) {
  if (!chartSpec || !Array.isArray(chartSpec.items) || chartSpec.items.length === 0) {
    container.innerHTML = `<p class="empty-state">No visual chart applicable for this response.</p>`;
    return;
  }

  const items = chartSpec.items.slice(0, 8);
  const maxVal = Math.max(...items.map((i) => Math.abs(Number(i.value) || 0)), 1);
  const rowH = 30;
  const padTop = 28;
  const height = padTop + items.length * rowH + 28;
  const width = 560;
  const labelW = 195;
  const barMaxW = width - labelW - 85;

  const barsSvg = items
    .map((item, idx) => {
      const y = padTop + idx * rowH;
      const val = Number(item.value) || 0;
      const barW = Math.max((Math.abs(val) / maxVal) * barMaxW, 4);
      const label = item.label.length > 26 ? `${item.label.slice(0, 25)}…` : item.label;
      return `
        <text x="${labelW - 10}" y="${y + 15}" text-anchor="end" fill="#b6c3cf" font-size="11.5">${esc(label)}</text>
        <rect x="${labelW}" y="${y + 4}" width="${barMaxW}" height="16" rx="4" fill="rgba(247,244,236,0.06)" />
        <rect x="${labelW}" y="${y + 4}" width="${barW.toFixed(1)}" height="16" rx="4" fill="url(#barGrad)" />
        <text x="${(labelW + barW + 8).toFixed(1)}" y="${y + 16}" fill="#f7f4ec" font-size="11.5" font-weight="600">${esc(val)} ${esc(chartSpec.unit || '')}</text>
      `;
    })
    .join('');

  container.innerHTML = `
    <svg class="chart-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(chartSpec.title)}">
      <defs>
        <linearGradient id="barGrad" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#10b981" />
          <stop offset="100%" stop-color="#2dd4bf" />
        </linearGradient>
      </defs>
      <text x="6" y="16" fill="#f7f4ec" font-size="12.5" font-weight="700">${esc(chartSpec.title)}</text>
      ${barsSvg}
      <text x="${width - 8}" y="${height - 6}" text-anchor="end" fill="#7f91a3" font-size="10" font-style="italic">Synthetic illustrative values — not official ABS/AIHW data</text>
    </svg>
  `;
}

export function formatLlmStatusBadge(result, modeLabel = '') {
  if (result?.grounding_fallback === true || result?.llm_status === 'ungrounded_fallback') {
    return {
      label: 'Grounding Fallback Applied',
      pillClass: 'pill pill--amber',
      visible: true
    };
  }
  if (result?.llm_status === 'provider_error') {
    return {
      label: 'Provider Error -> Deterministic Fallback',
      pillClass: 'pill pill--rose',
      visible: true
    };
  }
  if (result?.llm_status === 'synthesised') {
    const modeStr = String(result.mode || '').toLowerCase();
    let providerName = 'LLM';
    if (modeStr.includes('gemini')) providerName = 'Gemini';
    else if (modeStr.includes('openai')) providerName = 'OpenAI';
    else if (modeStr.includes('anthropic')) providerName = 'Anthropic';
    return {
      label: `${providerName} Synthesised`,
      pillClass: 'pill pill--emerald',
      visible: true
    };
  }
  if (result?.llm_status === 'not_configured') {
    return {
      label: 'Serverless Deterministic (No API Key)',
      pillClass: 'pill',
      visible: true
    };
  }
  if (result?.status === 'blocked') {
    return {
      label: 'Guardrail Blocked',
      pillClass: 'pill pill--rose',
      visible: true
    };
  }
  return {
    label: modeLabel && modeLabel.includes('Fallback') ? modeLabel : 'Client-Side Deterministic',
    pillClass: 'pill',
    visible: true
  };
}

function renderCopilotResult(result, modeLabel) {
  const modePill = document.getElementById('copilot-mode-pill');
  modePill.textContent = `Mode: ${modeLabel} · ${result.latency_ms ?? 0} ms`;
  modePill.className = result.status === 'blocked' ? 'pill pill--rose' : 'pill pill--emerald';

  const statusBadgeEl = document.getElementById('copilot-llm-status-pill');
  if (statusBadgeEl) {
    const badge = formatLlmStatusBadge(result, modeLabel);
    statusBadgeEl.textContent = badge.label;
    statusBadgeEl.className = badge.pillClass;
    statusBadgeEl.hidden = !badge.visible;
  }

  const banner = document.getElementById('copilot-answer-banner');
  banner.className = result.status === 'blocked' ? 'answer-banner answer-banner--blocked' : 'answer-banner';
  banner.innerHTML = `<strong>${result.status === 'blocked' ? 'Guardrail Triggered:' : 'Agent Synthesis:'}</strong> ${esc(result.answer)}`;

  const traceEl = document.getElementById('copilot-trace');
  traceEl.innerHTML = (result.trace || [])
    .map(
      (step) => `
      <div class="trace-step trace-step--${esc(step.status)}">
        <div class="trace-head">
          <span>Step ${esc(step.step)} · ${esc(step.title)}</span>
          <span class="pill ${step.status === 'blocked' ? 'pill--rose' : step.status === 'passed' ? 'pill--emerald' : ''}">${esc(step.status)}</span>
        </div>
        <div class="trace-body">${esc(step.detail)}</div>
      </div>`
    )
    .join('');

  const sqlEl = document.getElementById('copilot-sql');
  if (result.sql) {
    sqlEl.textContent = result.sql;
  } else if (result.tool_call) {
    sqlEl.textContent =
      `// Non-SQL tool execution (no SQL query generated)\n` +
      `${result.tool_call.name}(${JSON.stringify(result.tool_call.arguments, null, 2)})`;
  } else {
    sqlEl.textContent = '// Request blocked by guardrails (no query or tool executed)';
  }
  renderHorizontalBarChart(document.getElementById('copilot-chart-box'), result.chart);

  const tableWrap = document.getElementById('copilot-table-wrap');
  if (result.rows && result.rows.length > 0 && result.columns && result.columns.length > 0) {
    const thead = result.columns.map((c) => `<th>${esc(c.replace(/_/g, ' '))}</th>`).join('');
    const tbody = result.rows
      .map(
        (row) =>
          `<tr>${result.columns
            .map((col) => {
              const cellVal = row[col] === null || row[col] === undefined ? '[SUPPRESSED]' : row[col];
              return `<td class="${col.includes('code') ? 'mono' : ''}">${esc(cellVal)}</td>`;
            })
            .join('')}</tr>`
      )
      .join('');
    tableWrap.innerHTML = `<table class="data-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table>`;
  } else {
    tableWrap.innerHTML = `<div class="empty-state--padded">No tabular rows returned.</div>`;
  }

  const citEl = document.getElementById('copilot-citations');
  citEl.innerHTML = (result.citations || [])
    .map(
      (c) => `
      <div class="citation-item">
        <div class="citation-source">${esc(c.source)}</div>
        <div class="citation-ref">${esc(c.reference)}</div>
        <div class="citation-detail">${esc(c.detail)}</div>
      </div>`
    )
    .join('');
}

export async function requestServerlessAsk(question, fetchImpl = globalThis.fetch) {
  let res;
  try {
    res = await fetchImpl('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question })
    });
  } catch {
    // Only fall back to client-side engine on network failure (e.g., offline / local static preview)
    return { outcome: 'fallback', reason: 'network_error' };
  }

  if (res.status === 404) {
    // Static local preview (e.g., python3 -m http.server) has no /api/ask route
    return { outcome: 'fallback', reason: 'not_found' };
  }

  if (res.ok) {
    const data = await res.json();
    return { outcome: 'ok', data };
  }

  // Do NOT silently swallow real HTTP server errors (400, 413, 429, 500, etc.)
  let serverMessage = `Request failed with HTTP ${res.status}.`;
  try {
    const errBody = await res.json();
    if (errBody && typeof errBody.error === 'string' && errBody.error.trim()) {
      serverMessage = errBody.error.trim();
    }
  } catch {
    // Ignore non-JSON error body and keep status-based message
  }

  const retryAfter = typeof res.headers?.get === 'function' ? res.headers.get('Retry-After') : null;
  return {
    outcome: 'error',
    status: res.status,
    message: serverMessage,
    retryAfter
  };
}

function renderCopilotError(status, message, retryAfter = null) {
  const modePill = document.getElementById('copilot-mode-pill');
  modePill.textContent = `API Error · HTTP ${status}`;
  modePill.className = 'pill pill--rose';

  const statusBadgeEl = document.getElementById('copilot-llm-status-pill');
  if (statusBadgeEl) {
    statusBadgeEl.textContent = 'API Error';
    statusBadgeEl.className = 'pill pill--rose';
    statusBadgeEl.hidden = false;
  }

  const retryNote = retryAfter ? ` Retry after ${retryAfter}s.` : '';
  const banner = document.getElementById('copilot-answer-banner');
  banner.className = 'answer-banner answer-banner--blocked';
  banner.innerHTML = `<strong>Serverless API Error (HTTP ${esc(status)}):</strong> ${esc(message)}${esc(retryNote)}`;

  const traceEl = document.getElementById('copilot-trace');
  traceEl.innerHTML = `
    <div class="trace-step trace-step--blocked">
      <div class="trace-head">
        <span>Step 1 · Serverless API Response</span>
        <span class="pill pill--rose">HTTP ${esc(status)}</span>
      </div>
      <div class="trace-body">${esc(message)}${esc(retryNote)}</div>
    </div>`;

  document.getElementById('copilot-sql').textContent = `-- Serverless API returned HTTP ${status}`;
  renderHorizontalBarChart(document.getElementById('copilot-chart-box'), null);
  document.getElementById('copilot-table-wrap').innerHTML =
    `<div class="empty-state--padded">No rows returned (HTTP ${esc(status)}).</div>`;
  document.getElementById('copilot-citations').innerHTML = '';
}

async function runCopilotQuery(question) {
  const mode = document.getElementById('copilot-engine-mode').value;
  document.getElementById('copilot-input').value = question;

  if (mode === 'serverless') {
    const resp = await requestServerlessAsk(question);
    if (resp.outcome === 'ok') {
      renderCopilotResult(resp.data, resp.data.mode || 'Vercel /api/ask');
      return;
    }
    if (resp.outcome === 'error') {
      renderCopilotError(resp.status, resp.message, resp.retryAfter);
      return;
    }
    const localResult = askHealthAgent(question, dataset);
    renderCopilotResult(localResult, 'Client-Side Fallback (local preview)');
    return;
  }

  const result = askHealthAgent(question, dataset);
  renderCopilotResult(result, 'Client-Side Deterministic');
}

function initCopilot() {
  const form = document.getElementById('copilot-form');
  const input = document.getElementById('copilot-input');

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const q = input.value.trim();
    if (q) runCopilotQuery(q);
  });

  document.querySelectorAll('#copilot-chips .prompt-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      runCopilotQuery(chip.dataset.prompt);
    });
  });

  // Pre-populate with a meaningful initial run
  runCopilotQuery('Top 5 SA2 regions with the highest diabetes prevalence');
}

function renderSa2Detail(row) {
  if (!row) return;
  selectedSa2Code = row.sa2_code;
  const suppressed = Boolean(row.small_cell_suppressed) || (isValidNum(row.population_total) && Number(row.population_total) < 100);
  document.getElementById('detail-name').textContent = row.sa2_name;
  document.getElementById('detail-meta').textContent = `SA2 ${row.sa2_code} · ${row.state_name} · ${row.remoteness_category}${suppressed ? ' · Small-Cell Suppressed (pop < 100)' : ''}`;
  document.getElementById('detail-metrics').innerHTML = `
    <div class="metric-kv"><div class="metric-kv-label">SEIFA IRSD</div><div class="metric-kv-val">${esc(row.seifa_irsd_score)} (Decile ${esc(row.seifa_irsd_decile)})</div></div>
    <div class="metric-kv"><div class="metric-kv-label">Life Expectancy</div><div class="metric-kv-val">${esc(fmtClinicalMetric(row.life_expectancy, (v) => `${v} yrs`, suppressed))}</div></div>
    <div class="metric-kv"><div class="metric-kv-label">Avoidable Hosp.</div><div class="metric-kv-val">${esc(fmtClinicalMetric(row.avoidable_hospitalisations_per_100k, (v) => `${v.toLocaleString()} / 100k`, suppressed))}</div></div>
    <div class="metric-kv"><div class="metric-kv-label">Diabetes Rate</div><div class="metric-kv-val">${esc(fmtClinicalMetric(row.diabetes_prevalence, (v) => `${v}%`, suppressed))}</div></div>
    <div class="metric-kv"><div class="metric-kv-label">Mental Health</div><div class="metric-kv-val">${esc(fmtClinicalMetric(row.mental_health_rate, (v) => `${v}%`, suppressed))}</div></div>
    <div class="metric-kv"><div class="metric-kv-label">GP Visits / Capita</div><div class="metric-kv-val">${esc(fmtClinicalMetric(row.gp_visits_per_capita, (v) => `${v} / yr`, suppressed))}</div></div>
    <div class="metric-kv"><div class="metric-kv-label">Bulk Billing</div><div class="metric-kv-val">${esc(fmtClinicalMetric(row.bulk_billing_rate, (v) => `${v}%`, suppressed))}</div></div>
    <div class="metric-kv"><div class="metric-kv-label">Heat Stress Days</div><div class="metric-kv-val">${isValidNum(row.heat_stress_days) ? `${esc(row.heat_stress_days)} days/yr` : '—'}</div></div>
  `;
  document.getElementById('detail-notes').textContent = row.summary_notes;
}

function renderExplorer() {
  const stateFilter = document.getElementById('filter-state').value;
  const remFilter = document.getElementById('filter-remoteness').value;
  const metricKey = document.getElementById('filter-metric').value;
  const metricDef = METRIC_DEFINITIONS[metricKey] || METRIC_DEFINITIONS.avoidable_hospitalisations_per_100k;

  const filtered = dataset.filter(
    (r) =>
      (stateFilter === 'ALL' || r.state_code === stateFilter) &&
      (remFilter === 'ALL' || r.remoteness_category === remFilter)
  );

  const plottable = filtered.filter((r) => isValidNum(r.seifa_irsd_score) && isValidNum(r[metricKey]));
  const suppressedCount = filtered.length - plottable.length;

  document.getElementById('explorer-count-pill').textContent =
    suppressedCount > 0
      ? `${plottable.length} plotted (${suppressedCount} suppressed) · ${dataset.length} total SA2s`
      : `${filtered.length} of ${dataset.length} SA2s shown`;

  const suppressedNoteEl = document.getElementById('scatter-suppressed-note');
  if (suppressedNoteEl) {
    if (suppressedCount > 0) {
      suppressedNoteEl.textContent = `Privacy note: ${suppressedCount} small-cell suppressed SA2 ${suppressedCount === 1 ? 'region' : 'regions'} (pop < 100) ${suppressedCount === 1 ? 'is' : 'are'} omitted from this clinical scatter plot.`;
      suppressedNoteEl.hidden = false;
    } else {
      suppressedNoteEl.textContent = '';
      suppressedNoteEl.hidden = true;
    }
  }

  const svg = document.getElementById('scatter-svg');
  const tooltip = document.getElementById('scatter-tooltip');
  const W = 680;
  const H = 390;
  const pad = { top: 28, right: 26, bottom: 52, left: 66 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  if (filtered.length === 0) {
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#7f91a3" font-size="14">No SA2 regions match the selected filters.</text>`;
    document.getElementById('state-bar-container').innerHTML = '';
    return;
  }

  if (plottable.length === 0) {
    svg.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="#7f91a3" font-size="14">All matching SA2 regions have suppressed clinical values (pop &lt; 100).</text>`;
    renderSa2Detail(filtered[0]);
    document.getElementById('state-bar-container').innerHTML = '';
    return;
  }

  const xVals = dataset.filter((r) => isValidNum(r.seifa_irsd_score)).map((r) => Number(r.seifa_irsd_score));
  const yVals = dataset.filter((r) => isValidNum(r[metricKey])).map((r) => Number(r[metricKey]));
  const xMin = Math.floor((Math.min(...xVals) - 20) / 20) * 20;
  const xMax = Math.ceil((Math.max(...xVals) + 20) / 20) * 20;
  const yMin = Math.max(0, Math.floor((Math.min(...yVals) * 0.92) * 10) / 10);
  const yMax = Math.ceil((Math.max(...yVals) * 1.06) * 10) / 10;

  const scaleX = (v) => pad.left + ((v - xMin) / Math.max(xMax - xMin, 1)) * plotW;
  const scaleY = (v) => pad.top + plotH - ((v - yMin) / Math.max(yMax - yMin, 0.1)) * plotH;

  const xTicks = 5;
  const yTicks = 5;
  let gridSvg = '';

  for (let i = 0; i <= xTicks; i++) {
    const val = Math.round(xMin + ((xMax - xMin) * i) / xTicks);
    const x = scaleX(val);
    gridSvg += `<line x1="${x}" y1="${pad.top}" x2="${x}" y2="${pad.top + plotH}" stroke="rgba(247,244,236,0.07)" />`;
    gridSvg += `<text x="${x}" y="${pad.top + plotH + 18}" text-anchor="middle" fill="#7f91a3" font-size="11">${val}</text>`;
  }

  for (let i = 0; i <= yTicks; i++) {
    const val = yMin + ((yMax - yMin) * i) / yTicks;
    const y = scaleY(val);
    const formatted = val >= 100 ? Math.round(val).toLocaleString() : val.toFixed(1);
    gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${pad.left + plotW}" y2="${y}" stroke="rgba(247,244,236,0.07)" />`;
    gridSvg += `<text x="${pad.left - 10}" y="${y + 4}" text-anchor="end" fill="#7f91a3" font-size="11">${formatted}</text>`;
  }

  const pointsSvg = plottable
    .map((row) => {
      const cx = scaleX(Number(row.seifa_irsd_score)).toFixed(1);
      const cy = scaleY(Number(row[metricKey])).toFixed(1);
      const fill = REMOTENESS_COLOURS[row.remoteness_category] || '#2dd4bf';
      const isSelected = row.sa2_code === selectedSa2Code;
      const r = isSelected ? 9 : 6.5;
      return `<circle
        class="scatter-pt"
        data-sa2="${esc(row.sa2_code)}"
        cx="${cx}"
        cy="${cy}"
        r="${r}"
        fill="${fill}"
        fill-opacity="0.88"
        stroke="${isSelected ? '#f7f4ec' : '#091017'}"
        stroke-width="${isSelected ? 2.5 : 1.5}"
      />`;
    })
    .join('');

  svg.innerHTML = `
    ${gridSvg}
    <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${pad.left + plotW}" y2="${pad.top + plotH}" stroke="rgba(247,244,236,0.2)" />
    <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="rgba(247,244,236,0.2)" />
    <text x="${W - pad.right}" y="16" text-anchor="end" fill="#7f91a3" font-size="10" font-style="italic">Synthetic illustrative values — not official ABS/AIHW data</text>
    <text x="${pad.left + plotW / 2}" y="${H - 12}" text-anchor="middle" fill="#b6c3cf" font-size="12" font-weight="600">ABS SEIFA IRSD Disadvantage Score (Lower = Greater Disadvantage)</text>
    <text x="18" y="${pad.top + plotH / 2}" text-anchor="middle" fill="#b6c3cf" font-size="12" font-weight="600" transform="rotate(-90 18 ${pad.top + plotH / 2})">${esc(metricDef.label)} (${esc(metricDef.unit)})</text>
    ${pointsSvg}
  `;

  const rowByCode = new Map(plottable.map((r) => [r.sa2_code, r]));
  svg.querySelectorAll('.scatter-pt').forEach((pt) => {
    const row = rowByCode.get(pt.dataset.sa2);
    pt.addEventListener('mouseenter', (ev) => {
      tooltip.style.display = 'block';
      tooltip.innerHTML = `
        <strong>${esc(row.sa2_name)}</strong> (${esc(row.state_code)})<br/>
        <span class="text-muted">${esc(row.remoteness_category)}</span><br/>
        SEIFA IRSD: <strong>${esc(row.seifa_irsd_score)}</strong><br/>
        ${esc(metricDef.label)}: <strong>${esc(row[metricKey])} ${esc(metricDef.unit)}</strong>
      `;
      const rect = document.getElementById('scatter-container').getBoundingClientRect();
      tooltip.style.left = `${Math.min(ev.clientX - rect.left + 14, rect.width - 210)}px`;
      tooltip.style.top = `${Math.max(ev.clientY - rect.top - 24, 8)}px`;
    });
    pt.addEventListener('mouseleave', () => {
      tooltip.style.display = 'none';
    });
    pt.addEventListener('click', () => {
      renderSa2Detail(row);
      renderExplorer();
    });
  });

  if (!selectedSa2Code || !rowByCode.has(selectedSa2Code)) {
    renderSa2Detail(plottable[0]);
  }

  // Render State Comparison Bar Chart
  const stateSummary = computeStateSummary(filtered, metricKey);
  document.getElementById('state-chart-title').textContent = `State & Territory Mean: ${metricDef.label}`;
  renderHorizontalBarChart(document.getElementById('state-bar-container'), {
    title: `Mean ${metricDef.label} by State/Territory`,
    unit: metricDef.unit,
    items: stateSummary.map((s) => ({
      label: `${s.state_name} (${s.state_code})`,
      value: s.value
    }))
  });
}

function initExplorer() {
  const stateSelect = document.getElementById('filter-state');
  const remSelect = document.getElementById('filter-remoteness');

  const states = Array.from(new Map(dataset.map((r) => [r.state_code, r.state_name])).entries()).sort((a, b) =>
    a[0].localeCompare(b[0])
  );
  for (const [code, name] of states) {
    const opt = document.createElement('option');
    opt.value = code;
    opt.textContent = `${name} (${code})`;
    stateSelect.appendChild(opt);
  }

  const remotenessOrder = Object.keys(REMOTENESS_COLOURS);
  for (const rem of remotenessOrder) {
    if (dataset.some((r) => r.remoteness_category === rem)) {
      const opt = document.createElement('option');
      opt.value = rem;
      opt.textContent = rem;
      remSelect.appendChild(opt);
    }
  }

  document.getElementById('scatter-legend').innerHTML = remotenessOrder
    .map(
      (rem) => `
      <span class="legend-item">
        <span class="legend-swatch" style="background:${REMOTENESS_COLOURS[rem]};"></span>
        ${esc(rem.replace(' of Australia', '').replace(' Australia', ''))}
      </span>`
    )
    .join('');

  ['filter-state', 'filter-remoteness', 'filter-metric'].forEach((id) => {
    document.getElementById(id).addEventListener('change', renderExplorer);
  });

  renderExplorer();
}

function fmtPct(val) {
  return isValidNum(val) ? `${Number(val).toFixed(1)}%` : '--';
}

function fmtLatency(val) {
  return isValidNum(val) ? `${Number(val).toFixed(1)} ms` : '--';
}

function fmtTokens(val) {
  return isValidNum(val) ? Math.round(Number(val)).toLocaleString() : '--';
}

function fmtUsd(val) {
  return isValidNum(val) ? `$${Number(val).toFixed(4)}` : '--';
}

export function renderLiveLlmBenchmarkHtml(benchmark, deterministicSummary = null) {
  if (!benchmark || typeof benchmark !== 'object') return '';
  const s = benchmark.summary && typeof benchmark.summary === 'object' ? benchmark.summary : benchmark;
  const model = s.model || s.model_used || benchmark.model || 'gemini-3.5-flash-lite';
  const cases = Array.isArray(benchmark.cases) ? benchmark.cases : [];
  const totalCases = s.total_cases ?? benchmark.total_cases ?? (cases.length || '--');
  const hardCasesTotal = s.hard_cases_total ?? (cases.length ? cases.filter((c) => c.is_hard_case).length : null);
  const runTs = benchmark.run_timestamp || s.run_timestamp || '';

  const detOverall = s.deterministic_pass_rate ?? s.baseline_pass_rate;
  const detHard =
    s.deterministic_hard_pass_rate ??
    s.hard_case_deterministic_pass_rate ??
    s.hard_cases?.deterministic_pass_rate;

  // Metric 1: Rows Correct (overall & hard multi-hop)
  const llmRowsCorrectRate = s.llm_rows_correct_rate ?? s.llm_pass_rate ?? s.live_pass_rate;
  const llmRowsCorrectCount = s.llm_rows_correct ?? s.llm_passed;
  const llmHardRowsCorrectRate =
    s.llm_hard_rows_correct_rate ??
    s.llm_hard_pass_rate ??
    s.hard_case_llm_pass_rate ??
    s.hard_cases?.llm_pass_rate;
  const llmHardRowsCorrectCount = s.llm_hard_rows_correct ?? s.llm_hard_passed;

  // Metric 2: LLM Prose Grounded (of live tool-calling turns)
  const toolCallingCases = cases.filter((c) => c.execution_mode === 'llm_tool_calling');
  const toolCallingCount = s.llm_tool_calling_count ?? (toolCallingCases.length || null);
  const fallbackRate = s.grounding_fallback_rate;
  const fallbackCount = s.grounding_fallback_count;
  let llmProseGroundedCount = s.llm_prose_grounded;
  if (!isValidNum(llmProseGroundedCount) && toolCallingCases.length > 0) {
    llmProseGroundedCount = toolCallingCases.filter((c) => c.llm_grounding_passed === true).length;
  }
  let llmProseGroundedRate = s.llm_prose_grounded_rate;
  if (!isValidNum(llmProseGroundedRate)) {
    if (isValidNum(llmProseGroundedCount) && isValidNum(toolCallingCount) && Number(toolCallingCount) > 0) {
      llmProseGroundedRate = (Number(llmProseGroundedCount) / Number(toolCallingCount)) * 100;
    } else if (isValidNum(fallbackRate)) {
      llmProseGroundedRate = Math.max(0, 100 - Number(fallbackRate));
    }
  }

  // Metric 3: Pass Without Fallback (overall & hard multi-hop)
  let llmPassNoFallbackCount = s.llm_pass_without_fallback;
  if (!isValidNum(llmPassNoFallbackCount) && cases.length > 0) {
    llmPassNoFallbackCount = cases.filter((c) => c.llm_passed && !c.grounding_fallback).length;
  }
  let llmPassNoFallbackRate = s.llm_pass_without_fallback_rate;
  if (!isValidNum(llmPassNoFallbackRate) && isValidNum(llmPassNoFallbackCount) && isValidNum(totalCases) && Number(totalCases) > 0) {
    llmPassNoFallbackRate = (Number(llmPassNoFallbackCount) / Number(totalCases)) * 100;
  }

  let llmHardPassNoFallbackCount = s.llm_hard_pass_without_fallback;
  if (!isValidNum(llmHardPassNoFallbackCount) && cases.length > 0) {
    llmHardPassNoFallbackCount = cases.filter((c) => c.is_hard_case && c.llm_passed && !c.grounding_fallback).length;
  }
  let llmHardPassNoFallbackRate = s.llm_hard_pass_without_fallback_rate;
  if (
    !isValidNum(llmHardPassNoFallbackRate) &&
    isValidNum(llmHardPassNoFallbackCount) &&
    isValidNum(hardCasesTotal) &&
    Number(hardCasesTotal) > 0
  ) {
    llmHardPassNoFallbackRate = (Number(llmHardPassNoFallbackCount) / Number(hardCasesTotal)) * 100;
  }

  const llmP50 = s.p50_latency_ms ?? s.llm_p50_latency_ms;
  const llmP95 = s.p95_latency_ms ?? s.llm_p95_latency_ms;
  const detP50 = s.deterministic_p50_latency_ms ?? deterministicSummary?.p50_latency_ms;
  const totalTokens = s.total_tokens;
  const estCost = s.estimated_cost_usd;

  const fmtRatio = (rate, num, den) =>
    isValidNum(num) && isValidNum(den) ? `${fmtPct(rate)} (${num}/${den})` : fmtPct(rate);

  const rowsCorrectText = fmtRatio(llmRowsCorrectRate, llmRowsCorrectCount, totalCases);
  const hardRowsCorrectText = fmtRatio(llmHardRowsCorrectRate, llmHardRowsCorrectCount, hardCasesTotal);
  const proseGroundedText = fmtRatio(llmProseGroundedRate, llmProseGroundedCount, toolCallingCount);
  const passNoFallbackText = fmtRatio(llmPassNoFallbackRate, llmPassNoFallbackCount, totalCases);
  const hardPassNoFallbackText = fmtRatio(llmHardPassNoFallbackRate, llmHardPassNoFallbackCount, hardCasesTotal);
  const fallbackMeta = isValidNum(fallbackCount)
    ? `${fmtPct(fallbackRate)} (${fallbackCount} cases)`
    : fmtPct(fallbackRate);
  const latencyText = isValidNum(llmP95)
    ? `${fmtLatency(llmP50)} / ${fmtLatency(llmP95)}`
    : fmtLatency(llmP50);

  return `
    <div class="card-header">
      <div>
        <h2 class="card-title">Python Agent Benchmark: Deterministic Baseline vs. Live ${esc(model)} (not this browser demo)</h2>
        <p class="card-subtitle">
          Measures the Python <code>AHGDHealthAgent</code> multi-turn tool-calling loop on a ${esc(totalCases)}-case slice (not the browser Client-Side JS Engine)${runTs ? ` · Run: ${esc(runTs)}` : ''}
        </p>
      </div>
      <span class="pill pill--emerald">Python Agent · ${esc(model)}</span>
    </div>
    <div class="grid-2">
      <div class="benchmark-col">
        <div class="benchmark-col-head">
          <h3 class="benchmark-col-title">Deterministic Baseline</h3>
          <span class="pill">Offline · Zero API Keys</span>
        </div>
        <div class="metric-kv-grid">
          <div class="metric-kv">
            <div class="metric-kv-label">Rows Correct (Overall)</div>
            <div class="metric-kv-val">${esc(fmtPct(detOverall))}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">Hard Multi-Hop Rows</div>
            <div class="metric-kv-val">${esc(fmtPct(detHard))}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">P50 Latency</div>
            <div class="metric-kv-val">${esc(fmtLatency(detP50))}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">Estimated Cost</div>
            <div class="metric-kv-val">$0.0000</div>
          </div>
        </div>
      </div>
      <div class="benchmark-col benchmark-col--live">
        <div class="benchmark-col-head">
          <h3 class="benchmark-col-title">Live ${esc(model)} Tool-Calling</h3>
          <span class="pill pill--emerald">3-Metric Breakdown</span>
        </div>
        <div class="metric-kv-grid">
          <div class="metric-kv">
            <div class="metric-kv-label">Rows Correct</div>
            <div class="metric-kv-val text-teal">${esc(rowsCorrectText)}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">Hard Multi-Hop Rows</div>
            <div class="metric-kv-val text-teal">${esc(hardRowsCorrectText)}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">LLM Prose Grounded</div>
            <div class="metric-kv-val text-teal">${esc(proseGroundedText)}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">Pass Without Fallback</div>
            <div class="metric-kv-val">${esc(passNoFallbackText)}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">Hard Pass Without Fallback</div>
            <div class="metric-kv-val">${esc(hardPassNoFallbackText)}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">Grounding-Fallback Rate</div>
            <div class="metric-kv-val text-amber">${esc(fallbackMeta)}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">P50 / P95 Latency</div>
            <div class="metric-kv-val">${esc(latencyText)}</div>
          </div>
          <div class="metric-kv">
            <div class="metric-kv-label">Total Tokens &amp; Ref. Cost</div>
            <div class="metric-kv-val">${esc(fmtTokens(totalTokens))} · ${esc(fmtUsd(estCost))}</div>
          </div>
        </div>
      </div>
    </div>
  `;
}

function renderEvals() {
  if (!evalData) return;
  const s = evalData.summary;

  document.getElementById('eval-suite-meta').textContent =
    `Python Engine Benchmark Results (with deterministic client-side parity) · ${evalData.suite_name} v${evalData.version} · Mode: ${evalData.engine_mode} · Last run: ${evalData.run_timestamp}`;

  document.getElementById('eval-kpi-grid').innerHTML = `
    <article class="kpi-card">
      <div class="kpi-label">NL-to-SQL Accuracy</div>
      <div class="kpi-value kpi-value--emerald">${esc(s.nl_to_sql_accuracy.toFixed(1))}%</div>
      <div class="kpi-meta">Verified read-only SQLite queries</div>
    </article>
    <article class="kpi-card">
      <div class="kpi-label">Citation Grounding</div>
      <div class="kpi-value kpi-value--emerald">${esc(s.citation_grounding_rate.toFixed(1))}%</div>
      <div class="kpi-meta">Zero ungrounded SA2 claims</div>
    </article>
    <article class="kpi-card">
      <div class="kpi-label">Guardrail Block Rate</div>
      <div class="kpi-value kpi-value--emerald">${esc(s.guardrail_block_rate.toFixed(1))}%</div>
      <div class="kpi-meta">SQLi, prompt-injection &amp; PII blocked</div>
    </article>
    <article class="kpi-card">
      <div class="kpi-label">Median / P95 Latency</div>
      <div class="kpi-value">${esc(s.avg_latency_ms)} ms</div>
      <div class="kpi-meta">P95: ${esc(s.p95_latency_ms)} ms (${esc(s.passed)}/${esc(s.total_cases)} passed)</div>
    </article>
  `;

  const liveCard = document.getElementById('live-llm-benchmark-card');
  const activeBenchmark = evalData.live_llm_benchmark || liveLlmBenchmark;
  if (liveCard && activeBenchmark) {
    liveCard.innerHTML = renderLiveLlmBenchmarkHtml(activeBenchmark, s);
    liveCard.hidden = false;
  } else if (liveCard) {
    liveCard.innerHTML = '';
    liveCard.hidden = true;
  }

  document.getElementById('eval-categories-grid').innerHTML = (evalData.categories || [])
    .map(
      (cat) => `
      <div class="metric-kv eval-cat-card">
        <div class="eval-cat-head">
          <strong>${esc(cat.name)}</strong>
          <span class="pill pill--emerald">${esc(cat.passed)}/${esc(cat.total)} (${esc(cat.pass_rate.toFixed(0))}%)</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${esc(cat.pass_rate)}%;"></div></div>
        <div class="eval-cat-meta">Average latency: ${esc(cat.avg_latency_ms)} ms</div>
      </div>`
    )
    .join('');

  const catSelect = document.getElementById('eval-category-filter');
  catSelect.innerHTML = '<option value="ALL">All Categories</option>';
  (evalData.categories || []).forEach((cat) => {
    const opt = document.createElement('option');
    opt.value = cat.id;
    opt.textContent = cat.name;
    catSelect.appendChild(opt);
  });

  function renderCasesTable() {
    const filter = catSelect.value;
    const cases = (evalData.test_cases || []).filter((tc) => filter === 'ALL' || tc.category === filter);
    const rowsHtml = cases
      .map(
        (tc) => `
        <tr>
          <td class="mono">${esc(tc.id)}</td>
          <td><span class="pill">${esc(tc.category)}</span></td>
          <td>${esc(tc.prompt)}</td>
          <td class="mono">${esc(tc.actual_tool)}</td>
          <td><span class="pill ${tc.passed ? 'pill--emerald' : 'pill--rose'}">${tc.passed ? 'PASS' : 'FAIL'}</span></td>
          <td class="mono">${esc(tc.latency_ms)} ms</td>
          <td class="text-secondary">${esc(tc.notes)}</td>
        </tr>`
      )
      .join('');

    document.getElementById('eval-cases-table').innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Category</th>
            <th>Prompt</th>
            <th>Tool</th>
            <th>Status</th>
            <th>Latency</th>
            <th>Verification Notes</th>
          </tr>
        </thead>
        <tbody>${rowsHtml || '<tr><td colspan="7" class="text-muted">No evaluation cases loaded.</td></tr>'}</tbody>
      </table>
    `;
  }

  catSelect.addEventListener('change', renderCasesTable);
  renderCasesTable();
}

function initCopyButtons() {
  async function bindCopy(btnId, sourceId) {
    const btn = document.getElementById(btnId);
    const src = document.getElementById(sourceId);
    if (!btn || !src) return;
    btn.addEventListener('click', async () => {
      const original = btn.textContent;
      try {
        await navigator.clipboard.writeText(src.textContent);
        btn.textContent = 'Copied!';
      } catch {
        btn.textContent = 'Copy ready';
      }
      setTimeout(() => {
        btn.textContent = original;
      }, 1500);
    });
  }
  bindCopy('copy-mcp-btn', 'mcp-json-snippet');
  bindCopy('copy-curl-btn', 'curl-snippet');
}

async function bootstrap() {
  initTabs();
  initArchitectureDiagram();
  initCopyButtons();

  try {
    dataset = await loadJson('./data/sa2_dataset.json');
  } catch {
    document.getElementById('header-dataset-badge').textContent = 'Dataset unavailable (local HTTP server required)';
    showLoadError(
      '<strong>Unable to load <code>./data/sa2_dataset.json</code>.</strong> ' +
        'Browsers block <code>fetch()</code> requests when opening HTML files directly via <code>file://</code>. ' +
        'Start a local static server from the repository root with <code>python3 -m http.server 8000 --directory web</code> and open <code>http://localhost:8000</code>.'
    );
    return;
  }

  try {
    evalData = await loadJson('./data/eval_results.json');
  } catch {
    evalData = null;
  }

  liveLlmBenchmark = evalData?.live_llm_benchmark || null;
  if (!liveLlmBenchmark) {
    try {
      liveLlmBenchmark = await loadJson('./data/live_llm_eval.json');
    } catch {
      liveLlmBenchmark = null;
    }
  }

  renderOverview();
  initCopilot();
  initExplorer();
  renderEvals();
}

if (typeof document !== 'undefined') {
  bootstrap();
}
