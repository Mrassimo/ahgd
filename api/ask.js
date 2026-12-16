import { readFile } from 'node:fs/promises';
import { askHealthAgent, buildGuardrailBlockedResult, checkGuardrails } from '../web/engine.js';

export const DEFAULT_GEMINI_MODEL = 'gemini-3.5-flash-lite';
const DATASET_URL = new URL('../web/data/sa2_dataset.json', import.meta.url);

const MAX_QUESTION_LENGTH = 500;
const MAX_BODY_BYTES = 8192;
const RATE_LIMIT_MAX_REQUESTS = 20;
const RATE_LIMIT_WINDOW_MS = 60_000;
const UPSTREAM_TIMEOUT_MS = 6_000;
const NUMERIC_GROUNDING_TOLERANCE = 0.015;
const APPROX_ROUNDING_TOLERANCE = 0.5;
const NUMERIC_TOKEN_RE = /(?<![A-Za-z0-9_])-?\d{1,3}(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])-?\d+(?:\.\d+)?(?![A-Za-z0-9_])/g;
const APPROX_PREFIX_RE = /(?:\b(?:about|roughly|nearly|around|approximately|approx\.?)\s+|~\s*)$/i;

/**
 * Best-effort per-instance in-memory IP rate limiter.
 * NOTE: State is local to a single serverless instance and resets on cold starts.
 * Production multi-instance deployments should back rate limiting with Upstash Redis or Vercel KV.
 */
const RATE_LIMIT_METADATA = Object.freeze({
  scope: 'best_effort_per_instance',
  limit: RATE_LIMIT_MAX_REQUESTS,
  window_seconds: RATE_LIMIT_WINDOW_MS / 1000,
  note: 'Best-effort per-instance in-memory rate limiter (resets on cold starts; production multi-instance deployments should use Upstash Redis or Vercel KV).'
});

const AU_STATES = [
  { code: 'NSW', name: 'New South Wales' },
  { code: 'VIC', name: 'Victoria' },
  { code: 'QLD', name: 'Queensland' },
  { code: 'WA', name: 'Western Australia' },
  { code: 'SA', name: 'South Australia' },
  { code: 'TAS', name: 'Tasmania' },
  { code: 'NT', name: 'Northern Territory' },
  { code: 'ACT', name: 'Australian Capital Territory' }
];

const KNOWN_AU_PLACES = [
  'Sydney', 'Melbourne', 'Brisbane', 'Perth', 'Adelaide', 'Hobart', 'Darwin', 'Canberra',
  'Newcastle', 'Wollongong', 'Geelong', 'Cairns', 'Townsville', 'Toowoomba', 'Ballarat',
  'Bendigo', 'Launceston', 'Alice Springs', 'Kalgoorlie', 'Broome', 'Halls Creek',
  'Dandenong', 'Blacktown', 'Parramatta', 'Penrith', 'Fremantle', 'Mandurah', 'Bunbury',
  'Burnie', 'Devonport', 'Katherine', 'Tennant Creek', 'Mount Isa', 'Mackay', 'Rockhampton',
  'Bundaberg', 'Gladstone', 'Mildura', 'Shepparton', 'Albury', 'Wodonga', 'Wagga Wagga',
  'Port Augusta', 'Whyalla', 'Mount Gambier', 'Karratha', 'Port Hedland'
];

let cachedDataset = null;
const rateLimitStore = new Map();

export function resetRateLimiter() {
  rateLimitStore.clear();
}

export function resetDatasetCache() {
  cachedDataset = null;
}

function getClientIp(req) {
  // Prefer platform-set headers on Vercel; x-forwarded-for is only trustworthy
  // behind a trusted reverse proxy (such as Vercel's edge network).
  const vercelForwarded = req?.headers?.['x-vercel-forwarded-for'];
  if (typeof vercelForwarded === 'string' && vercelForwarded.trim()) {
    return vercelForwarded.split(',')[0].trim();
  }
  const realIp = req?.headers?.['x-real-ip'];
  if (typeof realIp === 'string' && realIp.trim()) {
    return realIp.trim();
  }
  const forwarded = req?.headers?.['x-forwarded-for'];
  if (typeof forwarded === 'string' && forwarded.trim()) {
    return forwarded.split(',')[0].trim();
  }
  return req?.socket?.remoteAddress || 'unknown';
}

function checkRateLimit(ip, now = Date.now()) {
  if (rateLimitStore.size > 5000) {
    for (const [key, entry] of rateLimitStore.entries()) {
      if (now >= entry.resetAt) rateLimitStore.delete(key);
    }
  }

  let entry = rateLimitStore.get(ip);
  if (!entry || now >= entry.resetAt) {
    entry = { count: 0, resetAt: now + RATE_LIMIT_WINDOW_MS };
    rateLimitStore.set(ip, entry);
  }

  entry.count += 1;
  if (entry.count > RATE_LIMIT_MAX_REQUESTS) {
    const retryAfterSec = Math.max(1, Math.ceil((entry.resetAt - now) / 1000));
    return { allowed: false, retryAfterSec };
  }
  return { allowed: true, retryAfterSec: 0 };
}

async function loadDataset() {
  if (cachedDataset) return cachedDataset;
  const raw = await readFile(DATASET_URL, 'utf-8');
  cachedDataset = JSON.parse(raw);
  return cachedDataset;
}

function scrubBenignNumericContext(text) {
  // Remove benign domain tokens (SA2, V3, 100k, Privacy Act 1988, SEIFA 2021)
  // and calendar/Census years (2011–2030) appearing near census/year/edition/asgs.
  return text
    .replace(/\bSA[1-4]\b/gi, ' ')
    .replace(/\bV[1-9]\b/gi, ' ')
    .replace(/\b100k\b/gi, ' ')
    .replace(/\bPrivacy\s+Act\s+1988\b/gi, ' ')
    .replace(/\bSEIFA\s+2021\b/gi, ' ')
    .replace(/\b(?:20(?:1[1-9]|2[0-9]|30))(?:\s+(?:abs|aihw))?\s+(?:census|year|edition|asgs)\b/gi, ' ')
    .replace(/\b(?:census|year|edition|asgs)(?:[\s:(-]+(?:edition\s+\d+\s*[(-]*)?)?(?:20(?:1[1-9]|2[0-9]|30))\b/gi, ' ');
}

function extractNumericClaims(text) {
  if (typeof text !== 'string' || !text) return [];
  const scrubbed = scrubBenignNumericContext(text);
  const claims = [];
  for (const match of scrubbed.matchAll(NUMERIC_TOKEN_RE)) {
    const val = Number(match[0].replace(/,/g, ''));
    if (!Number.isFinite(val)) continue;
    const prefix = scrubbed.slice(Math.max(0, (match.index ?? 0) - 24), match.index ?? 0);
    claims.push({
      value: val,
      approx: APPROX_PREFIX_RE.test(prefix)
    });
  }
  return claims;
}

function extractNumericTokens(text) {
  return extractNumericClaims(text).map((c) => c.value);
}

function escapeRegex(str) {
  return String(str).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function mentionsTerm(text, term, caseSensitive = false) {
  if (!text || !term) return false;
  const rx = new RegExp(`(?<![A-Za-z0-9])${escapeRegex(term)}(?![A-Za-z0-9])`, caseSensitive ? '' : 'i');
  return rx.test(text);
}

function collectRowNumbers(row) {
  const nums = [];
  if (!row || typeof row !== 'object') return nums;
  for (const [key, val] of Object.entries(row)) {
    if (typeof val === 'number' && Number.isFinite(val)) {
      nums.push(val, Math.abs(val));
    } else if (key === 'sa2_code' && typeof val === 'string' && /^\d{5,}$/.test(val.trim())) {
      nums.push(Number(val.trim()));
    }
  }
  return nums;
}

const METRIC_COLUMN_PATTERNS = [
  { key: 'diabetes_prevalence', regex: /\b(?:diabetes|diabetic|blood\s+sugar|glycaemic)\b/i },
  { key: 'mental_health_rate', regex: /\b(?:mental\s+health|psychological\s+distress|distress|depression|anxiety)\b/i },
  { key: 'seifa_irsd_score', regex: /\b(?:seifa|irsd|disadvantage\s+score|socio-?economic)\b/i },
  { key: 'gp_visits_per_capita', regex: /\b(?:gp\s+visits?|primary\s+care\s+visits?|doctor\s+visits?)\b/i },
  { key: 'avoidable_hospitalisations_per_100k', regex: /\b(?:avoidable\s+hospitalisations?|preventable\s+hospitalisations?|hospitalisations?)\b/i },
  { key: 'life_expectancy', regex: /\b(?:life\s+expectancy|longevity|lifespan)\b/i },
  { key: 'population_total', regex: /\b(?:population|residents)\b/i },
  { key: 'bulk_billing_rate', regex: /\b(?:bulk[- ]billing)\b/i },
  { key: 'cardiovascular_rate', regex: /\b(?:cardiovascular|heart\s+disease|cvd)\b/i },
  { key: 'heat_stress_days', regex: /\b(?:heat\s+stress|heatwave)\b/i }
];

const HIGH_SUPERLATIVE_RE = /\b(?:highest|maximum|largest|greatest|most\s+elevated)\b/i;
const LOW_SUPERLATIVE_RE = /\b(?:lowest|minimum|smallest|least|fewest)\b/i;
const UNSUPPORTED_COMPARATIVE_RE =
  /\b(?:double|twice|triple|thrice|quadruple|half|\d+(?:\.\d+)?\s*(?:x|times))\s+(?:the\s+)?(?:(?:national|state|australian|overall|regional|sample)\s+)?(?:average|mean|median|baseline)\b/i;

function detectMetricsInText(text) {
  if (!text) return [];
  const matched = [];
  for (const entry of METRIC_COLUMN_PATTERNS) {
    if (entry.regex.test(text)) matched.push(entry.key);
  }
  return matched;
}

function getRowMetricValues(row, metricKey) {
  if (!row || typeof row !== 'object') return [];
  if (typeof row[metricKey] === 'number' && Number.isFinite(row[metricKey])) {
    return [row[metricKey], Math.abs(row[metricKey])];
  }
  const avgKey = `avg_${metricKey}`;
  if (typeof row[avgKey] === 'number' && Number.isFinite(row[avgKey])) {
    return [row[avgKey], Math.abs(row[avgKey])];
  }
  if (typeof row.metric_value === 'number' && Number.isFinite(row.metric_value)) {
    return [row.metric_value, Math.abs(row.metric_value)];
  }
  return [];
}

function hasAverageBaseline(baseResult, rows) {
  if (baseResult?.tool_used === 'detect_equity_gaps' && typeof baseResult.answer === 'string' && /mean:\s*-?\d/i.test(baseResult.answer)) {
    return true;
  }
  return rows.some(
    (r) =>
      r &&
      typeof r === 'object' &&
      Object.keys(r).some((k) => /^(?:national_average|state_average|mean|average|avg_)/i.test(k))
  );
}

function numberMatchesPool(num, pool, tolerance = NUMERIC_GROUNDING_TOLERANCE) {
  const absNum = Math.abs(num);
  return pool.some(
    (g) => Math.abs(g - num) <= tolerance || Math.abs(g - absNum) <= tolerance
  );
}

export function isGroundedInToolOutput(llmText, baseResult, knownDataset = cachedDataset) {
  if (typeof llmText !== 'string' || !llmText.trim()) return false;

  const rows = Array.isArray(baseResult?.rows) ? baseResult.rows : [];
  const hasEntityRows = rows.some(
    (r) => r && typeof r === 'object' && ('sa2_name' in r || 'state_code' in r || 'remoteness_category' in r)
  );

  // Reject unsupported comparative multiplier claims (e.g. "double the national average")
  // when no average/mean baseline exists in the tool output.
  if (UNSUPPORTED_COMPARATIVE_RE.test(llmText) && !hasAverageBaseline(baseResult, rows)) {
    return false;
  }

  const allowedStateCodes = new Set();
  const allowedEntities = new Set();

  for (const row of rows) {
    if (!row || typeof row !== 'object') continue;
    if (typeof row.sa2_name === 'string' && row.sa2_name.trim()) {
      const nameLower = row.sa2_name.trim().toLowerCase();
      allowedEntities.add(nameLower);
      const basePart = nameLower.split(/\s+-\s+/)[0]?.trim();
      if (basePart && basePart.length > 2) allowedEntities.add(basePart);
    }
    if (row.sa2_code) {
      allowedEntities.add(String(row.sa2_code).trim().toLowerCase());
    }
    if (typeof row.state_code === 'string' && row.state_code.trim()) {
      const code = row.state_code.trim().toUpperCase();
      allowedStateCodes.add(code);
      allowedEntities.add(code.toLowerCase());
      const st = AU_STATES.find((s) => s.code === code);
      if (st) allowedEntities.add(st.name.toLowerCase());
    }
    if (typeof row.state_name === 'string' && row.state_name.trim()) {
      allowedEntities.add(row.state_name.trim().toLowerCase());
    }
    if (typeof row.remoteness_category === 'string' && row.remoteness_category.trim()) {
      const remLower = row.remoteness_category.trim().toLowerCase();
      allowedEntities.add(remLower);
      allowedEntities.add(remLower.replace(/\s+of\s+australia$/, '').replace(/\s+australia$/, ''));
    }
  }

  // For cohort comparisons where rows are metric deltas, derive allowed cohorts from baseResult.answer
  if (!hasEntityRows && typeof baseResult?.answer === 'string') {
    for (const st of AU_STATES) {
      if (mentionsTerm(baseResult.answer, st.name, false) || mentionsTerm(baseResult.answer, st.code, true)) {
        allowedStateCodes.add(st.code);
        allowedEntities.add(st.code.toLowerCase());
        allowedEntities.add(st.name.toLowerCase());
      }
    }
    for (const place of KNOWN_AU_PLACES) {
      if (mentionsTerm(baseResult.answer, place, false)) {
        allowedEntities.add(place.toLowerCase());
      }
    }
    if (Array.isArray(knownDataset)) {
      for (const rec of knownDataset) {
        if (typeof rec?.sa2_name === 'string' && mentionsTerm(baseResult.answer, rec.sa2_name, false)) {
          allowedEntities.add(rec.sa2_name.toLowerCase());
        }
      }
    }
    for (const rem of ['Major Cities', 'Inner Regional', 'Outer Regional', 'Remote', 'Very Remote']) {
      if (mentionsTerm(baseResult.answer, rem, false)) {
        allowedEntities.add(rem.toLowerCase());
      }
    }
  }

  // Reject any mention of an Australian state/territory absent from result.rows
  for (const st of AU_STATES) {
    const mentioned = mentionsTerm(llmText, st.name, false) || mentionsTerm(llmText, st.code, true);
    if (mentioned && !allowedStateCodes.has(st.code)) {
      return false;
    }
  }

  // Reject any mention of a known SA2/city absent from result.rows
  const candidatePlaces = new Set(KNOWN_AU_PLACES);
  if (Array.isArray(knownDataset)) {
    for (const rec of knownDataset) {
      if (typeof rec?.sa2_name === 'string' && rec.sa2_name.trim()) {
        candidatePlaces.add(rec.sa2_name.trim());
      }
    }
  }
  const allowedEntityList = Array.from(allowedEntities);
  for (const place of candidatePlaces) {
    const placeLower = place.toLowerCase();
    const isAllowed =
      allowedEntities.has(placeLower) ||
      allowedEntityList.some((allowed) => allowed.includes(placeLower));
    if (!isAllowed && mentionsTerm(llmText, place, false)) {
      return false;
    }
  }

  const hasQuantitativeRows = rows.some(
    (r) => r && typeof r === 'object' && Object.values(r).some((v) => typeof v === 'number' && Number.isFinite(v))
  );

  const claimed = extractNumericClaims(llmText);
  if (claimed.length === 0) {
    if (rows.length === 0) return true;
    // When quantitative rows exist, reject zero-number LLM prose so fabricated qualitative
    // claims or swapped superlatives cannot bypass numeric grounding.
    if (hasQuantitativeRows) {
      return false;
    }
    const deterministicHasNumbers = extractNumericTokens(baseResult?.answer || '').length > 0;
    if (deterministicHasNumbers) {
      return false;
    }
    const mentionsAllowedEntity = allowedEntityList.some((ent) => {
      if (ent.length <= 3 && AU_STATES.some((s) => s.code.toLowerCase() === ent)) {
        return mentionsTerm(llmText, ent.toUpperCase(), true);
      }
      return mentionsTerm(llmText, ent, false);
    });
    return mentionsAllowedEntity;
  }

  // Build strict numeric match pool from tool rows only (no rows.length, no citation IDs)
  const groundedNumbers = new Set();
  for (const row of rows) {
    for (const num of collectRowNumbers(row)) {
      groundedNumbers.add(num);
    }
  }

  // For anomaly detection, also permit the summary mean and std_dev reported in baseResult.answer
  if (baseResult?.tool_used === 'detect_equity_gaps' && typeof baseResult.answer === 'string') {
    const meanMatch = baseResult.answer.match(/mean:\s*(-?\d+(?:\.\d+)?)/i);
    const stdMatch = baseResult.answer.match(/σ=(-?\d+(?:\.\d+)?)/i);
    if (meanMatch) groundedNumbers.add(Number(meanMatch[1]));
    if (stdMatch) groundedNumbers.add(Number(stdMatch[1]));
  }

  const groundedArray = Array.from(groundedNumbers);
  const countContextRe = /\b(?:top|bottom|first|last)\s+(\d{1,3})\b|\b(\d{1,3})\s+(?:sa2s?|regions?|areas?|rows?|outliers?|records?)\b/gi;
  const allowedRowCounts = new Set();
  for (const m of llmText.matchAll(countContextRe)) {
    const n = Number(m[1] || m[2]);
    if (Number.isFinite(n) && n === rows.length) {
      allowedRowCounts.add(n);
    }
  }
  for (const claim of claimed) {
    const tol = claim.approx ? APPROX_ROUNDING_TOLERANCE : NUMERIC_GROUNDING_TOLERANCE;
    if (!numberMatchesPool(claim.value, groundedArray, tol) && !allowedRowCounts.has(claim.value)) {
      return false;
    }
  }

  // Claim-level (Entity, Metric, Value) column binding and superlative direction check
  const sa2Rows = rows.filter((r) => r && typeof r === 'object' && (r.sa2_name || r.sa2_code));
  if (sa2Rows.length > 0) {
    const sentences = llmText.split(/(?<=[.!?])\s+/);
    for (const sentence of sentences) {
      const clauses = sentence
        .split(/(?:,(?!\d)|;|\b(?:while|whereas|and|but)\b)/i)
        .map((c) => c.trim())
        .filter(Boolean);

      let activeRows = [];
      let activeMetrics = [];

      for (const clause of clauses) {
        const clauseMatchedRows = sa2Rows.filter(
          (r) =>
            (r.sa2_name && mentionsTerm(clause, r.sa2_name, false)) ||
            (r.sa2_code && mentionsTerm(clause, String(r.sa2_code), false))
        );
        if (clauseMatchedRows.length > 0) {
          activeRows = clauseMatchedRows;
        }

        const clauseMetrics = detectMetricsInText(clause);
        if (clauseMetrics.length > 0) {
          activeMetrics = clauseMetrics;
        }

        const effectiveMetrics = clauseMetrics.length > 0 ? clauseMetrics : activeMetrics;

        // Superlative direction check: verify claimed highest/lowest matches the actual extreme in rows
        if (activeRows.length > 0 && effectiveMetrics.length > 0) {
          const claimsHigh = HIGH_SUPERLATIVE_RE.test(clause);
          const claimsLow = LOW_SUPERLATIVE_RE.test(clause);
          if (claimsHigh || claimsLow) {
            for (const metricKey of effectiveMetrics) {
              const allVals = sa2Rows
                .map((r) => r[metricKey])
                .filter((v) => typeof v === 'number' && Number.isFinite(v));
              if (allVals.length < 2) continue;
              const maxVal = Math.max(...allVals);
              const minVal = Math.min(...allVals);
              if (maxVal <= minVal) continue;

              const entityVals = activeRows
                .map((r) => r[metricKey])
                .filter((v) => typeof v === 'number' && Number.isFinite(v));
              if (entityVals.length === 0) continue;

              if (claimsHigh && !entityVals.some((v) => Math.abs(v - maxVal) <= NUMERIC_GROUNDING_TOLERANCE)) {
                return false;
              }
              if (claimsLow && !entityVals.some((v) => Math.abs(v - minVal) <= NUMERIC_GROUNDING_TOLERANCE)) {
                return false;
              }
            }
          }
        }

        const clauseClaims = extractNumericClaims(clause);
        if (clauseClaims.length === 0) continue;

        if (activeRows.length > 0) {
          let boundPool = [];
          if (effectiveMetrics.length > 0) {
            for (const mr of activeRows) {
              for (const metricKey of effectiveMetrics) {
                boundPool.push(...getRowMetricValues(mr, metricKey));
              }
            }
          }
          if (boundPool.length === 0) {
            for (const mr of activeRows) {
              boundPool.push(...collectRowNumbers(mr));
            }
          }
          for (const claim of clauseClaims) {
            const tol = claim.approx ? APPROX_ROUNDING_TOLERANCE : NUMERIC_GROUNDING_TOLERANCE;
            if (!numberMatchesPool(claim.value, boundPool, tol)) {
              return false;
            }
          }
        } else if (effectiveMetrics.length > 0) {
          // Even without a named SA2 in the clause, numbers bound to a metric keyword must
          // exist in that specific metric column across the returned rows.
          const metricColPool = [];
          for (const r of sa2Rows) {
            for (const metricKey of effectiveMetrics) {
              metricColPool.push(...getRowMetricValues(r, metricKey));
            }
          }
          if (metricColPool.length > 0) {
            for (const claim of clauseClaims) {
              const tol = claim.approx ? APPROX_ROUNDING_TOLERANCE : NUMERIC_GROUNDING_TOLERANCE;
              if (!numberMatchesPool(claim.value, metricColPool, tol)) {
                return false;
              }
            }
          }
        }
      }
    }
  }

  return true;
}

export function selectConfiguredProvider(env = process.env) {
  const explicit = (env.AHGD_LLM_PROVIDER || '').trim().toLowerCase();
  if (explicit === 'offline' || explicit === 'none') return null;

  if (explicit === 'openai') {
    return env.OPENAI_API_KEY ? 'openai' : null;
  }
  if (explicit === 'anthropic') {
    return env.ANTHROPIC_API_KEY ? 'anthropic' : null;
  }
  if (explicit === 'gemini') {
    return env.GEMINI_API_KEY ? 'gemini' : null;
  }

  if (env.OPENAI_API_KEY) return 'openai';
  if (env.ANTHROPIC_API_KEY) return 'anthropic';
  if (env.GEMINI_API_KEY) return 'gemini';
  return null;
}

async function fetchWithTimeout(url, options, timeoutMs = UPSTREAM_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

function logProviderError(provider, status) {
  console.warn(JSON.stringify({ event: 'llm_provider_error', provider, status }));
}

async function synthesiseWithProvider(question, baseResult) {
  const provider = selectConfiguredProvider(process.env);
  if (!provider) return { status: 'not_configured', provider: null, text: null };

  const contextSummary = JSON.stringify({
    tool_used: baseResult.tool_used,
    sql: baseResult.sql,
    row_count: baseResult.rows.length,
    top_rows: baseResult.rows.slice(0, 5),
    citations: baseResult.citations
  });

  const systemPrompt =
    'You are the AHGD V3 Australian Health Geography Intelligence analyst. ' +
    'Use British English (e.g., standardise, utilise, hospitalisation, centre). ' +
    'Provide a concise 2-3 sentence executive synthesis grounded strictly in the provided SA2 JSON results. ' +
    'Never invent numbers or reveal individual patient data.';

  const userPrompt = `Question: ${question}\n\nVerified Tool Output:\n${contextSummary}`;

  try {
    if (provider === 'openai') {
      const res = await fetchWithTimeout('https://api.openai.com/v1/chat/completions', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${process.env.OPENAI_API_KEY}`
        },
        body: JSON.stringify({
          model: process.env.OPENAI_MODEL || process.env.AHGD_OPENAI_MODEL || 'gpt-4o-mini',
          temperature: 0.1,
          max_tokens: 220,
          messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: userPrompt }
          ]
        })
      });
      if (!res.ok) {
        logProviderError('openai', res.status ?? 'http_error');
        return { status: 'provider_error', provider: 'openai', text: null };
      }
      const json = await res.json();
      const text = json?.choices?.[0]?.message?.content?.trim();
      if (text) return { status: 'synthesised', provider: 'openai', text };
      logProviderError('openai', 'empty_response');
      return { status: 'provider_error', provider: 'openai', text: null };
    }

    if (provider === 'anthropic') {
      const res = await fetchWithTimeout('https://api.anthropic.com/v1/messages', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': process.env.ANTHROPIC_API_KEY,
          'anthropic-version': '2023-06-01'
        },
        body: JSON.stringify({
          model: process.env.ANTHROPIC_MODEL || process.env.AHGD_ANTHROPIC_MODEL || 'claude-sonnet-4-6',
          max_tokens: 220,
          system: systemPrompt,
          messages: [{ role: 'user', content: userPrompt }]
        })
      });
      if (!res.ok) {
        logProviderError('anthropic', res.status ?? 'http_error');
        return { status: 'provider_error', provider: 'anthropic', text: null };
      }
      const json = await res.json();
      const text = json?.content?.[0]?.text?.trim();
      if (text) return { status: 'synthesised', provider: 'anthropic', text };
      logProviderError('anthropic', 'empty_response');
      return { status: 'provider_error', provider: 'anthropic', text: null };
    }

    if (provider === 'gemini') {
      const model = process.env.GEMINI_MODEL || process.env.AHGD_GEMINI_MODEL || DEFAULT_GEMINI_MODEL;
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`;
      const res = await fetchWithTimeout(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': process.env.GEMINI_API_KEY
        },
        body: JSON.stringify({
          contents: [{ parts: [{ text: `${systemPrompt}\n\n${userPrompt}` }] }],
          generationConfig: { temperature: 0.1, maxOutputTokens: 220 }
        })
      });
      if (!res.ok) {
        logProviderError('gemini', res.status ?? 'http_error');
        return { status: 'provider_error', provider: 'gemini', text: null };
      }
      const json = await res.json();
      const text = json?.candidates?.[0]?.content?.parts?.[0]?.text?.trim();
      if (text) return { status: 'synthesised', provider: 'gemini', text };
      logProviderError('gemini', 'empty_response');
      return { status: 'provider_error', provider: 'gemini', text: null };
    }
  } catch (err) {
    const status = err?.name === 'AbortError' ? 'timeout' : 'network_error';
    logProviderError(provider, status);
    return { status: 'provider_error', provider, text: null };
  }

  return { status: 'not_configured', provider: null, text: null };
}

export default async function handler(req, res) {
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');

  if (req.method !== 'POST') {
    res.statusCode = 405;
    res.end(JSON.stringify({ error: 'Method not allowed. Use POST /api/ask with {"question": "..."}.' }));
    return;
  }

  const clientIp = getClientIp(req);
  const rate = checkRateLimit(clientIp);
  if (!rate.allowed) {
    res.setHeader('Retry-After', String(rate.retryAfterSec));
    res.statusCode = 429;
    res.end(
      JSON.stringify({
        error: 'Rate limit exceeded. Please try again shortly.',
        rate_limit: RATE_LIMIT_METADATA
      })
    );
    return;
  }

  const contentLength = Number(req?.headers?.['content-length'] || 0);
  if (Number.isFinite(contentLength) && contentLength > MAX_BODY_BYTES) {
    res.statusCode = 413;
    res.end(JSON.stringify({ error: 'Request payload exceeds maximum allowed size.' }));
    return;
  }

  let body = req.body;
  if (typeof body === 'string') {
    if (Buffer.byteLength(body, 'utf-8') > MAX_BODY_BYTES) {
      res.statusCode = 413;
      res.end(JSON.stringify({ error: 'Request payload exceeds maximum allowed size.' }));
      return;
    }
    try {
      body = JSON.parse(body);
    } catch {
      res.statusCode = 400;
      res.end(JSON.stringify({ error: 'Invalid JSON request body.' }));
      return;
    }
  } else if (body && typeof body === 'object') {
    try {
      if (Buffer.byteLength(JSON.stringify(body), 'utf-8') > MAX_BODY_BYTES) {
        res.statusCode = 413;
        res.end(JSON.stringify({ error: 'Request payload exceeds maximum allowed size.' }));
        return;
      }
    } catch {
      res.statusCode = 400;
      res.end(JSON.stringify({ error: 'Invalid JSON request body.' }));
      return;
    }
  }

  if (typeof body?.question !== 'string' || !body.question.trim()) {
    res.statusCode = 400;
    res.end(JSON.stringify({ error: 'Invalid input: "question" must be a non-empty string.' }));
    return;
  }

  const question = body.question.trim();
  if (question.length > MAX_QUESTION_LENGTH) {
    res.statusCode = 400;
    res.end(JSON.stringify({ error: `Question exceeds the ${MAX_QUESTION_LENGTH}-character limit.` }));
    return;
  }

  // Short-circuit guardrails BEFORE loading the dataset or running agent tools
  const guardStart = Date.now();
  const guard = checkGuardrails(question);
  if (!guard.allowed) {
    const elapsed = Number((Date.now() - guardStart).toFixed(2));
    res.statusCode = 200;
    res.end(
      JSON.stringify({
        ...buildGuardrailBlockedResult(guard, elapsed),
        mode: 'serverless_guardrail',
        rate_limit: RATE_LIMIT_METADATA
      })
    );
    return;
  }

  try {
    const dataset = await loadDataset();
    const baseResult = askHealthAgent(question, dataset);

    const llmResult = await synthesiseWithProvider(question, baseResult);

    let payload;
    if (llmResult.status === 'synthesised' && llmResult.text) {
      if (isGroundedInToolOutput(llmResult.text, baseResult, dataset)) {
        payload = {
          ...baseResult,
          answer: llmResult.text,
          mode: `serverless_${llmResult.provider}`,
          llm_status: 'synthesised',
          rate_limit: RATE_LIMIT_METADATA
        };
      } else {
        payload = {
          ...baseResult,
          mode: 'deterministic_serverless',
          llm_status: 'ungrounded_fallback',
          grounding_fallback: true,
          rate_limit: RATE_LIMIT_METADATA
        };
      }
    } else if (llmResult.status === 'provider_error') {
      payload = {
        ...baseResult,
        mode: 'deterministic_serverless',
        llm_status: 'provider_error',
        rate_limit: RATE_LIMIT_METADATA
      };
    } else {
      payload = {
        ...baseResult,
        mode: 'deterministic_serverless',
        llm_status: 'not_configured',
        rate_limit: RATE_LIMIT_METADATA
      };
    }

    res.statusCode = 200;
    res.end(JSON.stringify(payload));
  } catch {
    res.statusCode = 500;
    res.end(
      JSON.stringify({
        error: 'Internal server error while executing AHGD query.'
      })
    );
  }
}
