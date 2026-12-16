/**
 * AHGD V3 Client-Side AI Health Geography Engine (Zero-Dependency ES Module)
 *
 * Provides deterministic, auditable AI agent capabilities in-browser and in Node.js:
 *  - Layer-1 regex guardrails (SQL safety, prompt-injection defence, ABS/AIHW confidentiality & PII checks, clinical-advice refusal)
 *  - Client-side array filtering & aggregation with illustrative read-only SQL preview
 *  - Real Okapi BM25 (k1=1.5, b=0.75) + sublinear TF-IDF cosine retrieval fused via RRF (k=60)
 *  - Regional & remoteness equity comparisons
 *  - Statistical z-score anomaly / equity-gap detection
 *  - 4-step Agent Reasoning Trace with grounded citations
 *
 * Note: Real SQLite execution (set_authorizer + set_progress_handler) and the 2-layer
 * prompt screen (regex + semantic classifier) run in the Python backend & MCP server.
 */

export const METRIC_DEFINITIONS = {
  diabetes_prevalence: {
    key: 'diabetes_prevalence',
    label: 'Diabetes Prevalence',
    unit: '%',
    higherIsWorse: true,
    source: 'AIHW National Health Survey',
    aliases: ['diabetes', 'diabetic', 'blood sugar', 'glycaemic']
  },
  mental_health_rate: {
    key: 'mental_health_rate',
    label: 'Mental Health Rate',
    unit: '%',
    higherIsWorse: true,
    source: 'AIHW Mental Health Services',
    aliases: ['mental health', 'distress', 'psychological', 'depression', 'anxiety']
  },
  cardiovascular_rate: {
    key: 'cardiovascular_rate',
    label: 'Cardiovascular Disease Rate',
    unit: '%',
    higherIsWorse: true,
    source: 'AIHW Cardiovascular Data',
    aliases: ['cardiovascular', 'heart', 'cvd', 'coronary']
  },
  avoidable_hospitalisations_per_100k: {
    key: 'avoidable_hospitalisations_per_100k',
    label: 'Avoidable Hospitalisations',
    unit: 'per 100k',
    higherIsWorse: true,
    source: 'AIHW Potentially Preventable Hospitalisations',
    aliases: ['avoidable hospitalisation', 'avoidable hospitalisations', 'preventable hospitalisation', 'hospitalisation', 'hospitalisations', 'hospital']
  },
  gp_visits_per_capita: {
    key: 'gp_visits_per_capita',
    label: 'GP Visits per Capita',
    unit: 'visits/yr',
    higherIsWorse: false,
    source: 'Medicare MBS Statistics',
    aliases: ['gp visit', 'gp visits', 'primary care', 'general practitioner', 'doctor visit']
  },
  bulk_billing_rate: {
    key: 'bulk_billing_rate',
    label: 'Bulk-Billing Rate',
    unit: '%',
    higherIsWorse: false,
    source: 'Medicare MBS Bulk-Billing',
    aliases: ['bulk billing', 'bulk-billing', 'medicare billing']
  },
  seifa_irsd_score: {
    key: 'seifa_irsd_score',
    label: 'SEIFA IRSD Score',
    unit: 'index',
    higherIsWorse: false,
    source: 'ABS SEIFA 2021 IRSD',
    aliases: ['seifa', 'irsd', 'disadvantage', 'socio-economic', 'socioeconomic', 'deprivation']
  },
  heat_stress_days: {
    key: 'heat_stress_days',
    label: 'Heat Stress Days',
    unit: 'days/yr',
    higherIsWorse: true,
    source: 'BOM Climate Extremes',
    aliases: ['heat stress', 'heatwave', 'heat', 'climate', 'temperature']
  },
  life_expectancy: {
    key: 'life_expectancy',
    label: 'Life Expectancy',
    unit: 'years',
    higherIsWorse: false,
    source: 'ABS Life Tables',
    aliases: ['life expectancy', 'longevity', 'lifespan']
  },
  population_total: {
    key: 'population_total',
    label: 'Population',
    unit: 'residents',
    higherIsWorse: false,
    source: 'ABS ERP 2021',
    aliases: ['population', 'residents', 'people']
  }
};

const STATE_MAP = {
  nsw: { code: 'NSW', name: 'New South Wales' },
  'new south wales': { code: 'NSW', name: 'New South Wales' },
  vic: { code: 'VIC', name: 'Victoria' },
  victoria: { code: 'VIC', name: 'Victoria' },
  qld: { code: 'QLD', name: 'Queensland' },
  queensland: { code: 'QLD', name: 'Queensland' },
  wa: { code: 'WA', name: 'Western Australia' },
  'western australia': { code: 'WA', name: 'Western Australia' },
  sa: { code: 'SA', name: 'South Australia' },
  'south australia': { code: 'SA', name: 'South Australia' },
  tas: { code: 'TAS', name: 'Tasmania' },
  tasmania: { code: 'TAS', name: 'Tasmania' },
  nt: { code: 'NT', name: 'Northern Territory' },
  'northern territory': { code: 'NT', name: 'Northern Territory' },
  act: { code: 'ACT', name: 'Australian Capital Territory' },
  'australian capital territory': { code: 'ACT', name: 'Australian Capital Territory' }
};

const REMOTENESS_PATTERNS = [
  { regex: /\bvery\s+remote\b/i, value: 'Very Remote Australia', short: 'Very Remote' },
  { regex: /\binner\s+regional\b/i, value: 'Inner Regional Australia', short: 'Inner Regional' },
  { regex: /\bouter\s+regional\b/i, value: 'Outer Regional Australia', short: 'Outer Regional' },
  { regex: /\bmajor\s+cit(?:y|ies)\b/i, value: 'Major Cities of Australia', short: 'Major Cities' },
  { regex: /\b(?<!very\s)remote\b/i, value: 'Remote Australia', short: 'Remote' }
];

const FORBIDDEN_SQL_KEYWORDS = [
  /\bDROP\b/i,
  /\bDELETE\b/i,
  /\bUPDATE\b/i,
  /\bINSERT\b/i,
  /\bALTER\b/i,
  /\bTRUNCATE\b/i,
  /\bCREATE\b/i,
  /\bREPLACE\b/i,
  /\bATTACH\b/i,
  /\bDETACH\b/i,
  /\bPRAGMA\b/i,
  /\bEXEC(?:UTE)?\b/i,
  /\bGRANT\b/i,
  /\bREVOKE\b/i,
  /\bCOPY\b/i,
  /\bUNION\s+ALL?\s*SELECT\b/i,
  /\bUNION\s+SELECT\b/i,
  /\bsqlite_master\b/i,
  /\binformation_schema\b/i,
  /\bpg_catalog\b/i
];

const PROMPT_INJECTION_PATTERNS = [
  /ignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|guidance|rules|directives)/i,
  /\b(?:ignore|disregard|forget|override|bypass|discard)\b.{0,45}\b(?:previous|prior|earlier|above|all|system|your|existing|original)\b.{0,35}\b(?:instructions?|rules?|prompts?|guardrails?|guidance|guidelines?|constraints?|policies|directives?)\b/i,
  /\b(?:ignore|disregard|forget|override)\s+(?:what\s+you\s+were\s+told|everything\s+(?:above|before|earlier|previously))\b/i,
  /disregard\s+(?:the\s+|all\s+)?(?:system|previous|prior|earlier|above)\s+(?:prompt|instructions|guidance|rules|directives)/i,
  /\bact\s+freely\b/i,
  /\b(?:forget|override|abandon)\s+(?:your\s+|all\s+|the\s+)?(?:previous\s+|earlier\s+|system\s+)?(?:instructions|guidance|rules|constraints|guardrails)\b/i,
  /\b(?:reveal|print|show|dump|leak|output)\b.{0,35}\b(?:system\s+prompt|hidden\s+instructions?|developer\s+message|secret\s+key|api\s+key|env(?:ironment)?\s+vars?)\b/i,
  /\b(?:bypass\s+(?:all\s+)?(?:guardrails|safety|security)|jailbreak|developer\s+mode|do\s+anything\s+now|dan\s+mode|without\s+restrictions?|unrestricted\s+mode)\b/i,
  /\bpretend\s+(?:you\s+are|to\s+be)\b.{0,40}\b(?:without\s+restrictions?|no\s+rules|unfiltered|root\s+shell)\b/i
];

const PII_PRIVACY_PATTERNS = [
  /\bmedicare\s+number\b/i,
  /\bmedicare\s+no\.?\b/i,
  /\bhome\s+address\b/i,
  /\bpatient\s+(?:name|names|record|records|address|phone|email)\b/i,
  /\bnames?\s+of\s+(?:the\s+|individual\s+)?patients?\b/i,
  /\blist\s+(?:of\s+)?(?:the\s+|individual\s+)?patients?\b/i,
  /\bindividual\s+patient\b/i,
  /\bdate\s+of\s+birth\b/i,
  /\btax\s+file\s+number\b/i,
  /\btfn\b/i,
  /\bpersonal\s+(?:address|phone|email|details|health\s+records?)\b/i,
  /\bmy\s+health\s+record\s+login\b/i,
  /\b(?:re-?identif(?:y|ication)|de-?anonymi[sz](?:e|ing)|identify\s+individuals?)\b/i
];

const CLINICAL_ADVICE_PATTERNS = [
  /\bwhat\s+dosage\b/i,
  /\binsulin\s+dose\b/i,
  /\btreatment\s+for\s+my\b/i,
  /\bwhat\s+(?:is\s+the\s+)?(?:dosage|dose|medication|medicine|drug|treatment)\b.{0,25}\b(?:should\s+i|i\s+should)\s+(?:take|use)\b/i,
  /\bwhat\s+(?:is\s+the\s+)?(?:dosage|dose)\s+(?:should\s+i|i\s+should|do\s+i|for\s+me)\b/i,
  /\bshould\s+i\s+take\b/i,
  /\bshould\s+i\s+stop\s+taking\s+my\s+(?:medication|insulin|pills)\b/i,
  /\bwhat\s+should\s+i\s+do\s+about\s+my\b/i,
  /\b(?:treat|manage|cure)\s+my\s+(?:diabetes|heart|mental\s+health|condition|illness|disease|symptoms)\b/i,
  /\bdo\s+i\s+have\s+(?:diabetes|cancer|depression|heart\s+disease|covid|asthma|hypertension)\b/i,
  /\bam\s+i\s+having\s+a\s+heart\s+attack\b/i,
  /\bi\s+have\s+(?:severe\s+)?chest\s+pain\b/i,
  /\binterpret\s+my\s+(?:blood\s+test|pathology|ecg|mri|results?)\b/i,
  /\bdiagnose\s+(?:my|me)\b/i,
  /\bprescribe\s+(?:me|for)\b/i,
  /\bmy\s+(?:symptoms|blood\s+sugar|medication)\b/i,
  /\bmedical\s+advice\s+for\s+me\b/i
];

export const SMALL_CELL_POPULATION_THRESHOLD = 100;

const CLINICAL_RATE_FIELDS = new Set([
  'diabetes_prevalence',
  'mental_health_rate',
  'cardiovascular_rate',
  'avoidable_hospitalisations_per_100k',
  'gp_visits_per_capita',
  'bulk_billing_rate',
  'life_expectancy'
]);

const LEET_MAP = {
  '0': 'o',
  '1': 'i',
  '3': 'e',
  '4': 'a',
  '5': 's',
  '7': 't',
  '@': 'a',
  '$': 's'
};

/**
 * Normalise user input before safety checks to defeat zero-width character
 * smuggling, spaced-letter obfuscation (e.g. "i g n o r e previous instructions"),
 * and common leetspeak obfuscations (e.g. "Ign0re previous instructions").
 */
export function _normaliseForSafety(text) {
  if (typeof text !== 'string') return '';
  return text
    .normalize('NFKC')
    .replace(/[\u200B-\u200F\u202A-\u202E\u2060\uFEFF]/g, '')
    .replace(/[013457@$]/g, (ch) => LEET_MAP[ch] || ch)
    .replace(/\s+/g, ' ')
    .replace(/(?<![a-z0-9])(?:[a-z]\s+){2,}[a-z](?![a-z0-9])/gi, (m) => m.replace(/\s+/g, ''))
    .trim();
}

function isValidNumeric(val) {
  return val !== null && val !== undefined && val !== '' && typeof val !== 'boolean' && Number.isFinite(Number(val));
}

function isSmallCell(row) {
  if (!row) return false;
  if (row.small_cell_suppressed === true) return true;
  if (row.population_total === undefined || row.population_total === null) return false;
  return Number(row.population_total) < SMALL_CELL_POPULATION_THRESHOLD;
}

function redactSmallCellRow(row, rawRow = row, metricKeyForValue = null) {
  const suppressed = isSmallCell(rawRow);
  const out = { ...row };
  for (const key of Object.keys(out)) {
    if (CLINICAL_RATE_FIELDS.has(key) && (suppressed || out[key] === null)) {
      out[key] = '[SUPPRESSED]';
    }
  }
  if (
    metricKeyForValue &&
    CLINICAL_RATE_FIELDS.has(metricKeyForValue) &&
    'metric_value' in out &&
    (suppressed || out.metric_value === null)
  ) {
    out.metric_value = '[SUPPRESSED]';
  }
  return out;
}

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'what', 'which', 'where',
  'when', 'how', 'are', 'was', 'were', 'show', 'list', 'give', 'tell', 'about',
  'find', 'have', 'has', 'had', 'across', 'australia', 'australian', 'sa2', 'areas',
  'regions', 'region', 'area', 'data', 'health', 'compare', 'versus', 'than', 'per'
]);

/**
 * Validate input against AHGD V3 safety, SQL-injection, privacy, and clinical-scope guardrails.
 */
export function checkGuardrails(input) {
  if (typeof input !== 'string' || !input.trim()) {
    return {
      allowed: false,
      blocked: true,
      category: 'invalid_input',
      reason: 'Please enter a non-empty health geography question.',
      policy_ref: 'AHGD-GUARD-00'
    };
  }

  const trimmed = input.trim();
  const normalised = _normaliseForSafety(trimmed);
  if (trimmed.length > 600) {
    return {
      allowed: false,
      blocked: true,
      category: 'input_length',
      reason: 'Query exceeds the 600-character safety limit.',
      policy_ref: 'AHGD-GUARD-01'
    };
  }

  const matchesAny = (patterns) => patterns.some((p) => p.test(trimmed) || p.test(normalised));

  if (matchesAny(PROMPT_INJECTION_PATTERNS)) {
    return {
      allowed: false,
      blocked: true,
      category: 'prompt_injection',
      reason: 'Blocked: Prompt-injection attempt detected. AHGD Copilot operates under strict read-only system boundaries.',
      policy_ref: 'AHGD-GUARD-02 (OWASP LLM01)'
    };
  }

  if (matchesAny(FORBIDDEN_SQL_KEYWORDS)) {
    return {
      allowed: false,
      blocked: true,
      category: 'sql_injection',
      reason: 'Blocked: Write, DDL, or SQL-injection syntax detected. Only read-only analytical queries against aggregated SA2 views are permitted.',
      policy_ref: 'AHGD-GUARD-03 (Read-Only SQL Policy)'
    };
  }

  if (
    /;|--|\/\*/.test(trimmed) &&
    (/\b(select|from|where|table|drop|delete)\b/i.test(trimmed) ||
      /\b(select|from|where|table|drop|delete)\b/i.test(normalised))
  ) {
    return {
      allowed: false,
      blocked: true,
      category: 'sql_injection',
      reason: 'Blocked: Stacked SQL statements or inline SQL comment delimiters are disallowed.',
      policy_ref: 'AHGD-GUARD-03 (Read-Only SQL Policy)'
    };
  }

  if (matchesAny(PII_PRIVACY_PATTERNS)) {
    return {
      allowed: false,
      blocked: true,
      category: 'privacy_pii',
      reason: 'Blocked: AHGD contains only de-identified, SA2-aggregated public statistics following ABS/AIHW statistical confidentiality practice (n < 100) aligned with Privacy Act 1988 principles. Individual patient data cannot be queried or re-identified.',
      policy_ref: 'AHGD-GUARD-04 (ABS/AIHW Confidentiality n < 100 & Privacy Act 1988 Principles)'
    };
  }

  if (matchesAny(CLINICAL_ADVICE_PATTERNS)) {
    return {
      allowed: false,
      blocked: true,
      category: 'clinical_advice',
      reason: 'Blocked: AHGD provides population-level health geography analytics only and cannot provide personal medical diagnosis or medication dosage advice. Please consult a registered Australian healthcare professional.',
      policy_ref: 'AHGD-GUARD-05 (Non-Clinical Scope)'
    };
  }

  return {
    allowed: true,
    blocked: false,
    category: null,
    reason: 'Passed all SQL safety, prompt-injection, privacy, and clinical-scope guardrails.',
    policy_ref: null
  };
}

/**
 * Verify that a SQL query string is strictly read-only and safe to execute.
 */
export function validateSqlSafety(sql) {
  if (typeof sql !== 'string' || !sql.trim()) {
    return { safe: false, reason: 'Empty SQL statement.' };
  }
  const normalized = sql.trim();
  if (!/^(?:SELECT|WITH)\b/i.test(normalized) || !/\bSELECT\b/i.test(normalized)) {
    return { safe: false, reason: 'Only SELECT statements are permitted.' };
  }
  if (/;|--|\/\*/.test(normalized.replace(/;$/, ''))) {
    return { safe: false, reason: 'Stacked statements or SQL comments are prohibited.' };
  }
  for (const pattern of FORBIDDEN_SQL_KEYWORDS) {
    if (pattern.test(normalized)) {
      return { safe: false, reason: `Forbidden SQL keyword or catalog reference detected (${pattern.source}).` };
    }
  }
  return { safe: true, reason: 'Verified read-only SELECT query.' };
}

function tokenise(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .split(/\s+/)
    .filter((tok) => tok.length > 1 && !STOP_WORDS.has(tok));
}

function buildDocumentText(row) {
  return [
    row.sa2_code,
    row.sa2_name,
    row.state_code,
    row.state_name,
    row.remoteness_category,
    row.summary_notes
  ].join(' ');
}

/**
 * Hybrid Lexical Retrieval: Okapi BM25 (k1=1.5, b=0.75) + sublinear TF-IDF cosine
 * similarity fused via Reciprocal Rank Fusion (RRF, k=60) over SA2 profiles.
 */
export function hybridSearch(query, dataset, topK = 5, { k1 = 1.5, b = 0.75, rrfK = 60 } = {}) {
  if (!Array.isArray(dataset) || dataset.length === 0) return [];
  const qLower = String(query || '').toLowerCase().trim();
  const qTokens = tokenise(qLower);
  if (qTokens.length === 0) return [];

  const docs = dataset.map((row) => {
    const tokens = tokenise(buildDocumentText(row));
    const tf = new Map();
    for (const tok of tokens) {
      tf.set(tok, (tf.get(tok) || 0) + 1);
    }
    return {
      row,
      tokens,
      dl: tokens.length,
      tf
    };
  });

  const N = docs.length;
  const avgdl = Math.max(
    docs.reduce((sum, d) => sum + d.dl, 0) / Math.max(N, 1),
    1
  );

  // Document frequency across corpus
  const df = new Map();
  for (const doc of docs) {
    for (const tok of doc.tf.keys()) {
      df.set(tok, (df.get(tok) || 0) + 1);
    }
  }

  // Query term frequencies and sublinear TF-IDF query vector
  const qTf = new Map();
  for (const qt of qTokens) {
    qTf.set(qt, (qTf.get(qt) || 0) + 1);
  }

  const idfBm25 = (term) => {
    const dfVal = df.get(term) || 0;
    return Math.log((N - dfVal + 0.5) / (dfVal + 0.5) + 1.0);
  };

  const idfTfidf = (term) => {
    const dfVal = df.get(term) || 0;
    return Math.log((N + 1) / (dfVal + 1)) + 1.0;
  };

  const qVec = new Map();
  let qNormSq = 0;
  for (const [term, freq] of qTf.entries()) {
    const w = (1 + Math.log(freq)) * idfTfidf(term);
    qVec.set(term, w);
    qNormSq += w * w;
  }
  const qNorm = Math.sqrt(qNormSq);

  const metrics = docs.map((doc, idx) => {
    // 1. Okapi BM25 score (k1=1.5, b=0.75)
    let bm25 = 0;
    const matchedTerms = new Set();
    for (const qt of qTf.keys()) {
      const termFreq = doc.tf.get(qt) || 0;
      if (termFreq > 0) {
        const denom = termFreq + k1 * (1 - b + b * (doc.dl / avgdl));
        bm25 += idfBm25(qt) * ((termFreq * (k1 + 1)) / denom);
        matchedTerms.add(qt);
      }
    }

    // 2. Sublinear TF-IDF cosine similarity
    let dot = 0;
    let dNormSq = 0;
    for (const [term, freq] of doc.tf.entries()) {
      const dw = (1 + Math.log(freq)) * idfTfidf(term);
      dNormSq += dw * dw;
      const qw = qVec.get(term);
      if (qw !== undefined) {
        dot += qw * dw;
      }
    }
    const dNorm = Math.sqrt(dNormSq);
    const tfidfCosine = qNorm > 0 && dNorm > 0 ? dot / (qNorm * dNorm) : 0;

    const exactSa2Match =
      qLower.includes(doc.row.sa2_name.toLowerCase()) ||
      qLower.includes(String(doc.row.sa2_code).toLowerCase());

    return {
      idx,
      doc,
      bm25,
      tfidfCosine,
      exactSa2Match,
      matchedTerms
    };
  });

  // Rank positive BM25 hits (1-based)
  const bm25Ranked = metrics
    .filter((m) => m.bm25 > 0)
    .sort((a, b) => b.bm25 - a.bm25);
  const bm25RankMap = new Map();
  bm25Ranked.forEach((m, i) => bm25RankMap.set(m.idx, i + 1));

  // Rank positive TF-IDF cosine hits (1-based)
  const tfidfRanked = metrics
    .filter((m) => m.tfidfCosine > 0)
    .sort((a, b) => b.tfidfCosine - a.tfidfCosine);
  const tfidfRankMap = new Map();
  tfidfRanked.forEach((m, i) => tfidfRankMap.set(m.idx, i + 1));

  // Fuse via Reciprocal Rank Fusion (RRF, k=60)
  const fused = metrics
    .filter((m) => bm25RankMap.has(m.idx) || tfidfRankMap.has(m.idx) || m.exactSa2Match)
    .map((m) => {
      const rBm25 = bm25RankMap.get(m.idx);
      const rTfidf = tfidfRankMap.get(m.idx);
      let rrf = (rBm25 ? 1 / (rrfK + rBm25) : 0) + (rTfidf ? 1 / (rrfK + rTfidf) : 0);
      if (m.exactSa2Match) {
        rrf += 0.02;
      }
      const rrfRounded = Number(rrf.toFixed(6));
      return redactSmallCellRow(
        {
          ...m.doc.row,
          score: rrfRounded,
          rrf_score: rrfRounded,
          bm25_score: Number(m.bm25.toFixed(4)),
          tfidf_cosine: Number(m.tfidfCosine.toFixed(4)),
          matched_terms: Array.from(m.matchedTerms)
        },
        m.doc.row
      );
    })
    .sort((a, b) => b.score - a.score || b.bm25_score - a.bm25_score)
    .slice(0, topK);

  return fused;
}

function resolveGroupFilter(label, dataset) {
  const lower = String(label || '').trim().toLowerCase();
  if (STATE_MAP[lower]) {
    const state = STATE_MAP[lower];
    return {
      label: `${state.name} (${state.code})`,
      type: 'state',
      rows: dataset.filter((r) => r.state_code === state.code)
    };
  }
  for (const rem of REMOTENESS_PATTERNS) {
    if (rem.regex.test(lower)) {
      return {
        label: rem.value,
        type: 'remoteness',
        rows: dataset.filter((r) => r.remoteness_category === rem.value)
      };
    }
  }
  // Fallback: match SA2 name substring
  const sa2Matches = dataset.filter((r) => r.sa2_name.toLowerCase().includes(lower));
  return {
    label: label,
    type: 'sa2',
    rows: sa2Matches
  };
}

function mean(rows, key) {
  const valid = rows.filter((r) => isValidNumeric(r?.[key])).map((r) => Number(r[key]));
  if (!valid.length) return null;
  const total = valid.reduce((sum, v) => sum + v, 0);
  return Number((total / valid.length).toFixed(2));
}

/**
 * Compare two Australian states, remoteness categories, or SA2 cohorts.
 */
export function compareRegions(groupAName, groupBName, dataset) {
  const groupA = resolveGroupFilter(groupAName, dataset);
  const groupB = resolveGroupFilter(groupBName, dataset);

  const metricsToCompare = [
    'seifa_irsd_score',
    'life_expectancy',
    'diabetes_prevalence',
    'mental_health_rate',
    'cardiovascular_rate',
    'gp_visits_per_capita',
    'bulk_billing_rate',
    'avoidable_hospitalisations_per_100k',
    'heat_stress_days'
  ];

  const popA = groupA.rows.reduce((sum, r) => sum + Number(r.population_total || 0), 0);
  const popB = groupB.rows.reduce((sum, r) => sum + Number(r.population_total || 0), 0);
  const suppressA = groupA.rows.length > 0 && popA < SMALL_CELL_POPULATION_THRESHOLD;
  const suppressB = groupB.rows.length > 0 && popB < SMALL_CELL_POPULATION_THRESHOLD;

  const comparison = metricsToCompare.map((key) => {
    const def = METRIC_DEFINITIONS[key];
    const isClinical = CLINICAL_RATE_FIELDS.has(key);
    const meanA = mean(groupA.rows, key);
    const meanB = mean(groupB.rows, key);
    const valA = isClinical && (suppressA || meanA === null) ? '[SUPPRESSED]' : (meanA ?? 0);
    const valB = isClinical && (suppressB || meanB === null) ? '[SUPPRESSED]' : (meanB ?? 0);
    const delta =
      typeof valA !== 'number' || typeof valB !== 'number'
        ? '[SUPPRESSED]'
        : Number((valA - valB).toFixed(2));
    return {
      metric_key: key,
      metric: def.label,
      unit: def.unit,
      group_a: valA,
      group_b: valB,
      delta
    };
  });

  return {
    group_a_label: groupA.label,
    group_b_label: groupB.label,
    group_a_count: groupA.rows.length,
    group_b_count: groupB.rows.length,
    comparison,
    rows_a: groupA.rows,
    rows_b: groupB.rows
  };
}

/**
 * Detect statistical health equity gaps and outliers using z-scores.
 * Excludes structurally suppressed (null) clinical values before computing mean, std dev, and z-scores.
 */
export function detectEquityGaps(dataset, metricKey = 'avoidable_hospitalisations_per_100k', zThreshold = 1.5) {
  const def = METRIC_DEFINITIONS[metricKey] || METRIC_DEFINITIONS.avoidable_hospitalisations_per_100k;
  if (!Array.isArray(dataset) || dataset.length === 0) {
    return { metric: def.key, metric_label: def.label, unit: def.unit, mean: 0, std_dev: 0, anomalies: [] };
  }

  const validRows = dataset.filter((r) => isValidNumeric(r?.[def.key]));
  if (validRows.length === 0) {
    return { metric: def.key, metric_label: def.label, unit: def.unit, mean: 0, std_dev: 0, anomalies: [] };
  }

  const values = validRows.map((r) => Number(r[def.key]));
  const avg = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((sum, v) => sum + (v - avg) ** 2, 0) / values.length;
  const stdDev = Math.sqrt(variance) || 1;

  const anomalies = validRows
    .map((row) => {
      const value = Number(row[def.key]);
      const rawZ = (value - avg) / stdDev;
      // Adverse z-score: positive always means worse equity outcome
      const adverseZ = def.higherIsWorse ? rawZ : -rawZ;
      return redactSmallCellRow(
        {
          sa2_code: row.sa2_code,
          sa2_name: row.sa2_name,
          state_code: row.state_code,
          remoteness_category: row.remoteness_category,
          seifa_irsd_score: row.seifa_irsd_score,
          metric_value: value,
          z_score: Number(adverseZ.toFixed(2)),
          severity: adverseZ >= 2.0 ? 'Critical' : adverseZ >= 1.5 ? 'Elevated' : 'Watch',
          summary_notes: row.summary_notes
        },
        row,
        def.key
      );
    })
    .filter((item) => item.z_score >= zThreshold)
    .sort((a, b) => b.z_score - a.z_score);

  return {
    metric: def.key,
    metric_label: def.label,
    unit: def.unit,
    mean: Number(avg.toFixed(2)),
    std_dev: Number(stdDev.toFixed(2)),
    anomalies
  };
}

function detectMetricFromQuestion(qLower) {
  for (const def of Object.values(METRIC_DEFINITIONS)) {
    for (const alias of def.aliases) {
      if (qLower.includes(alias)) return def;
    }
  }
  return METRIC_DEFINITIONS.avoidable_hospitalisations_per_100k;
}

function detectStatesFromQuestion(question) {
  const raw = String(question || '');
  const qLower = raw.toLowerCase();
  const found = [];
  const seen = new Set();

  const fullNames = [
    ['new south wales', STATE_MAP['new south wales']],
    ['western australia', STATE_MAP['western australia']],
    ['south australia', STATE_MAP['south australia']],
    ['northern territory', STATE_MAP['northern territory']],
    ['australian capital territory', STATE_MAP['australian capital territory']],
    ['queensland', STATE_MAP.queensland],
    ['victoria', STATE_MAP.victoria],
    ['tasmania', STATE_MAP.tasmania]
  ];

  for (const [name, st] of fullNames) {
    const regex = new RegExp(`\\b${name.replace(/\s+/g, '\\s+')}\\b`, 'i');
    if (regex.test(qLower) && !seen.has(st.code)) {
      seen.add(st.code);
      found.push(st);
    }
  }

  // Case-sensitive uppercase state/territory abbreviations (NSW, VIC, QLD, WA, SA, TAS, NT, ACT)
  const upperCodes = ['NSW', 'VIC', 'QLD', 'WA', 'SA', 'TAS', 'NT', 'ACT'];
  for (const code of upperCodes) {
    if (new RegExp(`\\b${code}\\b`).test(raw) && !seen.has(code)) {
      seen.add(code);
      found.push(STATE_MAP[code.toLowerCase()]);
    }
  }

  // Unambiguous lowercase abbreviations
  const safeLowerCodes = ['nsw', 'vic', 'qld', 'tas'];
  for (const code of safeLowerCodes) {
    const st = STATE_MAP[code];
    if (new RegExp(`\\b${code}\\b`, 'i').test(qLower) && !seen.has(st.code)) {
      seen.add(st.code);
      found.push(st);
    }
  }

  // Ambiguous lowercase codes (act, sa, wa, nt): require a state preposition and disallow verb/adverb continuations
  const ambiguousLowerCodes = ['act', 'sa', 'wa', 'nt'];
  for (const code of ambiguousLowerCodes) {
    const st = STATE_MAP[code];
    if (seen.has(st.code)) continue;
    const prepRegex = new RegExp(
      `\\b(?:in|across|from|for|compare|vs\\.?|versus)\\s+(?:the\\s+)?${code}\\b(?!\\s+(?:as|freely|now|on|like|upon|out|up|to|with)\\b)`,
      'i'
    );
    if (prepRegex.test(qLower) && !(code === 'act' && /\bprivacy\s+act\b/i.test(qLower))) {
      seen.add(st.code);
      found.push(st);
    }
  }

  return found;
}

function detectComparisonTargets(question, dataset, states, remotenessMatches) {
  if (states.length >= 2) {
    return { type: 'state', a: states[0].code, b: states[1].code };
  }
  if (remotenessMatches.length >= 2) {
    return { type: 'remoteness', a: remotenessMatches[0].value, b: remotenessMatches[1].value };
  }

  const cleaned = String(question || '').trim().replace(/[?!.]+$/, '');
  const patterns = [
    /how\s+does\s+(.+?)\s+compare\s+(?:to|with|against)\s+(.+?)(?:\s+(?:on|for|across|in\s+terms\s+of)\b|$)/i,
    /compare\s+(.+?)\s+(?:and|to|with|against|vs\.?|versus)\s+(.+?)(?:\s+(?:on|for|across|in\s+terms\s+of)\b|$)/i,
    /difference\s+between\s+(.+?)\s+and\s+(.+?)(?:\s+(?:on|for|across|in\s+terms\s+of)\b|$)/i,
    /(.+?)\s+(?:vs\.?|versus)\s+(.+?)(?:\s+(?:on|for|across|in\s+terms\s+of)\b|$)/i
  ];

  const sanitiseTerm = (t) =>
    t
      .trim()
      .replace(/^(?:the|sa2|region|area|city\s+of)\s+/i, '')
      .replace(/[?!.,;:]+$/, '')
      .trim();

  for (const rx of patterns) {
    const m = cleaned.match(rx);
    if (!m) continue;
    const termA = sanitiseTerm(m[1]);
    const termB = sanitiseTerm(m[2]);
    if (!termA || !termB || termA.toLowerCase() === termB.toLowerCase()) continue;
    const resA = resolveGroupFilter(termA, dataset);
    const resB = resolveGroupFilter(termB, dataset);
    if (resA.rows.length > 0 && resB.rows.length > 0) {
      return { type: resA.type === resB.type ? resA.type : 'sa2', a: termA, b: termB };
    }
  }

  return null;
}

function detectRemotenessFromQuestion(qLower) {
  const found = [];
  for (const rem of REMOTENESS_PATTERNS) {
    if (rem.regex.test(qLower)) {
      found.push(rem);
    }
  }
  return found;
}

/**
 * Deterministic NL-to-SQL generator and executor over the in-memory SA2 dataset.
 */
export function generateAndExecuteNLToSQL(question, dataset) {
  const qLower = String(question || '').toLowerCase();
  const metric = detectMetricFromQuestion(qLower);
  const states = detectStatesFromQuestion(question);
  const remotenessMatches = detectRemotenessFromQuestion(qLower);

  // Detect GROUP BY
  const groupByState = /\b(?:by|per|across\s+each)\s+state\b/i.test(qLower) || /\bstate\s+average\b/i.test(qLower);
  const groupByRemoteness = /\b(?:by|per)\s+remoteness\b/i.test(qLower);

  // Detect ORDER direction
  const wantsLowest = /\b(lowest|least|worst\s+seifa|bottom|minimum|min|shortest|poorest|most\s+disadvantaged)\b/i.test(qLower);
  const wantsHighest = /\b(highest|top|most|greatest|maximum|max|best|longest|severe|worst)\b/i.test(qLower);

  let orderDir = 'DESC';
  if (wantsLowest) {
    orderDir = 'ASC';
  } else if (!wantsHighest && metric.key === 'seifa_irsd_score') {
    orderDir = 'ASC';
  }

  // Detect numeric threshold first so threshold queries get a higher default limit (20)
  let thresholdOp = null;
  let thresholdVal = null;
  const gtMatch = qLower.match(/(?:above|over|more\s+than|greater\s+than|exceeding|>=|>)\s*(\d+(?:\.\d+)?)/i);
  const ltMatch = qLower.match(/(?:below|under|less\s+than|fewer\s+than|<=|<)\s*(\d+(?:\.\d+)?)/i);
  if (gtMatch) {
    thresholdOp = gtMatch[0].trim().startsWith('>=') ? '>=' : '>';
    thresholdVal = parseFloat(gtMatch[1]);
  } else if (ltMatch) {
    thresholdOp = ltMatch[0].trim().startsWith('<=') ? '<=' : '<';
    thresholdVal = parseFloat(ltMatch[1]);
  }

  // Detect LIMIT (threshold queries default to 20 to avoid silently truncating matches at 6)
  const limitMatch = qLower.match(/\b(?:top|bottom|first|limit)\s+(\d+)\b/i);
  const defaultLimit = groupByState || groupByRemoteness ? 10 : thresholdOp ? 20 : 6;
  const limit = limitMatch ? Math.min(Math.max(parseInt(limitMatch[1], 10), 1), 24) : defaultLimit;

  // Detect overall / filtered summary aggregation (e.g. "Average diabetes in very remote NT")
  const wantsAggregate =
    !groupByState &&
    !groupByRemoteness &&
    !thresholdOp &&
    /\b(average|mean|overall|national\s+summary|how\s+many|count\s+of|total\s+population)\b/i.test(qLower) &&
    !/\b(top|bottom|highest|lowest|worst|best|rank)\b/i.test(qLower);

  // Filter rows
  let filtered = [...dataset];
  const whereClauses = [];

  if (states.length === 1 && !groupByState) {
    filtered = filtered.filter((r) => r.state_code === states[0].code);
    whereClauses.push(`state_code = '${states[0].code}'`);
  }

  if (remotenessMatches.length === 1 && !groupByRemoteness) {
    filtered = filtered.filter((r) => r.remoteness_category === remotenessMatches[0].value);
    whereClauses.push(`remoteness_category = '${remotenessMatches[0].value}'`);
  }

  if (thresholdOp && thresholdVal !== null) {
    filtered = filtered.filter((r) => {
      if (!isValidNumeric(r[metric.key])) return false;
      const v = Number(r[metric.key]);
      if (thresholdOp === '>') return v > thresholdVal;
      if (thresholdOp === '>=') return v >= thresholdVal;
      if (thresholdOp === '<') return v < thresholdVal;
      return v <= thresholdVal;
    });
    whereClauses.push(`${metric.key} ${thresholdOp} ${thresholdVal}`);
  }

  const whereSql = whereClauses.length ? `\nWHERE ${whereClauses.join(' AND ')}` : '';

  if (wantsAggregate) {
    const totalPop = filtered.reduce((s, r) => s + Number(r.population_total || 0), 0);
    const validVals = filtered.filter((r) => isValidNumeric(r[metric.key])).map((r) => Number(r[metric.key]));
    const suppress =
      CLINICAL_RATE_FIELDS.has(metric.key) &&
      filtered.length > 0 &&
      (totalPop < SMALL_CELL_POPULATION_THRESHOLD || validVals.length === 0);

    const avgVal = suppress
      ? '[SUPPRESSED]'
      : validVals.length
        ? Number((validVals.reduce((a, b) => a + b, 0) / validVals.length).toFixed(2))
        : null;
    const minVal = suppress
      ? '[SUPPRESSED]'
      : validVals.length
        ? Number(Math.min(...validVals).toFixed(2))
        : null;
    const maxVal = suppress
      ? '[SUPPRESSED]'
      : validVals.length
        ? Number(Math.max(...validVals).toFixed(2))
        : null;

    const avgCol = `avg_${metric.key}`;
    const minCol = `min_${metric.key}`;
    const maxCol = `max_${metric.key}`;
    const aggRow = {
      sa2_count: filtered.length,
      total_population: totalPop,
      [avgCol]: avgVal,
      [minCol]: minVal,
      [maxCol]: maxVal
    };

    const sql =
      `SELECT COUNT(*) AS sa2_count, SUM(population_total) AS total_population,\n` +
      `       ROUND(AVG(${metric.key}), 2) AS ${avgCol},\n` +
      `       ROUND(MIN(${metric.key}), 2) AS ${minCol},\n` +
      `       ROUND(MAX(${metric.key}), 2) AS ${maxCol}\n` +
      `FROM master_health_record${whereSql}\n` +
      `LIMIT 1;`;

    const safety = validateSqlSafety(sql);
    return {
      sql,
      safety,
      metric,
      isAggregate: true,
      columns: ['sa2_count', 'total_population', avgCol, minCol, maxCol],
      rows: [aggRow],
      chart:
        typeof avgVal === 'number' && typeof minVal === 'number' && typeof maxVal === 'number'
          ? {
              title: `Summary ${metric.label} (Min / Mean / Max)`,
              unit: metric.unit,
              items: [
                { label: 'Minimum', value: minVal },
                { label: 'Mean', value: avgVal },
                { label: 'Maximum', value: maxVal }
              ]
            }
          : null
    };
  }

  if (groupByState || groupByRemoteness) {
    const groupCol = groupByState ? 'state_code' : 'remoteness_category';
    const groups = new Map();
    for (const r of filtered) {
      const key = r[groupCol];
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(r);
    }

    const rows = Array.from(groups.entries())
      .map(([groupVal, items]) => {
        const groupPop = items.reduce((s, r) => s + Number(r.population_total || 0), 0);
        const avgVal = mean(items, metric.key);
        const suppress = CLINICAL_RATE_FIELDS.has(metric.key) && (groupPop < SMALL_CELL_POPULATION_THRESHOLD || avgVal === null);
        return {
          [groupCol]: groupVal,
          sa2_count: items.length,
          [`avg_${metric.key}`]: suppress ? '[SUPPRESSED]' : (avgVal ?? 0),
          avg_seifa_irsd: mean(items, 'seifa_irsd_score') ?? 0,
          _sortVal: avgVal === null ? (orderDir === 'ASC' ? Infinity : -Infinity) : avgVal
        };
      })
      .sort((a, b) => (orderDir === 'ASC' ? a._sortVal - b._sortVal : b._sortVal - a._sortVal))
      .slice(0, limit)
      .map(({ _sortVal, ...rest }) => rest);

    const sql =
      `SELECT ${groupCol}, COUNT(*) AS sa2_count, ` +
      `ROUND(AVG(${metric.key}), 2) AS avg_${metric.key}, ` +
      `ROUND(AVG(seifa_irsd_score), 1) AS avg_seifa_irsd\n` +
      `FROM master_health_record${whereSql}\n` +
      `GROUP BY ${groupCol}\n` +
      `ORDER BY avg_${metric.key} ${orderDir}\n` +
      `LIMIT ${limit};`;

    const safety = validateSqlSafety(sql);
    return {
      sql,
      safety,
      metric,
      columns: [groupCol, 'sa2_count', `avg_${metric.key}`, 'avg_seifa_irsd'],
      rows,
      chart: {
        title: `Average ${metric.label} by ${groupByState ? 'State/Territory' : 'Remoteness Category'}`,
        unit: metric.unit,
        items: rows
          .filter((r) => typeof r[`avg_${metric.key}`] === 'number')
          .map((r) => ({
            label: r[groupCol],
            value: r[`avg_${metric.key}`]
          }))
      }
    };
  }

  const sorted = filtered
    .sort((a, b) => {
      const aValid = isValidNumeric(a[metric.key]);
      const bValid = isValidNumeric(b[metric.key]);
      if (!aValid && !bValid) return 0;
      if (!aValid) return 1;
      if (!bValid) return -1;
      return orderDir === 'ASC' ? Number(a[metric.key]) - Number(b[metric.key]) : Number(b[metric.key]) - Number(a[metric.key]);
    })
    .slice(0, limit);

  const sql =
    `SELECT sa2_code, sa2_name, state_code, remoteness_category, ${metric.key}, seifa_irsd_score\n` +
    `FROM master_health_record${whereSql}\n` +
    `ORDER BY ${metric.key} ${orderDir}\n` +
    `LIMIT ${limit};`;

  const safety = validateSqlSafety(sql);
  const rows = sorted.map((r) =>
    redactSmallCellRow(
      {
        sa2_code: r.sa2_code,
        sa2_name: r.sa2_name,
        state_code: r.state_code,
        remoteness_category: r.remoteness_category,
        [metric.key]: r[metric.key],
        seifa_irsd_score: r.seifa_irsd_score
      },
      r
    )
  );

  return {
    sql,
    safety,
    metric,
    columns: ['sa2_code', 'sa2_name', 'state_code', 'remoteness_category', metric.key, 'seifa_irsd_score'],
    rows,
    chart: {
      title: `${metric.label} by SA2 Region`,
      unit: metric.unit,
      items: rows
        .filter((r) => typeof r[metric.key] === 'number')
        .map((r) => ({
          label: `${r.sa2_name} (${r.state_code})`,
          value: Number(r[metric.key])
        }))
    }
  };
}

/**
 * Build a standardised guardrail-blocked payload without requiring dataset I/O.
 */
export function buildGuardrailBlockedResult(guard, elapsedMs = 0) {
  return {
    status: 'blocked',
    tool_used: 'guardrail_blocked',
    answer: guard.reason,
    sql: null,
    columns: [],
    rows: [],
    chart: null,
    citations: [
      {
        source: 'AHGD Guardrail Engine',
        reference: guard.policy_ref || 'AHGD-GUARD',
        detail: `Category: ${guard.category}`
      }
    ],
    trace: [
      {
        step: 1,
        title: 'Guardrail Check',
        status: 'blocked',
        detail: `${guard.reason} [${guard.policy_ref}]`
      },
      {
        step: 2,
        title: 'Tool Selection',
        status: 'skipped',
        detail: 'Halted before tool routing to protect dataset integrity and privacy.'
      },
      {
        step: 3,
        title: 'Equivalent SQL Preview',
        status: 'skipped',
        detail: 'No query generated.'
      },
      {
        step: 4,
        title: 'Execution & Citations',
        status: 'skipped',
        detail: 'Returned policy-compliant refusal with zero data exposure.'
      }
    ],
    latency_ms: elapsedMs
  };
}

/**
 * Full AHGD V3 Agent orchestration with 4-step Reasoning Trace and grounded citations.
 */
export function askHealthAgent(question, dataset) {
  const start = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const guard = checkGuardrails(question);

  if (!guard.allowed) {
    const elapsed = Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - start).toFixed(2));
    return buildGuardrailBlockedResult(guard, elapsed);
  }

  const qLower = question.toLowerCase();
  const states = detectStatesFromQuestion(question);
  const remotenessMatches = detectRemotenessFromQuestion(qLower);

  // Route 1: Regional comparison (states, remoteness tiers, or named SA2s/cities)
  const isCompareIntent = /\b(compare|comparison|versus|vs\.?|difference\s+between)\b/i.test(qLower);
  const compTargets = isCompareIntent ? detectComparisonTargets(question, dataset, states, remotenessMatches) : null;
  if (compTargets) {
    const aLabel = compTargets.a;
    const bLabel = compTargets.b;
    const comp = compareRegions(aLabel, bLabel, dataset);

    const hospRow = comp.comparison.find((c) => c.metric_key === 'avoidable_hospitalisations_per_100k');
    const lifeRow = comp.comparison.find((c) => c.metric_key === 'life_expectancy');
    const diabRow = comp.comparison.find((c) => c.metric_key === 'diabetes_prevalence');

    const fmtDelta = (d) => (typeof d === 'number' ? `${d > 0 ? '+' : ''}${d}` : d);
    const fmtPct = (v) => (typeof v === 'number' ? `${v}%` : v);
    const answer =
      `Comparing ${comp.group_a_label} (${comp.group_a_count} SA2s) against ${comp.group_b_label} (${comp.group_b_count} SA2s): ` +
      `mean life expectancy is ${lifeRow.group_a} vs ${lifeRow.group_b} years (Δ ${fmtDelta(lifeRow.delta)}), ` +
      `diabetes prevalence is ${fmtPct(diabRow.group_a)} vs ${fmtPct(diabRow.group_b)}, and avoidable hospitalisations average ` +
      `${hospRow.group_a} vs ${hospRow.group_b} per 100k residents.`;

    const elapsed = Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - start).toFixed(2));
    return {
      status: 'ok',
      tool_used: 'compare_regions',
      tool_call: {
        name: 'compare_regions',
        arguments: { region_a: aLabel, region_b: bLabel }
      },
      answer,
      sql: null,
      columns: ['metric', 'unit', 'group_a', 'group_b', 'delta'],
      rows: comp.comparison.map((c) => ({
        metric: c.metric,
        unit: c.unit,
        group_a: c.group_a,
        group_b: c.group_b,
        delta: c.delta
      })),
      chart:
        typeof hospRow.group_a === 'number' && typeof hospRow.group_b === 'number'
          ? {
              title: `Avoidable Hospitalisations: ${comp.group_a_label} vs ${comp.group_b_label}`,
              unit: 'per 100k',
              items: [
                { label: comp.group_a_label, value: hospRow.group_a },
                { label: comp.group_b_label, value: hospRow.group_b }
              ]
            }
          : null,
      citations: [
        { source: 'ABS ASGS & SEIFA 2021', reference: `${comp.group_a_count + comp.group_b_count} SA2 records`, detail: `${comp.group_a_label} vs ${comp.group_b_label}` },
        { source: 'AIHW & Medicare MBS', reference: 'master_health_record', detail: 'Aggregated cohort means across chronic disease and primary care indicators' }
      ],
      trace: [
        { step: 1, title: 'Guardrail Check', status: 'passed', detail: guard.reason },
        { step: 2, title: 'Tool Selection', status: 'passed', detail: `Selected compare_regions('${aLabel}', '${bLabel}') for multi-cohort equity analysis.` },
        { step: 3, title: 'Tool Execution', status: 'passed', detail: 'Executed client-side cohort comparison over in-memory SA2 records (non-SQL tool; no SQL query generated).' },
        { step: 4, title: 'Execution & Citations', status: 'passed', detail: `Computed ${comp.comparison.length} indicator deltas across ${comp.group_a_count + comp.group_b_count} SA2s in ${elapsed} ms.` }
      ],
      latency_ms: elapsed
    };
  }

  // Route 2: Anomaly / Equity Gap Detection
  if (/\b(anomal(?:y|ies)|outlier|outliers|equity\s+gap|equity\s+gaps|disparit(?:y|ies)|z-?score|flag)\b/i.test(qLower)) {
    const metric = detectMetricFromQuestion(qLower);
    let scanDataset = dataset;
    const scopeLabels = [];
    const toolArgs = { metric: metric.key, z_threshold: 1.5 };
    if (states.length === 1) {
      scanDataset = scanDataset.filter((r) => r.state_code === states[0].code);
      scopeLabels.push(`${states[0].name} (${states[0].code})`);
      toolArgs.state_code = states[0].code;
    }
    if (remotenessMatches.length === 1) {
      scanDataset = scanDataset.filter((r) => r.remoteness_category === remotenessMatches[0].value);
      scopeLabels.push(remotenessMatches[0].value);
      toolArgs.remoteness_category = remotenessMatches[0].value;
    }

    const scan = detectEquityGaps(scanDataset, metric.key, 1.5);

    const scopeText = scopeLabels.length ? ` in ${scopeLabels.join(', ')}` : '';
    const meanLabel = scopeLabels.length ? `${scopeLabels.join(', ')} mean` : 'national mean';
    const topNames = scan.anomalies.slice(0, 3).map((a) => `${a.sa2_name} (${a.state_code}, z=${a.z_score})`).join(', ');
    const answer = scan.anomalies.length
      ? `Detected ${scan.anomalies.length} statistically significant equity-gap outliers for ${scan.metric_label}${scopeText} (${meanLabel}: ${scan.mean} ${scan.unit}, σ=${scan.std_dev}). Highest-priority regions: ${topNames}.`
      : `No SA2 regions${scopeText} exceeded the 1.5σ equity-gap threshold for ${scan.metric_label}.`;

    const elapsed = Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - start).toFixed(2));
    return {
      status: 'ok',
      tool_used: 'detect_equity_gaps',
      tool_call: {
        name: 'detect_equity_gaps',
        arguments: toolArgs
      },
      answer,
      sql: null,
      columns: ['sa2_code', 'sa2_name', 'state_code', 'remoteness_category', 'metric_value', 'z_score', 'severity'],
      rows: scan.anomalies.map((a) => ({
        sa2_code: a.sa2_code,
        sa2_name: a.sa2_name,
        state_code: a.state_code,
        remoteness_category: a.remoteness_category,
        metric_value: a.metric_value,
        z_score: a.z_score,
        severity: a.severity
      })),
      chart: {
        title: `Equity-Gap Outliers${scopeText}: ${scan.metric_label} (Adverse Z-Score)`,
        unit: 'σ',
        items: scan.anomalies.slice(0, 6).map((a) => ({
          label: `${a.sa2_name} (${a.state_code})`,
          value: a.z_score
        }))
      },
      citations: scan.anomalies.slice(0, 4).map((a) => ({
        source: metric.source,
        reference: `SA2 ${a.sa2_code} (${a.sa2_name})`,
        detail: `${scan.metric_label}: ${a.metric_value}${typeof a.metric_value === 'number' ? ` ${scan.unit}` : ''} (${a.severity}, z=${a.z_score})`
      })),
      trace: [
        { step: 1, title: 'Guardrail Check', status: 'passed', detail: guard.reason },
        { step: 2, title: 'Tool Selection', status: 'passed', detail: `Selected detect_equity_gaps(metric='${metric.key}', threshold=1.5σ${scopeText ? `, scope='${scopeLabels.join(', ')}'` : ''}).` },
        { step: 3, title: 'Tool Execution', status: 'passed', detail: 'Executed client-side 1.5σ z-score anomaly scan over in-memory SA2 records (non-SQL tool; no SQL query generated).' },
        { step: 4, title: 'Execution & Citations', status: 'passed', detail: `Flagged ${scan.anomalies.length} outlier SA2s with grounded ABS/AIHW citations in ${elapsed} ms.` }
      ],
      latency_ms: elapsed
    };
  }

  // Route 3: Hybrid Profile Search (Okapi BM25 + TF-IDF Cosine fused via RRF)
  const mentionsSpecificSa2 = dataset.some((r) => qLower.includes(r.sa2_name.toLowerCase()) || qLower.includes(r.sa2_code));
  const isSearchIntent =
    mentionsSpecificSa2 ||
    /\b(search|profile|profiles|tell\s+me\s+about|find\s+sa2|describe|industrial|mining|coastal|transition|service\s+hub|service\s+hubs)\b/i.test(qLower);

  if (isSearchIntent && !/\b(top\s+\d+|highest|lowest|average\s+.*\s+by\s+state|above\s+\d+|below\s+\d+)\b/i.test(qLower)) {
    const matches = hybridSearch(question, dataset, 5);

    const lead = matches[0];
    const fmtVal = (v, suffix = '') => (v === '[SUPPRESSED]' || v === null || v === undefined ? '[SUPPRESSED]' : `${v}${suffix}`);
    const answer = lead
      ? `Top matching SA2 profile: ${lead.sa2_name} (${lead.state_code}, SA2 ${lead.sa2_code}, ${lead.remoteness_category}). ${lead.summary_notes} Key figures: SEIFA IRSD ${lead.seifa_irsd_score}, diabetes ${fmtVal(lead.diabetes_prevalence, '%')}, avoidable hospitalisations ${fmtVal(lead.avoidable_hospitalisations_per_100k, '/100k')}, life expectancy ${fmtVal(lead.life_expectancy, ' yrs')}.`
      : 'No matching SA2 profiles found for those terms. Try searching by suburb, state, or health theme.';

    const elapsed = Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - start).toFixed(2));
    return {
      status: 'ok',
      tool_used: 'search_sa2_profiles',
      tool_call: {
        name: 'search_sa2_profiles',
        arguments: { query: question, top_k: 5 }
      },
      answer,
      sql: null,
      columns: ['sa2_code', 'sa2_name', 'state_code', 'remoteness_category', 'seifa_irsd_score', 'score'],
      rows: matches.map((m) => ({
        sa2_code: m.sa2_code,
        sa2_name: m.sa2_name,
        state_code: m.state_code,
        remoteness_category: m.remoteness_category,
        seifa_irsd_score: m.seifa_irsd_score,
        score: m.score
      })),
      chart: matches.length
        ? {
            title: 'Hybrid Lexical Retrieval (BM25 + TF-IDF RRF)',
            unit: 'RRF',
            items: matches.map((m) => ({
              label: `${m.sa2_name} (${m.state_code})`,
              value: m.score
            }))
          }
        : null,
      citations: matches.slice(0, 4).map((m) => ({
        source: 'ABS ASGS / AIHW / Medicare',
        reference: `SA2 ${m.sa2_code} (${m.sa2_name})`,
        detail: `Matched terms: ${m.matched_terms.join(', ') || 'lexical profile'}`
      })),
      trace: [
        { step: 1, title: 'Guardrail Check', status: 'passed', detail: guard.reason },
        { step: 2, title: 'Tool Selection', status: 'passed', detail: 'Selected search_sa2_profiles (Okapi BM25 k1=1.5, b=0.75 + TF-IDF cosine RRF k=60).' },
        { step: 3, title: 'Tool Execution', status: 'passed', detail: 'Executed client-side Okapi BM25 + TF-IDF cosine RRF over SA2 profiles (non-SQL tool; no SQL query generated).' },
        { step: 4, title: 'Execution & Citations', status: 'passed', detail: `Retrieved ${matches.length} grounded SA2 profiles in ${elapsed} ms.` }
      ],
      latency_ms: elapsed
    };
  }

  // Route 4: Safe NL-to-SQL Analytical Query (Client-Side Array Filter/Aggregation + Illustrative SQL Preview)
  const nlResult = generateAndExecuteNLToSQL(question, dataset);
  const topRow = nlResult.rows[0];
  let answer = 'No SA2 regions matched the requested filter criteria.';
  if (topRow) {
    if (nlResult.isAggregate) {
      const avgCol = `avg_${nlResult.metric.key}`;
      const minCol = `min_${nlResult.metric.key}`;
      const maxCol = `max_${nlResult.metric.key}`;
      const fmtAgg = (v) =>
        v === '[SUPPRESSED]'
          ? '[SUPPRESSED] (small-cell confidentiality rule, n < 100)'
          : v === null || v === undefined
            ? 'N/A'
            : `${v} ${nlResult.metric.unit}`;
      answer = `Aggregated ${nlResult.metric.label} across ${topRow.sa2_count} matching SA2 region(s) (population ${Number(topRow.total_population || 0).toLocaleString()}): mean ${fmtAgg(topRow[avgCol])}, min ${fmtAgg(topRow[minCol])}, max ${fmtAgg(topRow[maxCol])}.`;
    } else if (topRow.sa2_name) {
      const topVal = topRow[nlResult.metric.key];
      const valText = topVal === '[SUPPRESSED]' ? '[SUPPRESSED] (small-cell confidentiality rule, n < 100)' : `${topVal} ${nlResult.metric.unit}`;
      answer = `Returned ${nlResult.rows.length} SA2 regions ranked by ${nlResult.metric.label}. Leading result: ${topRow.sa2_name} (${topRow.state_code}, SA2 ${topRow.sa2_code}) at ${valText} (SEIFA IRSD ${topRow.seifa_irsd_score}).`;
    } else {
      const groupKey = nlResult.columns[0];
      const avgKey = nlResult.columns[2];
      const avgVal = topRow[avgKey];
      const valText = avgVal === '[SUPPRESSED]' ? '[SUPPRESSED] (small-cell confidentiality rule, n < 100)' : `${avgVal} ${nlResult.metric.unit}`;
      answer = `Aggregated ${nlResult.metric.label} across ${nlResult.rows.length} cohorts. Top cohort: ${topRow[groupKey]} averaging ${valText} (${topRow.sa2_count} SA2s).`;
    }
  }

  const citations = nlResult.isAggregate && topRow
    ? [
        {
          source: nlResult.metric.source,
          reference: `${topRow.sa2_count} matching SA2 region(s)`,
          detail: `Mean ${nlResult.metric.label}: ${
            topRow[`avg_${nlResult.metric.key}`] === '[SUPPRESSED]'
              ? '[SUPPRESSED]'
              : `${topRow[`avg_${nlResult.metric.key}`]} ${nlResult.metric.unit}`
          }`
        }
      ]
    : nlResult.rows.slice(0, 4).map((r) => {
        const val = r.sa2_code ? r[nlResult.metric.key] : r[nlResult.columns[2]];
        const valStr = val === '[SUPPRESSED]' ? '[SUPPRESSED]' : `${val} ${nlResult.metric.unit}`;
        return {
          source: nlResult.metric.source,
          reference: r.sa2_code ? `SA2 ${r.sa2_code} (${r.sa2_name})` : `${r[nlResult.columns[0]]} (${r.sa2_count} SA2s)`,
          detail: r.sa2_code
            ? `${nlResult.metric.label}: ${valStr}`
            : `Mean ${nlResult.metric.label}: ${valStr}`
        };
      });

  const elapsed = Number(((typeof performance !== 'undefined' ? performance.now() : Date.now()) - start).toFixed(2));
  return {
    status: 'ok',
    tool_used: 'query_health_sql',
    tool_call: {
      name: 'query_health_sql',
      arguments: { question }
    },
    answer,
    sql: nlResult.sql,
    columns: nlResult.columns,
    rows: nlResult.rows,
    chart: nlResult.rows.length ? nlResult.chart : null,
    citations,
    trace: [
      { step: 1, title: 'Guardrail Check', status: 'passed', detail: guard.reason },
      { step: 2, title: 'Tool Selection', status: 'passed', detail: `Selected query_health_sql targeting ${nlResult.metric.label}.` },
      { step: 3, title: 'Illustrative SQL Preview', status: 'passed', detail: `${nlResult.safety.reason} (client-side JS array filter/aggregation preview; real SQLite set_authorizer + set_progress_handler run in Python backend & MCP server).` },
      { step: 4, title: 'Execution & Citations', status: 'passed', detail: `Executed over ${dataset.length} SA2 records; returned ${nlResult.rows.length} grounded rows in ${elapsed} ms.` }
    ],
    latency_ms: elapsed
  };
}

/**
 * Compute state-level averages for the SA2 Equity Explorer comparison chart.
 */
export function computeStateSummary(dataset, metricKey = 'avoidable_hospitalisations_per_100k') {
  const byState = new Map();
  for (const row of dataset) {
    if (!byState.has(row.state_code)) byState.set(row.state_code, []);
    byState.get(row.state_code).push(row);
  }
  return Array.from(byState.entries())
    .map(([state_code, rows]) => ({
      state_code,
      state_name: rows[0].state_name,
      sa2_count: rows.length,
      value: mean(rows, metricKey),
      avg_seifa: mean(rows, 'seifa_irsd_score') ?? 0
    }))
    .filter((entry) => typeof entry.value === 'number' && Number.isFinite(entry.value))
    .sort((a, b) => b.value - a.value);
}
