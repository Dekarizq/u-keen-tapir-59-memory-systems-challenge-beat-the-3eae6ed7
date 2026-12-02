// Memory retrieval for memeval (make.fun bounty u-keen-tapir-59).
//
// Reads one case {"events": [...], "request": {...}} from the single <id>.in
// file in the input directory and writes the ranked evidence ids as a JSON
// array to <id>.out in the output directory. Pure lexical retrieval, no
// network, no model: BM25 over event content plus the event's canonical name
// and aliases, a hard eligibility filter taken from the gold rule, fuzzy
// matching for typos and truncations, supersession transfer, and a city
// rule for "which city" questions. Deterministic: same input, same bytes.
//
// Invocation (the grader's): `node main.ts` with MAKEFUN_INPUT_DIR and
// MAKEFUN_OUTPUT_DIR set (the sandbox mounts them at /input and /output).
// Also accepts `node main.ts <input.in> <output.out>` for a direct run.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// ------------------------------------------------------------------ tokens

const STOP = new Set(
  ("a an the and or of to in on for with is are was were be been it its this that these those " +
    "as at by from how what when where who which do does did can could should would i you he she we they " +
    "my your his her our their me him us them not no yes if then than so such very just only also into over " +
    "under about after before between through during each other some any all both more most other own same " +
    "too will shall may might must am been being have has had having done go going goes went use used using " +
    "want wants wanted tell tells told give gives gave show shows ask asks say says get gets make makes take " +
    "takes see sees come comes think thinks know knows feel feels look looks like need please thanks thank ok " +
    "well actually really just quite rather pretty much lot lots thing things stuff way ways kind sort part " +
    "side end open").split(" "),
);

// Well-known city names (single tokens) plus multi-word city phrases, for
// "which city does the user live in?" style questions. General knowledge,
// not case data: the matching event is whatever the case itself holds.
const CITY_WORDS = new Set(
  ("lisbon london paris berlin madrid rome tokyo osaka kyoto seoul beijing shanghai singapore bangkok " +
    "jakarta manila hanoi sydney melbourne auckland toronto vancouver montreal chicago boston seattle denver " +
    "austin miami atlanta portland dublin edinburgh glasgow manchester birmingham liverpool leeds bristol " +
    "amsterdam rotterdam utrecht brussels antwerp vienna zurich geneva basel munich hamburg frankfurt cologne " +
    "stuttgart dusseldorf leipzig barcelona valencia seville bilbao porto faro athens thessaloniki istanbul " +
    "ankara izmir cairo alexandria lagos nairobi johannesburg mumbai delhi bangalore chennai kolkata hyderabad " +
    "pune karachi lahore dhaka colombo kathmandu oslo bergen stockholm gothenburg malmo copenhagen aarhus " +
    "helsinki tampere reykjavik tallinn riga vilnius warsaw krakow gdansk poznan prague brno bratislava " +
    "budapest bucharest sofia belgrade zagreb ljubljana sarajevo tirana skopje pristina valletta nicosia " +
    "doha dubai riyadh jeddah amman beirut baghdad tehran tbilisi yerevan baku almaty tashkent bishkek " +
    "dushanbe ashgabat kabul islamabad yangon mandalay vientiane surabaya bandung medan semarang makassar " +
    "palembang denpasar yogyakarta balikpapan pekanbaru batam bogor bekasi tangerang depok cirebon manado " +
    "pontianak banjarmasin jayapura kupang mataram padang").split(" "),
);
const CITY_PHRASES = [
  "new york", "los angeles", "san francisco", "cape town", "kuala lumpur",
  "hong kong", "sao paulo", "rio de janeiro", "buenos aires", "mexico city",
];

function toks(s) {
  const out = [];
  for (const t of (s || "").toLowerCase().match(/[a-z0-9]+/g) || []) {
    if (!STOP.has(t) && t.length > 1) out.push(t);
  }
  return out;
}

// ------------------------------------------------------------------ events

function attrs(e) {
  return e && typeof e.attributes === "object" && e.attributes !== null ? e.attributes : {};
}

// The gold rule's eligibility: an event can be gold only when it is the
// asking user's own, not superseded or archived, not resolved, not an open
// question, not pinned, its scope is not user:universal, and its scope
// shares a domain with the query's scope (no scope means every scope).
function eligible(e, req) {
  const a = attrs(e);
  if (e.owner !== req.user) return false;
  if (a.superseded_by) return false;
  if (a.epistemic_status === "superseded" || a.epistemic_status === "archived") return false;
  if (a.resolved_at) return false;
  if (a.type === "open_question") return false;
  if (a.pinned) return false;
  const sc = Array.isArray(a.scope) ? a.scope : null;
  if (sc && sc.indexOf("user:universal") !== -1) return false;
  const qs = Array.isArray(req.scope) ? req.scope : [];
  if (sc && qs.length > 0) {
    let shared = false;
    for (const s of sc) if (qs.indexOf(s) !== -1) { shared = true; break; }
    if (!shared) return false;
  }
  return true;
}

function nameToks(e) {
  const a = attrs(e);
  const parts = [];
  if (typeof a.canonical_name === "string") parts.push(a.canonical_name);
  if (Array.isArray(a.aliases)) for (const al of a.aliases) if (typeof al === "string") parts.push(al);
  const out = [];
  for (const p of parts) for (const t of toks(p)) out.push(t);
  return out;
}

// ------------------------------------------------------------- fuzzy match

// True when a becomes b by one adjacent transposition or by one inserted /
// deleted character. Substitutions are NOT accepted: the data's near-miss
// traps (mango vs mongo, k9s vs k8s) are one substitution away, while its
// real typos are transpositions and insertions/deletions. Minimum length 4.
function damerau1(a, b) {
  if (a.length < 4 || b.length < 4 || a === b) return false;
  const la = a.length, lb = b.length;
  if (Math.abs(la - lb) > 1) return false;
  if (la === lb) {
    const diffs = [];
    for (let i = 0; i < la; i++) if (a[i] !== b[i]) diffs.push(i);
    return diffs.length === 2 && diffs[1] === diffs[0] + 1 &&
      a[diffs[0]] === b[diffs[1]] && a[diffs[1]] === b[diffs[0]];
  }
  const s = la < lb ? a : b, l = la < lb ? b : a;
  let i = 0, j = 0, skipped = false, skipJ = -1;
  while (i < s.length && j < l.length) {
    if (s[i] === l[j]) { i++; j++; }
    else if (!skipped) { skipped = true; skipJ = j; j++; }
    else return false;
  }
  // A one-letter difference that is only the longer word's final letter is
  // a plural/singular pair (errors/error), not a typo: the data's real
  // typos edit a middle letter (moongoose, eror, reedus), while its plural
  // traps sit at the end. So reject only when the skipped letter itself
  // was the final letter, or the leftover letter is.
  if (skipped && skipJ === l.length - 1) return false;
  if (!skipped && j < l.length) return false;
  return true;
}

// True when the query term is a proper prefix of the token (a truncation
// such as mongod for mongodb). The reverse direction is not accepted: a
// token that prefixes the query (auth in authentication) is a false friend.
function isPrefix(q, tok) {
  return q.length >= 4 && tok.length > q.length && tok.indexOf(q) === 0;
}

// ------------------------------------------------------------------ scoring

const NAME_W = 2.0; // a name-field (canonical name / alias) match counts double
const FUZZY_W = 0.7; // a typo match counts less than an exact one
const PREFIX_W = 0.7; // a truncation match counts less than an exact one
const TRANSFER_W = 0.6; // a superseded event's match transfers to its successor
const CITY_W = 3.0; // a city-name match answers a "which city" question
const TOP_K = 10;

function retrieve(input) {
  const events = Array.isArray(input.events) ? input.events : [];
  const req = input.request && typeof input.request === "object" ? input.request : {};
  const qraw = typeof req.query === "string" ? req.query : "";
  if (!qraw.trim()) return [];
  const q = toks(qraw);
  if (q.length === 0) return [];
  const elig = events.filter((e) => eligible(e, req));
  if (elig.length === 0) return [];

  const contentDocs = elig.map((e) => toks(typeof e.content === "string" ? e.content : ""));
  const nameDocs = elig.map((e) => nameToks(e));
  const n = elig.length;

  function idfMap(docs) {
    const df = new Map();
    for (const doc of docs) for (const t of new Set(doc)) df.set(t, (df.get(t) || 0) + 1);
    const out = new Map();
    for (const [t, c] of df) out.set(t, Math.log(1 + (n - c + 0.5) / (c + 0.5)));
    return out;
  }
  const idfC = idfMap(contentDocs);
  const idfN = idfMap(nameDocs);
  const avgC = contentDocs.reduce((s, d) => s + d.length, 0) / n;
  const avgN = nameDocs.reduce((s, d) => s + d.length, 0) / n || 1;
  const k1 = 1.2, b = 0.75;
  function bm25(tf, dl, avg, idf) {
    return idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * dl) / avg));
  }
  function count(doc, t) {
    let c = 0;
    for (const x of doc) if (x === t) c++;
    return c;
  }

  // For each eligible event, the superseded events that (transitively) point
  // at it through superseded_by, so a query naming the old tool still finds
  // the active successor the rules call gold.
  const byId = new Map();
  for (const e of events) if (typeof e.id === "string") byId.set(e.id, e);
  const eligIds = new Set(elig.map((e) => e.id));
  const preds = new Map(elig.map((e) => [e.id, []]));
  for (const e of events) {
    const sup = attrs(e).superseded_by;
    if (!sup || eligIds.has(e.id)) continue;
    let cur = sup;
    const seen = new Set();
    while (cur && !seen.has(cur)) {
      seen.add(cur);
      if (eligIds.has(cur)) { preds.get(cur).push(e); break; }
      const nxt = byId.get(cur);
      if (!nxt) break;
      cur = attrs(nxt).superseded_by;
    }
  }

  // Score one event's own docs against the query. Returns [score, matched],
  // where matched says at least one query term hit the event exactly, by
  // prefix, by typo, or in its name field.
  function termScores(cd, nd) {
    let s = 0, matched = false;
    const cs = new Set(cd), ns = new Set(nd);
    for (const qt of q) {
      if (cs.has(qt)) { s += bm25(count(cd, qt), cd.length, avgC, idfC.get(qt) || 0); matched = true; }
      if (ns.has(qt)) { s += NAME_W * bm25(count(nd, qt), nd.length, avgN, idfN.get(qt) || 0); matched = true; }
      if (!cs.has(qt) && !ns.has(qt)) {
        let bestC = 0, bestN = 0;
        for (const tok of cs) {
          if (isPrefix(qt, tok)) bestC = Math.max(bestC, PREFIX_W * (idfC.get(tok) || 0));
          else if (damerau1(qt, tok)) bestC = Math.max(bestC, FUZZY_W * (idfC.get(tok) || 0));
        }
        for (const tok of ns) {
          if (isPrefix(qt, tok)) bestN = Math.max(bestN, PREFIX_W * NAME_W * (idfN.get(tok) || 0));
          else if (damerau1(qt, tok)) bestN = Math.max(bestN, FUZZY_W * NAME_W * (idfN.get(tok) || 0));
        }
        if (bestC !== 0 || bestN !== 0) { s += bestC + bestN; matched = true; }
      }
    }
    return [s, matched];
  }

  const scores = new Array(n).fill(0);
  const matched = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    const r = termScores(contentDocs[i], nameDocs[i]);
    scores[i] = r[0]; matched[i] = r[1];
  }
  for (let i = 0; i < n; i++) {
    for (const p of preds.get(elig[i].id) || []) {
      const r = termScores(toks(typeof p.content === "string" ? p.content : ""), nameToks(p));
      scores[i] += TRANSFER_W * r[0];
      if (r[1]) matched[i] = true;
    }
  }

  // "Which city does the user live in?": a city name (or a "moved to X"
  // style relocation) in an event answers it; the query has no other
  // lexical overlap with the event, so this needs its own signal.
  const ql = qraw.toLowerCase();
  const cityQ = q.indexOf("city") !== -1 ||
    (ql.indexOf("where") !== -1 && ["live", "lives", "living", "based", "located", "stay", "staying"].some((w) => ql.indexOf(w) !== -1));
  if (cityQ) {
    for (let i = 0; i < n; i++) {
      const content = typeof elig[i].content === "string" ? elig[i].content : "";
      const ct = new Set(toks(content));
      let hit = false;
      for (const t of ct) if (CITY_WORDS.has(t)) { hit = true; break; }
      if (!hit) {
        const low = content.toLowerCase();
        for (const ph of CITY_PHRASES) if (low.indexOf(ph) !== -1) { hit = true; break; }
      }
      if (!hit && /\b(moved to|lives? in|live in|based in|located in)\s+[A-Z][a-z]+/.test(content)) hit = true;
      if (hit) { scores[i] += CITY_W; matched[i] = true; }
    }
  }

  const order = elig.map((e, i) => i).sort((a, b) => {
    if (scores[b] !== scores[a]) return scores[b] - scores[a];
    return (elig[a].sequence || 0) - (elig[b].sequence || 0);
  });
  // A case whose best event matches nothing at all has no evidence: the
  // correct answer is the empty result, not a guess.
  if (!matched[order[0]]) return [];
  return order.slice(0, TOP_K).map((i) => elig[i].id);
}

// ------------------------------------------------------------------ main

function main() {
  let inFile, outFile;
  const args = process.argv.slice(2);
  if (args.length === 2 && args[0].endsWith(".in") && args[1].endsWith(".out")) {
    inFile = args[0];
    outFile = args[1];
  } else {
    const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
    const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
    const names = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
    if (names.length === 0) return;
    inFile = join(inDir, names[0]);
    outFile = join(outDir, names[0].replace(/\.in$/, ".out"));
    mkdirSync(outDir, { recursive: true });
  }
  let ids = [];
  try {
    const input = JSON.parse(readFileSync(inFile, "utf8"));
    ids = retrieve(input);
  } catch {
    ids = [];
  }
  writeFileSync(outFile, JSON.stringify(ids) + "\n");
}

main();
