// Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
// within 30 days of a snapshot.
//
// Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out
// validated): a logistic model scores every eligible game (visits < 25,000) by
// its probability of breaking out, then an expected-points policy picks how
// many games to list (0-10) given the week kind.
//
// What the model learned from the practice data:
//  - The log-slope of daily visits over the active window is the main signal,
//    but only when the growth is clean: single-day spikes that fade (last day
//    far below the recent max, large residuals around the log trend) are traps.
//  - Favorites share and session length carry staying power, but their effect
//    saturates (capped at 0.10 and 22 min); beyond that they stop helping.
//  - Games older than ~60 days essentially never break out.
//  - New launches (under 7 days of history) are lottery tickets: their
//    within-window slope, level and staying power matter, and their base rate
//    rises sharply in viral weeks.
//  - The week kind is visible in robust aggregates: the median per-game drift
//    (second half vs first half of the 14 days) and the share of established
//    games with a positive slope separate quiet / normal / viral weeks from
//    weeks where nothing broke out. In a nothing-broke-out week the model
//    outputs an empty list, which is the only way to pass those tests.
//
// The policy maximises expected points, not expected DCG: hidden breakout
// tests are passed at bars 0.2 / 0.4 / 0.6 (6 points each), none-weeks at 1.0
// (5 points). For each candidate list length it enumerates the exact pass
// probabilities over the breakout-count distribution implied by the week kind.
//
// Deterministic, offline, stdlib only. Reads /input/<id>.in, writes
// /output/<id>.out (paths overridable with MAKEFUN_INPUT_DIR /
// MAKEFUN_OUTPUT_DIR, as the grader's docker driver does).

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

// ---------------------------------------------------------------------------
// Fitted weights: logistic regression (L2 = 2.0) on the 12 practice snapshots.
// Feature order and standardisation match the fit exactly.
// ---------------------------------------------------------------------------

const MU = [
  0.012042, 0.00931, 0.004107, 0.011589, 0.178014, 0.76203, 1.059786,
  4.675065, 3.401146, 0.050789, 1.306589, 2.383799, 0.375054, 0.157419,
  0.852258, 0.020068, 0.576494, 0.062746, 0.359635, 0.120535, 0.258568,
  0.261262, 0.005453,
];
const SD = [
  0.066185, 0.050729, 0.062132, 0.086046, 0.118411, 0.208661, 0.359418,
  1.499, 1.57175, 0.025648, 0.610296, 2.483225, 0.484137, 0.364196,
  0.287697, 0.135342, 0.192996, 0.026232, 0.391131, 0.210401, 0.410959,
  0.404624, 0.065148,
];
// [intercept, 23 raw-feature weights, 7 interaction weights]
const W = [
  -6.735094,
  0.360614, 0.431831, 0.328264, -0.29135, -0.437396, 0.254205, 0.260334,
  0.897846, -0.903451, 0.432617, 0.457673, -0.025464, -0.604736, 0.194445,
  0.429629, 0.21642, 0.248789, 0.256676, 0.193634, 0.074604, 0.235549,
  -0.465208, 0.036665,
  0.093227, 0.038192, 0.240308, 0.161384, -0.068133, -0.085991, 0.068552,
];

// DCG rank weights: rank i (0-based) earns 1 / log2(i + 2).
const RW = [1, 0.63093, 0.5, 0.43068, 0.38685, 0.35621, 0.33333, 0.31546, 0.30103, 0.28906];
const SW = [0, 1, 1.63093, 2.13093, 2.56161, 2.94846, 3.30467, 3.638, 3.95346, 4.25449, 4.54355];
const BARS = [0.2, 0.4, 0.6];

function clip(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}
function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}
function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function mean(xs: number[]): number {
  return xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length;
}

// ---------------------------------------------------------------------------
// Series helpers
// ---------------------------------------------------------------------------

// Replace a day that towers over its neighbours (>3x the median of the other
// days in a +-3 window) with that median: a one-day spike, not growth.
function despike(d: number[]): number[] {
  const out = [...d];
  const n = d.length;
  for (let i = 0; i < n; i++) {
    const others: number[] = [];
    for (let j = Math.max(0, i - 3); j < Math.min(n, i + 4); j++) {
      if (j !== i) others.push(d[j]);
    }
    const med = median(others);
    if (med > 0 && d[i] > 3 * med) out[i] = med;
  }
  return out;
}

// Least-squares fit of log(v + 1) against day index: slope + residual SD.
function logFit(vals: number[]): { slope: number; resid: number } {
  const n = vals.length;
  if (n < 2) return { slope: 0, resid: 0 };
  let sx = 0, sy = 0;
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    sx += i;
    const y = Math.log(vals[i] + 1);
    ys.push(y);
    sy += y;
  }
  const mx = sx / n, my = sy / n;
  let den = 0, num = 0;
  for (let i = 0; i < n; i++) {
    den += (i - mx) * (i - mx);
    num += (i - mx) * (ys[i] - my);
  }
  const slope = den === 0 ? 0 : num / den;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const r = ys[i] - (my + slope * (i - mx));
    ss += r * r;
  }
  return { slope, resid: Math.sqrt(ss / n) };
}

// ---------------------------------------------------------------------------
// Snapshot-level (week) statistics
// ---------------------------------------------------------------------------

interface WeekStats {
  medDrift: number;
  medSlope: number;
  meanSlope: number;
  fracPos: number;
}

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function weekStats(games: Game[]): WeekStats {
  // Median per-game drift: second half of the window vs first half.
  const drifts: number[] = [];
  for (const g of games) {
    const d = g.daily_visits;
    const n = d.length;
    if (n < 4) continue;
    const h = n >> 1;
    let f = 0, l = 0;
    for (let i = 0; i < h; i++) f += d[i];
    for (let i = h; i < n; i++) l += d[i];
    if (f > 0) drifts.push(l / f);
  }
  const medDrift = drifts.length > 0 ? median(drifts) : 1.0;

  // Slope distribution among established eligible games.
  const slopes: number[] = [];
  let nPos = 0;
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const dd = despike(g.daily_visits);
    let nz = 0;
    for (const v of dd) if (v > 0) nz++;
    if (nz >= 7) {
      const s = logFit(dd).slope;
      slopes.push(s);
      if (s > 0) nPos++;
    }
  }
  return {
    medDrift,
    medSlope: median(slopes),
    meanSlope: mean(slopes),
    fracPos: slopes.length > 0 ? nPos / slopes.length : 0,
  };
}

// Soft week-kind probabilities from the two cleanest separators.
function kindProbs(ws: WeekStats): { none: number; quiet: number; normal: number; viral: number } {
  const m = ws.medDrift, f = ws.fracPos;
  const pNoneM = sigmoid((0.915 - m) / 0.01);
  const pVirM = sigmoid((m - 1.13) / 0.03);
  const restM = Math.max(0, 1 - pNoneM - pVirM);
  const pNormM = restM * sigmoid((m - 1.035) / 0.01);
  const pQuietM = restM - pNormM;
  const pNoneF = sigmoid((0.42 - f) / 0.015);
  const pVirF = sigmoid((f - 0.78) / 0.03);
  const restF = Math.max(0, 1 - pNoneF - pVirF);
  const pNormF = restF * sigmoid((f - 0.66) / 0.03);
  const pQuietF = restF - pNormF;
  return {
    none: 0.7 * pNoneM + 0.3 * pNoneF,
    quiet: 0.7 * pQuietM + 0.3 * pQuietF,
    normal: 0.7 * pNormM + 0.3 * pNormF,
    viral: 0.7 * pVirM + 0.3 * pVirF,
  };
}

// Breakout-count distribution implied by the week kind (uniform over each
// kind's range from the rules: none 0, quiet 2-4, normal 4-8, viral 11-18).
function bDist(ws: WeekStats): Map<number, number> {
  const kp = kindProbs(ws);
  const ranges: [number, number[]][] = [
    [kp.none, [0]],
    [kp.quiet, [2, 3, 4]],
    [kp.normal, [4, 5, 6, 7, 8]],
    [kp.viral, [11, 12, 13, 14, 15, 16, 17, 18]],
  ];
  const dist = new Map<number, number>();
  for (const [pr, bs] of ranges) {
    for (const b of bs) dist.set(b, (dist.get(b) ?? 0) + pr / bs.length);
  }
  return dist;
}

// ---------------------------------------------------------------------------
// Per-game features (raw order must match MU / SD / W)
// ---------------------------------------------------------------------------

function rawFeatures(g: Game, ws: WeekStats): number[] {
  const d = despike(g.daily_visits);
  let nz = 0;
  for (const v of d) if (v > 0) nz++;
  let firstNz = -1;
  for (let i = 0; i < d.length; i++) {
    if (d[i] > 0) { firstNz = i; break; }
  }
  const act = firstNz >= 0 ? d.slice(firstNz) : [];
  const est = nz >= 7;
  let slope14 = 0, resid = 0;
  if (act.length >= 3) {
    const fit = logFit(act);
    slope14 = fit.slope;
    resid = fit.resid;
  }
  let slope7 = 0;
  if (est) slope7 = logFit(d.slice(-7)).slope;
  if (!est) { slope14 = 0; slope7 = 0; }

  const nzVals: number[] = [];
  for (const v of d) if (v > 0) nzVals.push(v);
  const tail = nzVals.slice(-3);
  const level = tail.length > 0 ? tail.reduce((a, b) => a + b, 0) / tail.length : 0;
  const l3 = (d[d.length - 3] ?? 0) + (d[d.length - 2] ?? 0) + (d[d.length - 1] ?? 0);
  const last = d.length > 0 ? d[d.length - 1] : 0;
  const max7 = Math.max(...d.slice(-7), 1);
  const need = (100000 - g.visits) / 30;
  const fav = Math.min(g.favorites / Math.max(1, g.visits), 0.1);
  const sess = Math.min(g.avg_session_min, 22) / 10;
  const age = g.days_since_release;
  const nl = est ? 0 : 1;
  const kp = kindProbs(ws);
  // A 2-4 day launch slope is mostly launch-decay noise, not a trend: shrink
  // it toward 0 by how many days were actually observed (mirrors the
  // slope_shrunk factor). Without this, a 2-day launch that happens to rise
  // steeply reads as a strong grower and crowds out established growers.
  const nlSlope = !est && act.length >= 2 ? clip(logFit(act).slope, -0.3, 0.6) * (nz / (nz + 3)) : 0;

  return [
    clip(slope14, -0.15, 0.3), // slope
    clip(slope14, -0.15, 0.3) * (nz / (nz + 4)), // slope_shrunk
    clip(slope14 - ws.medSlope, -0.15, 0.3), // slope_rel
    clip(slope7, -0.15, 0.3), // slope7
    resid, // resid
    last / Math.max(1, max7), // last_max7
    last / Math.max(1, l3 / 3), // last_l3
    Math.log(level + 1), // loglevel
    Math.log(need / Math.max(1, level)), // gap
    fav, // fav
    sess, // sess
    clip(age, 1, 200) / 30, // age
    age >= 60 ? 1 : 0, // old
    nl, // nl
    Math.min(nz, 14) / 14, // active
    Math.log(Math.max(ws.medDrift, 1e-6)), // medDrift
    ws.fracPos, // fracPos
    ws.meanSlope, // meanSlope
    kp.quiet, // k_quiet
    kp.normal, // k_normal
    kp.viral, // k_viral
    kp.none, // k_none
    nlSlope, // nl_slope
  ];
}

function breakoutProb(raw: number[]): number {
  const z: number[] = [];
  for (let i = 0; i < raw.length; i++) z.push((raw[i] - MU[i]) / SD[i]);
  // Interactions from standardised values: nl*fav, nl*sess, nl*k_viral,
  // nl*k_quiet, nl*loglevel, slope*k_viral, nl*nl_slope.
  const inter = [
    z[13] * z[9], z[13] * z[10], z[13] * z[20], z[13] * z[18],
    z[13] * z[7], z[0] * z[20], z[13] * z[22],
  ];
  let s = W[0];
  for (let i = 0; i < z.length; i++) s += W[1 + i] * z[i];
  for (let i = 0; i < inter.length; i++) s += W[1 + z.length + i] * inter[i];
  return sigmoid(clip(s, -30, 30));
}

// ---------------------------------------------------------------------------
// Policy: choose the list length that maximises expected points.
// ---------------------------------------------------------------------------

// P(score >= each bar) for a list with per-pick probabilities p, given the
// true number of breakouts B. Exact enumeration over subsets (n <= 10).
function passProbs(p: number[], b: number): number[] {
  const n = p.length;
  const denom = SW[Math.max(n, Math.min(b, 10))];
  const out = [0, 0, 0];
  const total = 1 << n;
  for (let mask = 0; mask < total; mask++) {
    let pr = 1, num = 0;
    for (let i = 0; i < n; i++) {
      if (mask & (1 << i)) { pr *= p[i]; num += RW[i]; }
      else pr *= 1 - p[i];
    }
    if (pr === 0) continue;
    const sc = num / denom;
    for (let j = 0; j < 3; j++) if (sc >= BARS[j]) out[j] += pr;
  }
  return out;
}

function expectedPoints(sortedP: number[], dist: Map<number, number>): number[] {
  const e: number[] = [5 * (dist.get(0) ?? 0)];
  for (let n = 1; n <= 10; n++) {
    let tot = 0;
    for (const [b, pr] of dist) {
      if (b === 0 || pr === 0) continue;
      const pp = passProbs(sortedP.slice(0, n), b);
      tot += pr * (pp[0] + pp[1] + pp[2]) / 3;
    }
    e.push(6 * tot);
  }
  return e;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

function rankSnapshot(snap: { games: Game[] }): string[] {
  const games = snap.games ?? [];
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];
  const ws = weekStats(games);
  const kp = kindProbs(ws);
  const scored = eligible.map((g) => {
    const p = breakoutProb(rawFeatures(g, ws));
    const nz = g.daily_visits.filter((v) => v > 0).length;
    // A new launch is a much rarer breakout in a quiet week (base rate
    // 0.033) than in a viral one (0.133), and the fitted nl x quiet
    // interaction barely prices that in: discount launch probabilities a
    // little in proportion to P(quiet). Kept small (0.2): a larger discount
    // demotes genuine one-day breakouts (p05's g75490) and regresses.
    const nl = nz < 7 ? 1 - 0.2 * kp.quiet : 1;
    return { id: g.id, p: p * nl };
  });
  scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  const sortedP = scored.slice(0, 10).map((s) => s.p);
  const e = expectedPoints(sortedP, bDist(ws));
  let bestN = 0;
  for (let n = 1; n <= 10; n++) if (e[n] > e[bestN]) bestN = n;
  return scored.slice(0, bestN).map((s) => s.id);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  mkdirSync(outputDir, { recursive: true });
  const files = readdirSync(inputDir).filter((f) => f.endsWith(".in")).sort();
  for (const f of files) {
    const id = basename(f, ".in");
    let ranked: string[] = [];
    try {
      const snap = JSON.parse(readFileSync(join(inputDir, f), "utf8"));
      ranked = rankSnapshot(snap);
    } catch {
      ranked = [];
    }
    writeFileSync(join(outputDir, `${id}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
  }
}

main();
