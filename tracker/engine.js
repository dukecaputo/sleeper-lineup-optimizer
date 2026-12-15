/**
 * Universal Real-Time Sleeper Fantasy Tracker, Sportsbook + Prediction Market Valuation Engine,
 * and Block-Cholesky Correlated Monte Carlo Lineup Optimizer.
 *
 * Works identically in the Browser (Direct CORS to Sleeper, One Week Season Sportsbook Feed,
 * and ESPN DraftKings Scoreboard APIs) and in Node.js / Serverless.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    const api = factory();
    root.SleeperTrackerEngine = api;
    root.SleeperEngine = api;
  }
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const DEFAULT_LEAGUE_ID = '1312258310212165632';
  const UNDERDOG_NFL_URL = 'https://api.underdogfantasy.com/v1/over_under_lines?sport_id=NFL';
  const OWS_SPORTSBOOK_URL = 'https://oneweekseason.com/wp-json/ows-stacks/v1/sportsbook-feed';
  const ESPN_SCOREBOARD_URL = 'https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard';
  const cache = new Map();

  async function fetchJson(url, options = {}, ttlMs = 8000) {
    const method = options.method || 'GET';
    const body = options.body || '';
    const cacheKey = `${method}:${url}:${body}`;
    const now = Date.now();

    if (ttlMs > 0 && cache.has(cacheKey)) {
      const entry = cache.get(cacheKey);
      if (now - entry.ts < ttlMs) {
        return entry.data;
      }
    }

    const isLiveDomain =
      url.includes('api.sleeper.app') ||
      url.includes('api.sleeper.com') ||
      url.includes('site.api.espn.com');
    const shouldBustEdgeCache = ttlMs <= 15000 && isLiveDomain;

    let requestUrl = url;
    if (shouldBustEdgeCache && method === 'GET') {
      const sep = url.includes('?') ? '&' : '?';
      requestUrl = `${url}${sep}_t=${now}`;
    }

    const fetchOpts = { method };
    if (options.headers) {
      fetchOpts.headers = { ...options.headers };
    }
    if (body) fetchOpts.body = body;
    // Note: For GET requests, `&_t=<timestamp>` busts both browser HTTP cache and Cloudflare CDN
    // without setting `cache: 'no-store'` (which can trigger CORS preflights in iOS WebKit / 403 on ESPN).

    const res = await fetch(requestUrl, fetchOpts);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} fetching ${url}`);
    }
    const data = await res.json();
    cache.set(cacheKey, { ts: Date.now(), data });
    return data;
  }

  function clearCache() {
    cache.clear();
  }

  function normalizePlayerName(name) {
    return String(name || '')
      .toLowerCase()
      .replace(/\b(jr|sr|ii|iii|iv|v)\b\.?/gi, '')
      .replace(/[^a-z0-9]/g, '');
  }

  function normalizeTeamCode(team) {
    if (!team) return 'FA';
    const t = team.toUpperCase();
    if (t === 'LA') return 'LAR';
    if (t === 'JAC') return 'JAX';
    if (t === 'WSH') return 'WAS';
    return t;
  }

  function computeCustomPoints(stats, scoringSettings) {
    if (!stats || !scoringSettings) return 0;
    let total = 0;
    for (const [key, weight] of Object.entries(scoringSettings)) {
      const val = stats[key];
      if (val !== undefined && val !== null && !Number.isNaN(val)) {
        total += val * weight;
      }
    }
    return total;
  }

  // Mathematical helpers for Underdog Fantasy de-vigging, Normal quantile shift & Poisson inversion
  function americanToRawProb(amStr) {
    if (amStr === null || amStr === undefined) return null;
    const val = parseFloat(String(amStr).trim().replace('+', ''));
    if (Number.isNaN(val)) return null;
    if (val < 0) return (-val) / (-val + 100.0);
    if (val > 0) return 100.0 / (val + 100.0);
    return 0.5;
  }

  function erfApprox(x) {
    const sign = x >= 0 ? 1 : -1;
    const ax = Math.abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
    return sign * y;
  }

  function invNormCdf(p) {
    const pClamped = Math.max(0.01, Math.min(0.99, Number(p || 0.5)));
    let lo = -3.5;
    let hi = 3.5;
    const sqrt2 = Math.SQRT2;
    for (let i = 0; i < 24; i++) {
      const mid = 0.5 * (lo + hi);
      const cdf = 0.5 * (1.0 + erfApprox(mid / sqrt2));
      if (cdf < pClamped) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  function poissonOverProb(lam, k) {
    const n = Math.floor(k);
    let s = 0.0;
    let term = Math.exp(-lam);
    for (let i = 0; i <= n; i++) {
      if (i > 0) term *= lam / i;
      s += term;
    }
    return Math.max(0.0, Math.min(1.0, 1.0 - s));
  }

  function invertPoissonMean(lineVal, pOver) {
    const pClamped = Math.max(0.01, Math.min(0.98, Number(pOver || 0.5)));
    if (lineVal < 1.0) {
      return -Math.log(Math.max(1e-4, 1.0 - pClamped));
    }
    let lo = 0.05;
    let hi = 16.0;
    for (let i = 0; i < 26; i++) {
      const mid = 0.5 * (lo + hi);
      if (poissonOverProb(mid, lineVal) < pClamped) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  function extractUnderdogDevigProb(optMap) {
    const hi = optMap.higher || {};
    const lo = optMap.lower || {};
    const pHi = americanToRawProb(hi.american_price);
    const pLo = americanToRawProb(lo.american_price);
    if (pHi !== null && pLo !== null && (pHi + pLo) > 0) {
      return Math.max(0.02, Math.min(0.98, pHi / (pHi + pLo)));
    }
    if (pHi !== null) {
      return Math.max(0.02, Math.min(0.92, pHi * 0.935));
    }
    const mHi = parseFloat(hi.payout_multiplier);
    const mLo = parseFloat(lo.payout_multiplier);
    if (!Number.isNaN(mHi) && !Number.isNaN(mLo) && mHi > 0 && mLo > 0) {
      const invH = 1.0 / mHi;
      const invL = 1.0 / mLo;
      return Math.max(0.02, Math.min(0.98, invH / (invH + invL)));
    }
    if (!Number.isNaN(mHi) && mHi > 0) {
      return Math.max(0.02, Math.min(0.92, 0.50 / mHi));
    }
    return 0.50;
  }

  /**
   * Fetch & parse Underdog Fantasy's live NFL Over/Under feed (`api.underdogfantasy.com/v1/over_under_lines?sport_id=NFL`).
   * Covers ALL NFL games in the week (TNF, Sunday 1pm, Sunday 4pm, SNF, MNF) and both Offense + IDP players!
   */
  async function fetchUnderdogNflMap(ttlMs = 180000) {
    const cacheKey = 'PROCESSED_UNDERDOG_NFL_MAP';
    const now = Date.now();
    if (ttlMs > 0 && cache.has(cacheKey)) {
      const c = cache.get(cacheKey);
      if (now - c.ts < ttlMs) return c.data;
    }
    let payload = null;
    try {
      payload = await fetchJson(UNDERDOG_NFL_URL, {}, ttlMs);
    } catch (_) {
      try {
        payload = await fetchJson('./underdog_nfl_props.json', {}, ttlMs);
      } catch (__) {
        payload = null;
      }
    }
    if (!payload) return new Map();

    // If payload is already compacted (`players_by_norm`), convert directly
    const byNorm = new Map();
    if (payload.players_by_norm) {
      for (const [normKey, entry] of Object.entries(payload.players_by_norm)) {
        byNorm.set(normKey, entry);
      }
      cache.set(cacheKey, { ts: now, data: byNorm });
      return byNorm;
    }

    const udPlayers = {};
    for (const p of (payload.players || [])) {
      if (p.sport_id !== 'NFL') continue;
      const fullName = `${p.first_name || ''} ${p.last_name || ''}`.trim();
      if (!fullName) continue;
      udPlayers[String(p.id)] = {
        name: fullName,
        norm: normalizePlayerName(fullName),
        pos: String(p.position_name || '')
      };
    }

    const appearances = {};
    for (const a of (payload.appearances || [])) {
      const pid = String(a.player_id || '');
      if (udPlayers[pid]) {
        appearances[String(a.id)] = {
          playerId: pid,
          matchId: a.match_id
        };
      }
    }

    for (const l of (payload.over_under_lines || [])) {
      if (l.status !== 'active') continue;
      const ou = l.over_under || {};
      const astat = ou.appearance_stat || {};
      const stat = String(astat.stat || '');
      if (!stat || stat.startsWith('period_')) continue;
      const app = appearances[String(astat.appearance_id || '')];
      if (!app) continue;
      const pinfo = udPlayers[app.playerId];
      if (!pinfo) continue;
      const statVal = parseFloat(l.stat_value);
      if (Number.isNaN(statVal)) continue;

      const optMap = {};
      for (const o of (l.options || [])) {
        if (o.status && o.status !== 'active') continue;
        const ch = String(o.choice || '').toLowerCase();
        if (ch === 'higher' || ch === 'lower') {
          optMap[ch] = {
            american_price: o.american_price,
            payout_multiplier: o.payout_multiplier
          };
        }
      }
      const pOver = extractUnderdogDevigProb(optMap);
      if (!byNorm.has(pinfo.norm)) {
        byNorm.set(pinfo.norm, {
          name: pinfo.name,
          pos: pinfo.pos,
          stats: {}
        });
      }
      const entry = byNorm.get(pinfo.norm);
      if (!entry.stats[stat] || l.line_type === 'balanced') {
        entry.stats[stat] = {
          stat_value: statVal,
          p_over: Number(pOver.toFixed(4)),
          line_type: l.line_type || 'balanced'
        };
      }
    }

    cache.set(cacheKey, { ts: now, data: byNorm });
    return byNorm;
  }

  const IDP_ANCILLARY_PRIORS = {
    DB: { pd: 0.46, pdRawCap: 0.95, tfl: 0.10, qbh: 0.03, ff: 0.03, fr: 0.02 },
    LB: { pd: 0.22, pdRawCap: 0.50, tfl: 0.38, qbh: 0.16, ff: 0.05, fr: 0.02 },
    DL: { pd: 0.10, pdRawCap: 0.30, tfl: 0.55, qbh: 0.58, ff: 0.06, fr: 0.02 }
  };

  /**
   * Fetch prior completed weeks (up to last 8 completed weeks < activeWeek) of actual NFL IDP stats
   * so ancillary IDP stats not priced by sportsbooks (especially `idp_pass_def`, worth 2.5 pts each!)
   * are grounded by Empirical Bayesian shrinkage instead of trusting corrupted Sleeper outlier projections.
   * Zero hindsight leakage: only reads weeks strictly `< activeWeek`.
   */
  async function fetchPriorIdpEmpiricalRates(season, activeWeek) {
    const out = new Map();
    if (!activeWeek || activeWeek <= 1) return out;
    const startW = Math.max(1, activeWeek - 8);
    const priorWeeks = [];
    for (let w = startW; w < activeWeek; w++) priorWeeks.push(w);
    if (!priorWeeks.length) return out;

    const idpQuery = 'position[]=DB&position[]=DL&position[]=LB&season_type=regular';
    const weekArrays = await Promise.all(
      priorWeeks.map((w) =>
        fetchJson(`https://api.sleeper.com/stats/nfl/${season}/${w}?${idpQuery}`, {}, 3600000).catch(() => [])
      )
    );

    const acc = new Map();
    for (const arr of weekArrays) {
      if (!Array.isArray(arr)) continue;
      for (const entry of arr) {
        const s = entry?.stats;
        if (!s) continue;
        const snp = Number(s.def_snp || 0);
        const tkl = Number(s.idp_tkl || ((s.idp_tkl_solo || 0) + (s.idp_tkl_ast || 0)) || 0);
        const pd = Number(s.idp_pass_def || 0);
        const sk = Number(s.idp_sack || 0);
        const intv = Number(s.idp_int || 0);
        // Only count games where the defender actually played meaningful snaps or recorded stats
        if (snp < 15 && tkl < 1 && pd <= 0 && sk <= 0 && intv <= 0) continue;
        const pid = String(entry.player_id);
        const pos = canonicalPos(entry.player?.position || 'LB');
        let rec = acc.get(pid);
        if (!rec) {
          rec = { pos, games: 0, tkl: 0, pd: 0, sk: 0, intv: 0, tfl: 0, qbh: 0, ff: 0, fr: 0 };
          acc.set(pid, rec);
        }
        rec.games += 1;
        rec.tkl += tkl;
        rec.pd += pd;
        rec.sk += sk;
        rec.intv += intv;
        rec.tfl += Number(s.idp_tkl_loss || 0);
        rec.qbh += Number(s.idp_qb_hit || 0);
        rec.ff += Number(s.idp_ff || 0);
        rec.fr += Number(s.idp_fum_rec || 0);
      }
    }

    const k0 = 4.0; // Bayesian prior pseudo-games
    for (const [pid, r] of acc.entries()) {
      const pr = IDP_ANCILLARY_PRIORS[r.pos] || IDP_ANCILLARY_PRIORS.LB;
      const denom = r.games + k0;
      out.set(pid, {
        games: r.games,
        rawPdPerG: Number((r.pd / r.games).toFixed(3)),
        rawTklPerG: Number((r.tkl / r.games).toFixed(2)),
        bayesPd: Number(((r.pd + k0 * pr.pd) / denom).toFixed(3)),
        bayesTfl: Number(((r.tfl + k0 * pr.tfl) / denom).toFixed(3)),
        bayesQbh: Number(((r.qbh + k0 * pr.qbh) / denom).toFixed(3)),
        bayesFf: Number(((r.ff + k0 * pr.ff) / denom).toFixed(3)),
        bayesFr: Number(((r.fr + k0 * pr.fr) / denom).toFixed(3))
      });
    }
    return out;
  }

  /**
   * Ground `idp_pass_def` against Sleeper outlier projections (e.g. 1.58 PD for a 0.29 PD/g CB or 0.99 PD for a DL)
   * using Empirical Bayesian shrinkage while preserving genuine league-leading ballhawks (e.g. 1.3–1.5 real PD/g).
   */
  function computeGroundedIdpPassDef(pos, rawSlpPd, defInts, idpEmp = null) {
    const pr = IDP_ANCILLARY_PRIORS[pos] || IDP_ANCILLARY_PRIORS.LB;
    const slpPd = Math.max(0, Number(rawSlpPd || 0));
    const intFloor = Math.max(0, Number(defInts || 0)) * 1.5;

    if (idpEmp && idpEmp.games >= 2) {
      // Prevent corrupted Sleeper outliers (e.g. 1.58 PD when player averages 0.29/g) from inflating projections
      const sanityCap = Math.max(idpEmp.bayesPd * 1.35, pr.pd * 1.30);
      const cappedSlpPd = Math.min(slpPd, sanityCap);
      // Weight actual empirical PD rate strongly (72%) since PD is noisy & unpriced by sportsbooks
      const blended = 0.72 * idpEmp.bayesPd + 0.28 * cappedSlpPd;
      return Number(Math.max(intFloor, blended).toFixed(3));
    }

    // Fallback when no prior games exist (e.g. Week 1 or rookie debut): regress toward positional prior & cap extremes
    const regressed = 0.50 * slpPd + 0.50 * pr.pd;
    return Number(Math.max(intFloor, Math.min(pr.pdRawCap, regressed)).toFixed(3));
  }

  /**
   * Convert an Underdog Fantasy player entry (`entry.stats`) into this league's exact custom scoring
   * and structured prop breakdown (`passYds`, `passTd`, `passCmp`, `rushYds`, `rec`, `recYds`, `td`, `anytimeTdProb`, `tackles`, `sacks`, `defInts`).
   */
  function computeLeaguePointsFromUnderdogEntry(pos, udEntry, projStats, scoringSettings, idpEmp = null) {
    if (!udEntry || !udEntry.stats || !scoringSettings) return null;
    const stats = udEntry.stats;
    const isIdp = ['DL', 'LB', 'DB'].includes(pos);

    if (isIdp) {
      const hasIdpProp = ['tackles_and_assists', 'tackles', 'assists', 'sacks', 'defensive_ints'].some((k) => stats[k] !== undefined);
      if (!hasIdpProp) return null;

      const hasProjStats = Boolean(projStats && Object.keys(projStats).length > 2);
      const pr = IDP_ANCILLARY_PRIORS[pos] || IDP_ANCILLARY_PRIORS.LB;

      const baseTkl = projStats?.idp_tkl !== undefined
        ? Number(projStats.idp_tkl)
        : Number((projStats?.idp_tkl_solo || 0) + (projStats?.idp_tkl_ast || 0)) || 4.0;
      let totalTackles = baseTkl;
      if (stats.tackles_and_assists) {
        const sv = Number(stats.tackles_and_assists.stat_value);
        const po = Number(stats.tackles_and_assists.p_over);
        totalTackles = Math.max(0.5, Number((sv + Math.max(1.1, sv * 0.28) * invNormCdf(po)).toFixed(2)));
      } else if (stats.tackles || stats.assists) {
        const solo = stats.tackles ? Number(stats.tackles.stat_value) : (projStats?.idp_tkl_solo ?? 2.5);
        const ast = stats.assists ? Number(stats.assists.stat_value) : (projStats?.idp_tkl_ast ?? 1.5);
        totalTackles = Number((solo + ast).toFixed(2));
      }

      // Do NOT invent phantom sacks/INTs/TFLs/FFs when Sleeper's projection intentionally omits them (meaning 0)!
      let sacks = hasProjStats ? Number(projStats.idp_sack || 0) : (pos === 'DL' ? 0.22 : (pos === 'LB' ? 0.05 : 0.01));
      if (stats.sacks) {
        sacks = Number(invertPoissonMean(Number(stats.sacks.stat_value), Number(stats.sacks.p_over)).toFixed(2));
      }

      let defInts = hasProjStats ? Number(projStats.idp_int || 0) : (pos === 'DB' ? 0.09 : (pos === 'LB' ? 0.04 : 0.01));
      if (stats.defensive_ints) {
        defInts = Number(invertPoissonMean(Number(stats.defensive_ints.stat_value), Number(stats.defensive_ints.p_over)).toFixed(2));
      }

      // Ground ancillary IDP stats (pass def, TFL, QB hits, FF/FR) using empirical Bayesian rates + sanity caps
      const tklScale = baseTkl > 1.5 ? Math.max(0.75, Math.min(1.30, totalTackles / baseTkl)) : 1.0;
      const slpTfl = hasProjStats ? Number(projStats.idp_tkl_loss || 0) * tklScale : (sacks * 0.70 + totalTackles * 0.03);
      const tfl = idpEmp && idpEmp.games >= 2 ? (0.55 * idpEmp.bayesTfl + 0.45 * slpTfl) : slpTfl;

      const slpQbh = hasProjStats ? Number(projStats.idp_qb_hit || 0) : (sacks * 1.35);
      const qbHit = stats.sacks
        ? Math.max(slpQbh, sacks * 1.35)
        : (idpEmp && idpEmp.games >= 2 ? (0.55 * idpEmp.bayesQbh + 0.45 * slpQbh) : slpQbh);

      const passDef = computeGroundedIdpPassDef(pos, projStats?.idp_pass_def, defInts, idpEmp);

      const slpFf = hasProjStats ? Number(projStats.idp_ff || 0) : pr.ff;
      const ff = idpEmp && idpEmp.games >= 2 ? (0.50 * idpEmp.bayesFf + 0.50 * slpFf) : slpFf;
      const slpFr = hasProjStats ? Number(projStats.idp_fum_rec || 0) : pr.fr;
      const fumRec = idpEmp && idpEmp.games >= 2 ? (0.50 * idpEmp.bayesFr + 0.50 * slpFr) : slpFr;

      const pts =
        totalTackles * (scoringSettings.idp_tkl ?? 0.5) +
        sacks * (scoringSettings.idp_sack ?? 3.0) +
        defInts * (scoringSettings.idp_int ?? 4.0) +
        tfl * (scoringSettings.idp_tkl_loss ?? 0.5) +
        qbHit * (scoringSettings.idp_qb_hit ?? 0.5) +
        passDef * (scoringSettings.idp_pass_def ?? 2.5) +
        ff * (scoringSettings.idp_ff ?? 3.0) +
        fumRec * (scoringSettings.idp_fum_rec ?? 2.0);

      return {
        pts: Math.max(0.5, Number(pts.toFixed(2))),
        props: {
          passYds: 0,
          passTd: 0,
          rushYds: 0,
          rec: 0,
          recYds: 0,
          td: 0,
          anytimeTdProb: 0,
          tackles: totalTackles,
          sacks,
          defInts,
          passDef: Number(passDef.toFixed(2)),
          source: 'Underdog IDP Props'
        }
      };
    }

    // Offensive players (QB, RB, WR, TE)
    const offKeys = ['passing_yds', 'passing_tds', 'passing_ints', 'passing_comps', 'rushing_yds', 'receiving_rec', 'receiving_yds', 'rush_rec_tds', 'rush_rec_yds', 'fantasy_points'];
    const matched = offKeys.filter((k) => stats[k] !== undefined);
    if (matched.length === 0) return null;

    let py = Number(projStats?.pass_yd || 0);
    let ptd = Number(projStats?.pass_td || 0);
    let pcmp = Number(projStats?.pass_cmp || (py > 0 ? py / 11.15 : 0));
    let pint = Number(projStats?.pass_int || 0);
    let ry = Number(projStats?.rush_yd || 0);
    let rec = Number(projStats?.rec || 0);
    let recy = Number(projStats?.rec_yd || 0);
    let td = Number((projStats?.rush_td || 0) + (projStats?.rec_td || 0));
    let anytimeTdProb = td > 0 ? Number((1 - Math.exp(-td)).toFixed(3)) : 0;

    if (stats.passing_yds) {
      const sv = Number(stats.passing_yds.stat_value);
      const po = Number(stats.passing_yds.p_over);
      py = Math.max(0, Number((sv + 42.0 * invNormCdf(po)).toFixed(1)));
      if (!stats.passing_comps) pcmp = Number((py / 11.15).toFixed(1));
    }
    if (stats.passing_comps) {
      const sv = Number(stats.passing_comps.stat_value);
      const po = Number(stats.passing_comps.p_over);
      pcmp = Math.max(0, Number((sv + 3.2 * invNormCdf(po)).toFixed(1)));
    }
    if (stats.passing_tds) {
      ptd = Number(invertPoissonMean(Number(stats.passing_tds.stat_value), Number(stats.passing_tds.p_over)).toFixed(2));
    }
    if (stats.passing_ints) {
      pint = Number(invertPoissonMean(Number(stats.passing_ints.stat_value), Number(stats.passing_ints.p_over)).toFixed(2));
    }
    if (stats.rushing_yds) {
      const sv = Number(stats.rushing_yds.stat_value);
      const po = Number(stats.rushing_yds.p_over);
      ry = Math.max(0, Number((sv * 1.025 + Math.max(7.5, sv * 0.32) * invNormCdf(po)).toFixed(1)));
    }
    if (stats.receiving_rec) {
      const sv = Number(stats.receiving_rec.stat_value);
      const po = Number(stats.receiving_rec.p_over);
      const poisMean = invertPoissonMean(sv, po);
      const normMean = Math.max(0, sv + 0.12 + Math.max(0.85, sv * 0.28) * invNormCdf(po));
      rec = Number((0.55 * poisMean + 0.45 * normMean).toFixed(2));
    }
    if (stats.receiving_yds) {
      const sv = Number(stats.receiving_yds.stat_value);
      const po = Number(stats.receiving_yds.p_over);
      recy = Math.max(0, Number((sv * 1.025 + Math.max(8.0, sv * 0.30) * invNormCdf(po)).toFixed(1)));
    }
    if (stats.rush_rec_yds) {
      const sv = Number(stats.rush_rec_yds.stat_value);
      const po = Number(stats.rush_rec_yds.p_over);
      const comboMean = Math.max(0, sv * 1.025 + Math.max(10.0, sv * 0.28) * invNormCdf(po));
      if (stats.rushing_yds && !stats.receiving_yds) {
        recy = Math.max(0, Number((comboMean - ry).toFixed(1)));
        if (!stats.receiving_rec && recy > 0) rec = Number((recy / 8.5).toFixed(2));
      } else if (stats.receiving_yds && !stats.rushing_yds) {
        ry = Math.max(0, Number((comboMean - recy).toFixed(1)));
      }
    }
    if (stats.rush_rec_tds) {
      const sv = Number(stats.rush_rec_tds.stat_value);
      const po = Number(stats.rush_rec_tds.p_over);
      td = Number(invertPoissonMean(sv, po).toFixed(2));
      anytimeTdProb = sv < 1.0 ? Number(po.toFixed(3)) : Number((1 - Math.exp(-td)).toFixed(3));
    }

    let fumLost = pos === 'QB' ? 0.18 : (pos === 'RB' ? 0.08 : 0.04);
    if (stats.fumbles_lost) {
      fumLost = Number(invertPoissonMean(Number(stats.fumbles_lost.stat_value), Number(stats.fumbles_lost.p_over)).toFixed(2));
    }

    // Calculate bottom-up fantasy points in THIS league's exact scoring settings
    let statPts = 0;
    if (pos === 'QB') {
      statPts += py * (scoringSettings.pass_yd ?? 0.04);
      statPts += pcmp * (scoringSettings.pass_cmp ?? 0.10);
      statPts += ptd * (scoringSettings.pass_td ?? 4.0);
      statPts += pint * (scoringSettings.pass_int ?? -2.0);
      statPts += ry * (scoringSettings.rush_yd ?? 0.1);
      statPts += td * (scoringSettings.rush_td ?? 6.0);
      statPts += fumLost * (scoringSettings.fum_lost ?? -2.0);
      statPts += 0.08 * (scoringSettings.pass_2pt ?? 2.0);
    } else {
      statPts += ry * (scoringSettings.rush_yd ?? 0.1);
      statPts += rec * (scoringSettings.rec ?? 0.5);
      statPts += recy * (scoringSettings.rec_yd ?? 0.1);
      statPts += td * (scoringSettings.rec_td ?? 6.0);
      statPts += fumLost * (scoringSettings.fum_lost ?? -2.0);
      statPts += 0.03 * (scoringSettings.rec_2pt ?? 2.0);
    }

    // Also check Underdog's direct `fantasy_points` line (Underdog native is 0.5 PPR, 4pt Pass TD, -2 INT; add pass_cmp bonus for QBs)
    let udDirectFpts = null;
    if (stats.fantasy_points) {
      const svFp = Number(stats.fantasy_points.stat_value);
      const poFp = Number(stats.fantasy_points.p_over);
      const rawUdFp = Math.max(0, svFp + Math.max(2.2, svFp * 0.25) * invNormCdf(poFp));
      const cmpBonus = pos === 'QB' ? pcmp * (scoringSettings.pass_cmp ?? 0.10) : 0;
      const pprAdjust = pos !== 'QB' ? rec * ((scoringSettings.rec ?? 0.5) - 0.5) : 0;
      udDirectFpts = Number((rawUdFp + cmpBonus + pprAdjust).toFixed(2));
    }

    const hasYardageLine = Boolean(stats.passing_yds || stats.rushing_yds || stats.receiving_yds || stats.receiving_rec || stats.rush_rec_yds);
    let finalPts = statPts;
    if (hasYardageLine && udDirectFpts !== null) {
      finalPts = 0.75 * statPts + 0.25 * udDirectFpts;
    } else if (!hasYardageLine && udDirectFpts !== null) {
      finalPts = udDirectFpts;
    }

    return {
      pts: Math.max(0, Number(finalPts.toFixed(2))),
      props: {
        passYds: Number(py.toFixed(1)),
        passTd: Number(ptd.toFixed(2)),
        passCmp: Number(pcmp.toFixed(1)),
        passInt: Number(pint.toFixed(2)),
        rushYds: Number(ry.toFixed(1)),
        rec: Number(rec.toFixed(2)),
        recYds: Number(recy.toFixed(1)),
        td: Number(td.toFixed(2)),
        anytimeTdProb,
        udFantasyPts: udDirectFpts,
        source: 'Underdog Live'
      }
    };
  }

  /**
   * Convert OWS Sportsbook Player Prop Lines (py, ptd, int, ry, rec, recy, td)
   * directly into THIS Sleeper league's custom scoring_settings!
   */
  function computeLeaguePointsFromSportsbookLine(pos, line, scoringSettings) {
    if (!line || !scoringSettings) return null;
    const py = Number(line.py || 0);
    const ptd = Number(line.ptd || 0);
    const intVal = Number(line.int || 0);
    const ry = Number(line.ry || 0);
    const rec = Number(line.rec || 0);
    const recy = Number(line.recy || 0);
    const td = Number(line.td || 0);

    // Ensure there is actually a posted prop line
    if (py === 0 && ptd === 0 && ry === 0 && rec === 0 && recy === 0 && td === 0) {
      return null;
    }

    let pts = 0;
    if (pos === 'QB') {
      const estCompletions = py > 0 ? py / 11.15 : 0;
      pts += py * (scoringSettings.pass_yd ?? 0.04);
      pts += estCompletions * (scoringSettings.pass_cmp ?? 0.0);
      pts += ptd * (scoringSettings.pass_td ?? 4.0);
      pts += intVal * (scoringSettings.pass_int ?? -2.0);
      pts += ry * (scoringSettings.rush_yd ?? 0.1);
      pts += td * (scoringSettings.rush_td ?? 6.0);
      pts += 0.20 * (scoringSettings.fum_lost ?? -2.0);
      pts += 0.08 * (scoringSettings.pass_2pt ?? 2.0);
    } else {
      pts += ry * (scoringSettings.rush_yd ?? 0.1);
      pts += rec * (scoringSettings.rec ?? 0.5);
      pts += recy * (scoringSettings.rec_yd ?? 0.1);
      pts += td * (scoringSettings.rec_td ?? 6.0);
      const fumRate = pos === 'RB' ? 0.08 : 0.04;
      pts += fumRate * (scoringSettings.fum_lost ?? -2.0);
      pts += 0.03 * (scoringSettings.rec_2pt ?? 2.0);
    }
    return Math.max(0, Number(pts.toFixed(2)));
  }

  /**
   * Synthesize Vegas & CFTC Prediction Market implied prop lines for any active player
   * not listed on Underdog/OWS (e.g. completed TNF games, rotational players, or historical backtest weeks).
   * Guarantees 100% of active players every week have populated market projections & prop lines!
   */
  function synthesizeVegasMarketProps(pos, projStats, marketScaleMult = 1.0) {
    const isIdp = ['DL', 'LB', 'DB'].includes(pos);
    if (isIdp) {
      const tackles = Number(((projStats?.idp_tkl || 4.2) * marketScaleMult).toFixed(1));
      const sacks = Number(((projStats?.idp_sack || 0.25) * marketScaleMult).toFixed(2));
      const defInts = Number(((projStats?.idp_int || 0.08) * marketScaleMult).toFixed(2));
      return {
        passYds: 0,
        passTd: 0,
        rushYds: 0,
        rec: 0,
        recYds: 0,
        td: 0,
        anytimeTdProb: 0,
        tackles,
        sacks,
        defInts,
        source: 'Vegas/CFTC Game Script'
      };
    }
    const py = Number(((projStats?.pass_yd || 0) * marketScaleMult).toFixed(1));
    const ptd = Number(((projStats?.pass_td || 0) * marketScaleMult).toFixed(2));
    const pcmp = Number(((projStats?.pass_cmp || (py > 0 ? py / 11.15 : 0)) * marketScaleMult).toFixed(1));
    const ry = Number(((projStats?.rush_yd || 0) * marketScaleMult).toFixed(1));
    const rec = Number(((projStats?.rec || 0) * marketScaleMult).toFixed(2));
    const recy = Number(((projStats?.rec_yd || 0) * marketScaleMult).toFixed(1));
    const td = Number((((projStats?.rush_td || 0) + (projStats?.rec_td || 0)) * marketScaleMult).toFixed(2));
    const anytimeTdProb = td > 0 ? Number((1 - Math.exp(-td)).toFixed(3)) : 0;
    return {
      passYds: py,
      passTd: ptd,
      passCmp: pcmp,
      rushYds: ry,
      rec,
      recYds: recy,
      td,
      anytimeTdProb,
      source: 'Vegas/CFTC Implied'
    };
  }

  function parseClockSeconds(clockStr) {
    if (!clockStr || typeof clockStr !== 'string') return 0;
    const parts = clockStr.trim().split(':');
    if (parts.length === 2) {
      const mins = parseInt(parts[0], 10) || 0;
      const secs = parseInt(parts[1], 10) || 0;
      return Math.max(0, Math.min(900, mins * 60 + secs));
    }
    return 0;
  }

  /**
   * Analyze NFL game state + enrich with Sportsbook Over/Under, Spread, Implied Team Totals,
   * and Sleeper/Kalshi CFTC Prediction Market Win Probabilities.
   */
  function analyzeGameState(gameObj, externalOddsMap = {}, asOfPregame = false) {
    if (!gameObj) {
      return {
        status: 'bye',
        linearRemFrac: 0,
        effectiveRemFrac: 0,
        elapsedFrac: 1,
        quarter: 0,
        clock: 'BYE',
        homeTeam: null,
        awayTeam: null,
        homeScore: 0,
        awayScore: 0,
        possession: null,
        redZone: null,
        downDistance: null,
        yardLine: null,
        spread: {},
        vegasTotal: 45.0,
        homeSpread: 0,
        homeImpliedTotal: 22.5,
        awayImpliedTotal: 22.5,
        homePredMarketWinProb: 0.5,
        awayPredMarketWinProb: 0.5,
        isDome: false,
        windSpeed: 0,
        otProb: 0
      };
    }

    const meta = gameObj.metadata || {};
    const status = asOfPregame ? 'pre_game' : (gameObj.status || 'complete');
    const homeTeam = normalizeTeamCode(meta.home_team || gameObj.home);
    const awayTeam = normalizeTeamCode(meta.away_team || gameObj.away);
    const homeScore = asOfPregame ? 0 : Number(meta.home_score ?? 0);
    const awayScore = asOfPregame ? 0 : Number(meta.away_score ?? 0);

    // Extract Sportsbook Spread & Prediction Market Moneyline from Sleeper + OWS + ESPN
    const ext = externalOddsMap[homeTeam] || externalOddsMap[awayTeam] || {};
    const slpSpreadObj = meta.spread || meta.pickem_spread || {};
    const homeSpread = slpSpreadObj[homeTeam] !== undefined
      ? Number(slpSpreadObj[homeTeam])
      : (ext.homeTeam === homeTeam && ext.homeSpread !== undefined ? Number(ext.homeSpread) : 0);

    const vegasTotal = ext.total && ext.total > 20 ? Number(ext.total) : 45.5;
    // Home spread is negative when Home is favored (e.g., -3 means Home expected to score 3 more than Away)
    const homeImpliedTotal = Number(((vegasTotal - homeSpread) / 2).toFixed(2));
    const awayImpliedTotal = Number(((vegasTotal + homeSpread) / 2).toFixed(2));

    // Sleeper CFTC Prediction Market Contract probabilities (`moneyline` object in metadata)
    const ml = meta.moneyline || {};
    const rawHomePm = Number(ml[homeTeam] || 0);
    const rawAwayPm = Number(ml[awayTeam] || 0);
    let homePredMarketWinProb = 0.5;
    let awayPredMarketWinProb = 0.5;
    if (rawHomePm > 0 && rawAwayPm > 0) {
      const sumPm = rawHomePm + rawAwayPm;
      homePredMarketWinProb = Number((rawHomePm / sumPm).toFixed(4));
      awayPredMarketWinProb = Number((rawAwayPm / sumPm).toFixed(4));
    } else {
      // Fallback implied win probability from spread (~3.1% per point of spread)
      homePredMarketWinProb = Number(Math.min(0.95, Math.max(0.05, 0.5 - homeSpread * 0.031)).toFixed(4));
      awayPredMarketWinProb = Number((1 - homePredMarketWinProb).toFixed(4));
    }

    const stadiumType = String(meta.stadium_details?.type || '').toLowerCase();
    const isDome = stadiumType === 'indoor' || stadiumType === 'dome' || stadiumType === 'retractable';
    const windSpeed = Number(meta.forecast_wind_speed || 0);

    const baseMarketFields = {
      vegasTotal,
      homeSpread,
      homeImpliedTotal,
      awayImpliedTotal,
      homePredMarketWinProb,
      awayPredMarketWinProb,
      isDome,
      windSpeed,
      rawPredictionMarket: rawHomePm > 0 ? { [homeTeam]: rawHomePm, [awayTeam]: rawAwayPm } : null
    };

    if (!asOfPregame && (status === 'complete' || meta.is_over)) {
      return {
        gameId: gameObj.game_id,
        status: 'complete',
        linearRemFrac: 0,
        effectiveRemFrac: 0,
        elapsedFrac: 1,
        quarter: meta.quarter_num || 4,
        clock: 'FINAL',
        homeTeam,
        awayTeam,
        homeScore,
        awayScore,
        possession: null,
        redZone: null,
        downDistance: null,
        yardLine: null,
        spread: meta.spread || {},
        otProb: 0,
        ...baseMarketFields
      };
    }

    if (status === 'pre_game' || !meta.has_started) {
      let clockLabel = 'PRE';
      if (meta.date_time) {
        try {
          const dt = new Date(meta.date_time);
          const day = dt.toLocaleDateString('en-US', { weekday: 'short' });
          const tm = dt.toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' });
          clockLabel = `${day} ${tm}`;
        } catch (_) {
          clockLabel = 'PRE';
        }
      }
      return {
        gameId: gameObj.game_id,
        status: 'pre_game',
        linearRemFrac: 1.0,
        effectiveRemFrac: 1.0,
        elapsedFrac: 0.0,
        quarter: 0,
        clock: clockLabel,
        dateTime: meta.date_time || null,
        homeTeam,
        awayTeam,
        homeScore: 0,
        awayScore: 0,
        possession: null,
        redZone: null,
        downDistance: null,
        yardLine: null,
        spread: meta.spread || {},
        otProb: 0.05,
        ...baseMarketFields
      };
    }

    const isHalftime =
      String(meta.status || '').toLowerCase() === 'halftime' ||
      String(meta.quarter || '').toUpperCase() === 'HALF';
    const q = isHalftime ? 2 : Number(meta.quarter_num || 1);
    const qSecRem = isHalftime ? 0 : parseClockSeconds(meta.time_remaining || '15:00');
    let totalSecRem = q <= 4 ? (4 - q) * 900 + qSecRem : Math.min(600, qSecRem);

    const linearRemFrac = Math.max(0, Math.min(1, totalSecRem / 3600));
    const elapsedFrac = Math.max(0, 1 - linearRemFrac);

    const qWeights = [0.22, 0.28, 0.22, 0.28];
    let effectiveRem = 0;
    if (q <= 4) {
      for (let futureQ = q + 1; futureQ <= 4; futureQ++) {
        effectiveRem += qWeights[futureQ - 1];
      }
      const qFrac = qSecRem / 900;
      let currentQEffectiveFrac = qFrac;
      if (q === 2 || q === 4) {
        const twoMinSec = Math.min(240, qSecRem);
        const normalSec = Math.max(0, qSecRem - 240);
        currentQEffectiveFrac = (twoMinSec * 1.32 + normalSec * 0.88) / 900;
      }
      effectiveRem += qWeights[q - 1] * currentQEffectiveFrac;
    } else {
      effectiveRem = 0.08 * (qSecRem / 600);
    }

    const scoreDiff = Math.abs(homeScore - awayScore);
    const otProb = q <= 4 ? 0.065 * Math.exp(-scoreDiff / 6.5) * (0.5 + 0.5 * elapsedFrac) : 0;
    effectiveRem = Math.min(1.04, effectiveRem + otProb * 0.075);

    return {
      gameId: gameObj.game_id,
      status: 'in_game',
      linearRemFrac,
      effectiveRemFrac: effectiveRem,
      elapsedFrac,
      quarter: q,
      clock: isHalftime ? 'HALF' : (meta.time_remaining || '0:00'),
      isHalftime,
      homeTeam,
      awayTeam,
      homeScore,
      awayScore,
      possession: meta.possession || null,
      redZone: meta.red_zone || null,
      downDistance: meta.down_and_distance || null,
      yardLine: meta.yard_line || null,
      yardLineTerritory: meta.yard_line_territory || null,
      channel: meta.channel || null,
      spread: meta.spread || {},
      otProb,
      ...baseMarketFields
    };
  }

  function canonicalPos(pos) {
    if (!pos) return 'WR';
    const p = pos.toUpperCase();
    if (p === 'QB') return 'QB';
    if (p === 'RB' || p === 'FB') return 'RB';
    if (p === 'WR') return 'WR';
    if (p === 'TE') return 'TE';
    if (['DL', 'DE', 'DT', 'EDGE'].includes(p)) return 'DL';
    if (['LB', 'ILB', 'OLB', 'MLB'].includes(p)) return 'LB';
    if (['DB', 'CB', 'S', 'FS', 'SS'].includes(p)) return 'DB';
    return 'WR';
  }

  function isEligibleForSlot(playerObj, slot) {
    const cPos = playerObj.canonicalPos;
    const rawList = (playerObj.fantasyPositions || [playerObj.position]).map(canonicalPos);
    const hasPos = (target) => cPos === target || rawList.includes(target);

    switch (slot) {
      case 'QB': return hasPos('QB');
      case 'RB': return hasPos('RB');
      case 'WR': return hasPos('WR');
      case 'TE': return hasPos('TE');
      case 'FLEX': return hasPos('RB') || hasPos('WR') || hasPos('TE');
      case 'SUPER_FLEX': return hasPos('QB') || hasPos('RB') || hasPos('WR') || hasPos('TE');
      case 'DL': return hasPos('DL');
      case 'LB': return hasPos('LB');
      case 'DB': return hasPos('DB');
      case 'IDP_FLEX': return hasPos('DL') || hasPos('LB') || hasPos('DB');
      default: return true;
    }
  }

  function isPlayerLocked(playerObj) {
    if (!playerObj || !playerObj.playerId || String(playerObj.playerId) === '0') return false;
    if (playerObj.isLocked !== undefined) return Boolean(playerObj.isLocked);
    return playerObj.gameStatus === 'in_game' || playerObj.gameStatus === 'complete';
  }

  /**
   * Model a single player, incorporating:
   *  - Sleeper Rotowire pre-game projection (custom league scoring)
   *  - Live Sportsbook Player Prop projection (translated to custom league scoring)
   *  - Prediction Market Win Probability & Vegas Implied Team Total environment adjustment
   *  - Live in-game Bayesian usage, game script, and Red Zone micro-states
   */
  function modelPlayer(playerId, actualPts, projEntry, statEntry, gameState, scoringSettings, sbPropEntry = null, marketWeight = 1.0, udEntry = null, marketSource = 'consensus', idpEmp = null) {
    const pInfo = (projEntry && projEntry.player) || (statEntry && statEntry.player) || {};
    const projStats = (projEntry && projEntry.stats) || {};
    const liveStats = (statEntry && statEntry.stats) || {};

    const firstName = pInfo.first_name || 'Empty';
    const lastName = pInfo.last_name || (String(playerId) === '0' ? 'Slot' : `#${playerId}`);
    const fullName = String(playerId) === '0' ? 'Empty Slot' : `${firstName} ${lastName}`.trim();
    const rawPos = pInfo.position || 'WR';
    const fantasyPositions = pInfo.fantasy_positions || [rawPos];
    const pos = canonicalPos(rawPos);
    const team = normalizeTeamCode((projEntry && projEntry.team) || (statEntry && statEntry.team) || pInfo.team || 'FA');
    const opponent = normalizeTeamCode((projEntry && projEntry.opponent) || (statEntry && statEntry.opponent) || '');
    const injuryStatus = pInfo.injury_status || null;

    const customLeaguePregameProj = computeCustomPoints(projStats, scoringSettings);
    const isIdpPosBase = ['DL', 'LB', 'DB'].includes(pos);
    const sleeperPregameProj = (!isIdpPosBase && projStats.pts_half_ppr !== undefined)
      ? Number(projStats.pts_half_ppr)
      : customLeaguePregameProj;
    const currentPts = (actualPts !== undefined && actualPts !== null)
      ? Number(actualPts)
      : computeCustomPoints(liveStats, scoringSettings);

    // Team Market Context (Implied Total, Spread, Prediction Market Win %)
    const isHome = Boolean(gameState && gameState.homeTeam === team);
    const teamImpliedTotal = gameState
      ? (isHome ? gameState.homeImpliedTotal : gameState.awayImpliedTotal)
      : 22.5;
    const oppImpliedTotal = gameState
      ? (isHome ? gameState.awayImpliedTotal : gameState.homeImpliedTotal)
      : 22.5;
    const teamSpread = gameState
      ? (isHome ? gameState.homeSpread : -gameState.homeSpread)
      : 0;
    const predMarketWinProb = gameState
      ? (isHome ? gameState.homePredMarketWinProb : gameState.awayPredMarketWinProb)
      : 0.5;
    const vegasTotal = gameState ? gameState.vegasTotal : 45.0;

    // 1. Underdog Fantasy Live Market Props (All NFL Games: Sun 1pm, 4pm, SNF, MNF, TNF + IDP)
    const udParsed = udEntry ? computeLeaguePointsFromUnderdogEntry(pos, udEntry, projStats, scoringSettings, idpEmp) : null;
    const rawUdProj = udParsed ? udParsed.pts : null;

    // 2. OWS Sportsbook Prop Implied Points (Sunday Main Slate)
    const sbLine = sbPropEntry ? sbPropEntry.line : null;
    const rawOwsProj = sbLine ? computeLeaguePointsFromSportsbookLine(pos, sbLine, scoringSettings) : null;
    const owsPropsObj = sbLine
      ? {
          passYds: Number(sbLine.py || 0),
          passTd: Number(sbLine.ptd || 0),
          passCmp: Number(((sbLine.py || 0) / 11.15).toFixed(1)),
          rushYds: Number(sbLine.ry || 0),
          rec: Number(sbLine.rec || 0),
          recYds: Number(sbLine.recy || 0),
          td: Number(sbLine.td || 0),
          anytimeTdProb: sbLine.td > 0 ? Number((1 - Math.exp(-Number(sbLine.td))).toFixed(3)) : 0,
          source: 'OWS Sportsbook'
        }
      : null;

    // 3. Vegas + Sleeper CFTC Prediction Market Environment Projection & Synthesized Props (100% Player Coverage)
    const isDome = Boolean(gameState && gameState.isDome);
    const windSpeed = Number((gameState && gameState.windSpeed) || 0);
    const spreadImpliedProb = Math.min(0.95, Math.max(0.05, 0.5 - teamSpread * 0.031));
    const pmEdge = predMarketWinProb - spreadImpliedProb;

    let envScaleMult = 1.0;
    if (!isIdpPosBase) {
      const totalTilt = Math.max(0.95, Math.min(1.06, Math.pow(teamImpliedTotal / 22.5, 0.11)));
      const pmScriptMod = 1.0 + pmEdge * (pos === 'RB' ? 0.22 : 0.14);
      const projRushAtt = Number(projStats.rush_att || 0);
      const rbVolumeBonus = (pos === 'RB' && projRushAtt >= 11 && predMarketWinProb >= 0.45) ? 1.025 : 1.0;
      const weatherMod = (!isDome && windSpeed >= 16 && ['QB', 'WR'].includes(pos))
        ? 0.965
        : (isDome && ['QB', 'WR'].includes(pos) ? 1.012 : 1.0);
      envScaleMult = totalTilt * pmScriptMod * rbVolumeBonus * weatherMod;
    } else {
      const oppPassHeavy = predMarketWinProb >= 0.55 ? 1.03 : 1.0;
      const gamePace = Math.max(0.95, Math.min(1.05, vegasTotal / 45.0));
      envScaleMult = pos === 'DL' ? oppPassHeavy : gamePace;
    }

    let groundedCustomPregameProj = customLeaguePregameProj;
    if (isIdpPosBase && customLeaguePregameProj > 0.2) {
      // Ground Sleeper-only IDP projections against outlier `idp_pass_def` spikes (worth 2.5 pts/PD)
      const rawSlpPd = Number(projStats.idp_pass_def || 0);
      const pdWeight = Number(scoringSettings?.idp_pass_def ?? 2.5);
      if (rawSlpPd > 0 || (idpEmp && idpEmp.games >= 2)) {
        const groundedPd = computeGroundedIdpPassDef(pos, rawSlpPd, projStats.idp_int, idpEmp);
        groundedCustomPregameProj = Math.max(0.2, customLeaguePregameProj + (groundedPd - rawSlpPd) * pdWeight);
      }
    }

    const vegasMarketProj = groundedCustomPregameProj > 0
      ? Number((groundedCustomPregameProj * envScaleMult).toFixed(2))
      : 0;
    const vegasPropsObj = synthesizeVegasMarketProps(pos, projStats, envScaleMult);

    // Combine Underdog + OWS Sportsbook + Vegas/CFTC according to `marketSource` so 100% of active players have props & projections
    let activeDirectMarketProj = null;
    let activePropsObj = vegasPropsObj;
    let marketSourceLabel = `PM + Vegas (${teamImpliedTotal.toFixed(1)} pts)`;

    if (marketSource === 'underdog') {
      if (rawUdProj !== null && rawUdProj > 0) {
        activeDirectMarketProj = rawUdProj;
        activePropsObj = udParsed.props;
        marketSourceLabel = udParsed.props.source;
      }
    } else if (marketSource === 'ows') {
      if (rawOwsProj !== null && rawOwsProj > 0) {
        activeDirectMarketProj = rawOwsProj;
        activePropsObj = owsPropsObj;
        marketSourceLabel = 'OWS Sportsbook';
      }
    } else if (marketSource !== 'vegas') {
      // 'consensus': Blend Underdog Live Props + OWS Sportsbook when both exist; otherwise use whichever exists!
      if (rawUdProj !== null && rawUdProj > 0 && rawOwsProj !== null && rawOwsProj > 0) {
        activeDirectMarketProj = Number((0.55 * rawUdProj + 0.45 * rawOwsProj).toFixed(2));
        activePropsObj = {
          passYds: Number((0.55 * udParsed.props.passYds + 0.45 * owsPropsObj.passYds).toFixed(1)),
          passTd: Number((0.55 * udParsed.props.passTd + 0.45 * owsPropsObj.passTd).toFixed(2)),
          passCmp: udParsed.props.passCmp,
          rushYds: Number((0.55 * udParsed.props.rushYds + 0.45 * owsPropsObj.rushYds).toFixed(1)),
          rec: Number((0.55 * udParsed.props.rec + 0.45 * owsPropsObj.rec).toFixed(2)),
          recYds: Number((0.55 * udParsed.props.recYds + 0.45 * owsPropsObj.recYds).toFixed(1)),
          td: Number((0.55 * udParsed.props.td + 0.45 * owsPropsObj.td).toFixed(2)),
          anytimeTdProb: Number((0.55 * udParsed.props.anytimeTdProb + 0.45 * owsPropsObj.anytimeTdProb).toFixed(3)),
          udFantasyPts: udParsed.props.udFantasyPts,
          source: 'Underdog + Sportsbook'
        };
        marketSourceLabel = 'Underdog + Sportsbook';
      } else if (rawUdProj !== null && rawUdProj > 0) {
        activeDirectMarketProj = rawUdProj;
        activePropsObj = udParsed.props;
        marketSourceLabel = udParsed.props.source;
      } else if (rawOwsProj !== null && rawOwsProj > 0) {
        activeDirectMarketProj = rawOwsProj;
        activePropsObj = owsPropsObj;
        marketSourceLabel = 'OWS Sportsbook';
      }
    }

    let marketImpliedPregame = groundedCustomPregameProj;
    let displayMarketProj = vegasMarketProj;
    if (activeDirectMarketProj !== null && activeDirectMarketProj > 0) {
      const pmScriptBoost = pos === 'RB' ? (1 + pmEdge * 0.18) : (['QB', 'WR', 'TE'].includes(pos) ? (1 + pmEdge * 0.08) : 1.0);
      const pureMarketEst = activeDirectMarketProj * pmScriptBoost;
      displayMarketProj = Number(pureMarketEst.toFixed(2));
      marketImpliedPregame = marketWeight * pureMarketEst + (1 - marketWeight) * groundedCustomPregameProj;
    } else if (groundedCustomPregameProj > 0 && gameState && gameState.status !== 'bye') {
      displayMarketProj = vegasMarketProj;
      marketImpliedPregame = marketWeight * vegasMarketProj + (1 - marketWeight) * groundedCustomPregameProj;
    }

    const LIVE_STAT_KEYS = [
      'pass_att', 'pass_cmp', 'pass_yd', 'pass_td', 'pass_int', 'pass_2pt',
      'rush_att', 'rush_yd', 'rush_td', 'rush_2pt',
      'rec_tgt', 'rec', 'rec_yd', 'rec_td', 'rec_2pt',
      'fum_lost',
      'idp_tkl', 'idp_tkl_solo', 'idp_tkl_ast', 'idp_tkl_loss',
      'idp_sack', 'idp_int', 'idp_pass_def', 'idp_ff', 'idp_fum_rec', 'idp_def_td', 'idp_qb_hit'
    ];
    const cleanLiveStats = {};
    for (const k of LIVE_STAT_KEYS) {
      const v = Number(liveStats[k] || 0);
      if (v !== 0) cleanLiveStats[k] = v;
    }
    const statSummary = formatLiveStatLine(pos, cleanLiveStats);

    const isBye = String(playerId) === '0' || !gameState || gameState.status === 'bye' || (!opponent && (!gameState || !gameState.homeTeam));
    if (isBye || gameState.status === 'complete') {
      const finalStatus = isBye ? 'bye' : 'complete';
      return {
        playerId,
        fullName,
        shortName: String(playerId) === '0' ? 'Empty' : `${firstName.charAt(0)}. ${lastName}`,
        position: rawPos,
        fantasyPositions,
        canonicalPos: pos,
        team,
        opponent,
        isHome,
        liveStats: isBye ? {} : cleanLiveStats,
        statSummary: isBye ? '' : statSummary,
        injuryStatus,
        gameStatus: finalStatus,
        isLocked: finalStatus === 'complete',
        gameId: isBye ? null : gameState.gameId,
        quarter: isBye ? 0 : gameState.quarter,
        clock: isBye ? 'BYE' : 'FINAL',
        gameScore: isBye ? 'BYE WEEK' : 'FINAL',
        hasPossession: false,
        inRedZone: false,
        currentPts: isBye ? 0 : currentPts,
        pregameProj: isBye ? 0 : Number(marketImpliedPregame.toFixed(2)),
        sleeperPregameProj: isBye ? 0 : Number(sleeperPregameProj.toFixed(2)),
        sportsbookProj: isBye ? 0 : displayMarketProj,
        underdogProj: rawUdProj,
        owsSportsbookProj: rawOwsProj,
        vegasMarketProj: isBye ? 0 : vegasMarketProj,
        sportsbookProps: isBye ? null : activePropsObj,
        sportsbookLine: sbLine,
        marketSourceLabel: isBye ? 'BYE' : `${marketSourceLabel} (Final)`,
        teamImpliedTotal,
        teamImpliedPts: teamImpliedTotal,
        oppImpliedTotal,
        vegasTotal,
        teamSpread,
        predMarketWinProb,
        sleeperProj: isBye ? 0 : currentPts,
        improvedProj: isBye ? 0 : currentPts,
        floor: isBye ? 0 : currentPts,
        p20Floor: isBye ? 0 : currentPts,
        ceiling: isBye ? 0 : currentPts,
        volumeFloorPts: isBye ? 0 : currentPts,
        volumeFloorRatio: 0.60,
        remMeanSleeper: 0,
        remMeanImproved: 0,
        remSdSleeper: 0,
        baseRemSdImproved: 0,
        componentRemSdImproved: 0,
        remSdImproved: 0,
        baseSkewness: 0,
        componentSkewness: 0,
        skewness: 0,
        factors: {
          linearRemFrac: 0,
          effectiveRemFrac: 0,
          bayesUsageMult: 1,
          gameScriptMult: 1,
          driveBonus: 0,
          reasons: isBye ? ['On BYE / Empty'] : []
        }
      };
    }

    const isOut = ['Out', 'IR', 'Doubtful', 'Suspension', 'COV'].includes(injuryStatus);
    const linearRem = isOut ? 0 : gameState.linearRemFrac;
    const effectiveRem = isOut ? 0 : gameState.effectiveRemFrac;
    const elapsed = gameState.elapsedFrac;

    const remMeanSleeper = sleeperPregameProj * linearRem;
    const sleeperProj = currentPts + remMeanSleeper;

    const reasons = [];
    let bayesUsageMult = 1.0;
    let gameScriptMult = 1.0;
    let driveBonus = 0.0;

    if (displayMarketProj > 0) {
      const sbDiff = marketImpliedPregame - sleeperPregameProj;
      if (Math.abs(sbDiff) >= 0.5) {
        reasons.push(`${marketSourceLabel} ${sbDiff >= 0 ? '+' : ''}${sbDiff.toFixed(1)} vs Slp`);
      }
    }

    if (isOut) {
      reasons.push(`Status: ${injuryStatus}`);
    } else if (gameState.status === 'in_game' && marketImpliedPregame > 0.5) {
      const isIdp = ['DL', 'LB', 'DB'].includes(pos);
      const tmSnaps = isIdp ? (liveStats.tm_def_snp || 0) : (liveStats.tm_off_snp || 0);
      const plSnaps = isIdp ? (liveStats.def_snp || 0) : (liveStats.off_snp || 0);

      let obsOpportunity = 0;
      let expOpportunityFull = 0;
      if (pos === 'QB') {
        obsOpportunity = (liveStats.pass_att || 0) + (liveStats.rush_att || 0) * 1.5;
        expOpportunityFull = (projStats.pass_att || 30) + (projStats.rush_att || 3) * 1.5;
      } else if (pos === 'RB') {
        obsOpportunity = (liveStats.rush_att || 0) + (liveStats.rec_tgt || liveStats.rec || 0) * 1.6;
        expOpportunityFull = (projStats.rush_att || 10) + (projStats.rec || 2) * 1.9;
      } else if (pos === 'WR' || pos === 'TE') {
        obsOpportunity = (liveStats.rec_tgt || (liveStats.rec || 0) * 1.45) + (liveStats.rush_att || 0);
        expOpportunityFull = (projStats.rec || 3) * 1.55 + (projStats.rush_att || 0);
      } else {
        obsOpportunity = (liveStats.idp_tkl || 0) + (liveStats.idp_qb_hit || 0) * 1.5 + (liveStats.idp_pass_def || 0) * 1.5;
        expOpportunityFull = (projStats.idp_tkl || 4) + (projStats.idp_qb_hit || 0.5) * 1.5 + (projStats.idp_pass_def || 0.3) * 1.5;
      }

      if (elapsed >= 0.18) {
        const expOppSoFar = Math.max(0.5, expOpportunityFull * elapsed);
        const rawVolRatio = obsOpportunity / expOppSoFar;
        const clampedRatio = Math.max(0.35, Math.min(1.75, rawVolRatio));
        const kappa = 1.45;
        bayesUsageMult = (kappa * 1.0 + elapsed * clampedRatio) / (kappa + elapsed);

        if (tmSnaps >= 18 && plSnaps === 0 && currentPts === 0 && obsOpportunity === 0) {
          bayesUsageMult = Math.max(0.12, Math.pow(1 - elapsed, 2.2));
          reasons.push('0 snaps recorded so far');
        } else if (bayesUsageMult >= 1.07) {
          reasons.push(`High live usage (+${Math.round((bayesUsageMult - 1) * 100)}%)`);
        } else if (bayesUsageMult <= 0.93) {
          reasons.push(`Low live usage (${Math.round((bayesUsageMult - 1) * 100)}%)`);
        }
      }

      const teamScore = isHome ? gameState.homeScore : gameState.awayScore;
      const oppScore = isHome ? gameState.awayScore : gameState.homeScore;
      const scoreDiff = teamScore - oppScore;

      const scriptWeight = Math.min(1.0, 0.35 + 0.85 * elapsed);
      if (scoreDiff <= -4) {
        const trailMag = Math.min(1.0, Math.abs(scoreDiff) / 16);
        if (pos === 'QB' || pos === 'WR' || pos === 'TE') {
          gameScriptMult = 1.0 + 0.16 * trailMag * scriptWeight;
          if (gameScriptMult >= 1.05) reasons.push(`Trailing script (+${Math.round((gameScriptMult - 1) * 100)}% pass vol)`);
        } else if (pos === 'RB') {
          const recShare = (projStats.rec || 0) / Math.max(1, (projStats.rush_att || 10) + (projStats.rec || 0));
          gameScriptMult = 1.0 - (0.14 * (1 - recShare * 1.5)) * trailMag * scriptWeight;
        } else if (pos === 'LB' || pos === 'DB') {
          gameScriptMult = 1.0 + 0.06 * trailMag * scriptWeight;
        }
      } else if (scoreDiff >= 6) {
        const leadMag = Math.min(1.0, scoreDiff / 16);
        if (pos === 'RB') {
          gameScriptMult = 1.0 + 0.16 * leadMag * scriptWeight;
          if (gameScriptMult >= 1.05) reasons.push(`Positive run script (+${Math.round((gameScriptMult - 1) * 100)}%)`);
        } else if (pos === 'QB' || pos === 'WR' || pos === 'TE') {
          gameScriptMult = 1.0 - 0.11 * leadMag * scriptWeight;
        } else if (pos === 'DL') {
          gameScriptMult = 1.0 + 0.12 * leadMag * scriptWeight;
          if (gameScriptMult >= 1.05) reasons.push('Pass-rush script boost');
        }
      }

      const isIdpPos = ['DL', 'LB', 'DB'].includes(pos);
      if (!isIdpPos && gameState.possession === team) {
        if (gameState.redZone === team) {
          const tdShare = Math.min(0.65, Math.max(0.08, marketImpliedPregame / 24));
          driveBonus = pos === 'QB' ? 0.68 : (0.55 * tdShare + 0.18);
          reasons.push('Live in Red Zone');
        } else {
          driveBonus = pos === 'QB' ? 0.22 : 0.14 * Math.min(1, marketImpliedPregame / 14);
          reasons.push('Has possession');
        }
      } else if (isIdpPos && gameState.possession && gameState.possession !== team) {
        driveBonus = 0.12;
      }

      if (effectiveRem - linearRem >= 0.025) {
        reasons.push('2-min/OT pace boost');
      }
    }

    const remMeanImproved = isOut
      ? 0
      : Math.max(0, marketImpliedPregame * effectiveRem * bayesUsageMult * gameScriptMult + driveBonus);
    const improvedProj = currentPts + remMeanImproved;

    const posVolatility = {
      QB: { cv: 0.40, baseSd: 2.2, skew: 0.55, baseVolRatio: 0.62 },
      RB: { cv: 0.52, baseSd: 2.0, skew: 0.95, baseVolRatio: 0.58 },
      WR: { cv: 0.62, baseSd: 2.1, skew: 1.15, baseVolRatio: 0.62 },
      TE: { cv: 0.66, baseSd: 1.8, skew: 1.25, baseVolRatio: 0.60 },
      DL: { cv: 0.74, baseSd: 1.5, skew: 1.35, baseVolRatio: 0.44 },
      LB: { cv: 0.52, baseSd: 1.4, skew: 0.85, baseVolRatio: 0.68 },
      DB: { cv: 0.66, baseSd: 1.4, skew: 1.15, baseVolRatio: 0.62 }
    }[pos] || { cv: 0.60, baseSd: 1.8, skew: 1.0, baseVolRatio: 0.58 };

    // Decompose projection into Volume Floor Points (receptions, carries, base yardage, tackles)
    // vs. Volatile Spike Points (touchdowns, sacks, turnovers, big-play bombs)
    let volumeFloorPts = 0;
    if (pos === 'QB') {
      const pYds = Number(activePropsObj?.passYds ?? projStats.pass_yd ?? 0);
      const rYds = Number(activePropsObj?.rushYds ?? projStats.rush_yd ?? 0);
      const pCmp = Number(activePropsObj?.passCmp ?? projStats.pass_cmp ?? (pYds / 11.2));
      volumeFloorPts = pYds * 0.04 * 0.72 + rYds * 0.10 * 0.75 + pCmp * Number(scoringSettings.pass_cmp || 0);
    } else if (pos === 'RB' || pos === 'WR' || pos === 'TE') {
      const recCnt = Number(activePropsObj?.rec ?? projStats.rec ?? 0);
      const recY = Number(activePropsObj?.recYds ?? projStats.rec_yd ?? 0);
      const rushY = Number(activePropsObj?.rushYds ?? projStats.rush_yd ?? 0);
      const rushA = Number(projStats.rush_att ?? (rushY / 4.3));
      const pprM = Number(scoringSettings.rec ?? 1.0);
      volumeFloorPts = recCnt * pprM * 0.86 + (recY + rushY) * 0.10 * 0.64 + Math.min(1.6, rushA * 0.08);
    } else {
      const tklTot = Number(activePropsObj?.tackles ?? projStats.idp_tkl ?? ((projStats.idp_tkl_solo || 0) + (projStats.idp_tkl_ast || 0)) ?? 0);
      const soloShare = pos === 'DL' ? 0.58 : (pos === 'LB' ? 0.60 : 0.68);
      const wTklBase = Number(scoringSettings.idp_tkl ?? 0);
      const wSolo = wTklBase + Number(scoringSettings.idp_tkl_solo ?? 0);
      const wAst = wTklBase + Number(scoringSettings.idp_tkl_ast ?? 0);
      const effTklW = (wSolo + wAst) > 0 ? (soloShare * wSolo + (1 - soloShare) * wAst) : 0.5;
      volumeFloorPts = tklTot * effTklW * 0.84;
    }

    const volumeFloorRatio = marketImpliedPregame > 0.5
      ? Number(Math.max(0.18, Math.min(0.92, volumeFloorPts / marketImpliedPregame)).toFixed(3))
      : posVolatility.baseVolRatio;
    const volRatioDiff = volumeFloorRatio - posVolatility.baseVolRatio;
    const componentCvMult = Math.max(0.76, Math.min(1.24, 1.0 - 0.82 * volRatioDiff));
    const componentSkewMult = Math.max(0.72, Math.min(1.28, 1.0 - 0.92 * volRatioDiff));

    const baseFullGameSd = marketImpliedPregame > 0.2
      ? Math.sqrt(Math.pow(posVolatility.cv * marketImpliedPregame, 2) + Math.pow(posVolatility.baseSd, 2))
      : 0;
    const fullGameSd = baseFullGameSd * componentCvMult;

    const remSdSleeper = baseFullGameSd * Math.pow(linearRem, 0.85);
    const baseRemSdImproved = isOut
      ? 0
      : baseFullGameSd * Math.sqrt(effectiveRem * bayesUsageMult * gameScriptMult) + (driveBonus > 0.3 ? 0.65 : 0);
    const remSdImproved = isOut
      ? 0
      : fullGameSd * Math.sqrt(effectiveRem * bayesUsageMult * gameScriptMult) + (driveBonus > 0.3 ? 0.65 : 0);

    const baseDynamicSkew = effectiveRem > 0
      ? Math.min(2.4, posVolatility.skew / Math.pow(Math.max(0.12, effectiveRem), 0.28))
      : 0;
    const dynamicSkew = baseDynamicSkew * componentSkewMult;

    const floorVal = Math.max(currentPts, Number((improvedProj - 1.2816 * remSdImproved).toFixed(2)));
    const p20FloorVal = Math.max(currentPts, Number((improvedProj - 0.8416 * remSdImproved + 0.22 * volRatioDiff * remMeanImproved).toFixed(2)));
    const ceilingVal = Number((improvedProj + 1.2816 * remSdImproved).toFixed(2));

    return {
      playerId,
      fullName,
      shortName: `${firstName.charAt(0)}. ${lastName}`,
      position: rawPos,
      fantasyPositions,
      canonicalPos: pos,
      team,
      opponent,
      isHome,
      liveStats: cleanLiveStats,
      statSummary,
      injuryStatus,
      gameStatus: gameState.status,
      isLocked: gameState.status === 'in_game' || gameState.status === 'complete',
      gameId: gameState.gameId,
      quarter: gameState.quarter,
      clock: gameState.clock,
      gameScore: gameState.status === 'in_game'
        ? `${gameState.awayTeam} ${gameState.awayScore} - ${gameState.homeTeam} ${gameState.homeScore}`
        : (gameState.status === 'pre_game' ? `${gameState.awayTeam} @ ${gameState.homeTeam}` : 'FINAL'),
      hasPossession: gameState.possession === team,
      inRedZone: gameState.redZone === team,
      currentPts,
      pregameProj: Number(marketImpliedPregame.toFixed(2)),
      sleeperPregameProj: Number(sleeperPregameProj.toFixed(2)),
      sportsbookProj: displayMarketProj,
      underdogProj: rawUdProj,
      owsSportsbookProj: rawOwsProj,
      vegasMarketProj,
      sportsbookProps: activePropsObj,
      sportsbookLine: sbLine,
      marketSourceLabel,
      teamImpliedTotal,
      teamImpliedPts: teamImpliedTotal,
      oppImpliedTotal,
      vegasTotal,
      teamSpread,
      predMarketWinProb,
      sleeperProj: Number(sleeperProj.toFixed(2)),
      improvedProj: Number(improvedProj.toFixed(2)),
      floor: floorVal,
      p20Floor: p20FloorVal,
      ceiling: ceilingVal,
      volumeFloorPts: Number(volumeFloorPts.toFixed(2)),
      volumeFloorRatio,
      remMeanSleeper: Number(remMeanSleeper.toFixed(3)),
      remMeanImproved: Number(remMeanImproved.toFixed(3)),
      remSdSleeper: Number(remSdSleeper.toFixed(3)),
      baseRemSdImproved: Number(baseRemSdImproved.toFixed(3)),
      componentRemSdImproved: Number(remSdImproved.toFixed(3)),
      remSdImproved: Number(remSdImproved.toFixed(3)),
      baseSkewness: Number(baseDynamicSkew.toFixed(3)),
      componentSkewness: Number(dynamicSkew.toFixed(3)),
      skewness: Number(dynamicSkew.toFixed(3)),
      factors: {
        linearRemFrac: linearRem,
        effectiveRemFrac: effectiveRem,
        bayesUsageMult,
        gameScriptMult,
        driveBonus,
        reasons
      }
    };
  }

  class FastRNG {
    constructor(seed = 1337) {
      this.state = seed >>> 0;
      this.spare = null;
      this.hasSpare = false;
    }
    nextUniform() {
      let t = (this.state += 0x6D2B79F5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    nextGaussian() {
      if (this.hasSpare) {
        this.hasSpare = false;
        return this.spare;
      }
      let u, v, s;
      do {
        u = this.nextUniform() * 2 - 1;
        v = this.nextUniform() * 2 - 1;
        s = u * u + v * v;
      } while (s >= 1 || s === 0);
      const mul = Math.sqrt((-2.0 * Math.log(s)) / s);
      this.spare = v * mul;
      this.hasSpare = true;
      return u * mul;
    }
  }

  function sampleSkewedRemaining(z, mu, sd, skew) {
    if (mu <= 0.001 && sd <= 0.001) return 0;
    const alpha = Math.min(0.36, Math.max(0.05, skew * 0.22));
    const normFactor = Math.sqrt(1 + 2 * alpha * alpha);
    const zEff = z < -1 / (2 * alpha) ? -1 / (2 * alpha) : z;
    const x = (zEff + alpha * (zEff * zEff - 1)) / normFactor;
    return mu + sd * x;
  }

  /**
   * Pairwise NFL Player Correlation Model (incorporating Vegas Game Total, Spread,
   * Stack Synergy, and Within-Team Target / Red-Zone TD Cannibalization).
   */
  function computePairwisePlayerCorrelation(pA, pB) {
    if (!pA || !pB || pA.playerId === pB.playerId) return 1.0;
    if (!pA.gameId || !pB.gameId || pA.gameId !== pB.gameId) return 0.0;

    const sameTeam = pA.team === pB.team;
    const posA = pA.canonicalPos;
    const posB = pB.canonicalPos;
    const isIdpA = ['DL', 'LB', 'DB'].includes(posA);
    const isIdpB = ['DL', 'LB', 'DB'].includes(posB);

    const vegasTotal = pA.vegasTotal || 45.5;
    const spreadMag = Math.abs(pA.teamSpread || 3.0);
    const totalDelta = Math.max(-0.25, Math.min(0.35, (vegasTotal - 45.0) / 14.0));
    const closenessBonus = Math.max(-0.15, Math.min(0.15, (7.0 - spreadMag) / 14.0));
    const shootoutFactor = 0.08 * totalDelta + 0.05 * closenessBonus;

    // 1. Offensive Skill Player Pairs
    if (!isIdpA && !isIdpB) {
      if (sameTeam) {
        // QB + WR / TE Stack: strong positive passing correlation
        if ((posA === 'QB' && (posB === 'WR' || posB === 'TE')) ||
            (posB === 'QB' && (posA === 'WR' || posA === 'TE'))) {
          const isUnderdog = (pA.teamSpread || 0) >= 3.0;
          const baseStack = (posA === 'TE' || posB === 'TE') ? 0.34 : 0.38;
          return Number(Math.min(0.65, baseStack + 0.5 * shootoutFactor + (isUnderdog ? 0.03 : 0)).toFixed(3));
        }
        // QB + RB on same team: mild shared drive efficiency offset by rushing vs passing TD split
        if ((posA === 'QB' && posB === 'RB') || (posB === 'QB' && posA === 'RB')) {
          return Number((0.08 + 0.25 * shootoutFactor).toFixed(3));
        }
        // Two RBs on same team: strong carry & goal-line cannibalization
        if (posA === 'RB' && posB === 'RB') {
          return -0.24;
        }
        // Same-team RB + WR / RB + TE: run-vs-pass script & red-zone TD cannibalization
        if (posA === 'RB' || posB === 'RB') {
          return -0.14;
        }
        // Same-team WR + WR or WR + TE: target & red-zone TD cannibalization
        return -0.11;
      } else {
        // Opposing team offensive players in the same game
        if (posA === 'RB' && posB === 'RB') {
          // Opposing RBs have negative game-script correlation (one team leading/running = other trailing/passing)
          return -0.10;
        }
        if (posA === 'RB' || posB === 'RB') {
          return -0.03;
        }
        // Opposing passing attacks (QB/WR/TE vs Opp QB/WR/TE) correlate positively in shootouts!
        return Number((0.14 + 0.85 * shootoutFactor).toFixed(3));
      }
    }

    // 2. IDP Correlations
    if (isIdpA && isIdpB) {
      return sameTeam ? -0.05 : 0.04;
    }

    const idpPos = isIdpA ? posA : posB;
    const offPos = isIdpA ? posB : posA;
    if (sameTeam) {
      // Pass rusher (DL) benefits when own offense scores & leads -> opponent forced to pass
      if (idpPos === 'DL' && ['QB', 'RB', 'WR'].includes(offPos)) return 0.10;
      return 0.02;
    } else {
      // Opposing team IDP vs Offense
      if (idpPos === 'DL' && offPos === 'QB') return -0.12;
      if ((idpPos === 'LB' || idpPos === 'DB') && ['RB', 'WR', 'TE'].includes(offPos)) return 0.09;
      return 0.0;
    }
  }

  /**
   * Compute exact lower-triangular Cholesky factor L of a symmetric correlation matrix `corr`
   * using robust Modified Cholesky with diagonal damping to guarantee Positive Definiteness.
   */
  function computeCholeskyFactor(corr) {
    const n = corr.length;
    const L = Array.from({ length: n }, () => new Float64Array(n));

    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = corr[i][j];
        for (let k = 0; k < j; k++) {
          sum -= L[i][k] * L[j][k];
        }
        if (i === j) {
          L[i][j] = Math.sqrt(Math.max(0.01, sum));
        } else {
          L[i][j] = sum / L[j][j];
        }
      }
      // Normalize row i to unit Euclidean norm so marginal variance is identically 1.0!
      let rowNormSq = 0;
      for (let j = 0; j <= i; j++) rowNormSq += L[i][j] * L[i][j];
      const invNorm = 1 / Math.sqrt(Math.max(1e-8, rowNormSq));
      for (let j = 0; j <= i; j++) L[i][j] *= invNorm;
    }
    return L;
  }

  function runJointLeagueSimulation(rostersData, numSims = 10000) {
    const rng = new FastRNG(20261031);
    const numTeams = rostersData.length;

    // Collect all unique active starter players across the 10 rosters, grouped by NFL gameId
    const playersById = new Map();
    const gameBuckets = new Map();

    for (const r of rostersData) {
      for (const p of r.starters) {
        if (p.remMeanImproved > 0.001 || p.remSdImproved > 0.001) {
          if (!playersById.has(p.playerId)) {
            playersById.set(p.playerId, p);
            const gKey = p.gameId || `solo_${p.playerId}`;
            if (!gameBuckets.has(gKey)) gameBuckets.set(gKey, []);
            gameBuckets.get(gKey).push(p);
          }
        }
      }
    }

    // Build per-game Block-Cholesky correlation matrices
    const gameBlocks = [];
    const playerSimSlot = new Map();
    let totalActivePlayers = 0;

    for (const [gKey, bucket] of gameBuckets.entries()) {
      const m = bucket.length;
      const corr = Array.from({ length: m }, () => new Float64Array(m));
      for (let i = 0; i < m; i++) {
        corr[i][i] = 1.0;
        for (let j = i + 1; j < m; j++) {
          const c = computePairwisePlayerCorrelation(bucket[i], bucket[j]);
          corr[i][j] = c;
          corr[j][i] = c;
        }
      }
      const L = computeCholeskyFactor(corr);
      const globalIndices = new Int32Array(m);
      for (let i = 0; i < m; i++) {
        const gIdx = totalActivePlayers++;
        globalIndices[i] = gIdx;
        playerSimSlot.set(bucket[i].playerId, gIdx);
      }
      gameBlocks.push({ m, L, players: bucket, globalIndices });
    }

    const compiledTeams = rostersData.map((r, tIdx) => {
      const starterSimIndices = [];
      const activePlayers = [];
      for (const p of r.starters) {
        if (p.remMeanImproved > 0.001 || p.remSdImproved > 0.001) {
          starterSimIndices.push(playerSimSlot.get(p.playerId));
          activePlayers.push(p);
        }
      }
      return {
        tIdx,
        rosterId: r.rosterId,
        matchupId: r.matchupId,
        currentPts: r.currentPts,
        starterSimIndices: new Int32Array(starterSimIndices),
        activePlayers
      };
    });

    const matchupMap = new Map();
    for (let i = 0; i < numTeams; i++) {
      const mid = rostersData[i].matchupId;
      if (!matchupMap.has(mid)) matchupMap.set(mid, []);
      matchupMap.get(mid).push(i);
    }
    const oppIndex = new Int32Array(numTeams).fill(-1);
    for (const pair of matchupMap.values()) {
      if (pair.length === 2) {
        oppIndex[pair[0]] = pair[1];
        oppIndex[pair[1]] = pair[0];
      }
    }

    const h2hWinsImp = new Float64Array(numTeams);
    const h2hWinsSlp = new Float64Array(numTeams);
    const medianWinsImp = new Float64Array(numTeams);
    const medianWinsSlp = new Float64Array(numTeams);
    const winBothImp = new Float64Array(numTeams);
    const winOneImp = new Float64Array(numTeams);
    const winZeroImp = new Float64Array(numTeams);

    const scoreSumImp = new Float64Array(numTeams);
    const scoreSqSumImp = new Float64Array(numTeams);
    const teamSamplesImp = Array.from({ length: numTeams }, () => new Float64Array(numSims));
    const medianSamplesImp = new Float64Array(numSims);
    const medianSamplesSlp = new Float64Array(numSims);

    const playerRemImp = new Float64Array(totalActivePlayers);
    const playerRemSlp = new Float64Array(totalActivePlayers);
    const epsBuf = new Float64Array(32);

    const trialScoresImp = new Float64Array(numTeams);
    const trialScoresSlp = new Float64Array(numTeams);
    const sortedImp = new Float64Array(numTeams);
    const sortedSlp = new Float64Array(numTeams);

    for (let s = 0; s < numSims; s++) {
      // 1. Sample correlated player outcomes block-by-block per NFL game
      for (let b = 0; b < gameBlocks.length; b++) {
        const blk = gameBlocks[b];
        const m = blk.m;
        const L = blk.L;
        for (let i = 0; i < m; i++) epsBuf[i] = rng.nextGaussian();
        for (let i = 0; i < m; i++) {
          let zCorr = 0;
          const rowL = L[i];
          for (let j = 0; j <= i; j++) zCorr += rowL[j] * epsBuf[j];
          const pl = blk.players[i];
          const gIdx = blk.globalIndices[i];
          playerRemImp[gIdx] = sampleSkewedRemaining(zCorr, pl.remMeanImproved, pl.remSdImproved, pl.skewness);
          playerRemSlp[gIdx] = pl.remMeanSleeper + pl.remSdSleeper * epsBuf[i];
        }
      }

      // 2. Sum each team's simulated score
      for (let i = 0; i < numTeams; i++) {
        const ct = compiledTeams[i];
        let remImp = 0;
        let remSlp = 0;
        const indices = ct.starterSimIndices;
        for (let k = 0; k < indices.length; k++) {
          const idx = indices[k];
          remImp += playerRemImp[idx];
          remSlp += playerRemSlp[idx];
        }
        const totImp = ct.currentPts + remImp;
        const totSlp = ct.currentPts + remSlp;
        trialScoresImp[i] = totImp;
        trialScoresSlp[i] = totSlp;
        sortedImp[i] = totImp;
        sortedSlp[i] = totSlp;

        teamSamplesImp[i][s] = totImp;
        scoreSumImp[i] += totImp;
        scoreSqSumImp[i] += totImp * totImp;
      }

      sortedImp.sort();
      sortedSlp.sort();
      const midRight = Math.floor(numTeams / 2);
      const midLeft = Math.max(0, midRight - 1);
      const medImp = 0.5 * (sortedImp[midLeft] + sortedImp[midRight]);
      const medSlp = 0.5 * (sortedSlp[midLeft] + sortedSlp[midRight]);
      medianSamplesImp[s] = medImp;
      medianSamplesSlp[s] = medSlp;

      for (let i = 0; i < numTeams; i++) {
        const opp = oppIndex[i];
        let wonH2HImp = 0;
        if (opp >= 0) {
          if (trialScoresImp[i] > trialScoresImp[opp]) wonH2HImp = 1;
          else if (trialScoresImp[i] === trialScoresImp[opp]) wonH2HImp = 0.5;

          if (trialScoresSlp[i] > trialScoresSlp[opp]) h2hWinsSlp[i] += 1;
          else if (trialScoresSlp[i] === trialScoresSlp[opp]) h2hWinsSlp[i] += 0.5;
        }
        h2hWinsImp[i] += wonH2HImp;

        let wonMedImp = 0;
        if (trialScoresImp[i] > medImp) wonMedImp = 1;
        else if (trialScoresImp[i] === medImp) wonMedImp = 0.5;
        medianWinsImp[i] += wonMedImp;

        if (trialScoresSlp[i] > medSlp) medianWinsSlp[i] += 1;
        else if (trialScoresSlp[i] === medSlp) medianWinsSlp[i] += 0.5;

        if (wonH2HImp === 1 && wonMedImp === 1) winBothImp[i] += 1;
        else if (wonH2HImp === 0 && wonMedImp === 0) winZeroImp[i] += 1;
        else winOneImp[i] += 1;
      }
    }

    medianSamplesImp.sort();
    const medianMeanImp = medianSamplesImp.reduce((a, b) => a + b, 0) / numSims;
    const medianSdImp = Math.sqrt(
      medianSamplesImp.reduce((acc, v) => acc + (v - medianMeanImp) ** 2, 0) / numSims
    );

    const midR = Math.floor(numTeams / 2);
    const midL = Math.max(0, midR - 1);
    const staticSleeperProjs = rostersData.map((r) => r.sleeperTotalProj).sort((a, b) => a - b);
    const sleeperStaticMedian = 0.5 * ((staticSleeperProjs[midL] || 0) + (staticSleeperProjs[midR] || 0));

    const staticImprovedProjs = rostersData.map((r) => r.improvedTotalProj).sort((a, b) => a - b);
    const improvedStaticMedian = 0.5 * ((staticImprovedProjs[midL] || 0) + (staticImprovedProjs[midR] || 0));

    const minMed = medianSamplesImp[Math.floor(numSims * 0.005)];
    const maxMed = medianSamplesImp[Math.floor(numSims * 0.995)];
    const numBins = 24;
    const binWidth = Math.max(0.25, (maxMed - minMed) / numBins);
    const medianHistogram = [];
    for (let b = 0; b < numBins; b++) {
      medianHistogram.push({
        binStart: Number((minMed + b * binWidth).toFixed(2)),
        binEnd: Number((minMed + (b + 1) * binWidth).toFixed(2)),
        binMid: Number((minMed + (b + 0.5) * binWidth).toFixed(2)),
        count: 0,
        density: 0
      });
    }
    for (let s = 0; s < numSims; s++) {
      const val = medianSamplesImp[s];
      const bIdx = Math.min(numBins - 1, Math.max(0, Math.floor((val - minMed) / binWidth)));
      medianHistogram[bIdx].count++;
    }
    for (const bin of medianHistogram) {
      bin.density = Number((bin.count / numSims).toFixed(4));
    }

    const teamSimResults = rostersData.map((r, i) => {
      const samples = teamSamplesImp[i];
      samples.sort();
      const meanSim = scoreSumImp[i] / numSims;
      const sdSim = Math.sqrt(Math.max(0, scoreSqSumImp[i] / numSims - meanSim * meanSim));

      const h2hProbImp = Math.min(0.999, Math.max(0.001, h2hWinsImp[i] / numSims));
      const h2hProbSlp = Math.min(0.999, Math.max(0.001, h2hWinsSlp[i] / numSims));
      const medProbImp = Math.min(0.999, Math.max(0.001, medianWinsImp[i] / numSims));
      const medProbSlp = Math.min(0.999, Math.max(0.001, medianWinsSlp[i] / numSims));

      const opp = oppIndex[i];
      const selfDone = compiledTeams[i].starterSimIndices.length === 0;
      const oppDone = opp >= 0 ? compiledTeams[opp].starterSimIndices.length === 0 : true;
      const finalH2hImp = (selfDone && oppDone && opp >= 0)
        ? (r.currentPts > rostersData[opp].currentPts ? 1.0 : (r.currentPts < rostersData[opp].currentPts ? 0.0 : 0.5))
        : h2hProbImp;
      const finalH2hSlp = (selfDone && oppDone && opp >= 0) ? finalH2hImp : h2hProbSlp;

      return {
        rosterId: r.rosterId,
        simMean: Number(meanSim.toFixed(2)),
        simSd: Number(sdSim.toFixed(2)),
        p10: Number(samples[Math.floor(numSims * 0.10)].toFixed(2)),
        p25: Number(samples[Math.floor(numSims * 0.25)].toFixed(2)),
        p50: Number(samples[Math.floor(numSims * 0.50)].toFixed(2)),
        p75: Number(samples[Math.floor(numSims * 0.75)].toFixed(2)),
        p90: Number(samples[Math.floor(numSims * 0.90)].toFixed(2)),
        h2hWinProbImproved: Number(finalH2hImp.toFixed(4)),
        h2hWinProbSleeper: Number(finalH2hSlp.toFixed(4)),
        medianWinProbImproved: Number(medProbImp.toFixed(4)),
        medianWinProbSleeper: Number(medProbSlp.toFixed(4)),
        prob2_0: Number((winBothImp[i] / numSims).toFixed(4)),
        prob1_1: Number((winOneImp[i] / numSims).toFixed(4)),
        prob0_2: Number((winZeroImp[i] / numSims).toFixed(4)),
        expectedWeeklyWins: Number((finalH2hImp + medProbImp).toFixed(3))
      };
    });

    return {
      numSims,
      leagueMedian: {
        expectedMedianImproved: Number(medianMeanImp.toFixed(2)),
        staticMedianImproved: Number(improvedStaticMedian.toFixed(2)),
        staticMedianSleeper: Number(sleeperStaticMedian.toFixed(2)),
        medianDiffVsSleeper: Number((medianMeanImp - sleeperStaticMedian).toFixed(2)),
        sd: Number(medianSdImp.toFixed(2)),
        p10: Number(medianSamplesImp[Math.floor(numSims * 0.10)].toFixed(2)),
        p25: Number(medianSamplesImp[Math.floor(numSims * 0.25)].toFixed(2)),
        p50: Number(medianSamplesImp[Math.floor(numSims * 0.50)].toFixed(2)),
        p75: Number(medianSamplesImp[Math.floor(numSims * 0.75)].toFixed(2)),
        p90: Number(medianSamplesImp[Math.floor(numSims * 0.90)].toFixed(2)),
        histogram: medianHistogram
      },
      teamSimResults
    };
  }

  /**
   * 4-WAY PLAY-IN CORRELATED MONTE CARLO SIMULATION (TOP K OF N ADVANCE)
   * Simulates 10,000 correlated NFL game slates across the 4 play-in teams (Joe, Chris, Tim, Garrett)
   * using Block-Cholesky game/stack correlations and right-skewed √t remaining variance.
   * Returns exact advancing odds, 1st/2nd/3rd/4th finish probabilities, all 6 advancing pair odds,
   * pairwise H2H odds matrix, and the simulated Top-2 Cut Line distribution.
   */
  function runPlayInSimulation(rostersData, playInRosterIds = [5, 10, 4, 9], topK = 2, numSims = 10000) {
    const rng = new FastRNG(20261214);
    const idSet = new Set(playInRosterIds.map(Number));
    const orderedRosters = playInRosterIds
      .map((rid) => rostersData.find((r) => Number(r.rosterId) === Number(rid)))
      .filter(Boolean);

    if (orderedRosters.length < 2) return null;
    const n = orderedRosters.length;
    const spots = Math.min(topK, n - 1);

    // Collect all unique active starters across the play-in teams, grouped by NFL gameId
    const playersById = new Map();
    const gameBuckets = new Map();
    for (const r of orderedRosters) {
      for (const p of (r.starters || [])) {
        if (p && p.playerId !== '0' && (p.remMeanImproved > 0.001 || p.remSdImproved > 0.001)) {
          if (!playersById.has(p.playerId)) {
            playersById.set(p.playerId, p);
            const gKey = p.gameId || `solo_${p.playerId}`;
            if (!gameBuckets.has(gKey)) gameBuckets.set(gKey, []);
            gameBuckets.get(gKey).push(p);
          }
        }
      }
    }

    // Build per-game Block-Cholesky correlation matrices
    const gameBlocks = [];
    const playerSimSlot = new Map();
    let totalActivePlayers = 0;

    for (const [, bucket] of gameBuckets.entries()) {
      const m = bucket.length;
      const corr = Array.from({ length: m }, () => new Float64Array(m));
      for (let i = 0; i < m; i++) {
        corr[i][i] = 1.0;
        for (let j = i + 1; j < m; j++) {
          const c = computePairwisePlayerCorrelation(bucket[i], bucket[j]);
          corr[i][j] = c;
          corr[j][i] = c;
        }
      }
      const L = computeCholeskyFactor(corr);
      const globalIndices = new Int32Array(m);
      for (let i = 0; i < m; i++) {
        const gIdx = totalActivePlayers++;
        globalIndices[i] = gIdx;
        playerSimSlot.set(bucket[i].playerId, gIdx);
      }
      gameBlocks.push({ m, L, players: bucket, globalIndices });
    }

    const compiledTeams = orderedRosters.map((r, idx) => {
      const starterSimIndices = [];
      for (const p of (r.starters || [])) {
        if (p && p.playerId !== '0' && (p.remMeanImproved > 0.001 || p.remSdImproved > 0.001)) {
          const slotIdx = playerSimSlot.get(p.playerId);
          if (slotIdx !== undefined) starterSimIndices.push(slotIdx);
        }
      }
      return {
        idx,
        rosterId: r.rosterId,
        currentPts: r.currentPts || 0,
        starterSimIndices: new Int32Array(starterSimIndices)
      };
    });

    const allTeamsDone = compiledTeams.every((ct) => ct.starterSimIndices.length === 0);

    const advanceImp = new Float64Array(n);
    const advanceSlp = new Float64Array(n);
    const rankCounts = Array.from({ length: n }, () => new Float64Array(n));
    const h2hWins = Array.from({ length: n }, () => new Float64Array(n));
    const pairCounts = new Map();
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        pairCounts.set(`${i}_${j}`, 0);
      }
    }

    const scoreSumImp = new Float64Array(n);
    const scoreSqSumImp = new Float64Array(n);
    const teamSamplesImp = Array.from({ length: n }, () => new Float64Array(numSims));
    const cutoffSamplesImp = new Float64Array(numSims);
    const cutoffSamplesSlp = new Float64Array(numSims);
    const secondPlaceSamplesImp = new Float64Array(numSims);
    const thirdPlaceSamplesImp = new Float64Array(numSims);
    const targetToAdvanceSum = new Float64Array(n);

    const playerRemImp = new Float64Array(totalActivePlayers);
    const playerRemSlp = new Float64Array(totalActivePlayers);
    const epsBuf = new Float64Array(32);

    const trialImp = new Float64Array(n);
    const trialSlp = new Float64Array(n);
    const orderIdx = new Int32Array(n);
    const orderSlpIdx = new Int32Array(n);
    const otherBuf = new Float64Array(Math.max(1, n - 1));

    for (let s = 0; s < numSims; s++) {
      for (let b = 0; b < gameBlocks.length; b++) {
        const blk = gameBlocks[b];
        const m = blk.m;
        const L = blk.L;
        for (let i = 0; i < m; i++) epsBuf[i] = rng.nextGaussian();
        for (let i = 0; i < m; i++) {
          let zCorr = 0;
          const rowL = L[i];
          for (let j = 0; j <= i; j++) zCorr += rowL[j] * epsBuf[j];
          const pl = blk.players[i];
          const gIdx = blk.globalIndices[i];
          playerRemImp[gIdx] = sampleSkewedRemaining(zCorr, pl.remMeanImproved, pl.remSdImproved, pl.skewness);
          playerRemSlp[gIdx] = Math.max(0, pl.remMeanSleeper + pl.remSdSleeper * epsBuf[i]);
        }
      }

      for (let i = 0; i < n; i++) {
        const ct = compiledTeams[i];
        let remI = 0;
        let remS = 0;
        const ids = ct.starterSimIndices;
        for (let k = 0; k < ids.length; k++) {
          const gIdx = ids[k];
          remI += playerRemImp[gIdx];
          remS += playerRemSlp[gIdx];
        }
        const totI = ct.currentPts + remI;
        const totS = ct.currentPts + remS;
        trialImp[i] = totI;
        trialSlp[i] = totS;
        teamSamplesImp[i][s] = totI;
        scoreSumImp[i] += totI;
        scoreSqSumImp[i] += totI * totI;
        orderIdx[i] = i;
        orderSlpIdx[i] = i;
      }

      // Insertion sort descending on orderIdx (n=4 is tiny & zero-allocation!)
      for (let a = 1; a < n; a++) {
        const key = orderIdx[a];
        const keyVal = trialImp[key];
        let b = a - 1;
        while (b >= 0 && trialImp[orderIdx[b]] < keyVal) {
          orderIdx[b + 1] = orderIdx[b];
          b--;
        }
        orderIdx[b + 1] = key;
      }

      for (let a = 1; a < n; a++) {
        const key = orderSlpIdx[a];
        const keyVal = trialSlp[key];
        let b = a - 1;
        while (b >= 0 && trialSlp[orderSlpIdx[b]] < keyVal) {
          orderSlpIdx[b + 1] = orderSlpIdx[b];
          b--;
        }
        orderSlpIdx[b + 1] = key;
      }

      const s2Imp = trialImp[orderIdx[spots - 1]];
      const s3Imp = trialImp[orderIdx[spots]];
      cutoffSamplesImp[s] = 0.5 * (s2Imp + s3Imp);
      secondPlaceSamplesImp[s] = s2Imp;
      thirdPlaceSamplesImp[s] = s3Imp;
      cutoffSamplesSlp[s] = 0.5 * (trialSlp[orderSlpIdx[spots - 1]] + trialSlp[orderSlpIdx[spots]]);

      // Assign exact ranks & advancing credit with proper tie handling (Improved)
      let pos = 0;
      while (pos < n) {
        let end = pos + 1;
        while (end < n && Math.abs(trialImp[orderIdx[end]] - trialImp[orderIdx[pos]]) < 1e-6) {
          end++;
        }
        const tieCount = end - pos;
        const spotsInGroup = Math.max(0, Math.min(end, spots) - pos);
        const advFrac = spotsInGroup / tieCount;
        for (let r = pos; r < end; r++) {
          const teamI = orderIdx[r];
          advanceImp[teamI] += advFrac;
          for (let slotRank = pos; slotRank < end; slotRank++) {
            rankCounts[teamI][slotRank] += 1 / tieCount;
          }
        }
        pos = end;
      }

      // Assign advancing credit (Sleeper baseline)
      let posS = 0;
      while (posS < n) {
        let endS = posS + 1;
        while (endS < n && Math.abs(trialSlp[orderSlpIdx[endS]] - trialSlp[orderSlpIdx[posS]]) < 1e-6) {
          endS++;
        }
        const tieCountS = endS - posS;
        const spotsInGroupS = Math.max(0, Math.min(endS, spots) - posS);
        const advFracS = spotsInGroupS / tieCountS;
        for (let r = posS; r < endS; r++) {
          advanceSlp[orderSlpIdx[r]] += advFracS;
        }
        posS = endS;
      }

      // Track Top-2 Advancing Pair (for spots === 2)
      if (spots === 2) {
        const t0 = orderIdx[0];
        const t1 = orderIdx[1];
        const pKey = t0 < t1 ? `${t0}_${t1}` : `${t1}_${t0}`;
        pairCounts.set(pKey, (pairCounts.get(pKey) || 0) + 1);
      }

      // Pairwise H2H wins & per-team target score needed (2nd-highest among the OTHER 3 teams)
      for (let i = 0; i < n; i++) {
        let oc = 0;
        for (let j = 0; j < n; j++) {
          if (i === j) continue;
          otherBuf[oc++] = trialImp[j];
          if (trialImp[i] > trialImp[j]) h2hWins[i][j] += 1;
          else if (trialImp[i] === trialImp[j]) h2hWins[i][j] += 0.5;
        }
        // Sort otherBuf descending to find the 2nd-highest among the other 3 (index spots - 1)
        for (let a = 1; a < oc; a++) {
          const v = otherBuf[a];
          let b = a - 1;
          while (b >= 0 && otherBuf[b] < v) {
            otherBuf[b + 1] = otherBuf[b];
            b--;
          }
          otherBuf[b + 1] = v;
        }
        targetToAdvanceSum[i] += otherBuf[spots - 1];
      }
    }

    cutoffSamplesImp.sort();
    secondPlaceSamplesImp.sort();
    thirdPlaceSamplesImp.sort();

    const cutMeanImp = cutoffSamplesImp.reduce((a, b) => a + b, 0) / numSims;
    const cutSdImp = Math.sqrt(
      cutoffSamplesImp.reduce((acc, v) => acc + (v - cutMeanImp) ** 2, 0) / numSims
    );
    const secondMeanImp = secondPlaceSamplesImp.reduce((a, b) => a + b, 0) / numSims;
    const thirdMeanImp = thirdPlaceSamplesImp.reduce((a, b) => a + b, 0) / numSims;

    const staticImpSorted = orderedRosters.map((r) => r.improvedTotalProj).sort((a, b) => b - a);
    const staticSlpSorted = orderedRosters.map((r) => r.sleeperTotalProj).sort((a, b) => b - a);
    const staticCutImp = 0.5 * ((staticImpSorted[spots - 1] || 0) + (staticImpSorted[spots] || 0));
    const staticCutSlp = 0.5 * ((staticSlpSorted[spots - 1] || 0) + (staticSlpSorted[spots] || 0));

    // Build 22-bin Cut Line Histogram
    const minCut = cutoffSamplesImp[Math.floor(numSims * 0.005)];
    const maxCut = cutoffSamplesImp[Math.floor(numSims * 0.995)];
    const numBins = 22;
    const binWidth = Math.max(0.25, (maxCut - minCut) / numBins);
    const cutoffHistogram = [];
    for (let b = 0; b < numBins; b++) {
      cutoffHistogram.push({
        binStart: Number((minCut + b * binWidth).toFixed(2)),
        binEnd: Number((minCut + (b + 1) * binWidth).toFixed(2)),
        binMid: Number((minCut + (b + 0.5) * binWidth).toFixed(2)),
        count: 0,
        density: 0
      });
    }
    for (let s = 0; s < numSims; s++) {
      const val = cutoffSamplesImp[s];
      const bIdx = Math.min(numBins - 1, Math.max(0, Math.floor((val - minCut) / binWidth)));
      cutoffHistogram[bIdx].count++;
    }
    for (const bin of cutoffHistogram) {
      bin.density = Number((bin.count / numSims).toFixed(4));
    }

    const teams = orderedRosters.map((r, i) => {
      const samples = teamSamplesImp[i];
      samples.sort();
      const meanSim = scoreSumImp[i] / numSims;
      const sdSim = Math.sqrt(Math.max(0, scoreSqSumImp[i] / numSims - meanSim * meanSim));
      const rawAdvImp = advanceImp[i] / numSims;
      const rawAdvSlp = advanceSlp[i] / numSims;
      const advProbImp = allTeamsDone ? rawAdvImp : Math.min(0.999, Math.max(0.001, rawAdvImp));
      const advProbSlp = allTeamsDone ? rawAdvSlp : Math.min(0.999, Math.max(0.001, rawAdvSlp));

      const h2hByRosterId = {};
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        h2hByRosterId[orderedRosters[j].rosterId] = Number((h2hWins[i][j] / numSims).toFixed(4));
      }

      return {
        rosterId: r.rosterId,
        teamName: r.teamName,
        ownerName: r.ownerName,
        avatarUrl: r.avatarUrl,
        record: `${r.wins}-${r.losses}${r.ties ? `-${r.ties}` : ''}`,
        currentPts: r.currentPts,
        sleeperTotalProj: r.sleeperTotalProj,
        improvedTotalProj: r.improvedTotalProj,
        projDeltaVsSleeper: r.projDeltaVsSleeper,
        vsCutLine: Number((r.improvedTotalProj - cutMeanImp).toFixed(2)),
        targetScoreToAdvance: Number((targetToAdvanceSum[i] / numSims).toFixed(2)),
        playersCompleted: r.playersCompleted,
        playersInProgress: r.playersInProgress,
        playersYetToPlay: r.playersYetToPlay,
        playersOnByeOrOut: r.playersOnByeOrOut,
        pctComplete: r.pctComplete,
        starters: r.starters,
        bench: r.bench,
        simMean: Number(meanSim.toFixed(2)),
        simSd: Number(sdSim.toFixed(2)),
        p10: Number(samples[Math.floor(numSims * 0.10)].toFixed(2)),
        p25: Number(samples[Math.floor(numSims * 0.25)].toFixed(2)),
        p50: Number(samples[Math.floor(numSims * 0.50)].toFixed(2)),
        p75: Number(samples[Math.floor(numSims * 0.75)].toFixed(2)),
        p90: Number(samples[Math.floor(numSims * 0.90)].toFixed(2)),
        advanceProb: Number(advProbImp.toFixed(4)),
        advanceProbSleeper: Number(advProbSlp.toFixed(4)),
        elimProb: Number((1 - advProbImp).toFixed(4)),
        finishProbs: Array.from(rankCounts[i], (c) => Number((c / numSims).toFixed(4))),
        h2hByRosterId
      };
    });

    // Sort leaderboard by improvedTotalProj descending (or currentPts if all done)
    const leaderboard = [...teams]
      .sort((a, b) => (allTeamsDone ? b.currentPts - a.currentPts : b.improvedTotalProj - a.improvedTotalProj) || b.advanceProb - a.advanceProb)
      .map((t, idx) => ({ ...t, rank: idx + 1 }));

    // Build sorted list of all 6 advancing pairs
    const advancingPairs = [];
    for (const [pKey, cnt] of pairCounts.entries()) {
      const [iStr, jStr] = pKey.split('_');
      const tA = teams[Number(iStr)];
      const tB = teams[Number(jStr)];
      advancingPairs.push({
        rosterIds: [tA.rosterId, tB.rosterId],
        teamA: tA.teamName,
        teamB: tB.teamName,
        prob: Number((cnt / numSims).toFixed(4))
      });
    }
    advancingPairs.sort((a, b) => b.prob - a.prob);

    return {
      numSims,
      topK: spots,
      allTeamsDone,
      cutLine: {
        expectedCutImproved: Number(cutMeanImp.toFixed(2)),
        expectedSecondPlace: Number(secondMeanImp.toFixed(2)),
        expectedThirdPlace: Number(thirdMeanImp.toFixed(2)),
        staticCutImproved: Number(staticCutImp.toFixed(2)),
        staticCutSleeper: Number(staticCutSlp.toFixed(2)),
        diffVsSleeper: Number((cutMeanImp - staticCutSlp).toFixed(2)),
        sd: Number(cutSdImp.toFixed(2)),
        p10: Number(cutoffSamplesImp[Math.floor(numSims * 0.10)].toFixed(2)),
        p25: Number(cutoffSamplesImp[Math.floor(numSims * 0.25)].toFixed(2)),
        p50: Number(cutoffSamplesImp[Math.floor(numSims * 0.50)].toFixed(2)),
        p75: Number(cutoffSamplesImp[Math.floor(numSims * 0.75)].toFixed(2)),
        p90: Number(cutoffSamplesImp[Math.floor(numSims * 0.90)].toFixed(2)),
        histogram: cutoffHistogram
      },
      leaderboard,
      advancingPairs
    };
  }

  /**
   * Compact human-readable stat line for Top-3 scorer cards & live feed.
   */
  function formatLiveStatLine(pos, s) {
    if (!s) return '';
    const parts = [];
    const isIdp = ['DL', 'LB', 'DB'].includes(pos);
    if (isIdp) {
      const tkl = Number(s.idp_tkl || ((s.idp_tkl_solo || 0) + (s.idp_tkl_ast || 0)) || 0);
      if (tkl) parts.push(`${tkl} tkl`);
      if (s.idp_sack) parts.push(`${s.idp_sack} sk`);
      if (s.idp_int) parts.push(`${s.idp_int} INT`);
      if (s.idp_pass_def) parts.push(`${s.idp_pass_def} PD`);
      if (s.idp_ff) parts.push(`${s.idp_ff} FF`);
      if (s.idp_fum_rec) parts.push(`${s.idp_fum_rec} FR`);
      if (s.idp_tkl_loss) parts.push(`${s.idp_tkl_loss} TFL`);
      if (s.idp_def_td) parts.push(`${s.idp_def_td} TD`);
      return parts.slice(0, 4).join(' • ');
    }
    if (pos === 'QB') {
      if (s.pass_yd || s.pass_cmp) parts.push(`${Math.round(s.pass_yd || 0)} py`);
      if (s.pass_td) parts.push(`${s.pass_td} pTD`);
      if (s.pass_int) parts.push(`${s.pass_int} INT`);
      if (s.rush_yd) parts.push(`${Math.round(s.rush_yd)} ry`);
      if (s.rush_td) parts.push(`${s.rush_td} rTD`);
      if (s.fum_lost) parts.push(`${s.fum_lost} FL`);
      return parts.slice(0, 4).join(' • ');
    }
    if (s.rush_yd || s.rush_att || s.rush_td) {
      if (s.rush_yd || s.rush_att) parts.push(`${Math.round(s.rush_yd || 0)} ry`);
      if (s.rush_td) parts.push(`${s.rush_td} rTD`);
    }
    if (s.rec || s.rec_yd || s.rec_td) {
      if (s.rec) parts.push(`${s.rec} rec`);
      if (s.rec_yd) parts.push(`${Math.round(s.rec_yd)} yd`);
      if (s.rec_td) parts.push(`${s.rec_td} TD`);
    }
    if (s.pass_td) parts.push(`${s.pass_td} pTD`);
    if (s.fum_lost) parts.push(`${s.fum_lost} FL`);
    return parts.slice(0, 4).join(' • ');
  }

  /**
   * Infer a concise play description when a starter's Sleeper liveStats change between 10s polls.
   */
  function describeLiveStatDelta(pos, prevStats, nextStats, deltaPts) {
    const p = prevStats || {};
    const n = nextStats || {};
    const d = (k) => Number(n[k] || 0) - Number(p[k] || 0);

    const bits = [];
    let playType = deltaPts < 0 ? 'TURNOVER' : 'SCORE';

    if (d('pass_td') > 0) {
      const yds = Math.round(d('pass_yd'));
      bits.push(yds > 0 ? `${yds} yd Pass TD` : `Pass TD`);
      playType = 'TD';
    } else if (d('rush_td') > 0) {
      const yds = Math.round(d('rush_yd'));
      bits.push(yds > 0 ? `${yds} yd Rush TD` : `Rush TD`);
      playType = 'TD';
    } else if (d('rec_td') > 0) {
      const yds = Math.round(d('rec_yd'));
      bits.push(yds > 0 ? `${yds} yd Rec TD` : `Rec TD`);
      playType = 'TD';
    } else if (d('idp_def_td') > 0) {
      bits.push('Defensive TD!');
      playType = 'TD';
    } else {
      if (d('rec') > 0 || d('rec_yd') !== 0) {
        const recD = d('rec');
        const ydD = Math.round(d('rec_yd'));
        if (recD > 0 && ydD !== 0) bits.push(`${recD} rec, ${ydD} yd${Math.abs(ydD) === 1 ? '' : 's'}`);
        else if (recD > 0) bits.push(`${recD} rec`);
        else bits.push(`${ydD >= 0 ? '+' : ''}${ydD} rec yds`);
        playType = 'REC';
      }
      if (d('rush_yd') !== 0 || d('rush_att') > 0) {
        const ydD = Math.round(d('rush_yd'));
        bits.push(`${ydD} yd rush`);
        if (playType === 'SCORE') playType = 'RUSH';
      }
      if (d('pass_yd') !== 0) {
        const ydD = Math.round(d('pass_yd'));
        bits.push(`${ydD} yd pass`);
        if (playType === 'SCORE') playType = 'PASS';
      }
    }

    if (d('pass_2pt') > 0 || d('rush_2pt') > 0 || d('rec_2pt') > 0) {
      bits.push('2-Pt Conv');
      if (playType === 'SCORE') playType = 'TD';
    }
    if (d('pass_int') > 0) { bits.push('Interception'); playType = 'TURNOVER'; }
    if (d('fum_lost') > 0) { bits.push('Fumble Lost'); playType = 'TURNOVER'; }
    if (d('idp_int') > 0) { bits.push('Interception!'); playType = 'INT'; }
    if (d('idp_sack') > 0) { bits.push(d('idp_sack') >= 1 ? 'Sack' : 'Half Sack'); playType = 'SACK'; }
    if (d('idp_ff') > 0) { bits.push('Forced Fumble'); if (playType === 'SCORE') playType = 'INT'; }
    if (d('idp_fum_rec') > 0) { bits.push('Fumble Rec'); if (playType === 'SCORE') playType = 'INT'; }
    if (d('idp_pass_def') > 0) { bits.push('Pass Defended'); if (playType === 'SCORE') playType = 'PD'; }
    const tklD = d('idp_tkl') || (d('idp_tkl_solo') + d('idp_tkl_ast'));
    if (tklD > 0) {
      bits.push(tklD === 1 ? 'Tackle' : `${tklD} Tackles`);
      if (playType === 'SCORE') playType = 'TKL';
    }
    if (d('idp_tkl_loss') > 0 && d('idp_sack') <= 0) bits.push('TFL');
    if (d('idp_qb_hit') > 0 && d('idp_sack') <= 0) bits.push('QB Hit');

    return {
      playType,
      playLabel: bits.length ? bits.join(' • ') : (deltaPts >= 0 ? 'Live Score Update' : 'Stat Correction')
    };
  }

  // Persistent cache for completed ESPN play-by-play game summaries (never needs re-fetching once FINAL)
  const completedEspnSummaryCache = new Map();

  function buildStarterMatchPatterns(starter) {
    const cleanFull = String(starter.fullName || '')
      .replace(/\b(Jr\.?|Sr\.?|II|III|IV|V)\b/gi, '')
      .replace(/\s+/g, ' ')
      .trim();
    const parts = cleanFull.split(' ');
    const first = parts[0] || '';
    const last = parts.slice(1).join(' ') || first;
    const esc = (str) => str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const firstInit = first.charAt(0);
    const firstTwo = first.slice(0, 2);
    // ESPN play-by-play uses "F.LastName", "Fi.LastName", or "First LastName" (in scoringPlays)
    const patterns = [];
    if (firstInit && last) {
      patterns.push(new RegExp(`\\b${esc(firstInit)}\\.\\s*${esc(last)}(?![A-Za-z])`, 'i'));
      if (firstTwo.length === 2) {
        patterns.push(new RegExp(`\\b${esc(firstTwo)}\\.\\s*${esc(last)}(?![A-Za-z])`, 'i'));
      }
      // Handle hyphenated or spaced last names like "A.St. Brown" or "J.Smith-Njigba"
      const lastNoSpace = last.replace(/\s+/g, '\\s*');
      if (lastNoSpace !== esc(last)) {
        patterns.push(new RegExp(`\\b${esc(firstInit)}\\.\\s*${lastNoSpace}(?![A-Za-z])`, 'i'));
      }
      if (first.length >= 2) {
        patterns.push(new RegExp(`\\b${esc(first)}\\s+${esc(last)}(?![A-Za-z])`, 'i'));
      }
    }
    return {
      firstInit: firstInit.toUpperCase(),
      lastName: last,
      patterns
    };
  }

  function matchesStarterInSegment(segment, meta) {
    if (!segment || !meta || !meta.patterns.length) return false;
    for (const rx of meta.patterns) {
      if (rx.test(segment)) return true;
    }
    return false;
  }

  /**
   * Fetch chronological scoring plays across all started/finished NFL games involving the 4 Play-In
   * teams' starters via ESPN's public CORS-enabled scoreboard + game summary play-by-play endpoints.
   * Gives instant backfill when opening the Play-In tracker mid-game or reviewing past weeks!
   */
  async function fetchPlayInRecentScorers(week, rostersData, playInRosterIds = [10, 4, 9, 5], scoringSettings = {}, forceRefresh = false) {
    const idSet = new Set(playInRosterIds.map(Number));
    const ss = scoringSettings || {};
    const wPassYd = ss.pass_yd ?? 0.04;
    const wPassTd = ss.pass_td ?? 4.0;
    const wPassInt = ss.pass_int ?? -2.0;
    const wPass2pt = ss.pass_2pt ?? 2.0;
    const wRushYd = ss.rush_yd ?? 0.1;
    const wRushTd = ss.rush_td ?? 6.0;
    const wRush2pt = ss.rush_2pt ?? 2.0;
    const wRec = ss.rec ?? 0.5;
    const wRecYd = ss.rec_yd ?? 0.1;
    const wRecTd = ss.rec_td ?? 6.0;
    const wRec2pt = ss.rec_2pt ?? 2.0;
    const wFumLost = ss.fum_lost ?? -2.0;
    const wTkl = (ss.idp_tkl ?? 0.5) + (ss.idp_tkl_solo ?? 0);
    const wTklAst = (ss.idp_tkl ?? 0.5) + (ss.idp_tkl_ast ?? 0);
    const wTfl = ss.idp_tkl_loss ?? 0.5;
    const wSack = ss.idp_sack ?? 3.0;
    const wInt = ss.idp_int ?? 4.0;
    const wPd = ss.idp_pass_def ?? 2.5;
    const wFf = ss.idp_ff ?? 3.0;
    const wFr = ss.idp_fum_rec ?? 2.0;
    const wDefTd = ss.idp_def_td ?? 6.0;

    // Collect all starters from the 4 play-in teams that have actually started or finished a game
    const startersByTeam = new Map();
    let hasAnyStartedGame = false;
    for (const r of (rostersData || [])) {
      if (!idSet.has(Number(r.rosterId))) continue;
      for (const p of (r.starters || [])) {
        if (!p || !p.playerId || String(p.playerId) === '0' || !p.team || p.team === 'FA') continue;
        if (p.gameStatus === 'in_game' || p.gameStatus === 'complete') hasAnyStartedGame = true;
        const tm = normalizeTeamCode(p.team);
        if (!startersByTeam.has(tm)) startersByTeam.set(tm, []);
        startersByTeam.get(tm).push({
          rosterId: Number(r.rosterId),
          player: p,
          isIdp: ['DL', 'LB', 'DB'].includes(p.canonicalPos || canonicalPos(p.position)),
          matchMeta: buildStarterMatchPatterns(p)
        });
      }
    }

    if (!hasAnyStartedGame) {
      return { events: [], gamesFetched: 0, liveGamesCount: 0 };
    }

    const sbUrl = `${ESPN_SCOREBOARD_URL}?seasontype=2&week=${Number(week)}`;
    const sbTtl = forceRefresh ? 0 : 8000;
    const board = await fetchJson(sbUrl, {}, sbTtl).catch(() => null);
    if (!board || !Array.isArray(board.events)) {
      return { events: [], gamesFetched: 0, liveGamesCount: 0 };
    }

    // Filter to started/completed games that feature at least one play-in starter
    const targetGames = [];
    let liveGamesCount = 0;
    for (const ev of board.events) {
      const comp = ev.competitions?.[0];
      if (!comp || !Array.isArray(comp.competitors)) continue;
      const state = comp.status?.type?.state || ev.status?.type?.state || 'pre';
      if (state === 'pre') continue;
      const home = comp.competitors.find((c) => c.homeAway === 'home');
      const away = comp.competitors.find((c) => c.homeAway === 'away');
      const homeAbbr = normalizeTeamCode(home?.team?.abbreviation || '');
      const awayAbbr = normalizeTeamCode(away?.team?.abbreviation || '');
      if (!startersByTeam.has(homeAbbr) && !startersByTeam.has(awayAbbr)) continue;
      const isFinal = state === 'post';
      if (!isFinal) liveGamesCount++;
      targetGames.push({
        eventId: String(ev.id),
        homeAbbr,
        awayAbbr,
        isFinal,
        startMs: ev.date ? Date.parse(ev.date) : Date.now()
      });
    }

    if (!targetGames.length) {
      return { events: [], gamesFetched: 0, liveGamesCount: 0 };
    }

    const summaries = await Promise.all(
      targetGames.map(async (g) => {
        if (g.isFinal && completedEspnSummaryCache.has(g.eventId)) {
          return { game: g, summary: completedEspnSummaryCache.get(g.eventId) };
        }
        const sumUrl = `https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event=${g.eventId}`;
        const summary = await fetchJson(sumUrl, {}, g.isFinal ? 3600000 : (forceRefresh ? 0 : 8000)).catch(() => null);
        if (g.isFinal && summary && (summary.drives?.previous?.length || summary.scoringPlays?.length)) {
          completedEspnSummaryCache.set(g.eventId, summary);
        }
        return { game: g, summary };
      })
    );

    const events = [];
    const seenKeys = new Set();

    for (const { game: g, summary } of summaries) {
      if (!summary) continue;
      const drives = [
        ...(summary.drives?.previous || []),
        ...(summary.drives?.current ? [summary.drives.current] : [])
      ];

      let playSeq = 0;
      for (const drive of drives) {
        const driveTeamRaw = drive.team?.abbreviation || '';
        const offTeam = normalizeTeamCode(driveTeamRaw);
        const defTeam = offTeam === g.homeAbbr ? g.awayAbbr : (offTeam === g.awayAbbr ? g.homeAbbr : '');
        const offStarters = startersByTeam.get(offTeam) || [];
        const defStarters = startersByTeam.get(defTeam) || [];
        if (!offStarters.length && !defStarters.length) continue;

        for (const play of (drive.plays || [])) {
          playSeq++;
          const txt = String(play.text || '').trim();
          const typeTxt = String(play.type?.text || '');
          if (!txt) continue;
          if (/NO PLAY|reversed by replay|challenged.*reversed/i.test(txt)) continue;
          if (/^(Timeout|Official Timeout|End Period|End of Half|End of Game|Two-Minute Warning|Penalty|Kickoff|Extra Point|Field Goal|Punt)/i.test(typeTxt)) {
            continue;
          }

          const q = Number(play.period?.number || 1);
          const clk = String(play.clock?.displayValue || '0:00');
          const yds = Number(play.statYardage || 0);
          const isTd = Boolean(play.scoringPlay) && /TOUCHDOWN/i.test(txt) && !/extra point|two-point/i.test(typeTxt);
          const is2ptSuccess = /TWO-POINT CONVERSION/i.test(txt) && /ATTEMPT SUCCEEDS/i.test(txt);
          const isSack = /Sack/i.test(typeTxt) || /\bsacked\b/i.test(txt);
          const isInt = /Interception/i.test(typeTxt) || /\bINTERCEPTED\b/.test(txt);
          const isPassPlay = !isSack && (/Pass/i.test(typeTxt) || /\bpass\b/i.test(txt));
          const isIncomplete = /Incompletion/i.test(typeTxt) || /\bpass incomplete\b/i.test(txt);
          const isRushPlay = !isPassPlay && !isSack && !isInt && (/Rush|Scramble/i.test(typeTxt) || /\b(left|right|up the middle|scrambles|rushes)\b/i.test(txt));
          const isFumble = /\bFUMBLES\b/i.test(txt);

          const tsMs = play.wallclock ? Date.parse(play.wallclock) : (g.startMs + playSeq * 35000);
          const awaySc = play.awayScore ?? 0;
          const homeSc = play.homeScore ?? 0;
          const gameLabel = `${g.awayAbbr} ${awaySc}-${homeSc} ${g.homeAbbr}`;

          // Strip leading formation parentheses like "(Shotgun) " or "(No Huddle, Shotgun) "
          const stripped = txt.replace(/^(\([^)]*\)\s*)+/, '').trim();
          // Extract trailing defender parentheses (tacklers, sackers, pass-defenders)
          const parenMatches = Array.from(stripped.matchAll(/\(([^)]+)\)/g)).map((m) => m[1]);
          const defenderParenText = parenMatches.join('; ');
          const beforeMainParen = stripped.replace(/\([^)]*\)/g, ' ').replace(/\s+/g, ' ').trim();

          const pushEvent = (stObj, ptsDelta, playType, playLabel) => {
            const rounded = Number(ptsDelta.toFixed(2));
            if (Math.abs(rounded) < 0.05) return;
            const key = `${g.eventId}_${play.id || playSeq}_${stObj.rosterId}_${stObj.player.playerId}_${playType}`;
            if (seenKeys.has(key)) return;
            seenKeys.add(key);
            events.push({
              id: key,
              source: 'espn',
              timestampMs: Number.isFinite(tsMs) ? tsMs : Date.now(),
              quarter: q,
              clock: clk,
              gameLabel,
              rosterId: stObj.rosterId,
              playerId: String(stObj.player.playerId),
              fullName: stObj.player.fullName,
              shortName: stObj.player.shortName,
              position: stObj.player.position,
              slot: stObj.player.slot,
              team: stObj.player.team,
              currentPts: stObj.player.currentPts,
              ptsDelta: rounded,
              playType,
              playLabel,
              playText: txt.length > 140 ? txt.slice(0, 137) + '...' : txt
            });
          };

          // 1) OFFENSIVE STARTERS ON `offTeam`
          if (offStarters.length) {
            if (is2ptSuccess) {
              if (/\bpass\b/i.test(stripped)) {
                const passIdx = stripped.search(/\bpass\b/i);
                const passerSeg = stripped.slice(0, passIdx);
                const recSeg = stripped.slice(passIdx);
                for (const st of offStarters) {
                  if (st.isIdp) continue;
                  if (matchesStarterInSegment(passerSeg, st.matchMeta)) {
                    pushEvent(st, wPass2pt, 'TD', '2-Pt Pass Conv');
                  } else if (matchesStarterInSegment(recSeg, st.matchMeta)) {
                    pushEvent(st, wRec2pt, 'TD', '2-Pt Rec Conv');
                  }
                }
              } else {
                for (const st of offStarters) {
                  if (st.isIdp) continue;
                  if (matchesStarterInSegment(beforeMainParen, st.matchMeta)) {
                    pushEvent(st, wRush2pt, 'TD', '2-Pt Rush Conv');
                  }
                }
              }
            } else if (isInt) {
              const passIdx = stripped.search(/\bpass\b/i);
              const passerSeg = passIdx > 0 ? stripped.slice(0, passIdx) : stripped.slice(0, 40);
              for (const st of offStarters) {
                if (st.isIdp) continue;
                if (matchesStarterInSegment(passerSeg, st.matchMeta)) {
                  pushEvent(st, wPassInt, 'TURNOVER', 'Interception');
                }
              }
            } else if (isPassPlay && !isIncomplete) {
              const passIdx = stripped.search(/\bpass\b/i);
              const passerSeg = passIdx > 0 ? stripped.slice(0, passIdx) : '';
              const afterPass = passIdx >= 0 ? stripped.slice(passIdx) : stripped;
              const toMatch = afterPass.match(/\bto\s+(.+?)(?=\s+(?:to|at|for|pushed|ran|out|ob|FUMBLES|,|\()|$)/i);
              const receiverSeg = toMatch ? toMatch[1] : afterPass.replace(/\([^)]*\)/g, '');
              const lostToDef = isFumble && new RegExp(`RECOVERED by\\s+${defTeam}\\b`, 'i').test(txt);

              for (const st of offStarters) {
                if (st.isIdp) continue;
                if (matchesStarterInSegment(passerSeg, st.matchMeta)) {
                  const pts = yds * wPassYd + (isTd ? wPassTd : 0);
                  pushEvent(st, pts, isTd ? 'TD' : 'PASS', isTd ? `${yds} yd Pass TD` : `${yds} yd Pass`);
                } else if (matchesStarterInSegment(receiverSeg, st.matchMeta)) {
                  const pts = wRec + yds * wRecYd + (isTd ? wRecTd : 0) + (lostToDef ? wFumLost : 0);
                  const lbl = isTd
                    ? `${yds} yd Rec TD`
                    : (lostToDef ? `${yds} yd Rec + Fum Lost` : `${yds} yd Rec`);
                  pushEvent(st, pts, isTd ? 'TD' : (lostToDef ? 'TURNOVER' : 'REC'), lbl);
                }
              }
            } else if (isRushPlay) {
              const rusherSeg = beforeMainParen.split(/\b(?:left|right|up the middle|scrambles|kneels|rushes|for|to)\b/i)[0] || beforeMainParen.slice(0, 45);
              const lostToDef = isFumble && new RegExp(`RECOVERED by\\s+${defTeam}\\b`, 'i').test(txt);
              for (const st of offStarters) {
                if (st.isIdp) continue;
                if (matchesStarterInSegment(rusherSeg, st.matchMeta)) {
                  const pts = yds * wRushYd + (isTd ? wRushTd : 0) + (lostToDef ? wFumLost : 0);
                  const lbl = isTd
                    ? `${yds} yd Rush TD`
                    : (lostToDef ? `${yds} yd Rush + Fum Lost` : `${yds} yd Rush`);
                  pushEvent(st, pts, isTd ? 'TD' : (lostToDef ? 'TURNOVER' : 'RUSH'), lbl);
                }
              }
            } else if (isSack && isFumble) {
              const lostToDef = new RegExp(`RECOVERED by\\s+${defTeam}\\b`, 'i').test(txt);
              if (lostToDef) {
                const qbSeg = beforeMainParen.split(/\bsacked\b/i)[0] || '';
                for (const st of offStarters) {
                  if (st.isIdp) continue;
                  if (matchesStarterInSegment(qbSeg, st.matchMeta)) {
                    pushEvent(st, wFumLost, 'TURNOVER', 'Sack Fumble Lost');
                  }
                }
              }
            }
          }

          // 2) DEFENSIVE (IDP) STARTERS ON `defTeam`
          if (defStarters.length) {
            for (const st of defStarters) {
              if (!st.isIdp) continue;
              let pts = 0;
              const tags = [];
              let pType = 'TKL';

              if (isInt) {
                const intMatch = txt.match(/INTERCEPTED by\s+([^.(]+)/i);
                if (intMatch && matchesStarterInSegment(intMatch[1], st.matchMeta)) {
                  pts += wInt;
                  tags.push('INT');
                  pType = 'INT';
                  if (isTd) { pts += wDefTd; tags.push('Pick-6 TD!'); pType = 'TD'; }
                }
              } else if (isSack) {
                if (matchesStarterInSegment(defenderParenText, st.matchMeta)) {
                  const isSplit = /split by|;|and/i.test(defenderParenText);
                  pts += (isSplit ? 0.5 * wSack + wTklAst : wSack + wTkl);
                  tags.push(isSplit ? 'Half Sack' : `Sack (${yds} yds)`);
                  pType = 'SACK';
                }
              } else if (isPassPlay && isIncomplete) {
                if (matchesStarterInSegment(defenderParenText, st.matchMeta)) {
                  pts += wPd;
                  tags.push('Pass Defended');
                  pType = 'PD';
                }
              } else if ((isPassPlay && !isIncomplete) || isRushPlay) {
                if (matchesStarterInSegment(defenderParenText, st.matchMeta)) {
                  const isAssist = /;|,/.test(defenderParenText);
                  pts += isAssist ? wTklAst : wTkl;
                  if (isRushPlay && yds < 0) {
                    pts += wTfl;
                    tags.push(`TFL (${yds} yds)`);
                  } else {
                    tags.push(isAssist ? 'Ast Tackle' : 'Tackle');
                  }
                }
              }

              if (isFumble) {
                const ffMatch = txt.match(/FUMBLES\s*\(([^)]+)\)/i);
                if (ffMatch && matchesStarterInSegment(ffMatch[1], st.matchMeta)) {
                  pts += wFf;
                  tags.push('Forced Fumble');
                  pType = 'INT';
                }
                const frMatch = txt.match(/RECOVERED by\s+[A-Z]{2,3}-([^.,(\s]+(?:\s+[^.,(\s]+)?)/i);
                if (frMatch && matchesStarterInSegment(frMatch[1], st.matchMeta)) {
                  pts += wFr;
                  tags.push('Fumble Rec');
                  pType = 'INT';
                  if (isTd) { pts += wDefTd; tags.push('Fum Ret TD!'); pType = 'TD'; }
                }
              }

              if (pts >= 0.05) {
                pushEvent(st, pts, pType, tags.join(' + '));
              }
            }
          }
        }
      }
    }

    events.sort((a, b) => b.timestampMs - a.timestampMs);
    return {
      events,
      gamesFetched: targetGames.length,
      liveGamesCount
    };
  }

  /**
   * SIMULATION-BASED MATCHUP & MEDIAN LINEUP OPTIMIZER
   *
   * Given a target `rosterId`:
   * 1. Pre-simulates 10,000 Common-Random-Number (CRN) correlated outcomes across ALL candidate players
   *    on `rosterId` (both starters and bench) AND all starters on the other 9 teams in the league
   *    using the exact Block-Cholesky Pairwise Correlation Matrix!
   * 2. Generates legal candidate lineups (varying competitive QB/SFLEX, RB/WR/TE/FLEX, and IDP choices).
   * 3. Evaluates every candidate lineup on the exact same 10,000 simulated slates against:
   *      - The H2H Opponent's correlated simulated score
   *      - The 9 other teams' simulated scores for the Top-5 League Median cutoff
   * 4. Also evaluates any custom "Pick K of N" subset decision (e.g., "Which 2 of these 3 players is best
   *    when 2 play on the same team?")!
   */
  function runSimulationLineupOptimizer(stateData, targetRosterId = 3, options = {}) {
    const startMs = Date.now();
    const opts = typeof options === 'number' ? { numSims: options, objective: arguments[3] } : (options || {});
    const numSims = opts.numSims || 8000;
    const objective = opts.objective || 'min_variance_floor';

    // All 8 Floor & Variance Minimization Options (Individually toggleable, all enabled by default)
    const optFlags = {
      useTargetFloorSurvival: opts.useTargetFloorSurvival !== undefined ? Boolean(opts.useTargetFloorSurvival) : true,
      useFloorVariancePenalty: opts.useFloorVariancePenalty !== undefined ? Boolean(opts.useFloorVariancePenalty) : true,
      useAntiStackDiversification: opts.useAntiStackDiversification !== undefined ? Boolean(opts.useAntiStackDiversification) : true,
      useComponentVariance: opts.useComponentVariance !== undefined ? Boolean(opts.useComponentVariance) : true,
      useRollingEmpiricalFloor: opts.useRollingEmpiricalFloor !== undefined ? Boolean(opts.useRollingEmpiricalFloor) : true,
      useIdpFloorOpt: opts.useIdpFloorOpt !== undefined ? Boolean(opts.useIdpFloorOpt) : true,
      useConvictionFilter: opts.useConvictionFilter !== undefined ? Boolean(opts.useConvictionFilter) : true,
      useAdaptivePosture: opts.useAdaptivePosture !== undefined ? Boolean(opts.useAdaptivePosture) : true
    };

    const playoffContext = opts.playoffContext || null;
    const isPlayoffMode = Boolean(playoffContext);

    const rostersData = (stateData.rostersData || []).map((r) => {
      if (isPlayoffMode && playoffContext.oppActiveRosterOverride && Number(r.rosterId) === Number(playoffContext.oppRosterId)) {
        return playoffContext.oppActiveRosterOverride;
      }
      if (isPlayoffMode && playoffContext.myActiveRosterOverride && Number(r.rosterId) === Number(targetRosterId)) {
        return playoffContext.myActiveRosterOverride;
      }
      return r;
    });
    const targetTeamIdx = rostersData.findIndex((r) => r.rosterId === Number(targetRosterId));
    if (targetTeamIdx < 0) return null;

    const targetRoster = rostersData[targetTeamIdx];
    const oppRoster = isPlayoffMode
      ? (rostersData.find((r) => Number(r.rosterId) === Number(playoffContext.oppRosterId)) || null)
      : (rostersData.find((r) => r.matchupId === targetRoster.matchupId && r.rosterId !== targetRoster.rosterId) || null);
    const slots = stateData.league.starterSlots || [];

    const adjustPlayerForOptions = (rawP) => {
      if (!rawP || rawP.playerId === '0') return rawP;
      const p = { ...rawP };
      const rawBaseProj = p.rawStaticImprovedProj !== undefined ? p.rawStaticImprovedProj : p.improvedProj;
      p.rawStaticImprovedProj = rawBaseProj;

      let effRemSd = optFlags.useComponentVariance
        ? (p.componentRemSdImproved !== undefined ? p.componentRemSdImproved : p.remSdImproved)
        : (p.baseRemSdImproved !== undefined ? p.baseRemSdImproved : p.remSdImproved);
      const effSkew = optFlags.useComponentVariance
        ? (p.componentSkewness !== undefined ? p.componentSkewness : p.skewness)
        : (p.baseSkewness !== undefined ? p.baseSkewness : p.skewness);

      let empFloorBonus = 0;
      const remFrac = p.factors?.linearRemFrac ?? (p.remMeanImproved > 0 ? 1.0 : 0);
      if (optFlags.useRollingEmpiricalFloor && p.empiricalProfile && p.empiricalProfile.empGames >= 2 && remFrac > 0) {
        const ep = p.empiricalProfile;
        // Calibrate player volatility using empirical floor-to-mean consistency ratio (without distorting current-week Vegas mean projection)
        const empConsistencyMult = Math.max(0.84, Math.min(1.16, 1.0 - 0.45 * ((ep.empFloorRatio || 0.68) - 0.68)));
        effRemSd = effRemSd * empConsistencyMult;
        if (ep.hotStreakLast2) {
          empFloorBonus = 0.28 * remFrac;
        }
      }

      p.empiricalAdjPts = Number(empFloorBonus.toFixed(2));
      p.improvedProj = Number(rawBaseProj.toFixed(2));
      p.remMeanImproved = Number(Math.max(0, p.improvedProj - p.currentPts).toFixed(3));
      p.remSdImproved = Number(effRemSd.toFixed(3));
      p.skewness = Number(effSkew.toFixed(3));

      const volRatio = p.volumeFloorRatio ?? 0.58;
      const volBonus = optFlags.useComponentVariance ? 0.16 * (volRatio - 0.58) * p.remMeanImproved : 0;
      // Excess volatility relative to baseline positional SD (penalizes TD/sack-dependent volatility without penalizing higher mean projections!)
      const excessPlayerSd = Math.max(0, p.remSdImproved - (p.baseRemSdImproved || p.remSdImproved));
      const savedPlayerSd = Math.max(0, (p.baseRemSdImproved || p.remSdImproved) - p.remSdImproved);
      p.p20Floor = Number(Math.max(p.currentPts, p.improvedProj - 0.8416 * p.remSdImproved + volBonus + empFloorBonus).toFixed(2));
      p.floor = Number(Math.max(p.currentPts, p.improvedProj - 1.2816 * p.remSdImproved + 0.5 * volBonus + 0.5 * empFloorBonus).toFixed(2));
      p.ceiling = Number((p.improvedProj + 1.2816 * p.remSdImproved).toFixed(2));

      p.riskAdjustedScore = Number(
        (
          p.improvedProj +
          (optFlags.useFloorVariancePenalty ? 0.15 * savedPlayerSd - 0.18 * excessPlayerSd + 0.20 * volBonus + empFloorBonus : 0)
        ).toFixed(3)
      );
      return p;
    };

    const rawStartersAdjusted = (targetRoster.rawStarters || targetRoster.starters || []).map(adjustPlayerForOptions);
    const rawBenchAdjusted = (targetRoster.rawBench || targetRoster.bench || []).map(adjustPlayerForOptions);

    // Gather all unique players on targetRoster (starters + bench) with positive projection or completed points
    const allRosterPlayersMap = new Map();
    for (const p of [...rawStartersAdjusted, ...rawBenchAdjusted]) {
      if (p && p.playerId !== '0' && (p.improvedProj > 0.2 || p.currentPts > 0)) {
        allRosterPlayersMap.set(p.playerId, p);
      }
    }
    const rosterPool = Array.from(allRosterPlayersMap.values());

    // Build global set of active players across ALL 10 teams + targetRoster's bench candidates for CRN Cholesky simulation
    const simPlayersById = new Map();
    const gameBuckets = new Map();

    const registerSimPlayer = (p) => {
      if (!p || p.playerId === '0') return;
      if (p.remMeanImproved > 0.001 || p.remSdImproved > 0.001) {
        if (!simPlayersById.has(p.playerId)) {
          simPlayersById.set(p.playerId, p);
          const gKey = p.gameId || `solo_${p.playerId}`;
          if (!gameBuckets.has(gKey)) gameBuckets.set(gKey, []);
          gameBuckets.get(gKey).push(p);
        }
      }
    };

    for (const p of rosterPool) registerSimPlayer(p);
    for (const r of rostersData) {
      for (const p of r.starters) registerSimPlayer(p);
    }

    const gameBlocks = [];
    const playerSimSlot = new Map();
    let totalActiveSimPlayers = 0;

    for (const [, bucket] of gameBuckets.entries()) {
      const m = bucket.length;
      const corr = Array.from({ length: m }, () => new Float64Array(m));
      for (let i = 0; i < m; i++) {
        corr[i][i] = 1.0;
        for (let j = i + 1; j < m; j++) {
          const c = computePairwisePlayerCorrelation(bucket[i], bucket[j]);
          corr[i][j] = c;
          corr[j][i] = c;
        }
      }
      const L = computeCholeskyFactor(corr);
      const globalIndices = new Int32Array(m);
      for (let i = 0; i < m; i++) {
        const gIdx = totalActiveSimPlayers++;
        globalIndices[i] = gIdx;
        playerSimSlot.set(bucket[i].playerId, gIdx);
      }
      gameBlocks.push({ m, L, players: bucket, globalIndices });
    }

    // Generate 10,000 CRN realizations for every player (both Correlated Cholesky and Independent Uncorrelated)
    // plus a macro Team Offensive Environment Shock per NFL team to capture implicit same-team concentration volatility!
    const rng = new FastRNG(20261031);
    const rngIndep = new FastRNG(987654321);
    const playerTotalMatrix = Array.from({ length: totalActiveSimPlayers }, () => new Float32Array(numSims));
    const playerIndepMatrix = Array.from({ length: totalActiveSimPlayers }, () => new Float32Array(numSims));
    const teamMacroShockByTeam = new Map();
    const epsBuf = new Float64Array(40);

    for (let b = 0; b < gameBlocks.length; b++) {
      for (const pl of gameBlocks[b].players) {
        if (pl.team && pl.team !== 'FA' && !teamMacroShockByTeam.has(pl.team)) {
          teamMacroShockByTeam.set(pl.team, new Float32Array(numSims));
        }
      }
    }

    for (let s = 0; s < numSims; s++) {
      for (let b = 0; b < gameBlocks.length; b++) {
        const blk = gameBlocks[b];
        const m = blk.m;
        const L = blk.L;
        for (let i = 0; i < m; i++) epsBuf[i] = rng.nextGaussian();

        // Record macro team environment shock for teams in this game block
        const gameEnvShock = epsBuf[0];
        const secondShock = m > 1 ? epsBuf[1] : epsBuf[0];
        const primaryTeam = blk.players[0]?.team;
        const seenTeamsInBlk = new Set();
        for (let i = 0; i < m; i++) {
          const tm = blk.players[i].team;
          if (tm && tm !== 'FA' && !seenTeamsInBlk.has(tm)) {
            seenTeamsInBlk.add(tm);
            const tVec = teamMacroShockByTeam.get(tm);
            if (tVec) {
              tVec[s] = tm === primaryTeam ? gameEnvShock : (0.55 * gameEnvShock + 0.835 * secondShock);
            }
          }
        }

        for (let i = 0; i < m; i++) {
          let zCorr = 0;
          const rowL = L[i];
          for (let j = 0; j <= i; j++) zCorr += rowL[j] * epsBuf[j];
          const pl = blk.players[i];
          const gIdx = blk.globalIndices[i];
          const remCorr = sampleSkewedRemaining(zCorr, pl.remMeanImproved, pl.remSdImproved, pl.skewness);
          playerTotalMatrix[gIdx][s] = pl.currentPts + remCorr;

          const zIndep = rngIndep.nextGaussian();
          const remIndep = sampleSkewedRemaining(zIndep, pl.remMeanImproved, pl.remSdImproved, pl.skewness);
          playerIndepMatrix[gIdx][s] = pl.currentPts + remIndep;
        }
      }
    }

    // Moment-match each player's CRN simulation vector so sample mean === exact pl.improvedProj
    // (eliminates finite-sample mean drift while preserving 100% of pairwise Cholesky correlations and skewness)
    for (let b = 0; b < gameBlocks.length; b++) {
      const blk = gameBlocks[b];
      for (let i = 0; i < blk.m; i++) {
        const pl = blk.players[i];
        const gIdx = blk.globalIndices[i];
        const vec = playerTotalMatrix[gIdx];
        const vecInd = playerIndepMatrix[gIdx];
        let sumV = 0;
        let sumInd = 0;
        for (let s = 0; s < numSims; s++) {
          sumV += vec[s];
          sumInd += vecInd[s];
        }
        const shift = pl.improvedProj - sumV / numSims;
        const shiftInd = pl.improvedProj - sumInd / numSims;
        for (let s = 0; s < numSims; s++) {
          vec[s] = Math.max(pl.currentPts, vec[s] + shift);
          vecInd[s] = Math.max(pl.currentPts, vecInd[s] + shiftInd);
        }
      }
    }

    // Compute the 9 other teams' total scores in each trial s, and determine:
    //  - Opponent's score in trial s: oppTrialScores[s]
    //  - The 5th-highest score among the OTHER 9 teams in trial s: fifthOtherScore[s]
    const otherTeamsIndices = [];
    let oppOtherIdx = -1;
    for (let i = 0; i < rostersData.length; i++) {
      if (i === targetTeamIdx) continue;
      if (oppRoster && rostersData[i].rosterId === oppRoster.rosterId) {
        oppOtherIdx = otherTeamsIndices.length;
      }
      otherTeamsIndices.push(i);
    }

    const otherTeamsSimData = otherTeamsIndices.map((rIdx) => {
      const r = rostersData[rIdx];
      let lockedPts = 0;
      const activeSimIds = [];
      for (const p of r.starters) {
        const sIdx = playerSimSlot.get(p.playerId);
        if (sIdx !== undefined) {
          activeSimIds.push(sIdx);
        } else {
          lockedPts += p.currentPts;
        }
      }
      return { lockedPts, activeSimIds: new Int32Array(activeSimIds) };
    });

    const oppTrialScores = new Float32Array(numSims);
    const fifthOtherScore = new Float32Array(numSims);
    const nineBuf = new Float32Array(otherTeamsSimData.length);

    for (let s = 0; s < numSims; s++) {
      for (let k = 0; k < otherTeamsSimData.length; k++) {
        const ot = otherTeamsSimData[k];
        let tot = ot.lockedPts;
        const ids = ot.activeSimIds;
        for (let j = 0; j < ids.length; j++) {
          tot += playerTotalMatrix[ids[j]][s];
        }
        nineBuf[k] = tot;
        if (k === oppOtherIdx) oppTrialScores[s] = tot;
      }
      nineBuf.sort();
      fifthOtherScore[s] = nineBuf[Math.max(0, nineBuf.length - 5)];
    }

    // In 2-Week Playoff Mode (Weeks 14+15 or 16+17, NO Medians):
    // Simulate the OTHER leg's correlated H2H margin (`otherOpp[s] - otherMy[s]`, or exact locked final diff
    // if the other leg is already complete) and fold it into `oppTrialScores[s]` so `A_active > oppTrialScores[s]`
    // is MATHEMATICALLY IDENTICAL to winning the 2-week combined series!
    let otherLegMyMean = 0;
    let otherLegOppMean = 0;
    let otherLegMyActual = 0;
    let otherLegOppActual = 0;
    let otherLegDiffVar = 0;
    let activeOppRawMean = 0;
    const otherLegDiffTrials = isPlayoffMode ? new Float32Array(numSims) : null;

    if (isPlayoffMode) {
      const oMy = playoffContext.otherLegMyRoster;
      const oOpp = playoffContext.otherLegOppRoster;
      otherLegMyMean = Number((oMy?.improvedTotalProj || oMy?.currentPts || 0).toFixed(2));
      otherLegOppMean = Number((oOpp?.improvedTotalProj || oOpp?.currentPts || 0).toFixed(2));
      otherLegMyActual = Number((oMy?.currentPts || 0).toFixed(2));
      otherLegOppActual = Number((oOpp?.currentPts || 0).toFixed(2));

      // Draw `numSims` correlated trials for the other leg using the exact Block-Cholesky game model
      const oRng = new FastRNG(20269901 + (playoffContext.otherLegWeek || 15) * 131 + Number(targetRosterId));
      const oPlayersMap = new Map();
      const oBuckets = new Map();
      for (const r of [oMy, oOpp]) {
        for (const p of (r?.starters || [])) {
          if (p && p.playerId !== '0' && (p.remMeanImproved > 0.001 || p.remSdImproved > 0.001)) {
            if (!oPlayersMap.has(p.playerId)) {
              oPlayersMap.set(p.playerId, p);
              const gk = p.gameId || `osolo_${p.playerId}`;
              if (!oBuckets.has(gk)) oBuckets.set(gk, []);
              oBuckets.get(gk).push(p);
            }
          }
        }
      }
      const oBlocks = [];
      const oSlotMap = new Map();
      let oTotal = 0;
      for (const [, bucket] of oBuckets.entries()) {
        const m = bucket.length;
        const corr = Array.from({ length: m }, () => new Float64Array(m));
        for (let i = 0; i < m; i++) {
          corr[i][i] = 1.0;
          for (let j = i + 1; j < m; j++) {
            const c = computePairwisePlayerCorrelation(bucket[i], bucket[j]);
            corr[i][j] = c;
            corr[j][i] = c;
          }
        }
        const L = computeCholeskyFactor(corr);
        const gIds = new Int32Array(m);
        for (let i = 0; i < m; i++) {
          const gIdx = oTotal++;
          gIds[i] = gIdx;
          oSlotMap.set(bucket[i].playerId, gIdx);
        }
        oBlocks.push({ m, L, players: bucket, gIds });
      }
      const oMyIds = [];
      const oOppIds = [];
      for (const p of (oMy?.starters || [])) if (p && oSlotMap.has(p.playerId)) oMyIds.push(oSlotMap.get(p.playerId));
      for (const p of (oOpp?.starters || [])) if (p && oSlotMap.has(p.playerId)) oOppIds.push(oSlotMap.get(p.playerId));

      const oMaxM = Math.max(1, ...oBlocks.map((b) => b.m));
      const oZ = new Float64Array(oMaxM);
      const oRem = new Float64Array(oTotal);
      let dSum = 0, dSq = 0;
      for (let s = 0; s < numSims; s++) {
        for (let b = 0; b < oBlocks.length; b++) {
          const blk = oBlocks[b];
          for (let i = 0; i < blk.m; i++) oZ[i] = oRng.nextGaussian();
          for (let i = 0; i < blk.m; i++) {
            let x = 0;
            const row = blk.L[i];
            for (let j = 0; j <= i; j++) x += row[j] * oZ[j];
            const pl = blk.players[i];
            oRem[blk.gIds[i]] = Math.max(0, sampleSkewedRemaining(x, pl.remMeanImproved, pl.remSdImproved, pl.skewness));
          }
        }
        let mTot = otherLegMyActual;
        let oTot = otherLegOppActual;
        for (let k = 0; k < oMyIds.length; k++) mTot += oRem[oMyIds[k]];
        for (let k = 0; k < oOppIds.length; k++) oTot += oRem[oOppIds[k]];
        const netOppNeeded = oTot - mTot; // positive => we trail in other leg, need MORE pts in active leg
        otherLegDiffTrials[s] = netOppNeeded;
        dSum += netOppNeeded;
        dSq += netOppNeeded * netOppNeeded;
      }
      const dMean = dSum / numSims;
      otherLegDiffVar = Math.max(0, dSq / numSims - dMean * dMean);

      let rawOppSum = 0;
      for (let s = 0; s < numSims; s++) {
        rawOppSum += oppTrialScores[s];
        oppTrialScores[s] = oppTrialScores[s] + otherLegDiffTrials[s];
      }
      activeOppRawMean = rawOppSum / numSims;
    }

    // Precompute opponent & median cutoff mean/variance for exact correlated Rao-Blackwell variance reduction
    let oppSum = 0, oppSqSum = 0, medSum = 0, medSqSum = 0;
    for (let s = 0; s < numSims; s++) {
      const o = oppTrialScores[s];
      const m = fifthOtherScore[s];
      oppSum += o;
      oppSqSum += o * o;
      medSum += m;
      medSqSum += m * m;
    }
    const oppMeanExact = oppSum / numSims;
    const oppVarExact = Math.max(9.0, oppSqSum / numSims - oppMeanExact * oppMeanExact);
    const medMeanExact = medSum / numSims;
    const medVarExact = Math.max(9.0, medSqSum / numSims - medMeanExact * medMeanExact);

    function normalCdf(z) {
      const t = 1 / (1 + 0.2316419 * Math.abs(z));
      const d = 0.3989422804014327 * Math.exp(-0.5 * z * z);
      const p = d * t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + 1.330274429 * t))));
      return z >= 0 ? 1 - p : p;
    }

    // Build smooth Gaussian-kernel probability density across fixed score grid [90 .. 240]
    const DIST_MIN = 90;
    const DIST_MAX = 240;
    const DIST_BINS = 42;
    const DIST_STEP = (DIST_MAX - DIST_MIN) / (DIST_BINS - 1);
    const distGridX = Array.from({ length: DIST_BINS }, (_, i) => Number((DIST_MIN + i * DIST_STEP).toFixed(1)));

    function computeKernelDensity(sortedSamples) {
      const n = sortedSamples.length;
      if (n === 0) return distGridX.map(() => 0);
      // Subsample 500 quantile points from sortedSamples for ultra-fast, noise-free Gaussian KDE
      const kPts = 250;
      const bandwidth = 5.2;
      const invBw = 1 / bandwidth;
      const normConst = 1 / (kPts * bandwidth * 2.50662827463);
      const density = new Array(DIST_BINS).fill(0);
      for (let q = 0; q < kPts; q++) {
        const val = sortedSamples[Math.floor(((q + 0.5) / kPts) * n)];
        for (let b = 0; b < DIST_BINS; b++) {
          const z = (distGridX[b] - val) * invBw;
          if (Math.abs(z) < 3.6) {
            density[b] += Math.exp(-0.5 * z * z);
          }
        }
      }
      return density.map((v) => Number((v * normConst).toFixed(5)));
    }

    const oppSortedSamples = new Float32Array(oppTrialScores);
    oppSortedSamples.sort();
    const oppDensityCurve = computeKernelDensity(oppSortedSamples);

    // Helper to evaluate ANY 14-player lineup array in ~0.3ms using precomputed CRN matrices,
    // exact pairwise Cholesky correlations, and implicit Same-Team Offensive Concentration Volatility!
    function evaluateCandidateLineup(lineupPlayers, includeDistribution = false) {
      let lockedSum = 0;
      let pureVegasPts = 0;
      let expectedPts = 0;
      let sleeperPts = 0;
      let indepVar = 0;
      let pairCovVar = 0;
      let oppCov = 0;
      const simIds = [];
      const activePlayers = [];
      const byTeamMap = new Map();

      for (const p of lineupPlayers) {
        if (!p || p.playerId === '0') continue;
        pureVegasPts += Number(p.sportsbookProj ?? p.vegasMarketProj ?? p.improvedProj ?? 0);
        expectedPts += p.improvedProj;
        sleeperPts += p.sleeperProj;
        const sd = p.remSdImproved || 0;
        indepVar += sd * sd;
        activePlayers.push(p);
        if (p.team && p.team !== 'FA' && !['DL', 'LB', 'DB'].includes(p.canonicalPos)) {
          if (!byTeamMap.has(p.team)) byTeamMap.set(p.team, []);
          byTeamMap.get(p.team).push(p);
        }
        const sIdx = playerSimSlot.get(p.playerId);
        if (sIdx !== undefined) {
          simIds.push(sIdx);
        } else {
          lockedSum += p.currentPts;
        }
      }

      // 1. Pairwise Cholesky correlations within the lineup & counter-correlations with opponent
      for (let i = 0; i < activePlayers.length; i++) {
        const pA = activePlayers[i];
        const sdA = pA.remSdImproved || 0;
        if (sdA <= 0) continue;
        for (let j = i + 1; j < activePlayers.length; j++) {
          const pB = activePlayers[j];
          const sdB = pB.remSdImproved || 0;
          if (sdB <= 0) continue;
          const rho = computePairwisePlayerCorrelation(pA, pB);
          if (rho !== 0) pairCovVar += 2 * rho * sdA * sdB;
        }
        if (oppRoster) {
          for (const oppP of oppRoster.starters) {
            if (!oppP || oppP.playerId === '0') continue;
            const sdOpp = oppP.remSdImproved || 0;
            if (sdOpp <= 0) continue;
            const rhoOpp = computePairwisePlayerCorrelation(pA, oppP);
            if (rhoOpp !== 0) oppCov += rhoOpp * sdA * sdOpp;
          }
        }
      }

      // 2. Implicit Same-Team Offensive Concentration Volatility:
      // Starting 2+ offensive players from the same NFL team concentrates your lineup's exposure
      // on that single NFL offense's macro scoring outcome (boom/shutout tail risk).
      const sameTeamGroups = [];
      const teamConcShocks = [];
      let totalTeamConcVar = 0;

      for (const [teamCode, tPlayers] of byTeamMap.entries()) {
        if (tPlayers.length < 2) continue;
        const k = tPlayers.length;
        const hasQb = tPlayers.some((p) => p.canonicalPos === 'QB');
        const hasRb = tPlayers.some((p) => p.canonicalPos === 'RB');
        const hasPassCatcher = tPlayers.some((p) => p.canonicalPos === 'WR' || p.canonicalPos === 'TE');

        let groupPairCov = 0;
        const pairDetails = [];
        for (let i = 0; i < k; i++) {
          for (let j = i + 1; j < k; j++) {
            const c = computePairwisePlayerCorrelation(tPlayers[i], tPlayers[j]);
            const cov = 2 * c * (tPlayers[i].remSdImproved || 0) * (tPlayers[j].remSdImproved || 0);
            groupPairCov += cov;
            pairDetails.push({
              pair: `${tPlayers[i].shortName} (${tPlayers[i].canonicalPos}) + ${tPlayers[j].shortName} (${tPlayers[j].canonicalPos})`,
              corr: c,
              covPts2: Number(cov.toFixed(2))
            });
          }
        }

        // Macro team-environment concentration shock (higher when 2 or 3 starters ride the same NFL team's offensive total)
        const sumSd = tPlayers.reduce((s, p) => s + (p.remSdImproved || 0), 0);
        const concScale = hasQb ? 0.045 * (k - 1) : 0.035 * (k - 1);
        const macroConcSd = sumSd * concScale;
        const macroConcVar = macroConcSd * macroConcSd;
        totalTeamConcVar += macroConcVar;

        const tShockVec = teamMacroShockByTeam.get(teamCode);
        if (tShockVec && macroConcSd > 0.01) {
          teamConcShocks.push({ vec: tShockVec, scale: macroConcSd });
        }

        const groupIndepVar = tPlayers.reduce((s, p) => s + Math.pow(p.remSdImproved || 0, 2), 0);
        const groupTotalVar = Math.max(2.0, groupIndepVar + groupPairCov + macroConcVar);
        const groupIndepSd = Math.sqrt(groupIndepVar);
        const groupTotalSd = Math.sqrt(groupTotalVar);

        let archetype = 'Same-Team Skill Pair';
        if (k >= 3) {
          archetype = `Heavy ${teamCode} Concentration (${k} Starters — High Boom/Bust Tail Risk)`;
        } else if (hasQb && hasPassCatcher) {
          archetype = `${teamCode} QB + Pass-Catcher Stack (Widens Ceiling & Volatility)`;
        } else if (hasQb && hasRb) {
          archetype = `${teamCode} QB + RB Offense Concentration`;
        } else if (hasRb && hasPassCatcher) {
          archetype = `${teamCode} RB + Pass-Catcher (Red-Zone TD Split vs Shared Team Risk)`;
        }

        sameTeamGroups.push({
          team: teamCode,
          count: k,
          archetype,
          teamImpliedPts: tPlayers[0]?.teamImpliedPts || 22.5,
          vegasTotal: tPlayers[0]?.vegasTotal || 45.0,
          opponent: tPlayers[0]?.opponent || '',
          combinedVegasPts: Number(tPlayers.reduce((s, p) => s + Number(p.sportsbookProj ?? p.improvedProj ?? 0), 0).toFixed(2)),
          combinedProj: Number(tPlayers.reduce((s, p) => s + (p.improvedProj || 0), 0).toFixed(2)),
          indepSd: Number(groupIndepSd.toFixed(2)),
          corrSd: Number(groupTotalSd.toFixed(2)),
          sdShiftPts: Number((groupTotalSd - groupIndepSd).toFixed(2)),
          pairCovPts2: Number(groupPairCov.toFixed(2)),
          macroConcVarPts2: Number(macroConcVar.toFixed(2)),
          netVarShiftPts2: Number((groupPairCov + macroConcVar).toFixed(2)),
          pairDetails,
          players: tPlayers.map((p) => ({
            playerId: p.playerId,
            shortName: p.shortName,
            fullName: p.fullName,
            position: p.position,
            canonicalPos: p.canonicalPos,
            slot: p.slot,
            improvedProj: p.improvedProj,
            sportsbookProj: p.sportsbookProj
          }))
        });
      }

      const exactVar = Math.max(4.0, indepVar + pairCovVar + totalTeamConcVar);
      const indepSd = Math.sqrt(Math.max(1.0, indepVar));

      const activeIds = new Int32Array(simIds);
      const targetWinScore = isPlayoffMode
        ? Number(oppMeanExact.toFixed(2))
        : Number(Math.max(medMeanExact, 0.58 * medMeanExact + 0.42 * oppMeanExact).toFixed(2));
      let h2hWins = 0;
      let medWins = 0;
      let bothWins = 0;
      let zeroWins = 0;
      let hitTargetSum = 0;
      let sumScore = 0;
      let sumSqScore = 0;
      const samples = new Float32Array(numSims);
      const indepSamples = includeDistribution ? new Float32Array(numSims) : null;

      for (let s = 0; s < numSims; s++) {
        let score = lockedSum;
        for (let j = 0; j < activeIds.length; j++) {
          score += playerTotalMatrix[activeIds[j]][s];
        }
        // Apply implicit macro same-team concentration shock for any NFL team with 2+ offensive starters
        for (let tc = 0; tc < teamConcShocks.length; tc++) {
          score += teamConcShocks[tc].vec[s] * teamConcShocks[tc].scale;
        }
        samples[s] = score;
        sumScore += score;
        sumSqScore += score * score;

        if (includeDistribution) {
          let indScore = lockedSum;
          for (let j = 0; j < activeIds.length; j++) {
            indScore += playerIndepMatrix[activeIds[j]][s];
          }
          indepSamples[s] = indScore;
        }

        const oppS = oppTrialScores[s];
        const medS = fifthOtherScore[s];
        const diff = score - oppS;

        const pH2H = 1 / (1 + Math.exp(-diff / 2.2));
        const pMed = 1 / (1 + Math.exp(-(score - medS) / 2.2));
        const pTgt = 1 / (1 + Math.exp(-(score - targetWinScore) / 2.2));
        const hardH2H = score > oppS ? 1 : (score === oppS ? 0.5 : 0);
        const hardMed = score > medS ? 1 : (score === medS ? 0.5 : 0);
        const hardTgt = score >= targetWinScore ? 1 : 0;

        const wonH2H = 0.65 * pH2H + 0.35 * hardH2H;
        const wonMed = 0.65 * pMed + 0.35 * hardMed;
        h2hWins += wonH2H;
        medWins += wonMed;
        bothWins += wonH2H * wonMed;
        zeroWins += (1 - wonH2H) * (1 - wonMed);
        hitTargetSum += 0.65 * pTgt + 0.35 * hardTgt;
      }

      samples.sort();
      const meanSim = sumScore / numSims;
      const sdSim = Math.sqrt(Math.max(0, sumSqScore / numSims - meanSim * meanSim));

      // Compute 20th-percentile floor (p20) and Expected Shortfall / CVaR in the worst 20% of trials (cvar20)
      const p20Val = Number(samples[Math.floor(numSims * 0.20)].toFixed(2));
      const cvarCount = Math.max(1, Math.floor(numSims * 0.20));
      let cvarSum = 0;
      for (let i = 0; i < cvarCount; i++) cvarSum += samples[i];
      const cvar20Val = Number((cvarSum / cvarCount).toFixed(2));

      // Exact analytical correlated win probabilities (zero finite-sample noise)
      const h2hDiffSd = Math.sqrt(Math.max(9.0, exactVar + oppVarExact - 2 * oppCov));
      const medDiffSd = Math.sqrt(Math.max(9.0, exactVar + medVarExact));
      const tgtDiffSd = Math.sqrt(Math.max(9.0, exactVar + 0.35 * medVarExact));
      const exactH2hProb = normalCdf((expectedPts - oppMeanExact) / h2hDiffSd);
      const exactMedProb = normalCdf((expectedPts - medMeanExact) / medDiffSd);
      const exactTgtProb = isPlayoffMode ? exactH2hProb : normalCdf((expectedPts - targetWinScore) / tgtDiffSd);

      const mcH2hProb = h2hWins / numSims;
      const mcMedProb = medWins / numSims;
      const mcTgtProb = isPlayoffMode ? mcH2hProb : (hitTargetSum / numSims);

      const h2hProb = 0.55 * exactH2hProb + 0.45 * mcH2hProb;
      const medProb = 0.55 * exactMedProb + 0.45 * mcMedProb;
      const probHitTarget = isPlayoffMode ? h2hProb : (0.55 * exactTgtProb + 0.45 * mcTgtProb);
      const prob2_0 = bothWins / numSims;
      const prob0_2 = zeroWins / numSims;
      const prob1_1 = Math.max(0, 1 - prob2_0 - prob0_2);
      const probAvoid0_2 = isPlayoffMode ? h2hProb : Math.max(0, 1 - prob0_2);
      const expWins = isPlayoffMode ? h2hProb : (h2hProb + medProb);

      let distribution = null;
      if (includeDistribution && indepSamples) {
        indepSamples.sort();
        distribution = {
          gridX: distGridX,
          correlatedDensity: computeKernelDensity(samples),
          uncorrelatedDensity: computeKernelDensity(indepSamples),
          oppDensity: oppDensityCurve,
          indepP10: Number(indepSamples[Math.floor(numSims * 0.10)].toFixed(2)),
          indepP90: Number(indepSamples[Math.floor(numSims * 0.90)].toFixed(2)),
          oppMean: Number(oppMeanExact.toFixed(2)),
          medCutoffMean: Number(medMeanExact.toFixed(2)),
          targetWinScore
        };
      }

      const avgVolumeFloorRatio = activePlayers.length
        ? Number((activePlayers.reduce((s, p) => s + (p.volumeFloorRatio ?? 0.58), 0) / activePlayers.length).toFixed(3))
        : 0.58;

      return {
        pureVegasPts: Number(pureVegasPts.toFixed(2)),
        expectedPts: Number(expectedPts.toFixed(2)),
        sleeperPts: Number(sleeperPts.toFixed(2)),
        simMean: Number(meanSim.toFixed(2)),
        simSd: Number(sdSim.toFixed(2)),
        stdDev: Number(sdSim.toFixed(2)),
        indepSd: Number(indepSd.toFixed(2)),
        volatilityDeltaSd: Number((sdSim - indepSd).toFixed(2)),
        pairCovVar: Number(pairCovVar.toFixed(2)),
        teamConcVar: Number(totalTeamConcVar.toFixed(2)),
        p05: Number(samples[Math.floor(numSims * 0.05)].toFixed(2)),
        p10: Number(samples[Math.floor(numSims * 0.10)].toFixed(2)),
        p20: p20Val,
        cvar20: cvar20Val,
        p25: Number(samples[Math.floor(numSims * 0.25)].toFixed(2)),
        p50: Number(samples[Math.floor(numSims * 0.50)].toFixed(2)),
        p75: Number(samples[Math.floor(numSims * 0.75)].toFixed(2)),
        p90: Number(samples[Math.floor(numSims * 0.90)].toFixed(2)),
        p95: Number(samples[Math.floor(numSims * 0.95)].toFixed(2)),
        targetWinScore,
        probHitTarget: Number(probHitTarget.toFixed(4)),
        probAvoid0_2: Number(probAvoid0_2.toFixed(4)),
        avgVolumeFloorRatio,
        h2hWinProb: Number(h2hProb.toFixed(4)),
        medianWinProb: Number(medProb.toFixed(4)),
        prob2_0: Number(prob2_0.toFixed(4)),
        prob1_1: Number(prob1_1.toFixed(4)),
        prob0_2: Number(prob0_2.toFixed(4)),
        expectedWeeklyWins: Number(expWins.toFixed(4)),
        sameTeamGroups,
        distribution
      };
    }

    // Generate candidate offensive + IDP lineups systematically:
    // Lock ANY player (starter OR bench) whose game is already 'complete' or 'in_game'!
    //  - Locked starters cannot be moved out of their current starting slot or slid to another slot.
    //  - Locked bench players cannot be subbed into any starting slot.
    const isHistPregame = Boolean(stateData.isHistoricalPregame);
    const rawStarters = rawStartersAdjusted;
    const rawBench = rawBenchAdjusted;
    const lockedSlots = new Array(slots.length).fill(null);
    const lockedPlayerIds = new Set();

    if (!isHistPregame) {
      for (let i = 0; i < slots.length; i++) {
        const st = rawStarters[i];
        if (st && st.playerId !== '0' && isPlayerLocked(st)) {
          lockedSlots[i] = { ...st, slot: slots[i], isLocked: true };
          lockedPlayerIds.add(st.playerId);
        }
      }
      for (const bp of rawBench) {
        if (bp && bp.playerId !== '0' && isPlayerLocked(bp)) {
          lockedPlayerIds.add(bp.playerId);
        }
      }
    }

    // Candidate pool by position for unlocked slots (excluding locked players, BYE, and Out/IR)
    const activePool = rosterPool.filter((p) => {
      if (lockedPlayerIds.has(p.playerId)) return false;
      if (!isHistPregame && isPlayerLocked(p)) return false;
      const isOut = ['Out', 'IR', 'Doubtful', 'Suspension', 'COV'].includes(p.injuryStatus);
      return p.gameStatus !== 'bye' && !isOut && p.improvedProj > 0.5;
    }).sort((a, b) => (b.riskAdjustedScore ?? b.improvedProj) - (a.riskAdjustedScore ?? a.improvedProj) || b.improvedProj - a.improvedProj);

    const qbs = activePool.filter((p) => p.canonicalPos === 'QB').slice(0, 4);
    const rbs = activePool.filter((p) => p.canonicalPos === 'RB').slice(0, 6);
    const wrs = activePool.filter((p) => p.canonicalPos === 'WR').slice(0, 7);
    const tes = activePool.filter((p) => p.canonicalPos === 'TE').slice(0, 3);
    const idps = activePool.filter((p) => ['DL', 'LB', 'DB'].includes(p.canonicalPos)).slice(0, 6);

    // Backtracking generator for top distinct legal offensive + IDP combinations
    const candidateLineups = [];
    const seenLineupSets = new Set();

    // Sort candidate pool per slot
    // Note: Because 6 RB/WR/TE players are already placed in RB1, RB2, WR1, WR2, WR3, TE before FLEX1 & FLEX2 are reached,
    // FLEX pools must include at least the top 11 eligible skill players so ranks #7-#11 are available for FLEX1/FLEX2!
    const slotPools = slots.map((slot, idx) => {
      if (lockedSlots[idx]) return [lockedSlots[idx]];
      const eligible = activePool.filter((p) => isEligibleForSlot(p, slot));
      const limit = (slot === 'FLEX' || slot === 'SUPER_FLEX') ? 11 : (slot === 'WR' || slot === 'RB' ? 6 : 3);
      return eligible.slice(0, limit);
    });

    // Greedy baseline max-projection and floor-adjusted lineups
    function buildGreedyLineup(scoreKey = 'improvedProj') {
      const used = new Set(lockedPlayerIds);
      const lineup = [...lockedSlots];
      // Fill tighter single-position slots first, then FLEX / SUPER_FLEX / IDP_FLEX
      const slotOrder = slots
        .map((s, i) => ({ s, i, priority: s.includes('FLEX') ? 2 : 1 }))
        .sort((a, b) => a.priority - b.priority);

      for (const { s, i } of slotOrder) {
        if (lineup[i]) continue;
        const candidates = activePool
          .filter((p) => !used.has(p.playerId) && isEligibleForSlot(p, s))
          .sort((a, b) => (b[scoreKey] ?? b.improvedProj) - (a[scoreKey] ?? a.improvedProj));
        if (candidates.length > 0) {
          lineup[i] = { ...candidates[0], slot: s };
          used.add(candidates[0].playerId);
        } else {
          lineup[i] = rawStarters[i] || { playerId: '0', fullName: 'Empty Slot', slot: s, currentPts: 0, improvedProj: 0, sleeperProj: 0 };
        }
      }
      return lineup;
    }

    const maxPtsLineup = buildGreedyLineup('improvedProj');
    const floorGreedyLineup = buildGreedyLineup('riskAdjustedScore');
    const p20GreedyLineup = buildGreedyLineup('p20Floor');
    const sleeperMaxLineup = buildGreedyLineup('sleeperProj');
    const maxPtsBenchmark = maxPtsLineup.reduce((acc, p) => acc + (p ? p.improvedProj : 0), 0);

    // Option 6 (useIdpFloorOpt): Select the 4 IDP slots using tackle-floor & variance-adjusted scoring (`floorGreedyLineup`)
    // when enabled (or raw `maxPtsLineup` when disabled), and lock the 4 leaf IDP slots during offensive DFS so all 400
    // DFS branches explore distinct offensive QB/RB/WR/TE/FLEX/SUPER_FLEX combinations without leaf-node explosion!
    const chosenIdpBaseLineup = optFlags.useIdpFloorOpt ? floorGreedyLineup : maxPtsLineup;
    for (let idx = 0; idx < slots.length; idx++) {
      if (lockedSlots[idx]) continue;
      if (['DL', 'LB', 'DB', 'IDP_FLEX'].includes(slots[idx]) && chosenIdpBaseLineup[idx]) {
        slotPools[idx] = [chosenIdpBaseLineup[idx]];
      }
    }

    // Always seed candidateLineups with floorGreedyLineup, p20GreedyLineup, maxPtsLineup, and sleeperMaxLineup first
    for (const seedLineup of [floorGreedyLineup, p20GreedyLineup, maxPtsLineup, sleeperMaxLineup]) {
      const idsKey = seedLineup.map((p) => p.playerId).slice().sort().join(',');
      if (!seenLineupSets.has(idsKey)) {
        seenLineupSets.add(idsKey);
        candidateLineups.push(seedLineup.map((p, i) => ({ ...p, slot: slots[i] })));
      }
    }

    // Search combinations near the top projection frontier (within 8.5 points of max mean projection)
    const currentAssignment = new Array(slots.length);
    const usedInSearch = new Set(lockedPlayerIds);

    // Precompute max possible remaining points from slot idx..end for branch-and-bound pruning
    const maxSlotProj = slotPools.map((pool) => (pool.length > 0 ? pool[0].improvedProj : 0));
    const suffixMax = new Float64Array(slots.length + 1);
    for (let i = slots.length - 1; i >= 0; i--) {
      suffixMax[i] = suffixMax[i + 1] + maxSlotProj[i];
    }

    function searchLineups(slotIdx, runningProj, prevChoiceIdx = -1) {
      if (candidateLineups.length >= 400) return;
      if (runningProj + suffixMax[slotIdx] < maxPtsBenchmark - 6.0) return;

      if (slotIdx === slots.length) {
        const idsKey = currentAssignment
          .map((p) => p.playerId)
          .slice()
          .sort()
          .join(',');
        if (!seenLineupSets.has(idsKey)) {
          seenLineupSets.add(idsKey);
          candidateLineups.push(currentAssignment.map((p, i) => ({ ...p, slot: slots[i] })));
        }
        return;
      }

      if (lockedSlots[slotIdx]) {
        currentAssignment[slotIdx] = lockedSlots[slotIdx];
        searchLineups(slotIdx + 1, runningProj + lockedSlots[slotIdx].improvedProj, -1);
        return;
      }

      const pool = slotPools[slotIdx];
      if (!pool || pool.length === 0) {
        const fallback = { playerId: '0', fullName: 'Empty Slot', shortName: 'Empty', team: 'FA', position: slots[slotIdx], slot: slots[slotIdx], currentPts: 0, improvedProj: 0, sleeperProj: 0, sportsbookProj: 0, underdogProj: null, owsSportsbookProj: null, vegasMarketProj: 0, floor: 0, ceiling: 0 };
        currentAssignment[slotIdx] = fallback;
        searchLineups(slotIdx + 1, runningProj, -1);
        return;
      }

      // Enforce canonical ordering across identical consecutive slots (RB1/RB2, WR1/WR2/WR3, FLEX1/FLEX2)
      const sameSlotAsPrev = slotIdx > 0 && slots[slotIdx] === slots[slotIdx - 1] && !lockedSlots[slotIdx - 1];
      const startK = sameSlotAsPrev ? prevChoiceIdx + 1 : 0;

      let triedAny = false;
      for (let k = startK; k < pool.length; k++) {
        const cand = pool[k];
        if (usedInSearch.has(cand.playerId)) continue;
        triedAny = true;
        usedInSearch.add(cand.playerId);
        currentAssignment[slotIdx] = cand;
        searchLineups(slotIdx + 1, runningProj + cand.improvedProj, k);
        usedInSearch.delete(cand.playerId);
      }
      if (!triedAny) {
        const fallback = { playerId: '0', fullName: 'Empty Slot', shortName: 'Empty', team: 'FA', position: slots[slotIdx], slot: slots[slotIdx], currentPts: 0, improvedProj: 0, sleeperProj: 0, sportsbookProj: 0, underdogProj: null, owsSportsbookProj: null, vegasMarketProj: 0, floor: 0, ceiling: 0 };
        currentAssignment[slotIdx] = fallback;
        searchLineups(slotIdx + 1, runningProj, -1);
      }
    }

    searchLineups(0, 0, -1);

    // Helper to analyze internal correlations & opponent correlations in any 14-slot lineup
    function analyzeLineupCorrelations(lineup) {
      const stackPairs = [];
      const cannibalPairs = [];
      const oppCorrelations = [];

      for (let i = 0; i < lineup.length; i++) {
        const pA = lineup[i];
        if (!pA || pA.playerId === '0') continue;
        for (let j = i + 1; j < lineup.length; j++) {
          const pB = lineup[j];
          if (!pB || pB.playerId === '0') continue;
          const c = computePairwisePlayerCorrelation(pA, pB);
          const sameTeam = pA.team === pB.team;
          if (c >= 0.12) {
            stackPairs.push({
              pA: pA.shortName,
              pB: pB.shortName,
              teamA: pA.team,
              teamB: pB.team,
              sameTeam,
              label: sameTeam ? `${pA.team} Teammate Stack` : `${pA.team}/${pB.team} Game Shootout`,
              corr: c
            });
          } else if (c <= -0.10) {
            cannibalPairs.push({
              pA: pA.shortName,
              pB: pB.shortName,
              team: pA.team,
              teamA: pA.team,
              teamB: pB.team,
              sameTeam,
              label: sameTeam ? `${pA.team} Same-Team TD Split` : `${pA.team} vs ${pB.team} Opposing RB Script`,
              corr: c
            });
          }
        }
        if (oppRoster) {
          for (const oppP of oppRoster.starters) {
            if (!oppP || oppP.playerId === '0') continue;
            const cOpp = computePairwisePlayerCorrelation(pA, oppP);
            if (Math.abs(cOpp) >= 0.10) {
              oppCorrelations.push({
                ownPlayer: pA.shortName,
                oppPlayer: oppP.shortName,
                team: pA.team,
                corr: cOpp
              });
            }
          }
        }
      }
      return { stackPairs, cannibalPairs, oppCorrelations };
    }

    // Ensure Current Set Lineup and Sleeper Max-Proj Lineup are also evaluated with full distributions for comparison
    const currentSetMetrics = evaluateCandidateLineup(rawStarters, true);
    const sleeperMaxMetrics = evaluateCandidateLineup(sleeperMaxLineup, true);

    // Option 8 (useAdaptivePosture): Determine Live Opponent & Median (or 2-Week Playoff H2H) Conditioned Posture
    const lockedCountNow = lockedSlots.filter(Boolean).length;
    let adaptivePosture = isPlayoffMode
      ? {
          mode: 'MIN_OUTCOME_TARGET',
          label: `🏆 2-Week Playoff H2H Floor & Variance Minimization (Need ≥ ${currentSetMetrics.targetWinScore.toFixed(1)} Pts in Wk ${playoffContext.activeLegWeek} — No Medians)`,
          lambdaSd: 0.014,
          stackPen: 0.009,
          floorWeight: 0.028
        }
      : {
          mode: 'MIN_OUTCOME_TARGET',
          label: `🎯 Minimum Outcome & Variance Minimization (Target ≥ ${currentSetMetrics.targetWinScore.toFixed(1)} Pts & Avoid 0-2)`,
          lambdaSd: 0.012,
          stackPen: 0.008,
          floorWeight: 0.025
        };

    if (optFlags.useAdaptivePosture) {
      if (isPlayoffMode) {
        if (currentSetMetrics.h2hWinProb <= 0.36) {
          adaptivePosture = {
            mode: 'CHASE_CEILING',
            label: `🚀 2-Week Playoff Deficit Chase Posture (2-Wk Win ${(currentSetMetrics.h2hWinProb * 100).toFixed(0)}% — Maximizing Ceiling & Correlated Stack Upside)`,
            lambdaSd: -0.012,
            stackPen: -0.012,
            floorWeight: 0.004
          };
        } else if (currentSetMetrics.h2hWinProb >= 0.62) {
          adaptivePosture = {
            mode: 'PROTECT_LEAD',
            label: `🛡️ 2-Week Playoff Lead-Protection Posture (2-Wk Win ${(currentSetMetrics.h2hWinProb * 100).toFixed(0)}% — Locking Down p20 Floor & Minimizing σ)`,
            lambdaSd: 0.018,
            stackPen: 0.013,
            floorWeight: 0.032
          };
        }
      } else if (currentSetMetrics.h2hWinProb < 0.25 && currentSetMetrics.medianWinProb < 0.25 && lockedCountNow >= 5) {
        adaptivePosture = {
          mode: 'CHASE_CEILING',
          label: '🚀 Late-Week Deficit Chase Posture (Trailing Both H2H & Median — Maximizing p90 Ceiling & Stack Upside)',
          lambdaSd: -0.012,
          stackPen: -0.012,
          floorWeight: 0.005
        };
      } else if (currentSetMetrics.h2hWinProb >= 0.58 && currentSetMetrics.medianWinProb >= 0.58) {
        adaptivePosture = {
          mode: 'PROTECT_LEAD',
          label: `🛡️ Favored Lead-Protection Posture (H2H ${(currentSetMetrics.h2hWinProb * 100).toFixed(0)}% / Med ${(currentSetMetrics.medianWinProb * 100).toFixed(0)}% — Locking Down p20 Floor & Minimizing σ)`,
          lambdaSd: 0.016,
          stackPen: 0.011,
          floorWeight: 0.030
        };
      }
    }

    // Evaluate all candidate lineups on the 10,000 CRN simulations
    const evaluatedCandidates = candidateLineups.map((lineup) => {
      const metrics = evaluateCandidateLineup(lineup, false);
      const { stackPairs, cannibalPairs, oppCorrelations } = analyzeLineupCorrelations(lineup);

      return {
        lineup,
        metrics,
        stackPairs,
        cannibalPairs,
        oppCorrelations
      };
    });

    // Compute Composite Objective Score incorporating Options 1, 2, 3, and 8
    // Uses exact analytical risk-adjusted floor & excess variance so higher mean projections are never
    // penalized for normal scale variance, while excess TD/sack volatility & same-team stack variance ARE penalized.
    const computeCandidateScore = (c) => {
      const m = c.metrics;
      const lineupRiskAdjPts = c.lineup.reduce((s, p) => s + ((p && (p.riskAdjustedScore ?? p.improvedProj)) || 0), 0);
      const excessStackSd = Math.max(0, m.volatilityDeltaSd);

      // 2-WEEK PLAYOFF MODE: PURE 2-WEEK H2H (ZERO MEDIAN WEIGHT!)
      if (isPlayoffMode) {
        if (objective === 'points') return m.expectedPts;
        if (objective === 'cvar_p20') {
          return lineupRiskAdjPts - (optFlags.useAntiStackDiversification ? 0.85 * excessStackSd : 0) + 2.2 * m.h2hWinProb;
        }
        if (objective === 'h2h') {
          return m.h2hWinProb + 0.032 * lineupRiskAdjPts - (optFlags.useAntiStackDiversification ? adaptivePosture.stackPen * excessStackSd : 0);
        }
        // Default 2-Week Playoff Floor & Variance Survival (Pure H2H + Floor Protection / Deficit Chase)
        let score = 1.65 * m.h2hWinProb;
        if (optFlags.useFloorVariancePenalty) {
          score += (adaptivePosture.mode === 'CHASE_CEILING' ? 0.032 * m.expectedPts + 0.014 * m.p90 : 0.045 * lineupRiskAdjPts);
        } else {
          score += 0.045 * m.expectedPts;
        }
        if (optFlags.useAntiStackDiversification) {
          score -= adaptivePosture.stackPen * excessStackSd;
        }
        return score;
      }

      if (objective === 'h2h') {
        return m.h2hWinProb + 0.035 * lineupRiskAdjPts - (optFlags.useAntiStackDiversification ? 0.012 * excessStackSd : 0);
      }
      if (objective === 'median') {
        return m.medianWinProb + 0.035 * lineupRiskAdjPts - (optFlags.useAntiStackDiversification ? 0.012 * excessStackSd : 0);
      }
      if (objective === 'sweep_2_0') {
        return m.prob2_0 + 0.25 * m.expectedWeeklyWins + 0.025 * lineupRiskAdjPts;
      }
      if (objective === 'points') {
        return m.expectedPts;
      }
      if (objective === 'cvar_p20') {
        return lineupRiskAdjPts - 0.85 * excessStackSd + 1.5 * m.probAvoid0_2 + 1.2 * m.expectedWeeklyWins;
      }

      // Default ('min_variance_floor', 'total_wins', 'expected_wins', 'adaptive_posture', 'dual')
      let score = m.expectedWeeklyWins;
      if (optFlags.useTargetFloorSurvival || objective === 'min_variance_floor') {
        score += 0.35 * m.probHitTarget + 0.30 * m.probAvoid0_2;
      }
      if (optFlags.useFloorVariancePenalty) {
        score += 0.045 * lineupRiskAdjPts;
      } else {
        score += 0.045 * m.expectedPts;
      }
      if (optFlags.useAntiStackDiversification) {
        score -= adaptivePosture.stackPen * excessStackSd;
      }
      return score;
    };

    const sortFn = (a, b) => {
      const sA = computeCandidateScore(a);
      const sB = computeCandidateScore(b);
      return sB - sA || b.metrics.p20 - a.metrics.p20 || b.metrics.expectedPts - a.metrics.expectedPts;
    };

    evaluatedCandidates.sort(sortFn);
    const rawOptimalCandidate = evaluatedCandidates[0] || {
      lineup: maxPtsLineup,
      metrics: evaluateCandidateLineup(maxPtsLineup, true),
      ...analyzeLineupCorrelations(maxPtsLineup)
    };

    // Align optimal lineup slot assignments with current starters so continuing starters stay in their original slots whenever valid
    // while strictly keeping any locked starter (`lockedSlots[s]`) fixed in its exact slot `s`!
    function alignLineupSlotsWithCurrent(optLineup, currStarters) {
      const currentSlotAssignment = new Array(slots.length).fill(null);
      const lockedStarterIds = new Set();
      for (let s = 0; s < slots.length; s++) {
        if (lockedSlots[s]) {
          currentSlotAssignment[s] = { ...lockedSlots[s], slot: slots[s] };
          lockedStarterIds.add(lockedSlots[s].playerId);
        }
      }

      const realPlayers = optLineup.filter(
        (p) => p && p.playerId && p.playerId !== '0' && !lockedStarterIds.has(p.playerId)
      );
      const bestSlotAssign = currentSlotAssignment.slice();
      let bestMatchScore = -1;

      // Sort unlocked players so more constrained positions are placed first
      const orderedPlayers = [...realPlayers].sort((a, b) => {
        const eligA = slots.filter((s, idx) => !lockedSlots[idx] && isEligibleForSlot(a, s)).length;
        const eligB = slots.filter((s, idx) => !lockedSlots[idx] && isEligibleForSlot(b, s)).length;
        return eligA - eligB;
      });

      function backtrackAssign(pIdx, matchScore) {
        if (matchScore + (orderedPlayers.length - pIdx) * 10 <= bestMatchScore) return;
        if (pIdx === orderedPlayers.length) {
          if (matchScore > bestMatchScore) {
            bestMatchScore = matchScore;
            for (let s = 0; s < slots.length; s++) {
              bestSlotAssign[s] = currentSlotAssignment[s];
            }
          }
          return;
        }

        const p = orderedPlayers[pIdx];
        // Prefer unlocked slots where p is currently starting in currStarters
        const candidateSlots = [];
        for (let s = 0; s < slots.length; s++) {
          if (currentSlotAssignment[s] !== null) continue;
          if (!isEligibleForSlot(p, slots[s])) continue;
          const isExactSlot = currStarters[s] && currStarters[s].playerId === p.playerId;
          const isSameSlotType = p.slot === slots[s];
          const gain = isExactSlot ? 10 : (isSameSlotType ? 2 : 0);
          candidateSlots.push({ s, gain });
        }
        candidateSlots.sort((a, b) => b.gain - a.gain);

        for (const { s, gain } of candidateSlots) {
          currentSlotAssignment[s] = { ...p, slot: slots[s] };
          backtrackAssign(pIdx + 1, matchScore + gain);
          currentSlotAssignment[s] = null;
        }
      }

      backtrackAssign(0, 0);

      if (bestMatchScore >= 0) {
        return slots.map((slotName, idx) =>
          bestSlotAssign[idx] || { playerId: '0', fullName: 'Empty Slot', shortName: 'Empty', team: 'FA', position: slotName, slot: slotName, currentPts: 0, improvedProj: 0, sleeperProj: 0, sportsbookProj: 0, underdogProj: null, owsSportsbookProj: null, vegasMarketProj: 0, floor: 0, ceiling: 0 }
        );
      }
      return optLineup;
    }

    let alignedOptimalLineup = alignLineupSlotsWithCurrent(rawOptimalCandidate.lineup, rawStarters);

    // Option 7 (useConvictionFilter): Filter out low-conviction micro-edge noise swaps (< 0.55 pts)
    // unless the incoming player meaningfully raises p20 floor, OR when the outgoing starter has a strong
    // multi-week empirical floor that exceeds their static projection.
    if (optFlags.useConvictionFilter) {
      const optPids = new Set(alignedOptimalLineup.map((p) => p?.playerId).filter(Boolean));
      const rawPids = new Set(rawStarters.map((p) => p?.playerId).filter(Boolean));
      let filteredAny = false;
      const filteredLineup = alignedOptimalLineup.map((inP, sIdx) => {
        const outP = rawStarters[sIdx];
        if (!outP || !inP || outP.playerId === inP.playerId) return inP;
        // Only filter direct 1-for-1 bench-for-starter replacements where outP is healthy/active
        if (optPids.has(outP.playerId) || rawPids.has(inP.playerId)) return inP;
        const outIsInactive = outP.gameStatus === 'bye' || ['Out', 'IR', 'Doubtful', 'Suspension', 'COV'].includes(outP.injuryStatus) || outP.improvedProj <= 1.0;
        if (outIsInactive) return inP;

        const projGain = (inP.improvedProj || 0) - (outP.improvedProj || 0);
        const p20Gain = (inP.p20Floor ?? inP.floor ?? 0) - (outP.p20Floor ?? outP.floor ?? 0);
        const outEmp = outP.empiricalProfile;

        const isMicroNoise = Boolean(outEmp && projGain < 0.48 && p20Gain < 0.40);
        const isHotEmpiricalStarter =
          outEmp &&
          outEmp.hotStreakLast2 &&
          outEmp.empP25Floor >= (outP.improvedProj || 8) * 0.88 &&
          projGain < 1.15;

        if (isMicroNoise || isHotEmpiricalStarter) {
          filteredAny = true;
          optPids.delete(inP.playerId);
          optPids.add(outP.playerId);
          return { ...outP, slot: slots[sIdx] };
        }
        return inP;
      });
      if (filteredAny) {
        alignedOptimalLineup = filteredLineup;
      }
    }

    const optimalCandidate = {
      ...rawOptimalCandidate,
      lineup: alignedOptimalLineup,
      metrics: evaluateCandidateLineup(alignedOptimalLineup, true),
      ...analyzeLineupCorrelations(alignedOptimalLineup)
    };

    // Identify true swaps between Optimal Lineup and Current Set Lineup
    const optimalStarterIds = new Set(optimalCandidate.lineup.map((p) => p.playerId).filter((id) => id !== '0'));
    const currentStarterIds = new Set(rawStarters.map((p) => p.playerId).filter((id) => id !== '0'));

    function computeSwapsAgainstBaseline(candidateLineup, baselineLineup) {
      const candIds = new Set(candidateLineup.map((p) => p?.playerId).filter((id) => id && id !== '0'));
      const baseIds = new Set(baselineLineup.map((p) => p?.playerId).filter((id) => id && id !== '0'));

      // Map where each playerId sits in baselineLineup and candidateLineup
      const baseSlotByPid = new Map();
      const candSlotByPid = new Map();
      for (let i = 0; i < slots.length; i++) {
        const bp = baselineLineup[i];
        const cp = candidateLineup[i];
        if (bp && bp.playerId && bp.playerId !== '0') baseSlotByPid.set(bp.playerId, i);
        if (cp && cp.playerId && cp.playerId !== '0') candSlotByPid.set(cp.playerId, i);
      }

      const visitedSlots = new Set();
      const swaps = [];

      const buildSwapReasons = (outP, inP, outSlotName, inSlotName, slideSteps, projDelta) => {
        const reasons = [];
        const outId = outP ? outP.playerId : '0';
        if (slideSteps.length > 0) {
          const slideDesc = slideSteps
            .map((st) => {
              const dualPos = (st.player.fantasyPositions || [st.player.position]).join('/');
              return `Slide ${st.player.fullName} (${dualPos}) from ${st.fromSlot} ➔ ${st.toSlot}`;
            })
            .join(' • ');
          reasons.push(`Double Swap: ${slideDesc}, then start ${inP.fullName} in ${inSlotName} (+${projDelta.toFixed(2)} net Vegas pts)`);
        } else if (outId === '0' || (outP && outP.gameStatus === 'bye') || (outP && ['Out', 'IR', 'Doubtful'].includes(outP.injuryStatus))) {
          reasons.push(`Fills open/inactive ${inSlotName} slot (+${projDelta.toFixed(2)} pts)`);
        } else if (projDelta > 0) {
          reasons.push(`+${projDelta.toFixed(2)} Vegas/market projection edge`);
        } else if (projDelta < 0) {
          reasons.push(`${projDelta.toFixed(2)} pts projection shift`);
        }

        if (inP && inP.sportsbookProj && inP.sportsbookProj > inP.sleeperProj + 0.4) {
          reasons.push(`Vegas props (${inP.sportsbookProj.toFixed(1)}) bullish vs Sleeper (${inP.sleeperProj.toFixed(1)})`);
        }
        if (inP) {
          for (const otherP of candidateLineup) {
            if (!otherP || otherP.playerId === '0' || otherP.playerId === inP.playerId) continue;
            const c = computePairwisePlayerCorrelation(inP, otherP);
            if (c >= 0.14) {
              reasons.push(`Positive correlation stack with ${otherP.shortName} (ρ = +${c.toFixed(2)})`);
            }
          }
        }
        if (outP && outId !== '0') {
          for (const otherP of candidateLineup) {
            if (!otherP || otherP.playerId === '0' || (inP && otherP.playerId === inP.playerId)) continue;
            const cOld = computePairwisePlayerCorrelation(outP, otherP);
            if (cOld <= -0.10) {
              if (outP.team === otherP.team) {
                reasons.push(`Avoids ${outP.team} same-team cannibalization with ${otherP.shortName} (ρ = ${cOld.toFixed(2)})`);
              } else {
                reasons.push(`Avoids ${outP.team}/${otherP.team} opposing RB game-script conflict with ${otherP.shortName} (ρ = ${cOld.toFixed(2)})`);
              }
            }
          }
        }
        return reasons;
      };

      // Pass 1: Trace chains starting from every slot where the baseline player is truly removed (benched or empty)
      for (let i = 0; i < slots.length; i++) {
        if (visitedSlots.has(i)) continue;
        const currP = baselineLineup[i];
        const optP = candidateLineup[i];
        const currId = currP ? currP.playerId : '0';
        const optId = optP ? optP.playerId : '0';
        if (currId === optId) {
          visitedSlots.add(i);
          continue;
        }

        const isStartTrueRemoval = currId === '0' || !candIds.has(currId);
        if (!isStartTrueRemoval) continue;

        visitedSlots.add(i);
        const outSlotIndex = i;
        const outSlot = slots[i];
        const outPlayer = currP;
        const slideSteps = [];
        const involvedSlotIndices = [i];

        let curSlotIdx = i;
        let incomingP = candidateLineup[curSlotIdx];
        let safety = 0;

        // If incomingP was already starting in baselineLineup at another slot `prevSlotIdx`, trace the positional slide chain!
        while (
          incomingP &&
          incomingP.playerId &&
          incomingP.playerId !== '0' &&
          baseIds.has(incomingP.playerId) &&
          safety < slots.length
        ) {
          safety++;
          const prevSlotIdx = baseSlotByPid.get(incomingP.playerId);
          if (prevSlotIdx === undefined || prevSlotIdx === curSlotIdx || visitedSlots.has(prevSlotIdx)) {
            break;
          }
          slideSteps.push({
            player: incomingP,
            fromSlotIndex: prevSlotIdx,
            fromSlot: slots[prevSlotIdx],
            toSlotIndex: curSlotIdx,
            toSlot: slots[curSlotIdx],
            dualPositions: (incomingP.fantasyPositions || [incomingP.position]).join('/')
          });
          visitedSlots.add(prevSlotIdx);
          involvedSlotIndices.push(prevSlotIdx);
          curSlotIdx = prevSlotIdx;
          incomingP = candidateLineup[curSlotIdx];
        }

        const inSlotIndex = curSlotIdx;
        const inSlot = slots[inSlotIndex];
        const inPlayer = incomingP;
        const inId = inPlayer ? inPlayer.playerId : '0';

        const projDelta = Number((((inPlayer && inPlayer.improvedProj) || 0) - ((outPlayer && outPlayer.improvedProj) || 0)).toFixed(2));
        const sleeperDelta = Number((((inPlayer && inPlayer.sleeperProj) || 0) - ((outPlayer && outPlayer.sleeperProj) || 0)).toFixed(2));
        const p20FloorDelta = Number((((inPlayer && (inPlayer.p20Floor ?? inPlayer.floor)) || 0) - ((outPlayer && (outPlayer.p20Floor ?? outPlayer.floor)) || 0)).toFixed(2));
        const sdDelta = Number((((inPlayer && inPlayer.remSdImproved) || 0) - ((outPlayer && outPlayer.remSdImproved) || 0)).toFixed(2));
        const inVolFloorPct = inPlayer ? Math.round((inPlayer.volumeFloorRatio ?? 0.58) * 100) : 58;
        const outVolFloorPct = outPlayer ? Math.round((outPlayer.volumeFloorRatio ?? 0.58) * 100) : 58;
        const reasons = buildSwapReasons(outPlayer, inPlayer, outSlot, inSlot, slideSteps, projDelta);
        if (p20FloorDelta >= 0.5) {
          reasons.push(`Raises p20 downside floor by +${p20FloorDelta.toFixed(2)} pts`);
        }
        if (sdDelta < -0.15) {
          reasons.push(`Reduces player volatility (Δσ ${sdDelta.toFixed(2)} pts, ${inVolFloorPct}% volume floor)`);
        } else if (inPlayer?.empiricalProfile?.empGames >= 2 && inPlayer.empiricalProfile.empP25Floor >= (inPlayer.pregameProj || 8) * 0.9) {
          reasons.push(`Strong ${inPlayer.empiricalProfile.empGames}-wk empirical floor (${inPlayer.empiricalProfile.empP25Floor.toFixed(1)} pts)`);
        }

        swaps.push({
          slotIndex: outSlotIndex,
          outSlotIndex,
          inSlotIndex,
          slot: slideSteps.length > 0 ? `${outSlot} ⇄ ${inSlot}` : outSlot,
          outSlot,
          inSlot,
          outPlayer,
          inPlayer,
          isDoubleSwap: slideSteps.length > 0,
          slideSteps,
          involvedSlotIndices,
          isTrueAddition: inId !== '0' && !baseIds.has(inId),
          isTrueRemoval: currId === '0' || !candIds.has(currId),
          projDelta,
          sleeperDelta,
          p20FloorDelta,
          sdDelta,
          inVolFloorPct,
          outVolFloorPct,
          reasons,
          summaryReason: reasons.join(' • ') || 'Optimizes joint simulation win probability & downside floor'
        });
      }

      // Pass 2: Any remaining unvisited changed slots (pure internal starter position swaps with no bench change)
      for (let i = 0; i < slots.length; i++) {
        if (visitedSlots.has(i)) continue;
        const currP = baselineLineup[i];
        const optP = candidateLineup[i];
        const currId = currP ? currP.playerId : '0';
        const optId = optP ? optP.playerId : '0';
        if (currId === optId) continue;
        visitedSlots.add(i);
        const projDelta = Number((((optP && optP.improvedProj) || 0) - ((currP && currP.improvedProj) || 0)).toFixed(2));
        swaps.push({
          slotIndex: i,
          outSlotIndex: i,
          inSlotIndex: i,
          slot: slots[i],
          outSlot: slots[i],
          inSlot: slots[i],
          outPlayer: currP,
          inPlayer: optP,
          isDoubleSwap: false,
          slideSteps: [],
          involvedSlotIndices: [i],
          isTrueAddition: optId !== '0' && !baseIds.has(optId),
          isTrueRemoval: currId === '0' || !candIds.has(currId),
          projDelta,
          sleeperDelta: 0,
          reasons: ['Internal positional slot swap'],
          summaryReason: 'Internal positional slot swap'
        });
      }

      return swaps;
    }

    const recommendedSwaps = computeSwapsAgainstBaseline(optimalCandidate.lineup, rawStarters);

    // Helper to check if a set of active players can legally fit into the league's 14 starter slots
    function checkLineupSlotValidity(activePlayersList) {
      const realList = activePlayersList.filter((p) => p && p.playerId && p.playerId !== '0');
      const usedSlot = new Array(slots.length).fill(false);
      // Sort most constrained players first
      const sorted = [...realList].sort((a, b) => {
        const cA = slots.filter((s) => isEligibleForSlot(a, s)).length;
        const cB = slots.filter((s) => isEligibleForSlot(b, s)).length;
        return cA - cB;
      });
      function matchPlayer(idx) {
        if (idx === sorted.length) return true;
        const p = sorted[idx];
        for (let s = 0; s < slots.length; s++) {
          if (!usedSlot[s] && isEligibleForSlot(p, slots[s])) {
            usedSlot[s] = true;
            if (matchPlayer(idx + 1)) return true;
            usedSlot[s] = false;
          }
        }
        return false;
      }
      const isValid = matchPlayer(0);
      return {
        isValid,
        note: isValid ? 'Valid 14-Slot Roster Fit' : 'Exceeds Positional Slot Cap (e.g. >4 RBs)'
      };
    }

    // Dynamic custom lineup evaluator (executes in <2ms on the precomputed 10,000 Cholesky & Independent simulation matrices)
    function evaluateCustomLineup(customLineupInput) {
      const resolvedLineup = slots.map((slotName, idx) => {
        const item = customLineupInput[idx];
        if (!item) {
          return { playerId: '0', fullName: 'Empty Slot', shortName: 'Empty', team: 'FA', position: slotName, slot: slotName, currentPts: 0, improvedProj: 0, sleeperProj: 0, sportsbookProj: 0, vegasMarketProj: 0, floor: 0, ceiling: 0 };
        }
        const pid = typeof item === 'string' ? item : String(item.playerId || '0');
        const fullPlayer = allRosterPlayersMap.get(pid) || (typeof item === 'object' ? item : null);
        if (!fullPlayer || pid === '0') {
          return { playerId: '0', fullName: 'Empty Slot', shortName: 'Empty', team: 'FA', position: slotName, slot: slotName, currentPts: 0, improvedProj: 0, sleeperProj: 0, sportsbookProj: 0, vegasMarketProj: 0, floor: 0, ceiling: 0 };
        }
        return { ...fullPlayer, slot: slotName };
      });

      const metrics = evaluateCandidateLineup(resolvedLineup, true);
      const { stackPairs, cannibalPairs, oppCorrelations } = analyzeLineupCorrelations(resolvedLineup);
      const swapsVsCurrent = computeSwapsAgainstBaseline(resolvedLineup, rawStarters);
      const swapsVsOptimal = computeSwapsAgainstBaseline(resolvedLineup, optimalCandidate.lineup);
      const slotValidity = checkLineupSlotValidity(resolvedLineup);

      return {
        lineup: resolvedLineup,
        metrics,
        stackPairs,
        cannibalPairs,
        oppCorrelations,
        swapsVsCurrent,
        swapsVsOptimal,
        slotValidity
      };
    }

    // Build Dynamic Lineup Presets so the user can 1-click inspect different lineup archetypes & same-team concentration profiles
    const ceilingStackCand = [...evaluatedCandidates].sort(
      (a, b) => (b.metrics.p90 + b.metrics.volatilityDeltaSd * 1.5) - (a.metrics.p90 + a.metrics.volatilityDeltaSd * 1.5)
    )[0] || optimalCandidate;

    const floorDiversifiedCand = [...evaluatedCandidates].sort(
      (a, b) => (b.metrics.p10 - b.metrics.volatilityDeltaSd * 1.5) - (a.metrics.p10 - a.metrics.volatilityDeltaSd * 1.5)
    )[0] || optimalCandidate;

    // Construct 3-Player Same-Team Concentration Test Lineups for any NFL team with >= 3 active offensive players on the roster
    const teamOffPoolMap = new Map();
    for (const p of activePool) {
      if (!p.team || p.team === 'FA' || ['DL', 'LB', 'DB'].includes(p.canonicalPos)) continue;
      if (!teamOffPoolMap.has(p.team)) teamOffPoolMap.set(p.team, []);
      teamOffPoolMap.get(p.team).push(p);
    }

    const lineupPresets = [
      {
        id: 'optimal',
        label: isPlayoffMode ? '🏆 #1 Playoff Optimal Lineup' : '🏆 #1 Optimal Vegas Lineup',
        subtitle: isPlayoffMode
          ? `2-Wk H2H Win ${(optimalCandidate.metrics.h2hWinProb * 100).toFixed(1)}% • ${optimalCandidate.metrics.expectedPts.toFixed(1)} pts`
          : `Max Expected Wins (${optimalCandidate.metrics.expectedWeeklyWins.toFixed(3)}) • ${optimalCandidate.metrics.expectedPts.toFixed(1)} pts`,
        lineup: alignedOptimalLineup
      },
      {
        id: 'current',
        label: '📋 Current Sleeper Lineup',
        subtitle: isPlayoffMode
          ? `Your Starters (${(currentSetMetrics.h2hWinProb * 100).toFixed(1)}% 2-Wk Win) • ${currentSetMetrics.expectedPts.toFixed(1)} pts`
          : `Your Live Starters (${currentSetMetrics.expectedWeeklyWins.toFixed(3)} E[Wins]) • ${currentSetMetrics.expectedPts.toFixed(1)} pts`,
        lineup: rawStarters
      },
      {
        id: 'ceiling_stack',
        label: '🚀 Max Ceiling / Stack Lineup',
        subtitle: `90th Percentile Ceiling: ${ceilingStackCand.metrics.p90.toFixed(1)} pts (σ = ${ceilingStackCand.metrics.stdDev.toFixed(1)})`,
        lineup: alignLineupSlotsWithCurrent(ceilingStackCand.lineup, rawStarters)
      },
      {
        id: 'floor_diversified',
        label: '🛡️ Diversified Floor Lineup',
        subtitle: `10th Percentile Floor: ${floorDiversifiedCand.metrics.p10.toFixed(1)} pts (σ = ${floorDiversifiedCand.metrics.stdDev.toFixed(1)})`,
        lineup: alignLineupSlotsWithCurrent(floorDiversifiedCand.lineup, rawStarters)
      }
    ];

    const threeStackTeams = [...teamOffPoolMap.entries()]
      .filter(([, tmPlayers]) => tmPlayers.length >= 3)
      .sort((a, b) => {
        const sumA = a[1].slice(0, 3).reduce((s, p) => s + (p.improvedProj || 0), 0);
        const sumB = b[1].slice(0, 3).reduce((s, p) => s + (p.improvedProj || 0), 0);
        return sumB - sumA;
      });

    for (const [tm, tmPlayers] of threeStackTeams) {
      const top3 = tmPlayers.slice(0, 3);
      const tempLineup = alignedOptimalLineup.map((p) => ({ ...p }));
      const presentIds = new Set(tempLineup.map((p) => p.playerId));
      for (const stackP of top3) {
        if (presentIds.has(stackP.playerId)) continue;
        let bestReplaceIdx = -1;
        let lowestPts = Infinity;
        for (let s = 0; s < slots.length; s++) {
          if (lockedSlots[s]) continue;
          if (!isEligibleForSlot(stackP, slots[s])) continue;
          const currInSlot = tempLineup[s];
          if (currInSlot && currInSlot.team === tm) continue;
          const pts = currInSlot ? currInSlot.improvedProj || 0 : 0;
          if (pts < lowestPts) {
            lowestPts = pts;
            bestReplaceIdx = s;
          }
        }
        if (bestReplaceIdx >= 0) {
          presentIds.delete(tempLineup[bestReplaceIdx]?.playerId);
          tempLineup[bestReplaceIdx] = { ...stackP, slot: slots[bestReplaceIdx] };
          presentIds.add(stackP.playerId);
        }
      }
      const concEval = evaluateCandidateLineup(tempLineup, false);
      lineupPresets.push({
        id: `same_team_3stack_${tm}`,
        label: `⚡ ${tm} 3-Player Stack (${top3.map((p) => p.shortName).join(' + ')})`,
        subtitle: `${concEval.expectedPts.toFixed(1)} pts • σ = ${concEval.stdDev.toFixed(1)} (Δσ ${concEval.volatilityDeltaSd >= 0 ? '+' : ''}${concEval.volatilityDeltaSd.toFixed(2)} pts)`,
        lineup: tempLineup
      });
    }

    const topCandidatesWithDist = evaluatedCandidates.slice(0, 6).map((c) => {
      const aligned = alignLineupSlotsWithCurrent(c.lineup, rawStarters);
      return {
        ...c,
        lineup: aligned,
        metrics: evaluateCandidateLineup(aligned, true)
      };
    });

    // Build full correlation matrix for all active skill/QB candidates on the target roster for visual display
    const displayPool = activePool.slice(0, 12);
    const rosterCorrMatrix = {
      players: displayPool.map((p) => ({
        playerId: p.playerId,
        shortName: p.shortName,
        fullName: p.fullName,
        team: p.team,
        position: p.position,
        improvedProj: p.improvedProj,
        sleeperProj: p.sleeperProj,
        sportsbookProj: p.sportsbookProj
      })),
      matrix: displayPool.map((pA) =>
        displayPool.map((pB) => computePairwisePlayerCorrelation(pA, pB))
      )
    };

    return {
      computeTimeMs: Date.now() - startMs,
      numSims,
      objective,
      slots,
      targetRosterId: targetRoster.rosterId,
      targetTeamName: targetRoster.teamName,
      oppTeamName: oppRoster ? oppRoster.teamName : 'Opponent',
      oppProjectedPts: oppRoster ? oppRoster.improvedTotalProj : 0,
      currentStarters: rawStarters,
      currentSetMetrics,
      sleeperMaxLineup,
      sleeperMaxMetrics,
      optimalCandidate,
      topCandidates: topCandidatesWithDist,
      lineupPresets,
      evaluateCustomLineup,
      isEligibleForSlot,
      isPlayerLocked,
      lockedSlots,
      lockedStarterCount: lockedSlots.filter(Boolean).length,
      optFlags,
      adaptivePosture,
      recommendedSwaps,
      rosterCorrMatrix,
      allRosterPlayers: rosterPool.sort((a, b) => b.improvedProj - a.improvedProj)
    };
  }

  function recomputeLeagueFromRosters(baseData, rostersData) {
    for (const r of rostersData) {
      let currentPtsSum = 0;
      let pregameTotalProj = 0;
      let sleeperTotalProj = 0;
      let improvedTotalProj = 0;
      let playersCompleted = 0;
      let playersInProgress = 0;
      let playersYetToPlay = 0;
      let playersOnByeOrOut = 0;
      let totalRemLinear = 0;

      for (const m of r.starters) {
        currentPtsSum += m.currentPts;
        pregameTotalProj += m.pregameProj;
        sleeperTotalProj += m.sleeperProj;
        improvedTotalProj += m.improvedProj;
        totalRemLinear += m.factors.linearRemFrac;

        const isOut = ['Out', 'IR', 'Doubtful', 'Suspension', 'COV'].includes(m.injuryStatus);
        if (m.gameStatus === 'bye' || (isOut && m.gameStatus !== 'complete')) {
          playersOnByeOrOut++;
        }
        if (m.gameStatus === 'in_game') playersInProgress++;
        else if (m.gameStatus === 'pre_game') playersYetToPlay++;
        else playersCompleted++;
      }

      r.currentPts = Number(currentPtsSum.toFixed(2));
      r.pregameTotalProj = Number(pregameTotalProj.toFixed(2));
      r.sleeperTotalProj = Number(sleeperTotalProj.toFixed(2));
      r.improvedTotalProj = Number(improvedTotalProj.toFixed(2));
      r.projDeltaVsSleeper = Number((improvedTotalProj - sleeperTotalProj).toFixed(2));
      r.playersCompleted = playersCompleted;
      r.playersInProgress = playersInProgress;
      r.playersYetToPlay = playersYetToPlay;
      r.playersOnByeOrOut = playersOnByeOrOut;
      r.pctComplete = Number((((r.starters.length - totalRemLinear) / Math.max(1, r.starters.length)) * 100).toFixed(1));
    }

    const simOutput = runJointLeagueSimulation(rostersData, 10000);
    const simByRoster = new Map(simOutput.teamSimResults.map((s) => [s.rosterId, s]));
    for (const r of rostersData) {
      r.simulation = simByRoster.get(r.rosterId);
    }

    const matchupsById = new Map();
    for (const r of rostersData) {
      if (!matchupsById.has(r.matchupId)) matchupsById.set(r.matchupId, []);
      matchupsById.get(r.matchupId).push(r);
    }

    const matchupCards = Array.from(matchupsById.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([matchupId, pair]) => ({
        matchupId,
        teamA: pair[0],
        teamB: pair[1] || null
      }));

    const medianLeaderboard = [...rostersData]
      .sort((a, b) => b.improvedTotalProj - a.improvedTotalProj || b.currentPts - a.currentPts)
      .map((r, idx) => ({
        rank: idx + 1,
        rosterId: r.rosterId,
        matchupId: r.matchupId,
        teamName: r.teamName,
        ownerName: r.ownerName,
        avatarUrl: r.avatarUrl,
        record: `${r.wins}-${r.losses}${r.ties ? `-${r.ties}` : ''}`,
        currentPts: r.currentPts,
        sleeperTotalProj: r.sleeperTotalProj,
        improvedTotalProj: r.improvedTotalProj,
        projDeltaVsSleeper: r.projDeltaVsSleeper,
        vsExpectedMedian: Number((r.improvedTotalProj - simOutput.leagueMedian.expectedMedianImproved).toFixed(2)),
        playersCompleted: r.playersCompleted,
        playersInProgress: r.playersInProgress,
        playersYetToPlay: r.playersYetToPlay,
        playersOnByeOrOut: r.playersOnByeOrOut,
        autoSubCount: r.autoSubCount || 0,
        pctComplete: r.pctComplete,
        simulation: r.simulation
      }));

    return {
      ...baseData,
      rostersData,
      leagueMedian: simOutput.leagueMedian,
      matchups: matchupCards,
      medianLeaderboard
    };
  }

  function applyAutoSubForByeOrOut(rostersData) {
    return rostersData.map((r) => {
      const clonedStarters = r.rawStarters.map((p) => ({ ...p, autoSubFor: null }));
      const availableBench = r.rawBench.map((p) => ({ ...p }));
      const usedBenchIds = new Set();
      let autoSubCount = 0;

      for (let i = 0; i < clonedStarters.length; i++) {
        const st = clonedStarters[i];
        const isOut = ['Out', 'IR', 'Doubtful', 'Suspension', 'COV'].includes(st.injuryStatus);
        const needsSub = st.gameStatus === 'bye' || (isOut && st.gameStatus === 'pre_game');
        if (!needsSub) continue;

        const slot = st.slot;
        let bestCandidate = null;
        for (const b of availableBench) {
          if (usedBenchIds.has(b.playerId)) continue;
          if (isPlayerLocked(b)) continue;
          const bOut = ['Out', 'IR', 'Doubtful', 'Suspension', 'COV'].includes(b.injuryStatus);
          if (b.gameStatus === 'bye' || bOut || b.improvedProj <= 0.5) continue;
          if (isEligibleForSlot(b, slot)) {
            if (!bestCandidate || b.improvedProj > bestCandidate.improvedProj) {
              bestCandidate = b;
            }
          }
        }

        if (bestCandidate) {
          usedBenchIds.add(bestCandidate.playerId);
          const reasonTag = st.gameStatus === 'bye' ? 'BYE' : st.injuryStatus;
          clonedStarters[i] = {
            ...bestCandidate,
            slot,
            autoSubFor: `${st.shortName} (${reasonTag})`
          };
          autoSubCount++;
        }
      }

      const remainingBench = availableBench.filter((b) => !usedBenchIds.has(b.playerId));
      return {
        ...r,
        starters: clonedStarters,
        bench: remainingBench,
        autoSubCount
      };
    });
  }

  /**
   * Fetch prior completed weeks (up to 4 prior weeks: max(1, activeWeek - 4) .. activeWeek - 1)
   * and attach a Rolling Multi-Week Empirical Floor & Consistency Profile (`p.empiricalProfile`)
   * to every rostered player with zero hindsight leakage.
   */
  async function fetchAndAttachRollingEmpiricalProfiles(leagueId, activeWeek, rostersData) {
    if (!activeWeek || activeWeek <= 1 || !Array.isArray(rostersData)) return;
    const startW = Math.max(1, activeWeek - 4);
    const priorWeeks = [];
    for (let w = startW; w < activeWeek; w++) priorWeeks.push(w);
    if (!priorWeeks.length) return;

    const priorMatchupsByWeek = await Promise.all(
      priorWeeks.map((w) =>
        fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/matchups/${w}`, {}, 3600000).catch(() => [])
      )
    );

    const playerHistoryMap = new Map();
    for (let idx = 0; idx < priorWeeks.length; idx++) {
      const mList = priorMatchupsByWeek[idx] || [];
      for (const m of mList) {
        const ptsMap = m.players_points || {};
        const stSet = new Set((m.starters || []).map(String));
        for (const [pid, rawPts] of Object.entries(ptsMap)) {
          const pts = Number(rawPts || 0);
          // Count game as active if player scored > 0.5 pts or was in a starting lineup
          if (pts > 0.5 || stSet.has(String(pid))) {
            if (!playerHistoryMap.has(String(pid))) playerHistoryMap.set(String(pid), []);
            playerHistoryMap.get(String(pid)).push(pts);
          }
        }
      }
    }

    const annotatePlayer = (p) => {
      if (!p || !p.playerId || p.playerId === '0') return;
      const rawScores = playerHistoryMap.get(String(p.playerId)) || [];
      const scores = rawScores.filter((x) => x > 1.5);
      if (scores.length < 1) {
        p.empiricalProfile = null;
        return;
      }
      const k = scores.length;
      const empMean = Number((scores.reduce((s, x) => s + x, 0) / k).toFixed(2));
      const sorted = [...scores].sort((a, b) => a - b);
      const q25Idx = 0.25 * (k - 1);
      const lo = Math.floor(q25Idx);
      const hi = Math.min(k - 1, lo + 1);
      const frac = q25Idx - lo;
      const empP25Floor = Number((sorted[lo] + frac * (sorted[hi] - sorted[lo])).toFixed(2));
      const empMinFloor = Number(sorted[0].toFixed(2));
      const empSd = Number(Math.sqrt(scores.reduce((s, x) => s + Math.pow(x - empMean, 2), 0) / k).toFixed(2));
      const empFloorRatio = empMean > 1.0 ? Number(Math.max(0.30, Math.min(0.95, empP25Floor / empMean)).toFixed(3)) : 0.65;
      const baseRef = Math.max(4.0, p.pregameProj || p.improvedProj || 8.0);
      const empConsistency = Number((scores.filter((x) => x >= 0.75 * baseRef).length / k).toFixed(2));
      const last2Scores = scores.slice(-2);
      const hotStreakLast2 = last2Scores.length === 2 && last2Scores[0] >= baseRef * 1.08 && last2Scores[1] >= baseRef * 1.15;
      const empFloorEdge = Number((empP25Floor - baseRef).toFixed(2));

      p.empiricalProfile = {
        empGames: k,
        empMean,
        empP25Floor,
        empMinFloor,
        empSd,
        empFloorRatio,
        empConsistency,
        hotStreakLast2,
        empFloorEdge,
        recentScores: scores
      };
    };

    for (const r of rostersData) {
      for (const p of (r.rawStarters || [])) annotatePlayer(p);
      for (const p of (r.rawBench || [])) annotatePlayer(p);
      for (const p of (r.starters || [])) annotatePlayer(p);
      for (const p of (r.bench || [])) annotatePlayer(p);
    }
  }

  async function getLeagueLiveState(leagueId = DEFAULT_LEAGUE_ID, requestedWeek = null, forceRefresh = false, autoSubByeOut = false, marketWeight = 1.0, marketSource = 'consensus') {
    const startMs = Date.now();
    // Keep live scores/stats/game-clocks fresh (<7.5s with CDN/browser cache-busting) while caching static metadata & props
    const liveTtl = forceRefresh ? 0 : 7500;
    const metaTtl = 120000;

    const [nflState, league, users, rosters, udByName, owsFeed, espnBoard] = await Promise.all([
      fetchJson('https://api.sleeper.app/v1/state/nfl', {}, liveTtl),
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}`, {}, metaTtl),
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/users`, {}, metaTtl),
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/rosters`, {}, liveTtl),
      fetchUnderdogNflMap(180000).catch(() => new Map()),
      fetchJson(OWS_SPORTSBOOK_URL, {}, 180000).catch(() => null),
      fetchJson(ESPN_SCOREBOARD_URL, {}, 60000).catch(() => null)
    ]);

    const season = league.season || nflState.season || '2026';
    const currentNflWeek = Number(nflState.display_week || nflState.week || league.settings?.leg || 8);
    const activeWeek = Number(requestedWeek || currentNflWeek);

    const canonicalPosQuery = 'position[]=DB&position[]=DL&position[]=LB&position[]=QB&position[]=RB&position[]=TE&position[]=WR&season_type=regular';
    const graphqlQuery = JSON.stringify({
      query: `query batch_scores { scores(sport: "nfl", season_type: "regular", season: "${season}", week: ${activeWeek}) { game_id status metadata date start_time } }`
    });

    const [matchups, projections, stats, scoresResp, idpEmpMap] = await Promise.all([
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/matchups/${activeWeek}`, {}, liveTtl),
      fetchJson(`https://api.sleeper.com/projections/nfl/${season}/${activeWeek}?${canonicalPosQuery}`, {}, metaTtl),
      fetchJson(`https://api.sleeper.com/stats/nfl/${season}/${activeWeek}?${canonicalPosQuery}`, {}, liveTtl),
      fetchJson('https://api.sleeper.com/graphql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: graphqlQuery
      }, liveTtl),
      fetchPriorIdpEmpiricalRates(season, activeWeek).catch(() => new Map())
    ]);

    // Build external game odds & sportsbook player prop maps (when activeWeek matches current week)
    const externalOddsMap = {};
    const sbPropsByName = new Map();
    const isCurrentWeek = activeWeek === currentNflWeek;

    if (espnBoard && Array.isArray(espnBoard.events)) {
      for (const ev of espnBoard.events) {
        const comp = ev.competitions?.[0];
        const odds = comp?.odds?.[0];
        if (!comp || !odds) continue;
        const competitors = comp.competitors || [];
        const homeComp = competitors.find((c) => c.homeAway === 'home');
        const awayComp = competitors.find((c) => c.homeAway === 'away');
        const homeAbbr = normalizeTeamCode(homeComp?.team?.abbreviation);
        const awayAbbr = normalizeTeamCode(awayComp?.team?.abbreviation);
        if (homeAbbr && awayAbbr) {
          const entry = {
            homeTeam: homeAbbr,
            awayTeam: awayAbbr,
            total: Number(odds.overUnder || 45.5),
            homeSpread: Number(odds.spread || 0)
          };
          externalOddsMap[homeAbbr] = entry;
          externalOddsMap[awayAbbr] = entry;
        }
      }
    }

    if (owsFeed && Number(owsFeed.week) === activeWeek) {
      for (const g of (owsFeed.games || [])) {
        const homeAbbr = normalizeTeamCode(g.home);
        const awayAbbr = normalizeTeamCode(g.away);
        const favAbbr = normalizeTeamCode(g.fav);
        const spreadMag = Math.abs(Number(g.spread || 0));
        const homeSpread = favAbbr === homeAbbr ? -spreadMag : (favAbbr === awayAbbr ? spreadMag : 0);
        const entry = {
          homeTeam: homeAbbr,
          awayTeam: awayAbbr,
          total: Number(g.total || 45.5),
          homeSpread
        };
        externalOddsMap[homeAbbr] = entry;
        externalOddsMap[awayAbbr] = entry;
      }
      for (const p of (owsFeed.players || [])) {
        sbPropsByName.set(normalizePlayerName(p.n), p);
      }
    }

    const scoresList = scoresResp?.data?.scores || [];
    const gameStatesByTeam = {};
    const allGames = [];

    for (const g of scoresList) {
      const gs = analyzeGameState(g, externalOddsMap);
      allGames.push(gs);
      if (gs.homeTeam) gameStatesByTeam[gs.homeTeam] = gs;
      if (gs.awayTeam) gameStatesByTeam[gs.awayTeam] = gs;
    }

    const projMap = new Map();
    if (Array.isArray(projections)) {
      for (const p of projections) projMap.set(String(p.player_id), p);
    }
    const statMap = new Map();
    if (Array.isArray(stats)) {
      for (const s of stats) statMap.set(String(s.player_id), s);
    }

    const userMap = new Map(users.map((u) => [u.user_id, u]));
    const rosterMap = new Map(rosters.map((r) => [r.roster_id, r]));
    const scoringSettings = league.scoring_settings || {};
    const starterSlots = (league.roster_positions || []).filter((p) => p !== 'BN');

    const allRosteredIds = new Set();
    for (const r of rosters) {
      for (const pid of (r.players || [])) allRosteredIds.add(String(pid));
      for (const pid of (r.starters || [])) if (pid && String(pid) !== '0') allRosteredIds.add(String(pid));
    }
    for (const m of matchups) {
      for (const pid of (m.players || [])) allRosteredIds.add(String(pid));
      for (const pid of (m.starters || [])) if (pid && String(pid) !== '0') allRosteredIds.add(String(pid));
    }

    const buildLeaguePlayer = (pidStr, actualPts, slotName) => {
      const pEntry = projMap.get(pidStr);
      const sEntry = statMap.get(pidStr);
      const pInfo = pEntry?.player || sEntry?.player || {};
      const fullName = `${pInfo.first_name || ''} ${pInfo.last_name || ''}`.trim();
      const normKey = normalizePlayerName(fullName);
      const sbEntry = sbPropsByName.get(normKey) || null;
      const udEntry = (isCurrentWeek && udByName) ? (udByName.get(normKey) || null) : null;
      const team = normalizeTeamCode(pEntry?.team || sEntry?.team || pInfo.team || 'FA');
      const gs = gameStatesByTeam[team] || null;
      // For in-game players during the live week, prefer Sleeper's 4-second live stats feed (exact scoring parity)
      // over the slower 60-second matchups aggregation so live plays reflect immediately.
      let liveActualPts = actualPts;
      if (isCurrentWeek && gs && gs.status === 'in_game' && sEntry && sEntry.stats && Object.keys(sEntry.stats).length > 0) {
        liveActualPts = Number(computeCustomPoints(sEntry.stats, scoringSettings).toFixed(2));
      }
      const modeled = modelPlayer(pidStr, liveActualPts, pEntry, sEntry, gs, scoringSettings, sbEntry, marketWeight, udEntry, marketSource, idpEmpMap.get(pidStr) || null);
      modeled.slot = slotName;
      return modeled;
    };

    let rostersData = matchups.map((m) => {
      const r = rosterMap.get(m.roster_id) || {};
      const u = userMap.get(r.owner_id) || {};
      const teamName = u.metadata?.team_name || u.display_name || `Team ${m.roster_id}`;
      const ownerName = u.display_name || `User ${m.roster_id}`;
      const avatarUrl = u.metadata?.avatar || (u.avatar ? `https://sleepercdn.com/avatars/thumbs/${u.avatar}` : null);

      // For current week, prefer live roster starters/players when updated on Sleeper
      const starterIds = (isCurrentWeek && r.starters && r.starters.length ? r.starters : (m.starters && m.starters.length ? m.starters : (r.starters || []))).map(String);
      const allPlayerIds = Array.from(new Set([...(r.players || []).map(String), ...(m.players || []).map(String)]));
      const starterPts = m.starters_points || [];
      const playersPoints = m.players_points || {};

      const starters = starterIds.map((pidStr, idx) => {
        const actualPts = playersPoints[pidStr] !== undefined
          ? playersPoints[pidStr]
          : (starterPts[idx] !== undefined ? starterPts[idx] : 0);
        return buildLeaguePlayer(pidStr, actualPts, starterSlots[idx] || 'FLEX');
      });

      const starterSet = new Set(starterIds.filter((id) => id !== '0'));
      const benchIds = allPlayerIds.filter((pid) => !starterSet.has(pid));
      const bench = benchIds
        .map((pidStr) => buildLeaguePlayer(pidStr, playersPoints[pidStr] ?? 0, 'BN'))
        .sort((a, b) => b.improvedProj - a.improvedProj);

      return {
        rosterId: m.roster_id,
        matchupId: m.matchup_id,
        teamName,
        ownerName,
        avatarUrl,
        division: r.settings?.division || 1,
        wins: r.settings?.wins || 0,
        losses: r.settings?.losses || 0,
        ties: r.settings?.ties || 0,
        fptsSeason: Number(((r.settings?.fpts || 0) + (r.settings?.fpts_decimal || 0) / 100).toFixed(2)),
        rawStarters: starters,
        rawBench: bench,
        starters,
        bench,
        autoSubCount: 0
      };
    });

    // Build Waiver Wire IDP Pool (All unrostered DL, LB, DB players with Week projections / Underdog IDP Props / Vegas lines)
    const waiverIdpPlayers = [];
    for (const [pidStr, pEntry] of projMap.entries()) {
      if (allRosteredIds.has(pidStr)) continue;
      const pInfo = pEntry?.player || {};
      const cPos = canonicalPos(pInfo.position);
      const fPos = (pInfo.fantasy_positions || [pInfo.position]).map(canonicalPos);
      const isIdp = ['DL', 'LB', 'DB'].includes(cPos) || fPos.some((fp) => ['DL', 'LB', 'DB'].includes(fp));
      if (!isIdp) continue;
      const prePts = computeCustomPoints(pEntry.stats || {}, scoringSettings);
      if (prePts < 2.2) continue;
      const modeled = buildLeaguePlayer(pidStr, 0, cPos);
      if (modeled.improvedProj >= 2.2 || (modeled.sportsbookProj || 0) >= 2.2) {
        waiverIdpPlayers.push(modeled);
      }
    }
    waiverIdpPlayers.sort((a, b) => {
      const aActive = a.gameStatus === 'pre_game' ? 1 : 0;
      const bActive = b.gameStatus === 'pre_game' ? 1 : 0;
      if (bActive !== aActive) return bActive - aActive;
      return b.improvedProj - a.improvedProj || (b.sportsbookProj ?? 0) - (a.sportsbookProj ?? 0);
    });

    await fetchAndAttachRollingEmpiricalProfiles(leagueId, activeWeek, rostersData);

    if (autoSubByeOut) {
      rostersData = applyAutoSubForByeOrOut(rostersData);
    }

    const baseData = {
      timestamp: new Date().toISOString(),
      computeTimeMs: Date.now() - startMs,
      autoSubByeOut,
      marketWeight,
      marketSource,
      sportsbookWeekLoaded: owsFeed ? Number(owsFeed.week) : null,
      underdogPlayersLoaded: udByName ? udByName.size : 0,
      waiverIdpPlayers: waiverIdpPlayers.slice(0, 80),
      league: {
        leagueId: league.league_id,
        name: league.name,
        season,
        week: activeWeek,
        currentNflWeek,
        playoffWeekStart: league.settings?.playoff_week_start || 14,
        playoffType: league.settings?.playoff_type ?? 0,
        totalRosters: league.total_rosters,
        leagueAverageMatch: Boolean(league.settings?.league_average_match),
        divisions: {
          1: league.metadata?.division_1 || 'Division 1',
          2: league.metadata?.division_2 || 'Division 2'
        },
        starterSlots,
        scoringSettings
      },
      nflGames: allGames
    };

    const result = recomputeLeagueFromRosters(baseData, rostersData);
    result.computeTimeMs = Date.now() - startMs;
    return result;
  }

  /**
   * Reconstruct the exact Pregame State of any historical week (e.g. Weeks 1..7)
   * with zero hindsight leakage for pregame projections/odds, while attaching
   * `realizedActualPts` to every player for ex-post backtest evaluation.
   */
  async function getPregameHistoricalWeekState(leagueId = DEFAULT_LEAGUE_ID, week = 1, marketWeight = 1.0) {
    const startMs = Date.now();
    const longTtl = 3600000; // 1 hour cache for completed historical weeks

    const [nflState, league, users, rosters] = await Promise.all([
      fetchJson('https://api.sleeper.app/v1/state/nfl', {}, 60000),
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}`, {}, longTtl),
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/users`, {}, longTtl),
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/rosters`, {}, longTtl)
    ]);

    const season = league.season || nflState.season || '2026';
    const currentNflWeek = Number(nflState.display_week || nflState.week || league.settings?.leg || 8);
    const activeWeek = Number(week);

    const canonicalPosQuery = 'position[]=DB&position[]=DL&position[]=LB&position[]=QB&position[]=RB&position[]=TE&position[]=WR&season_type=regular';
    const graphqlQuery = JSON.stringify({
      query: `query batch_scores { scores(sport: "nfl", season_type: "regular", season: "${season}", week: ${activeWeek}) { game_id status metadata date start_time } }`
    });

    const [matchups, projections, scoresResp, idpEmpMap] = await Promise.all([
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/matchups/${activeWeek}`, {}, longTtl),
      fetchJson(`https://api.sleeper.com/projections/nfl/${season}/${activeWeek}?${canonicalPosQuery}`, {}, longTtl),
      fetchJson('https://api.sleeper.com/graphql', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: graphqlQuery
      }, longTtl),
      fetchPriorIdpEmpiricalRates(season, activeWeek).catch(() => new Map())
    ]);

    // Derive pregame implied game totals from each team's QB1 + top skill projections + historical metadata.spread
    const teamPlayersByTeam = {};
    const projMap = new Map();
    if (Array.isArray(projections)) {
      for (const p of projections) {
        projMap.set(String(p.player_id), p);
        const t = normalizeTeamCode(p.team || p.player?.team || '');
        if (!t || !p.stats) continue;
        if (!teamPlayersByTeam[t]) teamPlayersByTeam[t] = [];
        teamPlayersByTeam[t].push(p);
      }
    }

    const teamOffProj = {};
    for (const [t, pList] of Object.entries(teamPlayersByTeam)) {
      const qbs = pList.filter((x) => x.player?.position === 'QB').sort((a, b) => (b.stats.pass_yd || 0) - (a.stats.pass_yd || 0));
      const rbs = pList.filter((x) => x.player?.position === 'RB').sort((a, b) => (b.stats.rush_yd || 0) - (a.stats.rush_yd || 0));
      const qb1 = qbs[0]?.stats || {};
      const rb1 = rbs[0]?.stats || {};
      const rb2 = rbs[1]?.stats || {};
      const passTd = Number(qb1.pass_td || 1.35);
      const passYd = Number(qb1.pass_yd || 215);
      const rushTd = Number(rb1.rush_td || 0.45) + Number(rb2.rush_td || 0.20) + Number(qb1.rush_td || 0.15);
      const rushYd = Number(rb1.rush_yd || 60) + Number(rb2.rush_yd || 28) + Number(qb1.rush_yd || 15);
      teamOffProj[t] = { passTd, rushTd, passYd, rushYd };
    }

    const externalOddsMap = {};
    const scoresList = scoresResp?.data?.scores || [];
    for (const g of scoresList) {
      const meta = g.metadata || {};
      const homeTeam = normalizeTeamCode(meta.home_team || '');
      const awayTeam = normalizeTeamCode(meta.away_team || '');
      if (!homeTeam || !awayTeam) continue;
      const hOff = teamOffProj[homeTeam] || { passTd: 1.4, rushTd: 0.8, passYd: 220, rushYd: 105 };
      const aOff = teamOffProj[awayTeam] || { passTd: 1.4, rushTd: 0.8, passYd: 220, rushYd: 105 };
      const hEstPts = 6.8 * (hOff.passTd + hOff.rushTd) + 0.012 * (hOff.passYd + hOff.rushYd) + 3.0;
      const aEstPts = 6.8 * (aOff.passTd + aOff.rushTd) + 0.012 * (aOff.passYd + aOff.rushYd) + 3.0;
      const estTotal = Math.max(38.5, Math.min(52.5, Number((hEstPts + aEstPts).toFixed(1))));
      const slpSpread = meta.spread || meta.pickem_spread || {};
      const homeSpread = slpSpread[homeTeam] !== undefined ? Number(slpSpread[homeTeam]) : Number((aEstPts - hEstPts).toFixed(1));
      const entry = {
        homeTeam,
        awayTeam,
        total: estTotal,
        homeSpread
      };
      externalOddsMap[homeTeam] = entry;
      externalOddsMap[awayTeam] = entry;
    }

    const gameStatesByTeam = {};
    const allGames = [];
    for (const g of scoresList) {
      const gs = analyzeGameState(g, externalOddsMap, true); // asOfPregame = true!
      allGames.push(gs);
      if (gs.homeTeam) gameStatesByTeam[gs.homeTeam] = gs;
      if (gs.awayTeam) gameStatesByTeam[gs.awayTeam] = gs;
    }

    const userMap = new Map(users.map((u) => [u.user_id, u]));
    const rosterMap = new Map(rosters.map((r) => [r.roster_id, r]));
    const scoringSettings = league.scoring_settings || {};
    const starterSlots = (league.roster_positions || []).filter((p) => p !== 'BN');

    const rostersData = matchups.map((m) => {
      const r = rosterMap.get(m.roster_id) || {};
      const u = userMap.get(r.owner_id) || {};
      const teamName = u.metadata?.team_name || u.display_name || `Team ${m.roster_id}`;
      const ownerName = u.display_name || `User ${m.roster_id}`;
      const avatarUrl = u.metadata?.avatar || (u.avatar ? `https://sleepercdn.com/avatars/thumbs/${u.avatar}` : null);

      const starterIds = (m.starters && m.starters.length ? m.starters : (r.starters || [])).map(String);
      const allPlayerIds = (m.players && m.players.length ? m.players : (r.players || [])).map(String);
      const starterPts = m.starters_points || [];
      const playersPoints = m.players_points || {};

      const buildHistoricalPregamePlayer = (pidStr, realizedPts, slotName) => {
        const rawPEntry = projMap.get(pidStr);
        // Prevent current-week injury status on `player` metadata from zeroing out a player who had positive pregame projections in Week `w`
        let pEntry = rawPEntry;
        if (rawPEntry && rawPEntry.player) {
          const preProj = computeCustomPoints(rawPEntry.stats || {}, scoringSettings);
          pEntry = {
            ...rawPEntry,
            player: {
              ...rawPEntry.player,
              injury_status: preProj > 0.5 ? null : rawPEntry.player.injury_status
            }
          };
        }
        const team = normalizeTeamCode(pEntry?.team || pEntry?.player?.team || 'FA');
        const gs = gameStatesByTeam[team] || null;
        // Pass actualPts = 0 and statEntry = null so modelPlayer runs 100% pregame!
        const modeled = modelPlayer(pidStr, 0, pEntry, null, gs, scoringSettings, null, marketWeight, null, 'consensus', idpEmpMap.get(pidStr) || null);
        modeled.slot = slotName;
        modeled.realizedActualPts = Number((realizedPts ?? 0).toFixed(2));
        return modeled;
      };

      const starters = starterIds.map((pidStr, idx) => {
        const realizedPts = starterPts[idx] !== undefined ? starterPts[idx] : (playersPoints[pidStr] ?? 0);
        return buildHistoricalPregamePlayer(pidStr, realizedPts, starterSlots[idx] || 'FLEX');
      });

      const starterSet = new Set(starterIds.filter((id) => id !== '0'));
      const benchIds = allPlayerIds.filter((pid) => !starterSet.has(pid));
      const bench = benchIds
        .map((pidStr) => buildHistoricalPregamePlayer(pidStr, playersPoints[pidStr] ?? 0, 'BN'))
        .sort((a, b) => b.improvedProj - a.improvedProj);

      const realizedTeamPts = Number((m.points !== undefined ? m.points : starters.reduce((a, b) => a + b.realizedActualPts, 0)).toFixed(2));

      return {
        rosterId: m.roster_id,
        matchupId: m.matchup_id,
        teamName,
        ownerName,
        avatarUrl,
        division: r.settings?.division || 1,
        wins: r.settings?.wins || 0,
        losses: r.settings?.losses || 0,
        ties: r.settings?.ties || 0,
        realizedTeamPts,
        rawStarters: starters,
        rawBench: bench,
        starters,
        bench,
        autoSubCount: 0
      };
    });

    await fetchAndAttachRollingEmpiricalProfiles(leagueId, activeWeek, rostersData);

    const histRosteredIds = new Set();
    for (const m of matchups) {
      for (const pid of (m.players || [])) histRosteredIds.add(String(pid));
      for (const pid of (m.starters || [])) if (pid && String(pid) !== '0') histRosteredIds.add(String(pid));
    }
    const histWaiverIdps = [];
    for (const [pidStr, rawPEntry] of projMap.entries()) {
      if (histRosteredIds.has(pidStr)) continue;
      const pInfo = rawPEntry?.player || {};
      const cPos = canonicalPos(pInfo.position);
      const fPos = (pInfo.fantasy_positions || [pInfo.position]).map(canonicalPos);
      const isIdp = ['DL', 'LB', 'DB'].includes(cPos) || fPos.some((fp) => ['DL', 'LB', 'DB'].includes(fp));
      if (!isIdp) continue;
      const prePts = computeCustomPoints(rawPEntry.stats || {}, scoringSettings);
      if (prePts < 2.2) continue;
      const team = normalizeTeamCode(rawPEntry?.team || pInfo.team || 'FA');
      const gs = gameStatesByTeam[team] || null;
      const pEntry = {
        ...rawPEntry,
        player: { ...pInfo, injury_status: prePts > 0.5 ? null : pInfo.injury_status }
      };
      const modeled = modelPlayer(pidStr, 0, pEntry, null, gs, scoringSettings, null, marketWeight, null, 'consensus', idpEmpMap.get(pidStr) || null);
      modeled.slot = cPos;
      if (modeled.improvedProj >= 2.2) histWaiverIdps.push(modeled);
    }
    histWaiverIdps.sort((a, b) => (b.sportsbookProj ?? b.improvedProj) - (a.sportsbookProj ?? a.improvedProj) || b.improvedProj - a.improvedProj);

    const baseData = {
      timestamp: new Date().toISOString(),
      computeTimeMs: Date.now() - startMs,
      autoSubByeOut: false,
      marketWeight,
      isHistoricalPregame: true,
      waiverIdpPlayers: histWaiverIdps.slice(0, 80),
      league: {
        leagueId: league.league_id,
        name: league.name,
        season,
        week: activeWeek,
        currentNflWeek,
        playoffWeekStart: league.settings?.playoff_week_start || 14,
        playoffType: league.settings?.playoff_type ?? 0,
        totalRosters: league.total_rosters,
        leagueAverageMatch: Boolean(league.settings?.league_average_match),
        divisions: {
          1: league.metadata?.division_1 || 'Division 1',
          2: league.metadata?.division_2 || 'Division 2'
        },
        starterSlots,
        scoringSettings
      },
      nflGames: allGames
    };

    return recomputeLeagueFromRosters(baseData, rostersData);
  }

  /**
   * Run a full multi-week Historical Backtest (Weeks 1 .. currentNflWeek-1) comparing:
   *  1) Actual Manager-Set Lineup vs. Naive Sleeper Static-Max vs. Tool Optimal Lineup vs. Hindsight Best-Ball
   *  2) Our Pregame Model Expectations (Expected Points, p10-p90 CI, H2H Win %, Median Win %, Expected Median Cutoff)
   *     against Actual Realized Outcomes & Sleeper's Baseline Expectations.
   */
  async function runHistoricalBacktest(leagueId = DEFAULT_LEAGUE_ID, targetRosterId = 3, options = {}) {
    const startMs = Date.now();
    const marketWeight = options.marketWeight !== undefined ? Number(options.marketWeight) : 1.0;
    const objective = options.objective || 'total_wins';

    const nflState = await fetchJson('https://api.sleeper.app/v1/state/nfl', {}, 60000);
    const currentNflWeek = Number(nflState.display_week || nflState.week || 8);
    const maxCompletedWeek = Math.max(1, (options.throughWeek || (currentNflWeek - 1)));

    const weekNumbers = [];
    for (let w = 1; w <= maxCompletedWeek; w++) weekNumbers.push(w);

    // Fetch all historical weeks in parallel
    const pregameStates = await Promise.all(
      weekNumbers.map((w) => getPregameHistoricalWeekState(leagueId, w, marketWeight))
    );

    const weeklyResults = [];
    const perTeamStatsMap = new Map();
    let leagueBrierH2hToolSum = 0;
    let leagueBrierH2hSlpSum = 0;
    let leagueBrierMedToolSum = 0;
    let leagueBrierMedSlpSum = 0;
    let leagueMaePtsToolSum = 0;
    let leagueMaePtsSlpSum = 0;
    let leagueCi80CoveredCount = 0;
    let totalTeamWeeks = 0;

    for (let idx = 0; idx < pregameStates.length; idx++) {
      const w = weekNumbers[idx];
      const state = pregameStates[idx];
      const slots = state.league.starterSlots || [];

      // Actual realized scores for all 10 teams in Week w
      const allRealizedScores = state.rostersData.map((r) => ({
        rosterId: r.rosterId,
        matchupId: r.matchupId,
        teamName: r.teamName,
        realizedPts: r.realizedTeamPts
      }));
      const sortedActual = [...allRealizedScores].sort((a, b) => b.realizedPts - a.realizedPts);
      const actualMedianCutoff = Number((0.5 * (sortedActual[4].realizedPts + sortedActual[5].realizedPts)).toFixed(2));

      // Accumulate league-wide calibration stats across all 10 teams in Week w
      for (const r of state.rostersData) {
        const opp = state.rostersData.find((x) => x.matchupId === r.matchupId && x.rosterId !== r.rosterId);
        const actualH2hWin = opp ? (r.realizedTeamPts > opp.realizedTeamPts ? 1 : (r.realizedTeamPts === opp.realizedTeamPts ? 0.5 : 0)) : 0.5;
        const actualMedWin = r.realizedTeamPts > actualMedianCutoff ? 1 : 0;

        const sim = r.simulation;
        leagueBrierH2hToolSum += Math.pow(sim.h2hWinProbImproved - actualH2hWin, 2);
        leagueBrierH2hSlpSum += Math.pow(sim.h2hWinProbSleeper - actualH2hWin, 2);
        leagueBrierMedToolSum += Math.pow(sim.medianWinProbImproved - actualMedWin, 2);
        leagueBrierMedSlpSum += Math.pow(sim.medianWinProbSleeper - actualMedWin, 2);

        leagueMaePtsToolSum += Math.abs(r.improvedTotalProj - r.realizedTeamPts);
        leagueMaePtsSlpSum += Math.abs(r.sleeperTotalProj - r.realizedTeamPts);

        const inCi80 = r.realizedTeamPts >= sim.p10 && r.realizedTeamPts <= sim.p90;
        if (inCi80) {
          leagueCi80CoveredCount++;
        }
        totalTeamWeeks++;

        if (!perTeamStatsMap.has(r.rosterId)) {
          perTeamStatsMap.set(r.rosterId, {
            rosterId: r.rosterId,
            teamName: r.teamName,
            ownerName: r.ownerName,
            weeks: 0,
            toolExpectedPts: 0,
            sleeperExpectedPts: 0,
            realizedPts: 0,
            toolExpectedWins: 0,
            sleeperExpectedWins: 0,
            realizedH2hWins: 0,
            realizedMedWins: 0,
            realizedTotalWins: 0,
            ci80CoveredWeeks: 0
          });
        }
        const tEntry = perTeamStatsMap.get(r.rosterId);
        tEntry.weeks += 1;
        tEntry.toolExpectedPts += r.improvedTotalProj;
        tEntry.sleeperExpectedPts += r.sleeperTotalProj;
        tEntry.realizedPts += r.realizedTeamPts;
        tEntry.toolExpectedWins += sim.expectedWeeklyWinsImproved;
        tEntry.sleeperExpectedWins += sim.expectedWeeklyWinsSleeper;
        tEntry.realizedH2hWins += actualH2hWin;
        tEntry.realizedMedWins += actualMedWin;
        tEntry.realizedTotalWins += (actualH2hWin + actualMedWin);
        if (inCi80) tEntry.ci80CoveredWeeks += 1;
      }

      // Run pregame simulation optimizer for targetRosterId in Week w, forwarding all 8 floor/variance options
      const opt = runSimulationLineupOptimizer(state, targetRosterId, {
        ...options,
        numSims: 4000,
        objective,
        marketWeight
      });

      const targetRoster = state.rostersData.find((r) => r.rosterId === Number(targetRosterId)) || state.rostersData[0];
      const oppRoster = state.rostersData.find((r) => r.matchupId === targetRoster.matchupId && r.rosterId !== targetRoster.rosterId);
      const other9ActualScores = state.rostersData
        .filter((r) => r.rosterId !== targetRoster.rosterId)
        .map((r) => r.realizedTeamPts)
        .sort((a, b) => b - a);
      // To beat the Top-5 median among 10 teams, a team's score must exceed at least 5 of the other 9 teams (i.e. > other9ActualScores[4])
      const targetMedianThreshold = other9ActualScores[4] || actualMedianCutoff;

      // Helper to evaluate what any 14-player lineup actually scored in Week w
      const evaluateRealizedLineup = (lineup) => {
        const realizedPts = Number(lineup.reduce((sum, p) => sum + (p?.realizedActualPts || 0), 0).toFixed(2));
        const oppPts = oppRoster ? oppRoster.realizedTeamPts : 0;
        const h2hWin = realizedPts > oppPts ? 1 : (realizedPts === oppPts ? 0.5 : 0);
        const medWin = realizedPts > targetMedianThreshold ? 1 : (realizedPts === targetMedianThreshold ? 0.5 : 0);
        return {
          realizedPts,
          h2hWin,
          medWin,
          totalWins: h2hWin + medWin
        };
      };

      // Build Hindsight Best-Ball Lineup (greedy on realizedActualPts)
      const allPool = [...targetRoster.rawStarters, ...targetRoster.rawBench].filter((p) => p && p.playerId !== '0');
      const usedHindsight = new Set();
      const hindsightLineup = new Array(slots.length).fill(null);
      const slotOrder = slots.map((s, i) => ({ s, i, prio: s.includes('FLEX') ? 2 : 1 })).sort((a, b) => a.prio - b.prio);
      for (const { s, i } of slotOrder) {
        const cands = allPool
          .filter((p) => !usedHindsight.has(p.playerId) && isEligibleForSlot(p, s))
          .sort((a, b) => (b.realizedActualPts || 0) - (a.realizedActualPts || 0));
        if (cands.length > 0) {
          hindsightLineup[i] = { ...cands[0], slot: s };
          usedHindsight.add(cands[0].playerId);
        }
      }

      const actualSetEval = evaluateRealizedLineup(targetRoster.rawStarters);
      const sleeperMaxEval = evaluateRealizedLineup(opt.sleeperMaxLineup);
      const toolOptEval = evaluateRealizedLineup(opt.optimalCandidate.lineup);
      const hindsightEval = evaluateRealizedLineup(hindsightLineup.filter(Boolean));

      // Audit recommended swaps in Week w against realized actual points
      const swapAudits = opt.recommendedSwaps.map((sw) => {
        const outActual = sw.outPlayer ? (sw.outPlayer.realizedActualPts || 0) : 0;
        const inActual = sw.inPlayer ? (sw.inPlayer.realizedActualPts || 0) : 0;
        return {
          slot: sw.slot,
          outPlayer: {
            shortName: sw.outPlayer?.shortName || 'Empty',
            fullName: sw.outPlayer?.fullName || 'Empty Slot',
            team: sw.outPlayer?.team || 'FA',
            position: sw.outPlayer?.position || '',
            expectedPts: sw.outPlayer?.improvedProj || 0,
            sleeperPts: sw.outPlayer?.sleeperProj || 0,
            actualPts: outActual
          },
          inPlayer: {
            shortName: sw.inPlayer?.shortName || 'Empty',
            fullName: sw.inPlayer?.fullName || 'Empty Slot',
            team: sw.inPlayer?.team || 'FA',
            position: sw.inPlayer?.position || '',
            expectedPts: sw.inPlayer?.improvedProj || 0,
            sleeperPts: sw.inPlayer?.sleeperProj || 0,
            actualPts: inActual
          },
          expectedDelta: sw.projDelta,
          actualDelta: Number((inActual - outActual).toFixed(2)),
          reasons: sw.reasons,
          summaryReason: sw.summaryReason
        };
      });

      weeklyResults.push({
        week: w,
        targetTeamName: targetRoster.teamName,
        oppTeamName: oppRoster ? oppRoster.teamName : 'Opponent',
        oppExpectedPts: oppRoster ? oppRoster.improvedTotalProj : 0,
        oppSleeperPts: oppRoster ? oppRoster.sleeperTotalProj : 0,
        oppActualPts: oppRoster ? oppRoster.realizedTeamPts : 0,
        medianCutoff: {
          toolExpected: state.leagueMedian.expectedMedianImproved,
          sleeperStatic: state.leagueMedian.staticMedianSleeper,
          actualRealized: actualMedianCutoff,
          toolError: Number((state.leagueMedian.expectedMedianImproved - actualMedianCutoff).toFixed(2)),
          sleeperError: Number((state.leagueMedian.staticMedianSleeper - actualMedianCutoff).toFixed(2))
        },
        actualSet: {
          expectedPts: opt.currentSetMetrics.expectedPts,
          sleeperPts: opt.currentSetMetrics.sleeperPts,
          p10: opt.currentSetMetrics.p10,
          p50: opt.currentSetMetrics.p50,
          p90: opt.currentSetMetrics.p90,
          expectedH2hWinProb: opt.currentSetMetrics.h2hWinProb,
          expectedMedWinProb: opt.currentSetMetrics.medianWinProb,
          expectedWeeklyWins: opt.currentSetMetrics.expectedWeeklyWins,
          realizedPts: actualSetEval.realizedPts,
          realizedH2hWin: actualSetEval.h2hWin,
          realizedMedWin: actualSetEval.medWin,
          realizedTotalWins: actualSetEval.totalWins,
          insideCi80: actualSetEval.realizedPts >= opt.currentSetMetrics.p10 && actualSetEval.realizedPts <= opt.currentSetMetrics.p90
        },
        sleeperMax: {
          expectedPts: opt.sleeperMaxMetrics.expectedPts,
          sleeperPts: opt.sleeperMaxMetrics.sleeperPts,
          expectedWeeklyWins: opt.sleeperMaxMetrics.expectedWeeklyWins,
          realizedPts: sleeperMaxEval.realizedPts,
          realizedH2hWin: sleeperMaxEval.h2hWin,
          realizedMedWin: sleeperMaxEval.medWin,
          realizedTotalWins: sleeperMaxEval.totalWins,
          ptsGainVsActualSet: Number((sleeperMaxEval.realizedPts - actualSetEval.realizedPts).toFixed(2)),
          winsGainVsActualSet: sleeperMaxEval.totalWins - actualSetEval.totalWins
        },
        toolOptimal: {
          expectedPts: opt.optimalCandidate.metrics.expectedPts,
          sleeperPts: opt.optimalCandidate.metrics.sleeperPts,
          p10: opt.optimalCandidate.metrics.p10,
          p50: opt.optimalCandidate.metrics.p50,
          p90: opt.optimalCandidate.metrics.p90,
          expectedH2hWinProb: opt.optimalCandidate.metrics.h2hWinProb,
          expectedMedWinProb: opt.optimalCandidate.metrics.medianWinProb,
          expectedWeeklyWins: opt.optimalCandidate.metrics.expectedWeeklyWins,
          realizedPts: toolOptEval.realizedPts,
          realizedH2hWin: toolOptEval.h2hWin,
          realizedMedWin: toolOptEval.medWin,
          realizedTotalWins: toolOptEval.totalWins,
          ptsGainVsActualSet: Number((toolOptEval.realizedPts - actualSetEval.realizedPts).toFixed(2)),
          ptsGainVsSleeperMax: Number((toolOptEval.realizedPts - sleeperMaxEval.realizedPts).toFixed(2)),
          winsGainVsActualSet: toolOptEval.totalWins - actualSetEval.totalWins,
          winsGainVsSleeperMax: toolOptEval.totalWins - sleeperMaxEval.totalWins,
          insideCi80: toolOptEval.realizedPts >= opt.optimalCandidate.metrics.p10 && toolOptEval.realizedPts <= opt.optimalCandidate.metrics.p90
        },
        hindsightBest: {
          realizedPts: hindsightEval.realizedPts,
          realizedTotalWins: hindsightEval.totalWins
        },
        swapAudits
      });
    }

    // Aggregate Summary across all backtested weeks
    const sumField = (arr, fn) => arr.reduce((acc, x) => acc + fn(x), 0);
    const allSwaps = weeklyResults.flatMap((w) => w.swapAudits.map((s) => ({ ...s, week: w.week })));
    const winningSwaps = allSwaps.filter((s) => s.actualDelta > 0);

    const summary = {
      weeksEvaluated: weeklyResults.length,
      targetRosterId: Number(targetRosterId),
      targetTeamName: weeklyResults[0]?.targetTeamName || 'Target Team',
      // Realized Points Totals
      actualSetTotalPts: Number(sumField(weeklyResults, (w) => w.actualSet.realizedPts).toFixed(2)),
      sleeperMaxTotalPts: Number(sumField(weeklyResults, (w) => w.sleeperMax.realizedPts).toFixed(2)),
      toolOptimalTotalPts: Number(sumField(weeklyResults, (w) => w.toolOptimal.realizedPts).toFixed(2)),
      hindsightBestTotalPts: Number(sumField(weeklyResults, (w) => w.hindsightBest.realizedPts).toFixed(2)),
      toolPtsGainVsActualSet: Number(sumField(weeklyResults, (w) => w.toolOptimal.ptsGainVsActualSet).toFixed(2)),
      toolPtsGainVsSleeperMax: Number(sumField(weeklyResults, (w) => w.toolOptimal.ptsGainVsSleeperMax).toFixed(2)),
      // Expected Points Totals (for Expectations vs Actual calibration)
      actualSetExpectedTotalPts: Number(sumField(weeklyResults, (w) => w.actualSet.expectedPts).toFixed(2)),
      actualSetSleeperExpectedPts: Number(sumField(weeklyResults, (w) => w.actualSet.sleeperPts).toFixed(2)),
      toolOptimalExpectedTotalPts: Number(sumField(weeklyResults, (w) => w.toolOptimal.expectedPts).toFixed(2)),
      // Realized Wins vs Expected Wins (out of 2 * weeksEvaluated possible games)
      maxPossibleWins: weeklyResults.length * 2,
      actualSetRealizedWins: sumField(weeklyResults, (w) => w.actualSet.realizedTotalWins),
      actualSetRealizedH2hWins: sumField(weeklyResults, (w) => w.actualSet.realizedH2hWin),
      actualSetRealizedMedWins: sumField(weeklyResults, (w) => w.actualSet.realizedMedWin),
      actualSetExpectedWins: Number(sumField(weeklyResults, (w) => w.actualSet.expectedWeeklyWins).toFixed(2)),
      sleeperMaxRealizedWins: sumField(weeklyResults, (w) => w.sleeperMax.realizedTotalWins),
      toolOptimalRealizedWins: sumField(weeklyResults, (w) => w.toolOptimal.realizedTotalWins),
      toolOptimalRealizedH2hWins: sumField(weeklyResults, (w) => w.toolOptimal.realizedH2hWin),
      toolOptimalRealizedMedWins: sumField(weeklyResults, (w) => w.toolOptimal.realizedMedWin),
      toolOptimalExpectedWins: Number(sumField(weeklyResults, (w) => w.toolOptimal.expectedWeeklyWins).toFixed(2)),
      toolWinsGainVsActualSet: sumField(weeklyResults, (w) => w.toolOptimal.winsGainVsActualSet),
      toolWinsGainVsSleeperMax: sumField(weeklyResults, (w) => w.toolOptimal.winsGainVsSleeperMax),
      // Swap Audit Stats
      totalSwapsRecommended: allSwaps.length,
      positiveSwapsCount: winningSwaps.length,
      swapHitRate: allSwaps.length > 0 ? Number((winningSwaps.length / allSwaps.length).toFixed(4)) : 0,
      avgPtsGainedPerWeek: Number((sumField(weeklyResults, (w) => w.toolOptimal.ptsGainVsActualSet) / Math.max(1, weeklyResults.length)).toFixed(2)),
      // League-Wide Model Calibration (Across all 70 Team-Weeks)
      calibration: {
        totalTeamWeeks,
        toolBrierH2h: Number((leagueBrierH2hToolSum / Math.max(1, totalTeamWeeks)).toFixed(4)),
        sleeperBrierH2h: Number((leagueBrierH2hSlpSum / Math.max(1, totalTeamWeeks)).toFixed(4)),
        toolBrierMed: Number((leagueBrierMedToolSum / Math.max(1, totalTeamWeeks)).toFixed(4)),
        sleeperBrierMed: Number((leagueBrierMedSlpSum / Math.max(1, totalTeamWeeks)).toFixed(4)),
        toolMaePts: Number((leagueMaePtsToolSum / Math.max(1, totalTeamWeeks)).toFixed(2)),
        sleeperMaePts: Number((leagueMaePtsSlpSum / Math.max(1, totalTeamWeeks)).toFixed(2)),
        ci80CoverageRate: Number((leagueCi80CoveredCount / Math.max(1, totalTeamWeeks)).toFixed(4)),
        toolMedianCutoffMae: Number((sumField(weeklyResults, (w) => Math.abs(w.medianCutoff.toolError)) / Math.max(1, weeklyResults.length)).toFixed(2)),
        sleeperMedianCutoffMae: Number((sumField(weeklyResults, (w) => Math.abs(w.medianCutoff.sleeperError)) / Math.max(1, weeklyResults.length)).toFixed(2))
      }
    };

    const leagueTeamCalibration = Array.from(perTeamStatsMap.values())
      .map((t) => ({
        rosterId: t.rosterId,
        teamName: t.teamName,
        ownerName: t.ownerName,
        weeks: t.weeks,
        toolExpectedPts: Number(t.toolExpectedPts.toFixed(2)),
        sleeperExpectedPts: Number(t.sleeperExpectedPts.toFixed(2)),
        realizedPts: Number(t.realizedPts.toFixed(2)),
        ptsVsToolExp: Number((t.realizedPts - t.toolExpectedPts).toFixed(2)),
        ptsVsSleeperExp: Number((t.realizedPts - t.sleeperExpectedPts).toFixed(2)),
        toolExpectedWins: Number(t.toolExpectedWins.toFixed(2)),
        sleeperExpectedWins: Number(t.sleeperExpectedWins.toFixed(2)),
        realizedH2hWins: t.realizedH2hWins,
        realizedMedWins: t.realizedMedWins,
        realizedTotalWins: t.realizedTotalWins,
        winsVsToolExp: Number((t.realizedTotalWins - t.toolExpectedWins).toFixed(2)),
        ci80CoveredWeeks: t.ci80CoveredWeeks,
        ci80CoverageRate: Number((t.ci80CoveredWeeks / Math.max(1, t.weeks)).toFixed(4))
      }))
      .sort((a, b) => b.realizedTotalWins - a.realizedTotalWins || b.realizedPts - a.realizedPts);

    return {
      computeTimeMs: Date.now() - startMs,
      summary,
      weeklyResults,
      leagueTeamCalibration
    };
  }

  /**
   * WAIVER WIRE IDP & DEFENSE UPGRADE ANALYZER
   * Compares all available Waiver Wire IDP players (DL, LB, DB) against the target team's
   * current IDP starters & bench using Underdog Fantasy IDP Props, Vegas Game Pace / Pass-Rush
   * Implied Totals, and Custom League IDP Scoring, and solves for the optimal 1-pickup and 2-pickup
   * 4-slot IDP unit (DL + LB + DB + IDP_FLEX).
   */
  function analyzeWaiverIdpUpgrades(stateData, targetRosterId = 3, optimizerResult = null) {
    if (!stateData || !stateData.rostersData) return null;
    const roster = stateData.rostersData.find((r) => r.rosterId === Number(targetRosterId)) || stateData.rostersData[0];
    const isHistoricalPregame = Boolean(stateData.isHistoricalPregame);
    const rawWaiverPool = stateData.waiverIdpPlayers || [];
    const waiverPool = isHistoricalPregame
      ? rawWaiverPool
      : rawWaiverPool.filter((wp) => !isPlayerLocked(wp) && wp.gameStatus === 'pre_game');
    const idpSlots = ['DL', 'LB', 'DB', 'IDP_FLEX'];

    // Extract current 4 IDP starter slots from rawStarters
    const currentIdpSlotPlayers = {};
    const lockedIdpSlotPlayers = {};
    for (const st of (roster.rawStarters || [])) {
      if (idpSlots.includes(st.slot)) {
        currentIdpSlotPlayers[st.slot] = st;
        if (!isHistoricalPregame && isPlayerLocked(st)) {
          lockedIdpSlotPlayers[st.slot] = st;
        }
      }
    }
    for (const s of idpSlots) {
      if (!currentIdpSlotPlayers[s]) {
        currentIdpSlotPlayers[s] = {
          playerId: '0',
          fullName: 'Empty Slot',
          shortName: 'Empty',
          position: s,
          canonicalPos: s === 'IDP_FLEX' ? 'LB' : s,
          fantasyPositions: [s],
          team: 'FA',
          opponent: '',
          slot: s,
          sportsbookProj: 0,
          underdogProj: null,
          vegasMarketProj: 0,
          improvedProj: 0,
          sleeperProj: 0,
          floor: 0,
          ceiling: 0
        };
      }
    }

    const rosterIdps = [
      ...(roster.rawStarters || []),
      ...(roster.rawBench || []).filter((p) => isHistoricalPregame || !isPlayerLocked(p))
    ].filter(
      (p) => p && p.playerId !== '0' && (['DL', 'LB', 'DB'].includes(p.canonicalPos) || isEligibleForSlot(p, 'IDP_FLEX'))
    );

    const getMktPts = (p) => Number(p?.sportsbookProj ?? p?.vegasMarketProj ?? p?.improvedProj ?? 0);
    const getBlendPts = (p) => Number(p?.improvedProj ?? 0);
    const getSlpPts = (p) => Number(p?.sleeperProj ?? 0);

    // Solve optimal assignment of up to 4 IDP players across ['DL', 'LB', 'DB', 'IDP_FLEX'],
    // respecting any locked IDP starter slots!
    const solveBest4IdpUnit = (candidatePlayers) => {
      let bestScore = -1;
      let bestAssign = null;

      // Include a dummy Empty player so fewer than 4 players still works cleanly
      const pool = [
        ...candidatePlayers,
        ...[1, 2, 3, 4].map((idx) => ({
          playerId: `empty_${idx}`,
          fullName: 'Empty Slot',
          shortName: 'Empty',
          position: 'IDP',
          canonicalPos: 'LB',
          fantasyPositions: ['DL', 'LB', 'DB'],
          team: 'FA',
          sportsbookProj: 0,
          improvedProj: 0,
          sleeperProj: 0,
          isEmpty: true
        }))
      ];

      for (let i0 = 0; i0 < pool.length; i0++) {
        const p0 = pool[i0];
        if (lockedIdpSlotPlayers.DL ? p0.playerId !== lockedIdpSlotPlayers.DL.playerId : (!p0.isEmpty && !isEligibleForSlot(p0, 'DL'))) continue;
        for (let i1 = 0; i1 < pool.length; i1++) {
          if (i1 === i0) continue;
          const p1 = pool[i1];
          if (lockedIdpSlotPlayers.LB ? p1.playerId !== lockedIdpSlotPlayers.LB.playerId : (!p1.isEmpty && !isEligibleForSlot(p1, 'LB'))) continue;
          for (let i2 = 0; i2 < pool.length; i2++) {
            if (i2 === i0 || i2 === i1) continue;
            const p2 = pool[i2];
            if (lockedIdpSlotPlayers.DB ? p2.playerId !== lockedIdpSlotPlayers.DB.playerId : (!p2.isEmpty && !isEligibleForSlot(p2, 'DB'))) continue;
            for (let i3 = 0; i3 < pool.length; i3++) {
              if (i3 === i0 || i3 === i1 || i3 === i2) continue;
              const p3 = pool[i3];
              if (lockedIdpSlotPlayers.IDP_FLEX ? p3.playerId !== lockedIdpSlotPlayers.IDP_FLEX.playerId : (!p3.isEmpty && !isEligibleForSlot(p3, 'IDP_FLEX'))) continue;
              const score = getBlendPts(p0) + getBlendPts(p1) + getBlendPts(p2) + getBlendPts(p3) + 0.01 * (getMktPts(p0) + getMktPts(p1) + getMktPts(p2) + getMktPts(p3));
              if (score > bestScore) {
                bestScore = score;
                bestAssign = [
                  { ...p0, assignedSlot: 'DL' },
                  { ...p1, assignedSlot: 'LB' },
                  { ...p2, assignedSlot: 'DB' },
                  { ...p3, assignedSlot: 'IDP_FLEX' }
                ];
              }
            }
          }
        }
      }

      const unit = bestAssign || [];
      return {
        unit,
        pureVegasTotal: Number(unit.reduce((s, p) => s + getMktPts(p), 0).toFixed(2)),
        blendedTotal: Number(unit.reduce((s, p) => s + getBlendPts(p), 0).toFixed(2)),
        sleeperTotal: Number(unit.reduce((s, p) => s + getSlpPts(p), 0).toFixed(2))
      };
    };

    const baselineUnit = solveBest4IdpUnit(rosterIdps);

    // Evaluate every single waiver IDP player as a 1-player addition
    const topCandidates = waiverPool.slice(0, 35);
    const singlePickupOptions = topCandidates
      .map((wp) => {
        const solved = solveBest4IdpUnit([...rosterIdps, wp]);
        const dVegas = Number((solved.pureVegasTotal - baselineUnit.pureVegasTotal).toFixed(2));
        const dBlend = Number((solved.blendedTotal - baselineUnit.blendedTotal).toFixed(2));
        const dSlp = Number((solved.sleeperTotal - baselineUnit.sleeperTotal).toFixed(2));
        const assignedEntry = solved.unit.find((u) => u.playerId === wp.playerId);
        // Find who was displaced from baselineUnit
        const displaced = baselineUnit.unit.find((b) => !solved.unit.some((u) => u.playerId === b.playerId)) || currentIdpSlotPlayers.IDP_FLEX;
        return {
          waiverPlayer: wp,
          assignedSlot: assignedEntry ? assignedEntry.assignedSlot : wp.canonicalPos,
          displacedPlayer: displaced,
          solvedUnit: solved,
          dVegas,
          dBlend,
          dSlp
        };
      })
      .filter((x) => x.dBlend > 0 || x.dVegas > 0)
      .sort((a, b) => b.dBlend - a.dBlend || b.dVegas - a.dVegas);

    // Evaluate best 2-player waiver additions (e.g., filling empty IDP_FLEX + upgrading lowest starter)
    const top12 = waiverPool.slice(0, 12);
    let bestTwoPickup = null;
    for (let i = 0; i < top12.length; i++) {
      for (let j = i + 1; j < top12.length; j++) {
        const solved = solveBest4IdpUnit([...rosterIdps, top12[i], top12[j]]);
        const dBlend = Number((solved.blendedTotal - baselineUnit.blendedTotal).toFixed(2));
        const dVegas = Number((solved.pureVegasTotal - baselineUnit.pureVegasTotal).toFixed(2));
        if (!bestTwoPickup || dBlend > bestTwoPickup.dBlend || (dBlend === bestTwoPickup.dBlend && dVegas > bestTwoPickup.dVegas)) {
          bestTwoPickup = {
            players: [top12[i], top12[j]],
            solvedUnit: solved,
            dBlend,
            dVegas
          };
        }
      }
    }

    // Slot-by-slot direct comparison against each of the 4 current IDP starters
    const slotComparisons = idpSlots.map((slot) => {
      const currP = currentIdpSlotPlayers[slot];
      const slotLocked = Boolean(lockedIdpSlotPlayers[slot]);
      const currMkt = getMktPts(currP);
      const currBlend = getBlendPts(currP);
      const currSlp = getSlpPts(currP);

      const betterOnWaivers = slotLocked
        ? []
        : waiverPool
            .filter((wp) => isEligibleForSlot(wp, slot) && (getMktPts(wp) > currMkt || getBlendPts(wp) > currBlend))
            .map((wp) => ({
              ...wp,
              edgeMkt: Number((getMktPts(wp) - currMkt).toFixed(2)),
              edgeBlend: Number((getBlendPts(wp) - currBlend).toFixed(2)),
              edgeSlp: Number((getSlpPts(wp) - currSlp).toFixed(2))
            }))
            .sort((a, b) => b.edgeBlend - a.edgeBlend || b.edgeMkt - a.edgeMkt);

      return {
        slot,
        slotLocked,
        currentStarter: currP,
        currMkt,
        currBlend,
        currSlp,
        upgradeCount: betterOnWaivers.length,
        topUpgrades: betterOnWaivers.slice(0, 6)
      };
    });

    // Annotate full waiver pool with comparison against user's lowest starter in their position AND IDP_FLEX
    const annotatedWaiverPool = waiverPool.map((wp) => {
      const posStarter = currentIdpSlotPlayers[wp.canonicalPos] || currentIdpSlotPlayers.IDP_FLEX;
      const flexStarter = currentIdpSlotPlayers.IDP_FLEX;
      // Also check if wp beats the weakest current active IDP starter on the roster
      const activeIdpStarters = idpSlots.map((s) => currentIdpSlotPlayers[s]).filter((p) => p && p.playerId !== '0');
      const weakestActiveStarter = activeIdpStarters.length
        ? [...activeIdpStarters].sort((a, b) => getBlendPts(a) - getBlendPts(b))[0]
        : posStarter;

      const edgeVsPosStarterMkt = Number((getMktPts(wp) - getMktPts(posStarter)).toFixed(2));
      const edgeVsPosStarterBlend = Number((getBlendPts(wp) - getBlendPts(posStarter)).toFixed(2));
      const edgeVsWeakestStarterMkt = Number((getMktPts(wp) - getMktPts(weakestActiveStarter)).toFixed(2));
      const edgeVsWeakestStarterBlend = Number((getBlendPts(wp) - getBlendPts(weakestActiveStarter)).toFixed(2));
      const edgeVsFlexStarterBlend = Number((getBlendPts(wp) - getBlendPts(flexStarter)).toFixed(2));

      return {
        ...wp,
        posStarterName: posStarter.shortName || posStarter.fullName,
        posStarterMkt: getMktPts(posStarter),
        posStarterBlend: getBlendPts(posStarter),
        weakestStarterName: weakestActiveStarter.shortName || weakestActiveStarter.fullName,
        weakestStarterSlot: weakestActiveStarter.slot,
        edgeVsPosStarterMkt,
        edgeVsPosStarterBlend,
        edgeVsWeakestStarterMkt,
        edgeVsWeakestStarterBlend,
        edgeVsFlexStarterBlend,
        beatsPosStarter: edgeVsPosStarterMkt > 0 || edgeVsPosStarterBlend > 0,
        beatsAnyActiveStarter: edgeVsWeakestStarterMkt > 0 || edgeVsWeakestStarterBlend > 0,
        fillsEmptyFlex: flexStarter.playerId === '0'
      };
    });

    return {
      rosterId: roster.rosterId,
      teamName: roster.teamName,
      currentIdpSlotPlayers,
      rosterIdps,
      baselineUnit,
      bestSinglePickup: singlePickupOptions[0] || null,
      singlePickupOptions: singlePickupOptions.slice(0, 10),
      bestTwoPickup,
      slotComparisons,
      annotatedWaiverPool
    };
  }

  /**
   * Solve the globally optimal 14-slot starting lineup for a team in a future week `w`,
   * automatically replacing players on NFL Bye weeks with the highest-projected eligible bench players.
   * Uses the exact matroid slot ordering:
   *   1) Mandatory single-position slots: QB, RB, RB, WR, WR, WR, TE, DL, LB, DB
   *   2) Restrictive flex slots: FLEX, FLEX, IDP_FLEX
   *   3) Broadest flex slot: SUPER_FLEX
   */
  function solveOptimalFutureWeekLineup(rosterCandidates, starterSlots) {
    const usedIds = new Set();
    const assignedBySlotIdx = new Array(starterSlots.length).fill(null);

    const slotPriority = (slot) => {
      if (['QB', 'RB', 'WR', 'TE', 'DL', 'LB', 'DB'].includes(slot)) return 1;
      if (slot === 'FLEX' || slot === 'IDP_FLEX') return 2;
      if (slot === 'SUPER_FLEX') return 3;
      return 4;
    };

    const orderedSlotIndices = starterSlots
      .map((slot, idx) => ({ slot, idx, prio: slotPriority(slot) }))
      .sort((a, b) => a.prio - b.prio || a.idx - b.idx);

    const activePool = rosterCandidates
      .filter((p) => p && !p.isOnBye && p.projPts > 0.1)
      .sort((a, b) => b.projPts - a.projPts);

    for (const { slot, idx } of orderedSlotIndices) {
      let bestP = null;
      for (const p of activePool) {
        if (usedIds.has(p.playerId)) continue;
        if (isEligibleForSlot(p, slot)) {
          bestP = p;
          break;
        }
      }
      if (bestP) {
        usedIds.add(bestP.playerId);
        assignedBySlotIdx[idx] = { ...bestP, assignedSlot: slot };
      } else {
        assignedBySlotIdx[idx] = {
          playerId: '0',
          fullName: 'Empty / Bye Gap',
          shortName: 'Empty',
          position: slot,
          canonicalPos: slot === 'SUPER_FLEX' ? 'QB' : (slot === 'FLEX' ? 'WR' : (slot === 'IDP_FLEX' ? 'LB' : slot)),
          team: 'FA',
          opponent: '',
          projPts: 0,
          sleeperPts: 0,
          sdPts: 2.0,
          assignedSlot: slot,
          isEmpty: true
        };
      }
    }

    let totalProj = 0;
    let totalSleeperProj = 0;
    let totalVar = 0;
    const byTeamOffense = new Map();

    for (const st of assignedBySlotIdx) {
      if (!st || st.isEmpty) continue;
      totalProj += st.projPts;
      totalSleeperProj += st.sleeperPts;
      totalVar += st.sdPts * st.sdPts;
      if (st.team && st.team !== 'FA' && !['DL', 'LB', 'DB'].includes(st.canonicalPos)) {
        if (!byTeamOffense.has(st.team)) byTeamOffense.set(st.team, []);
        byTeamOffense.get(st.team).push(st);
      }
    }

    // Account for same-team offensive stack covariance in future weeks
    for (const [, tPlayers] of byTeamOffense.entries()) {
      if (tPlayers.length < 2) continue;
      const hasQb = tPlayers.some((p) => p.canonicalPos === 'QB');
      const sumSd = tPlayers.reduce((s, p) => s + p.sdPts, 0);
      const scale = hasQb ? 0.18 * (tPlayers.length - 1) : 0.11 * (tPlayers.length - 1);
      totalVar += Math.pow(sumSd * scale, 2);
    }

    const totalSd = Math.sqrt(Math.max(100.0, totalVar));
    const onByePlayers = rosterCandidates
      .filter((p) => p && p.isOnBye && p.baselineValue >= 5.5)
      .sort((a, b) => b.baselineValue - a.baselineValue);

    const topStarters = [...assignedBySlotIdx]
      .filter((p) => p && !p.isEmpty)
      .sort((a, b) => b.projPts - a.projPts)
      .slice(0, 4);

    return {
      starters: assignedBySlotIdx,
      totalProj: Number(totalProj.toFixed(2)),
      totalSleeperProj: Number(totalSleeperProj.toFixed(2)),
      totalSd: Number(totalSd.toFixed(2)),
      onByePlayers,
      topStarters
    };
  }

  /**
   * REST OF SEASON (ROS) STANDINGS, SCHEDULE & PLAYOFF MONTE CARLO SIMULATOR
   *
   * Combines:
   *  1) Official Completed Standings & Points For (Weeks 1..last_scored_leg, e.g. Weeks 1-7)
   *  2) Current In-Progress / Live Week 8 State & Remaining Player Distributions
   *  3) Remaining Regular Season Schedule & Weekly Player Projections (Weeks 9..13)
   *     with Optimal 14-Starter Bye-Week Lineup Assignment & Vegas Market Talent Adjustments
   *  4) 4-Team Playoff Bracket Simulation across Weeks 14-17 (2-week Semifinals W14-15 + 2-week Finals W16-17)
   */
  async function runRestOfSeasonSimulation(leagueId = DEFAULT_LEAGUE_ID, currentState = null, options = {}) {
    const startMs = Date.now();
    const numSims = options.numSims || 6000;
    const marketWeight = options.marketWeight !== undefined
      ? Number(options.marketWeight)
      : (currentState?.marketWeight !== undefined ? Number(currentState.marketWeight) : 1.0);
    const useOptimalCurrentWeek = options.useOptimalCurrentWeek !== undefined ? Boolean(options.useOptimalCurrentWeek) : false;

    const longTtl = 1800000; // 30 min cache for future weekly projections & schedules
    const nflState = await fetchJson('https://api.sleeper.app/v1/state/nfl', {}, 60000);
    const currentNflWeek = Number(nflState.display_week || nflState.week || 8);

    // Ensure we have the live currentNflWeek state (even if user is inspecting an earlier week in the UI)
    let liveState = currentState;
    if (!liveState || Number(liveState.league?.week) !== currentNflWeek) {
      liveState = await getLeagueLiveState(leagueId, currentNflWeek, false, true, marketWeight, currentState?.marketSource || 'consensus');
    }

    const leagueInfo = await fetchJson(`https://api.sleeper.app/v1/league/${leagueId}`, {}, longTtl);
    const season = leagueInfo.season || liveState.league?.season || '2026';
    const scoringSettings = leagueInfo.scoring_settings || {};
    const starterSlots = (leagueInfo.roster_positions || []).filter((p) => p !== 'BN');
    const playoffWeekStart = Number(leagueInfo.settings?.playoff_week_start || 14);
    const regularSeasonEndWeek = playoffWeekStart - 1; // Week 13
    const playoffTeamsCount = Number(leagueInfo.settings?.playoff_teams || 4);
    const lastScoredWeek = Number(leagueInfo.settings?.last_scored_leg || (currentNflWeek - 1));

    // Future regular season weeks (e.g. 9..13) and playoff weeks (14..17)
    const futureRegWeeks = [];
    for (let w = currentNflWeek + 1; w <= regularSeasonEndWeek; w++) futureRegWeeks.push(w);
    const playoffWeeks = [14, 15, 16, 17].filter((w) => w >= playoffWeekStart);
    const allFutureWeeks = [...futureRegWeeks, ...playoffWeeks];

    const canonicalPosQuery = 'position[]=DB&position[]=DL&position[]=LB&position[]=QB&position[]=RB&position[]=TE&position[]=WR&season_type=regular';

    const [futureMatchupsArr, futureProjsArr] = await Promise.all([
      Promise.all(
        futureRegWeeks.map((w) =>
          fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/matchups/${w}`, {}, longTtl).catch(() => [])
        )
      ),
      Promise.all(
        allFutureWeeks.map((w) =>
          fetchJson(`https://api.sleeper.com/projections/nfl/${season}/${w}?${canonicalPosQuery}`, {}, longTtl).catch(() => [])
        )
      )
    ]);

    const matchupsByWeek = new Map();
    futureRegWeeks.forEach((w, idx) => {
      matchupsByWeek.set(w, futureMatchupsArr[idx] || []);
    });

    const projsByWeek = new Map();
    allFutureWeeks.forEach((w, idx) => {
      const map = new Map();
      for (const entry of (futureProjsArr[idx] || [])) {
        if (entry && entry.player_id) {
          map.set(String(entry.player_id), entry);
        }
      }
      projsByWeek.set(w, map);
    });

    // Extract player metadata and Vegas/Underdog market talent multiplier from liveState
    const playerMetaById = new Map();
    const rostersData = liveState.rostersData || [];
    const numTeams = rostersData.length;

    for (const r of rostersData) {
      const allPlayers = [...(r.rawStarters || r.starters || []), ...(r.rawBench || r.bench || [])];
      for (const p of allPlayers) {
        if (!p || !p.playerId || p.playerId === '0') continue;
        const slpPre = Number(p.sleeperPregameProj || 0);
        const mktPre = Number(p.sportsbookProj ?? p.pregameProj ?? slpPre);
        let talentMult = 1.0;
        if (slpPre >= 3.5 && mktPre > 0) {
          const rawRatio = mktPre / slpPre;
          // Persist 45% of the current Vegas/Underdog prop over/under-valuation into ROS weekly projections
          talentMult = Math.max(0.84, Math.min(1.20, 1.0 + 0.45 * (rawRatio - 1.0)));
        }
        playerMetaById.set(String(p.playerId), {
          playerId: String(p.playerId),
          fullName: p.fullName,
          shortName: p.shortName,
          position: p.position,
          canonicalPos: p.canonicalPos,
          fantasyPositions: p.fantasyPositions,
          team: p.team,
          talentMult,
          baselineValue: Math.max(mktPre, slpPre, Number(p.improvedProj || 0))
        });
      }
    }

    const posCvMap = {
      QB: { cv: 0.38, baseSd: 2.2 },
      RB: { cv: 0.50, baseSd: 2.0 },
      WR: { cv: 0.58, baseSd: 2.1 },
      TE: { cv: 0.62, baseSd: 1.8 },
      DL: { cv: 0.70, baseSd: 1.5 },
      LB: { cv: 0.50, baseSd: 1.4 },
      DB: { cv: 0.62, baseSd: 1.4 }
    };

    // Build optimal weekly projections for every team across all future weeks (Weeks 9..17)
    // teamWeeklyModels.get(w) -> Map<rosterId, { totalProj, totalSleeperProj, totalSd, starters, onByePlayers, topStarters }>
    const teamWeeklyModels = new Map();

    for (const w of allFutureWeeks) {
      const wProjMap = projsByWeek.get(w) || new Map();
      const weekTeamMap = new Map();

      for (const r of rostersData) {
        const rosterPlayerIds = Array.from(
          new Set(
            [...(r.rawStarters || r.starters || []), ...(r.rawBench || r.bench || [])]
              .map((p) => String(p?.playerId || '0'))
              .filter((id) => id !== '0')
          )
        );

        const candidates = rosterPlayerIds.map((pid) => {
          const meta = playerMetaById.get(pid) || {};
          const pEntry = wProjMap.get(pid);
          const pInfo = pEntry?.player || {};
          const cPos = meta.canonicalPos || canonicalPos(pInfo.position || 'WR');
          const fPos = meta.fantasyPositions || (pInfo.fantasy_positions || [cPos]);
          const team = normalizeTeamCode(pEntry?.team || meta.team || pInfo.team || 'FA');
          const opponent = normalizeTeamCode(pEntry?.opponent || '');
          const isOnBye = !pEntry || !opponent || opponent === 'FA';

          const rawSlpPts = isOnBye ? 0 : computeCustomPoints(pEntry.stats || {}, scoringSettings);
          const tMult = meta.talentMult || 1.0;
          const blendedMult = 1.0 + marketWeight * (tMult - 1.0);
          const projPts = isOnBye ? 0 : Number((rawSlpPts * blendedMult).toFixed(2));
          const vol = posCvMap[cPos] || { cv: 0.55, baseSd: 1.8 };
          const sdPts = projPts > 0.2 ? Math.sqrt(Math.pow(vol.cv * projPts, 2) + Math.pow(vol.baseSd, 2)) : 0;

          return {
            playerId: pid,
            fullName: meta.fullName || `${pInfo.first_name || ''} ${pInfo.last_name || ''}`.trim() || `#${pid}`,
            shortName: meta.shortName || `${(pInfo.first_name || 'P').charAt(0)}. ${pInfo.last_name || pid}`,
            position: meta.position || pInfo.position || cPos,
            canonicalPos: cPos,
            fantasyPositions: fPos,
            team,
            opponent,
            isOnBye,
            projPts,
            sleeperPts: Number(rawSlpPts.toFixed(2)),
            sdPts,
            baselineValue: meta.baselineValue || rawSlpPts
          };
        });

        const solved = solveOptimalFutureWeekLineup(candidates, starterSlots);
        weekTeamMap.set(r.rosterId, solved);
      }

      teamWeeklyModels.set(w, weekTeamMap);
    }

    // Build opponent lookup per week (Week 8 live + Weeks 9..13 future)
    const rosterIdxById = new Map();
    rostersData.forEach((r, idx) => rosterIdxById.set(r.rosterId, idx));

    const buildWeekOppIndex = (matchupsList) => {
      const oppIdx = new Int32Array(numTeams).fill(-1);
      const byMid = new Map();
      for (const m of matchupsList) {
        const rIdx = rosterIdxById.get(m.roster_id ?? m.rosterId);
        const mid = m.matchup_id ?? m.matchupId;
        if (rIdx === undefined || !mid) continue;
        if (!byMid.has(mid)) byMid.set(mid, []);
        byMid.get(mid).push(rIdx);
      }
      for (const pair of byMid.values()) {
        if (pair.length === 2) {
          oppIdx[pair[0]] = pair[1];
          oppIdx[pair[1]] = pair[0];
        }
      }
      return oppIdx;
    };

    const weekOppIndices = new Map();
    weekOppIndices.set(currentNflWeek, buildWeekOppIndex(rostersData));
    for (const w of futureRegWeeks) {
      weekOppIndices.set(w, buildWeekOppIndex(matchupsByWeek.get(w) || []));
    }

    // Prepare Week 8 (currentNflWeek) parameters per team
    const w8Mean = new Float64Array(numTeams);
    const w8Sd = new Float64Array(numTeams);
    const w8CurrentPts = new Float64Array(numTeams);
    const w8SleeperProj = new Float64Array(numTeams);

    for (let i = 0; i < numTeams; i++) {
      const r = rostersData[i];
      w8CurrentPts[i] = Number(r.currentPts || 0);
      w8Mean[i] = Number(r.simulation?.simMean ?? r.improvedTotalProj ?? r.currentPts ?? 140);
      w8Sd[i] = Number(r.simulation?.simSd ?? 16.5);
      w8SleeperProj[i] = Number(r.sleeperTotalProj ?? w8Mean[i]);
    }

    // Prepare Future Weeks (9..17) mean & SD arrays indexed by [week][teamIdx]
    const futureMeanByWeek = new Map();
    const futureSdByWeek = new Map();
    for (const w of allFutureWeeks) {
      const mArr = new Float64Array(numTeams);
      const sArr = new Float64Array(numTeams);
      const wMap = teamWeeklyModels.get(w);
      for (let i = 0; i < numTeams; i++) {
        const mod = wMap.get(rostersData[i].rosterId);
        mArr[i] = mod ? mod.totalProj : 145.0;
        sArr[i] = mod ? mod.totalSd : 22.0;
      }
      futureMeanByWeek.set(w, mArr);
      futureSdByWeek.set(w, sArr);
    }

    // Track per-week matchup and median win counts across all simulations
    const allRegSimWeeks = [currentNflWeek, ...futureRegWeeks];
    const weeklyStatsAccum = new Map();
    for (const w of allRegSimWeeks) {
      weeklyStatsAccum.set(w, {
        h2hWins: new Float64Array(numTeams),
        medWins: new Float64Array(numTeams),
        win2_0: new Float64Array(numTeams),
        win1_1: new Float64Array(numTeams),
        win0_2: new Float64Array(numTeams),
        medianCutoffSum: 0
      });
    }

    // Track season-level accumulators across numSims
    const baseWins = rostersData.map((r) => Number(r.wins || 0));
    const baseLosses = rostersData.map((r) => Number(r.losses || 0));
    const baseFpts = rostersData.map((r) => Number(r.fptsSeason || 0));
    const totalRegSeasonGames = regularSeasonEndWeek * 2; // 13 weeks * 2 = 26 games

    const totalWinsSum = new Float64Array(numTeams);
    const totalPtsSum = new Float64Array(numTeams);
    const ros9to13WinsSum = new Float64Array(numTeams);
    const winDistCounts = Array.from({ length: numTeams }, () => new Int32Array(totalRegSeasonGames + 1));
    const teamWinSamples = Array.from({ length: numTeams }, () => new Float32Array(numSims));
    const teamPtsSamples = Array.from({ length: numTeams }, () => new Float32Array(numSims));

    const seedCounts = Array.from({ length: numTeams }, () => new Int32Array(numTeams));
    const playoffCounts = new Int32Array(numTeams);
    const top2SeedCounts = new Int32Array(numTeams);
    const firstSeedCounts = new Int32Array(numTeams);
    const finalsCounts = new Int32Array(numTeams);
    const champCounts = new Int32Array(numTeams);

    const rng = new FastRNG(20261102);
    const simWins = new Float64Array(numTeams);
    const simFpts = new Float64Array(numTeams);
    const weekScores = new Float64Array(numTeams);
    const sortedScores = new Float64Array(numTeams);
    const rankIndices = Array.from({ length: numTeams }, (_, i) => i);

    for (let s = 0; s < numSims; s++) {
      for (let i = 0; i < numTeams; i++) {
        simWins[i] = baseWins[i];
        simFpts[i] = baseFpts[i];
      }

      // Simulate Week 8 (live) + Weeks 9..13 (future regular season)
      for (let wIdx = 0; wIdx < allRegSimWeeks.length; wIdx++) {
        const w = allRegSimWeeks[wIdx];
        const isLive = w === currentNflWeek;
        const mArr = isLive ? w8Mean : futureMeanByWeek.get(w);
        const sArr = isLive ? w8Sd : futureSdByWeek.get(w);
        const oppIdx = weekOppIndices.get(w);
        const wAcc = weeklyStatsAccum.get(w);

        // Shared weekly NFL scoring environment shock (subtle league-wide high/low scoring week correlation)
        const leagueEnvZ = rng.nextGaussian() * 0.18;

        for (let i = 0; i < numTeams; i++) {
          const z = 0.983 * rng.nextGaussian() + leagueEnvZ;
          let sc;
          if (isLive) {
            const remMean = Math.max(0, mArr[i] - w8CurrentPts[i]);
            sc = w8CurrentPts[i] + sampleSkewedRemaining(z, remMean, sArr[i], 0.45);
          } else {
            sc = sampleSkewedRemaining(z, mArr[i], sArr[i], 0.35);
          }
          weekScores[i] = sc;
          sortedScores[i] = sc;
          simFpts[i] += sc;
        }

        sortedScores.sort();
        const midR = Math.floor(numTeams / 2);
        const midL = Math.max(0, midR - 1);
        const medCutoff = 0.5 * (sortedScores[midL] + sortedScores[midR]);
        wAcc.medianCutoffSum += medCutoff;

        for (let i = 0; i < numTeams; i++) {
          const opp = oppIdx[i];
          let wonH2H = 0;
          if (opp >= 0) {
            if (weekScores[i] > weekScores[opp]) wonH2H = 1;
            else if (weekScores[i] === weekScores[opp]) wonH2H = 0.5;
          }
          let wonMed = 0;
          if (weekScores[i] > medCutoff) wonMed = 1;
          else if (weekScores[i] === medCutoff) wonMed = 0.5;

          const wWins = wonH2H + wonMed;
          simWins[i] += wWins;
          if (!isLive) {
            ros9to13WinsSum[i] += wWins;
          }

          wAcc.h2hWins[i] += wonH2H;
          wAcc.medWins[i] += wonMed;
          if (wonH2H === 1 && wonMed === 1) wAcc.win2_0[i] += 1;
          else if (wonH2H === 0 && wonMed === 0) wAcc.win0_2[i] += 1;
          else wAcc.win1_1[i] += 1;
        }
      }

      // Record regular-season totals & rank teams 1..10 (Tiebreaker: Total Season Fantasy Points)
      for (let i = 0; i < numTeams; i++) {
        totalWinsSum[i] += simWins[i];
        totalPtsSum[i] += simFpts[i];
        teamWinSamples[i][s] = simWins[i];
        teamPtsSamples[i][s] = simFpts[i];
        const wBucket = Math.max(0, Math.min(totalRegSeasonGames, Math.round(simWins[i])));
        winDistCounts[i][wBucket]++;
      }

      rankIndices.sort((a, b) => (simWins[b] - simWins[a]) || (simFpts[b] - simFpts[a]));

      for (let rank = 0; rank < numTeams; rank++) {
        const tIdx = rankIndices[rank];
        seedCounts[tIdx][rank]++;
        if (rank < playoffTeamsCount) playoffCounts[tIdx]++;
        if (rank < 2) top2SeedCounts[tIdx]++;
        if (rank === 0) firstSeedCounts[tIdx]++;
      }

      // Simulate 4-Team Playoff Bracket (2-Week Semifinals in Weeks 14-15, 2-Week Championship in Weeks 16-17)
      const seed1 = rankIndices[0];
      const seed2 = rankIndices[1];
      const seed3 = rankIndices[2];
      const seed4 = rankIndices[3];

      const samplePlayoff2WeekScore = (tIdx, wA, wB) => {
        const mA = futureMeanByWeek.get(wA)?.[tIdx] || 148.0;
        const sA = futureSdByWeek.get(wA)?.[tIdx] || 22.0;
        const mB = futureMeanByWeek.get(wB)?.[tIdx] || 148.0;
        const sB = futureSdByWeek.get(wB)?.[tIdx] || 22.0;
        const scA = sampleSkewedRemaining(rng.nextGaussian(), mA, sA, 0.35);
        const scB = sampleSkewedRemaining(rng.nextGaussian(), mB, sB, 0.35);
        return scA + scB;
      };

      const sf1Score1 = samplePlayoff2WeekScore(seed1, 14, 15);
      const sf1Score4 = samplePlayoff2WeekScore(seed4, 14, 15);
      const finalist1 = sf1Score1 >= sf1Score4 ? seed1 : seed4;

      const sf2Score2 = samplePlayoff2WeekScore(seed2, 14, 15);
      const sf2Score3 = samplePlayoff2WeekScore(seed3, 14, 15);
      const finalist2 = sf2Score2 >= sf2Score3 ? seed2 : seed3;

      finalsCounts[finalist1]++;
      finalsCounts[finalist2]++;

      const finScore1 = samplePlayoff2WeekScore(finalist1, 16, 17);
      const finScore2 = samplePlayoff2WeekScore(finalist2, 16, 17);
      const champion = finScore1 >= finScore2 ? finalist1 : finalist2;
      champCounts[champion]++;
    }

    // Build detailed week-by-week schedule & forecast for every team (Weeks 8..13)
    const teamSchedules = {};
    const teamSosRaw = new Float64Array(numTeams);

    for (let i = 0; i < numTeams; i++) {
      const r = rostersData[i];
      const sched = [];
      let oppFuturePtsSum = 0;

      for (const w of allRegSimWeeks) {
        const isLive = w === currentNflWeek;
        const oppIdx = weekOppIndices.get(w)[i];
        const oppR = oppIdx >= 0 ? rostersData[oppIdx] : null;
        const wAcc = weeklyStatsAccum.get(w);

        const teamMod = isLive ? null : teamWeeklyModels.get(w)?.get(r.rosterId);
        const oppMod = (isLive || !oppR) ? null : teamWeeklyModels.get(w)?.get(oppR.rosterId);

        const teamProj = isLive ? Number(w8Mean[i].toFixed(2)) : (teamMod ? teamMod.totalProj : 145.0);
        const teamSleeperProj = isLive ? Number(w8SleeperProj[i].toFixed(2)) : (teamMod ? teamMod.totalSleeperProj : 142.0);
        const teamSd = isLive ? Number(w8Sd[i].toFixed(2)) : (teamMod ? teamMod.totalSd : 22.0);
        const oppProj = isLive
          ? (oppIdx >= 0 ? Number(w8Mean[oppIdx].toFixed(2)) : 145.0)
          : (oppMod ? oppMod.totalProj : 145.0);

        if (!isLive) {
          oppFuturePtsSum += oppProj;
        }

        // For live Week 8, use the exact joint simulation probabilities from liveState so they match 100%
        const h2hWinProb = isLive
          ? Number((r.simulation?.h2hWinProbImproved ?? (wAcc.h2hWins[i] / numSims)).toFixed(4))
          : Number((wAcc.h2hWins[i] / numSims).toFixed(4));
        const medianWinProb = isLive
          ? Number((r.simulation?.medianWinProbImproved ?? (wAcc.medWins[i] / numSims)).toFixed(4))
          : Number((wAcc.medWins[i] / numSims).toFixed(4));
        const prob2_0 = isLive
          ? Number((r.simulation?.prob2_0 ?? (wAcc.win2_0[i] / numSims)).toFixed(4))
          : Number((wAcc.win2_0[i] / numSims).toFixed(4));
        const prob1_1 = isLive
          ? Number((r.simulation?.prob1_1 ?? (wAcc.win1_1[i] / numSims)).toFixed(4))
          : Number((wAcc.win1_1[i] / numSims).toFixed(4));
        const prob0_2 = isLive
          ? Number((r.simulation?.prob0_2 ?? (wAcc.win0_2[i] / numSims)).toFixed(4))
          : Number((wAcc.win0_2[i] / numSims).toFixed(4));

        sched.push({
          week: w,
          isLiveWeek: isLive,
          oppRosterId: oppR ? oppR.rosterId : null,
          oppTeamName: oppR ? oppR.teamName : 'BYE',
          oppOwnerName: oppR ? oppR.ownerName : '',
          currentPts: isLive ? Number(w8CurrentPts[i].toFixed(2)) : null,
          oppCurrentPts: (isLive && oppR) ? Number(oppR.currentPts.toFixed(2)) : null,
          teamProj,
          teamSleeperProj,
          teamSd,
          oppProj,
          projDiff: Number((teamProj - oppProj).toFixed(2)),
          leagueMedianProj: isLive
            ? Number((liveState.leagueMedian?.expectedMedianImproved || (wAcc.medianCutoffSum / numSims)).toFixed(2))
            : Number((wAcc.medianCutoffSum / numSims).toFixed(2)),
          h2hWinProb,
          medianWinProb,
          prob2_0,
          prob1_1,
          prob0_2,
          expectedWins: Number((h2hWinProb + medianWinProb).toFixed(3)),
          onByePlayers: isLive ? [] : (teamMod?.onByePlayers || []).slice(0, 5),
          topStarters: isLive
            ? [...(r.starters || [])].sort((a, b) => b.improvedProj - a.improvedProj).slice(0, 4).map((p) => ({
                shortName: p.shortName,
                position: p.canonicalPos || p.position,
                team: p.team,
                projPts: p.improvedProj
              }))
            : (teamMod?.topStarters || []).map((p) => ({
                shortName: p.shortName,
                position: p.canonicalPos || p.position,
                team: p.team,
                projPts: p.projPts
              }))
        });
      }

      teamSchedules[r.rosterId] = sched;
      teamSosRaw[i] = futureRegWeeks.length > 0 ? oppFuturePtsSum / futureRegWeeks.length : 145.0;
    }

    // Rank Strength of Schedule (SOS): #1 = Hardest remaining opponent PPG, #10 = Easiest
    const sosOrder = Array.from({ length: numTeams }, (_, i) => i).sort((a, b) => teamSosRaw[b] - teamSosRaw[a]);
    const sosRankByTeamIdx = new Int32Array(numTeams);
    sosOrder.forEach((tIdx, rnk) => {
      sosRankByTeamIdx[tIdx] = rnk + 1;
    });

    // Assemble final standingsProjections for all 10 teams
    const standingsProjections = rostersData.map((r, i) => {
      const winSamps = teamWinSamples[i];
      const ptsSamps = teamPtsSamples[i];
      winSamps.sort();
      ptsSamps.sort();

      const expWins = totalWinsSum[i] / numSims;
      const expLosses = totalRegSeasonGames - expWins;
      const expSeasonPts = totalPtsSum[i] / numSims;
      const sched = teamSchedules[r.rosterId] || [];
      const futureSched = sched.filter((x) => !x.isLiveWeek);
      const liveWeekEntry = sched.find((x) => x.isLiveWeek) || null;

      const rosFuturePts = futureSched.reduce((acc, x) => acc + x.teamProj, 0);
      const rosFutureAvgPpg = futureSched.length > 0 ? rosFuturePts / futureSched.length : 0;
      const rosFutureExpWins = futureSched.reduce((acc, x) => acc + x.expectedWins, 0);

      // Playoff weeks (14-17) average projected PPG
      const playoffPpg = playoffWeeks.length > 0
        ? playoffWeeks.reduce((acc, w) => acc + (teamWeeklyModels.get(w)?.get(r.rosterId)?.totalProj || 0), 0) / playoffWeeks.length
        : rosFutureAvgPpg;

      const winHistogram = [];
      for (let wCount = 0; wCount <= totalRegSeasonGames; wCount++) {
        winHistogram.push({
          wins: wCount,
          losses: totalRegSeasonGames - wCount,
          prob: Number((winDistCounts[i][wCount] / numSims).toFixed(4))
        });
      }

      return {
        rosterId: r.rosterId,
        teamName: r.teamName,
        ownerName: r.ownerName,
        avatarUrl: r.avatarUrl,
        division: r.division,
        // Official Completed Record (Weeks 1..7)
        currentWins: baseWins[i],
        currentLosses: baseLosses[i],
        currentFpts: baseFpts[i],
        // Live Week 8 Forecast
        liveWeek: liveWeekEntry,
        // Remaining Regular Season (Weeks 9..13)
        rosWeeksCount: futureSched.length,
        rosDecisionsCount: futureSched.length * 2,
        rosAvgPpg: Number(rosFutureAvgPpg.toFixed(2)),
        rosTotalPts: Number(rosFuturePts.toFixed(2)),
        rosExpectedWins: Number(rosFutureExpWins.toFixed(2)),
        playoffAvgPpg: Number(playoffPpg.toFixed(2)),
        sosAvgOppPpg: Number(teamSosRaw[i].toFixed(2)),
        sosRank: sosRankByTeamIdx[i],
        // Projected Final Regular Season Standing (After Week 13 — 26 Total Decisions)
        expectedWins: Number(expWins.toFixed(2)),
        expectedLosses: Number(expLosses.toFixed(2)),
        medianWins: Number(winSamps[Math.floor(numSims * 0.50)].toFixed(1)),
        p10Wins: Number(winSamps[Math.floor(numSims * 0.10)].toFixed(1)),
        p90Wins: Number(winSamps[Math.floor(numSims * 0.90)].toFixed(1)),
        expectedSeasonPts: Number(expSeasonPts.toFixed(2)),
        p10SeasonPts: Number(ptsSamps[Math.floor(numSims * 0.10)].toFixed(1)),
        p90SeasonPts: Number(ptsSamps[Math.floor(numSims * 0.90)].toFixed(1)),
        // Seed & Playoff Probabilities
        playoffProb: Number((playoffCounts[i] / numSims).toFixed(4)),
        top2SeedProb: Number((top2SeedCounts[i] / numSims).toFixed(4)),
        firstSeedProb: Number((firstSeedCounts[i] / numSims).toFixed(4)),
        finalsProb: Number((finalsCounts[i] / numSims).toFixed(4)),
        champProb: Number((champCounts[i] / numSims).toFixed(4)),
        seedProbs: Array.from(seedCounts[i]).map((c) => Number((c / numSims).toFixed(4))),
        winHistogram
      };
    });

    standingsProjections.sort(
      (a, b) => b.expectedWins - a.expectedWins || b.expectedSeasonPts - a.expectedSeasonPts
    );

    standingsProjections.forEach((t, idx) => {
      t.projectedRank = idx + 1;
    });

    // Estimate the expected Playoff Cutoff Wins (4th seed win total distribution)
    const fourthSeedTeam = standingsProjections[Math.min(playoffTeamsCount - 1, standingsProjections.length - 1)];
    const fifthSeedTeam = standingsProjections[Math.min(playoffTeamsCount, standingsProjections.length - 1)];
    const expectedPlayoffCutoffWins = Number(
      (0.5 * ((fourthSeedTeam?.expectedWins || 15) + (fifthSeedTeam?.expectedWins || 14))).toFixed(1)
    );

    return {
      computeTimeMs: Date.now() - startMs,
      numSims,
      season,
      currentNflWeek,
      lastScoredWeek,
      regularSeasonEndWeek,
      playoffWeekStart,
      playoffTeamsCount,
      totalRegSeasonGames,
      expectedPlayoffCutoffWins,
      standingsProjections,
      teamSchedules
    };
  }

  /**
   * For future playoff legs (e.g., Week 15/16/17 before managers set lineups),
   * auto-fill empty/BYE/OUT slots — or build the optimal 14-man lineup from the team's own roster
   * when Sleeper has 0 starters populated for that future week.
   */
  function prepareFutureLegRoster(rosterObj, starterSlots) {
    if (!rosterObj) return null;
    const slots = starterSlots || [];
    const curStarters = rosterObj.starters || [];
    const curBench = rosterObj.bench || [];

    const isUnusable = (p) =>
      !p ||
      !p.playerId ||
      String(p.playerId) === '0' ||
      p.gameStatus === 'bye' ||
      ['Out', 'IR', 'PUP', 'NFI', 'Sus', 'COV'].includes(p.injuryStatus);

    const validCount = curStarters.filter((p) => !isUnusable(p)).length;
    let finalStarters = curStarters.map((p) => (p ? { ...p } : null));
    let finalBench = curBench.map((p) => ({ ...p }));
    let isAutoProjectedLineup = false;

    if (validCount < Math.max(8, slots.length - 3)) {
      // Unset future week lineup (e.g. 0 starters in Week 15/16/17): solve optimal legal lineup from own roster
      const poolMap = new Map();
      for (const p of [...curStarters, ...curBench]) {
        if (!p || !p.playerId || String(p.playerId) === '0') continue;
        if (!poolMap.has(String(p.playerId))) poolMap.set(String(p.playerId), { ...p });
      }
      const pool = Array.from(poolMap.values()).sort((a, b) => (b.improvedProj || 0) - (a.improvedProj || 0));
      const used = new Set();
      const assigned = new Array(slots.length).fill(null);

      // Fill strict single-position slots before multi-position FLEX / SUPER_FLEX / IDP_FLEX slots
      const slotPriority = slots
        .map((s, idx) => ({
          slot: s,
          idx,
          prio: ['QB', 'TE', 'DL', 'DB', 'LB', 'RB', 'WR'].includes(s) ? 0 : (s === 'FLEX' || s === 'IDP_FLEX' ? 1 : 2)
        }))
        .sort((a, b) => a.prio - b.prio || a.idx - b.idx);

      for (const { slot, idx } of slotPriority) {
        const best = pool.find((p) => !used.has(String(p.playerId)) && !isUnusable(p) && isEligibleForSlot(p, slot));
        if (best) {
          used.add(String(best.playerId));
          assigned[idx] = { ...best, slot, autoSubFor: 'Auto-Projected Future Leg' };
        } else {
          assigned[idx] = curStarters[idx]
            ? { ...curStarters[idx], slot }
            : {
                playerId: '0',
                fullName: 'Empty Slot',
                shortName: 'Empty',
                position: slot,
                canonicalPos: slot,
                team: 'FA',
                opponent: '',
                gameStatus: 'bye',
                slot,
                currentPts: 0,
                improvedProj: 0,
                sleeperProj: 0,
                remMeanImproved: 0,
                remMeanSleeper: 0,
                remSdImproved: 0,
                remSdSleeper: 0,
                skewness: 0
              };
        }
      }
      finalStarters = assigned;
      finalBench = pool.filter((p) => !used.has(String(p.playerId))).map((p) => ({ ...p, slot: 'BN' }));
      isAutoProjectedLineup = true;
    } else if (validCount < slots.length) {
      // Mostly set future lineup with 1-3 empty/BYE/OUT slots: auto-sub those specific slots from bench
      const usedBench = new Set();
      for (let i = 0; i < slots.length; i++) {
        if (!isUnusable(finalStarters[i])) continue;
        const slot = slots[i];
        const sub = finalBench
          .filter((b) => !usedBench.has(String(b.playerId)) && !isUnusable(b) && isEligibleForSlot(b, slot))
          .sort((a, b) => (b.improvedProj || 0) - (a.improvedProj || 0))[0];
        if (sub) {
          usedBench.add(String(sub.playerId));
          const old = finalStarters[i];
          finalStarters[i] = { ...sub, slot, autoSubFor: old && old.playerId !== '0' ? `Auto-Sub for ${old.shortName}` : 'Auto-Filled Empty Slot' };
          if (old && old.playerId !== '0') finalBench.push({ ...old, slot: 'BN', autoSubFor: null });
          isAutoProjectedLineup = true;
        }
      }
      finalBench = finalBench.filter((b) => !usedBench.has(String(b.playerId))).sort((a, b) => (b.improvedProj || 0) - (a.improvedProj || 0));
    }

    const currentPts = Number(finalStarters.reduce((s, p) => s + (p?.currentPts || 0), 0).toFixed(2));
    const improvedTotalProj = Number(finalStarters.reduce((s, p) => s + (p?.improvedProj || 0), 0).toFixed(2));
    const sleeperTotalProj = Number(finalStarters.reduce((s, p) => s + (p?.sleeperProj || 0), 0).toFixed(2));
    const playersInProgress = finalStarters.filter((p) => p && p.gameStatus === 'in_game').length;
    const playersYetToPlay = finalStarters.filter((p) => p && p.gameStatus === 'pre_game').length;
    const playersComplete = finalStarters.filter((p) => p && p.gameStatus === 'complete').length;
    const playersOnByeOrOut = finalStarters.filter((p) => isUnusable(p)).length;

    return {
      ...rosterObj,
      starters: finalStarters,
      bench: finalBench,
      currentPts,
      improvedTotalProj,
      sleeperTotalProj,
      playersInProgress,
      playersYetToPlay,
      playersComplete,
      playersOnByeOrOut,
      isAutoProjectedLineup
    };
  }

  /**
   * 10,000-Trial Correlated Block-Cholesky Monte Carlo Simulator for a 2-Week Cumulative
   * Head-to-Head Playoff Series (Weeks 14+15 Semifinals or Weeks 16+17 Championship/3rd Place).
   * Pure 2-Week H2H — NO league medians.
   */
  function simulateTwoWeekH2HSeries(teamA_w1, teamB_w1, teamA_w2, teamB_w2, numSims = 10000, seed = 20261415) {
    const rng = new FastRNG(seed);

    const compileLegBlocks = (rA, rB) => {
      const playersById = new Map();
      const gameBuckets = new Map();
      for (const r of [rA, rB]) {
        for (const p of (r?.starters || [])) {
          if (p && p.playerId !== '0' && (p.remMeanImproved > 0.001 || p.remSdImproved > 0.001)) {
            if (!playersById.has(p.playerId)) {
              playersById.set(p.playerId, p);
              const gKey = p.gameId || `solo_${p.playerId}`;
              if (!gameBuckets.has(gKey)) gameBuckets.set(gKey, []);
              gameBuckets.get(gKey).push(p);
            }
          }
        }
      }
      const gameBlocks = [];
      const playerSlot = new Map();
      let totalActive = 0;
      for (const [, bucket] of gameBuckets.entries()) {
        const m = bucket.length;
        const corr = Array.from({ length: m }, () => new Float64Array(m));
        for (let i = 0; i < m; i++) {
          corr[i][i] = 1.0;
          for (let j = i + 1; j < m; j++) {
            const c = computePairwisePlayerCorrelation(bucket[i], bucket[j]);
            corr[i][j] = c;
            corr[j][i] = c;
          }
        }
        const L = computeCholeskyFactor(corr);
        const globalIndices = new Int32Array(m);
        for (let i = 0; i < m; i++) {
          const gIdx = totalActive++;
          globalIndices[i] = gIdx;
          playerSlot.set(bucket[i].playerId, gIdx);
        }
        gameBlocks.push({ m, L, players: bucket, globalIndices });
      }
      const idxA = [];
      const idxB = [];
      for (const p of (rA?.starters || [])) {
        if (p && playerSlot.has(p.playerId)) idxA.push(playerSlot.get(p.playerId));
      }
      for (const p of (rB?.starters || [])) {
        if (p && playerSlot.has(p.playerId)) idxB.push(playerSlot.get(p.playerId));
      }
      return {
        gameBlocks,
        totalActive,
        curA: rA?.currentPts || 0,
        curB: rB?.currentPts || 0,
        idxA: new Int32Array(idxA),
        idxB: new Int32Array(idxB)
      };
    };

    const leg1 = compileLegBlocks(teamA_w1, teamB_w1);
    const leg2 = compileLegBlocks(teamA_w2, teamB_w2);
    const allComplete = leg1.totalActive === 0 && leg2.totalActive === 0;

    const maxBlockSize = Math.max(
      1,
      ...leg1.gameBlocks.map((b) => b.m),
      ...leg2.gameBlocks.map((b) => b.m)
    );
    const zScratch = new Float64Array(maxBlockSize);
    const remImp1 = new Float64Array(leg1.totalActive);
    const remSlp1 = new Float64Array(leg1.totalActive);
    const remImp2 = new Float64Array(leg2.totalActive);
    const remSlp2 = new Float64Array(leg2.totalActive);

    const drawLeg = (leg, outImp, outSlp) => {
      for (let b = 0; b < leg.gameBlocks.length; b++) {
        const blk = leg.gameBlocks[b];
        const m = blk.m;
        const L = blk.L;
        for (let i = 0; i < m; i++) zScratch[i] = rng.nextGaussian();
        for (let i = 0; i < m; i++) {
          let x = 0;
          const row = L[i];
          for (let j = 0; j <= i; j++) x += row[j] * zScratch[j];
          const p = blk.players[i];
          const gIdx = blk.globalIndices[i];
          outImp[gIdx] = Math.max(0, sampleSkewedRemaining(x, p.remMeanImproved, p.remSdImproved, p.skewness));
          outSlp[gIdx] = Math.max(0, sampleSkewedRemaining(x, p.remMeanSleeper, p.remSdSleeper, p.skewness * 0.85));
        }
      }
    };

    let winsImpA = 0;
    let winsSlpA = 0;
    const samplesA = new Float64Array(numSims);
    const samplesB = new Float64Array(numSims);
    const margins = new Float64Array(numSims);

    for (let s = 0; s < numSims; s++) {
      if (leg1.totalActive > 0) drawLeg(leg1, remImp1, remSlp1);
      if (leg2.totalActive > 0) drawLeg(leg2, remImp2, remSlp2);

      let impA = leg1.curA + leg2.curA;
      let slpA = leg1.curA + leg2.curA;
      let impB = leg1.curB + leg2.curB;
      let slpB = leg1.curB + leg2.curB;

      for (let k = 0; k < leg1.idxA.length; k++) { impA += remImp1[leg1.idxA[k]]; slpA += remSlp1[leg1.idxA[k]]; }
      for (let k = 0; k < leg2.idxA.length; k++) { impA += remImp2[leg2.idxA[k]]; slpA += remSlp2[leg2.idxA[k]]; }
      for (let k = 0; k < leg1.idxB.length; k++) { impB += remImp1[leg1.idxB[k]]; slpB += remSlp1[leg1.idxB[k]]; }
      for (let k = 0; k < leg2.idxB.length; k++) { impB += remImp2[leg2.idxB[k]]; slpB += remSlp2[leg2.idxB[k]]; }

      samplesA[s] = impA;
      samplesB[s] = impB;
      margins[s] = impA - impB;

      if (impA > impB) winsImpA += 1;
      else if (impA === impB) winsImpA += 0.5;

      if (slpA > slpB) winsSlpA += 1;
      else if (slpA === slpB) winsSlpA += 0.5;
    }

    samplesA.sort();
    samplesB.sort();
    margins.sort();

    const pct = (arr, q) => Number(arr[Math.min(arr.length - 1, Math.max(0, Math.floor(arr.length * q)))].toFixed(2));
    const calcSd = (arr) => {
      let mean = 0;
      for (let i = 0; i < arr.length; i++) mean += arr[i];
      mean /= arr.length;
      let v = 0;
      for (let i = 0; i < arr.length; i++) v += (arr[i] - mean) ** 2;
      return Number(Math.sqrt(v / arr.length).toFixed(2));
    };

    const winProbA = Number((winsImpA / numSims).toFixed(4));
    const winProbB = Number((1 - winProbA).toFixed(4));
    const sleeperWinProbA = Number((winsSlpA / numSims).toFixed(4));
    const sleeperWinProbB = Number((1 - sleeperWinProbA).toFixed(4));

    const seriesLiveA = Number(((teamA_w1?.currentPts || 0) + (teamA_w2?.currentPts || 0)).toFixed(2));
    const seriesLiveB = Number(((teamB_w1?.currentPts || 0) + (teamB_w2?.currentPts || 0)).toFixed(2));
    const seriesProjImpA = Number(((teamA_w1?.improvedTotalProj || 0) + (teamA_w2?.improvedTotalProj || 0)).toFixed(2));
    const seriesProjImpB = Number(((teamB_w1?.improvedTotalProj || 0) + (teamB_w2?.improvedTotalProj || 0)).toFixed(2));
    const seriesProjSlpA = Number(((teamA_w1?.sleeperTotalProj || 0) + (teamA_w2?.sleeperTotalProj || 0)).toFixed(2));
    const seriesProjSlpB = Number(((teamB_w1?.sleeperTotalProj || 0) + (teamB_w2?.sleeperTotalProj || 0)).toFixed(2));

    // Build 16-bin Margin Histogram (Team A - Team B)
    const minM = Math.min(-10, pct(margins, 0.01));
    const maxM = Math.max(10, pct(margins, 0.99));
    const numBins = 16;
    const binW = Math.max(1.0, (maxM - minM) / numBins);
    const histogram = Array.from({ length: numBins }, (_, b) => ({
      binStart: Number((minM + b * binW).toFixed(1)),
      binEnd: Number((minM + (b + 1) * binW).toFixed(1)),
      binMid: Number((minM + (b + 0.5) * binW).toFixed(1)),
      count: 0,
      density: 0
    }));
    for (let s = 0; s < numSims; s++) {
      const idx = Math.min(numBins - 1, Math.max(0, Math.floor((margins[s] - minM) / binW)));
      histogram[idx].count++;
    }
    for (const h of histogram) h.density = Number((h.count / numSims).toFixed(4));

    const packTeam = (r1, r2, liveTot, projImp, projSlp, winP, slpWinP, arr) => ({
      rosterId: r1?.rosterId ?? r2?.rosterId,
      teamName: r1?.teamName || r2?.teamName || 'TBD',
      ownerName: r1?.ownerName || r2?.ownerName || '',
      avatarUrl: r1?.avatarUrl || r2?.avatarUrl || null,
      wins: r1?.wins ?? r2?.wins ?? 0,
      losses: r1?.losses ?? r2?.losses ?? 0,
      seriesLivePts: liveTot,
      seriesProjImp: projImp,
      seriesProjSlp: projSlp,
      seriesWinProb: winP,
      seriesSleeperWinProb: slpWinP,
      seriesP10: pct(arr, 0.10),
      seriesP50: pct(arr, 0.50),
      seriesP90: pct(arr, 0.90),
      seriesSd: calcSd(arr),
      playersInProgress: (r1?.playersInProgress || 0) + (r2?.playersInProgress || 0),
      playersYetToPlay: (r1?.playersYetToPlay || 0) + (r2?.playersYetToPlay || 0),
      playersComplete: (r1?.playersComplete || 0) + (r2?.playersComplete || 0),
      leg1: r1,
      leg2: r2
    });

    return {
      numSims,
      allComplete,
      teamA: packTeam(teamA_w1, teamA_w2, seriesLiveA, seriesProjImpA, seriesProjSlpA, winProbA, sleeperWinProbA, samplesA),
      teamB: packTeam(teamB_w1, teamB_w2, seriesLiveB, seriesProjImpB, seriesProjSlpB, winProbB, sleeperWinProbB, samplesB),
      margin: {
        liveDiff: Number((seriesLiveA - seriesLiveB).toFixed(2)),
        projDiffImp: Number((seriesProjImpA - seriesProjImpB).toFixed(2)),
        projDiffSlp: Number((seriesProjSlpA - seriesProjSlpB).toFixed(2)),
        p10: pct(margins, 0.10),
        p50: pct(margins, 0.50),
        p90: pct(margins, 0.90),
        histogram
      }
    };
  }

  /**
   * 2-WEEK CUMULATIVE HEAD-TO-HEAD PLAYOFF TRACKER ENGINE (NO MEDIANS)
   * Combines Weeks 14 + 15 (Semifinals) and Weeks 16 + 17 (Championship & 3rd Place)
   * using live Sleeper brackets, real-time active-week data, and future-week optimal lineups.
   */
  async function getPlayoffTwoWeekState(leagueId = DEFAULT_LEAGUE_ID, requestedRound = null, forceRefresh = false, marketWeight = 1.0, existingLiveState = null, autoFillUnsetLive = false, marketSource = 'consensus') {
    const startMs = Date.now();
    const bracketTtl = forceRefresh ? 0 : 60000;

    // Determine current NFL week from existing live state or Sleeper state
    let currentNflWeek = existingLiveState?.league?.currentNflWeek || null;
    if (!currentNflWeek) {
      const nflState = await fetchJson('https://api.sleeper.app/v1/state/nfl', {}, 15000).catch(() => null);
      currentNflWeek = Number(nflState?.display_week || nflState?.week || 14);
    }

    const activeRound = requestedRound ? Number(requestedRound) : (currentNflWeek >= 16 ? 2 : 1);
    const week1 = activeRound === 1 ? 14 : 16;
    const week2 = activeRound === 1 ? 15 : 17;

    const loadWeek = async (w) => {
      if (existingLiveState && existingLiveState.league && Number(existingLiveState.league.week) === Number(w)) {
        return existingLiveState;
      }
      return getLeagueLiveState(leagueId, w, forceRefresh && w === currentNflWeek, false, marketWeight, marketSource);
    };

    const [winnersBracket, losersBracket, stateW1, stateW2] = await Promise.all([
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/winners_bracket`, {}, bracketTtl).catch(() => []),
      fetchJson(`https://api.sleeper.app/v1/league/${leagueId}/losers_bracket`, {}, bracketTtl).catch(() => []),
      loadWeek(week1),
      loadWeek(week2)
    ]);

    currentNflWeek = stateW1?.league?.currentNflWeek || currentNflWeek;
    const starterSlots = stateW1?.league?.starterSlots || stateW2?.league?.starterSlots || [];

    const buildRosterMapForLeg = (weekState, wNum) => {
      const map = new Map();
      const isFuture = wNum > currentNflWeek;
      const shouldAutoFill = isFuture || (autoFillUnsetLive && wNum === currentNflWeek);
      for (const r of (weekState?.rostersData || [])) {
        map.set(Number(r.rosterId), shouldAutoFill ? prepareFutureLegRoster(r, starterSlots) : r);
      }
      return map;
    };

    const rMapW1 = buildRosterMapForLeg(stateW1, week1);
    const rMapW2 = buildRosterMapForLeg(stateW2, week2);

    const leg1Status = week1 < currentNflWeek ? 'complete' : (week1 === currentNflWeek ? 'live' : 'upcoming');
    const leg2Status = week2 < currentNflWeek ? 'complete' : (week2 === currentNflWeek ? 'live' : 'upcoming');

    // Compute playoff seeds directly from the official Winners Bracket (1v4, 2v3), falling back to standings
    const standingsSorted = [...(stateW1?.rostersData || [])].sort(
      (a, b) => (b.wins - a.wins) || (b.fptsSeason - a.fptsSeason)
    );
    const seedByRosterId = new Map();
    standingsSorted.forEach((r, idx) => seedByRosterId.set(Number(r.rosterId), idx + 1));
    const wbSemisForSeeds = (winnersBracket || []).filter((e) => Number(e.r) === 1 && e.t1 && e.t2).sort((a, b) => a.m - b.m);
    if (wbSemisForSeeds.length >= 2) {
      seedByRosterId.set(Number(wbSemisForSeeds[0].t1), 1);
      seedByRosterId.set(Number(wbSemisForSeeds[0].t2), 4);
      seedByRosterId.set(Number(wbSemisForSeeds[1].t1), 2);
      seedByRosterId.set(Number(wbSemisForSeeds[1].t2), 3);
    }

    const isToiletBowl = (stateW1?.league?.playoffType ?? 0) === 0;

    const buildSeriesForMatch = (entry, bracketType, idxLabel) => {
      const idA = entry.t1 ? Number(entry.t1) : null;
      const idB = entry.t2 ? Number(entry.t2) : null;
      if (!idA || !idB) return null;
      const rA1 = rMapW1.get(idA);
      const rB1 = rMapW1.get(idB);
      const rA2 = rMapW2.get(idA);
      const rB2 = rMapW2.get(idB);
      if (!rA1 || !rB1 || !rA2 || !rB2) return null;

      const sim = simulateTwoWeekH2HSeries(rA1, rB1, rA2, rB2, 10000, 20260000 + week1 * 100 + entry.m + (bracketType === 'losers' ? 50 : 0));
      sim.teamA.seed = seedByRosterId.get(idA) || null;
      sim.teamB.seed = seedByRosterId.get(idB) || null;
      const isTbMatch = bracketType === 'losers' && isToiletBowl;
      if (isTbMatch) {
        sim.teamA.escapeProb = sim.teamA.seriesWinProb;
        sim.teamB.escapeProb = sim.teamB.seriesWinProb;
        sim.teamA.toiletAdvanceProb = Number((1 - sim.teamA.seriesWinProb).toFixed(4));
        sim.teamB.toiletAdvanceProb = Number((1 - sim.teamB.seriesWinProb).toFixed(4));
      }
      return {
        seriesId: `${bracketType}_r${activeRound}_m${entry.m}`,
        bracketType,
        isToiletBowl: isTbMatch,
        isToiletElimination: isTbMatch && (activeRound === 1 || entry.p === 1),
        round: activeRound,
        matchNum: entry.m,
        place: entry.p || null,
        label: idxLabel,
        week1,
        week2,
        leg1Status,
        leg2Status,
        winnerRosterId: entry.w ? Number(entry.w) : null,
        ...sim
      };
    };

    const roundLabel = (entry, bracketType) => {
      if (bracketType === 'winners') {
        if (activeRound === 1) return `Semifinal ${entry.m}`;
        if (entry.p === 1) return 'Championship Final';
        if (entry.p === 3) return '3rd Place Match';
        return `Playoff Match ${entry.m}`;
      }
      if (isToiletBowl) {
        if (activeRound === 1) return `Toilet Bowl Semi ${entry.m}`;
        if (entry.p === 1) return 'Toilet Bowl Final (Last Place)';
        if (entry.p === 3) return '7th / 8th Place (Escaped)';
        return `Toilet Bowl Match ${entry.m}`;
      }
      if (activeRound === 1) return `Consolation Semi ${entry.m}`;
      if (entry.p === 1) return 'Consolation Final';
      return `Consolation Match ${entry.m}`;
    };

    const wbRound = (winnersBracket || []).filter((e) => Number(e.r) === activeRound);
    const lbRound = (losersBracket || []).filter((e) => Number(e.r) === activeRound);

    const winnersSeries = wbRound
      .map((e) => buildSeriesForMatch(e, 'winners', roundLabel(e, 'winners')))
      .filter(Boolean);
    const losersSeries = lbRound
      .map((e) => buildSeriesForMatch(e, 'losers', roundLabel(e, 'losers')))
      .filter(Boolean);

    // Compute exact 4-Team Championship Odds & 4-Team Toilet Bowl ("Last Place") Odds (reusing Wks 16 & 17 once!)
    let championshipOdds = [];
    let possibleFinalsMatchups = [];
    let finalsProjectedPreviewSeries = [];
    let toiletBowlOdds = [];
    let possibleToiletFinalsMatchups = [];
    let toiletFinalsProjectedPreviewSeries = [];

    const sfEntries = (winnersBracket || []).filter((e) => Number(e.r) === 1 && e.t1 && e.t2);
    const tbSfEntries = (losersBracket || []).filter((e) => Number(e.r) === 1 && e.t1 && e.t2);

    if (sfEntries.length === 2 || tbSfEntries.length === 2) {
      // Load Weeks 16 & 17 once (or reuse stateW1/stateW2 if already in Round 2)
      const [s16, s17] = activeRound === 2
        ? [stateW1, stateW2]
        : await Promise.all([loadWeek(16), loadWeek(17)]);
      const rMap16 = buildRosterMapForLeg(s16, 16);
      const rMap17 = buildRosterMapForLeg(s17, 17);

      // Lazily load Weeks 14 & 15 once if previewing Round 2 while Round 1 winners are not locked yet
      const needsR1SimAny =
        activeRound !== 1 &&
        (sfEntries.some((e) => !e.w) || tbSfEntries.some((e) => !e.w));
      let rMap14 = null, rMap15 = null;
      if (needsR1SimAny) {
        const [s14, s15] = await Promise.all([loadWeek(14), loadWeek(15)]);
        rMap14 = buildRosterMapForLeg(s14, 14);
        rMap15 = buildRosterMapForLeg(s15, 15);
      }

      const buildSemiForOdds = (e, seedSalt, isLosersTb = false) => {
        const idA = Number(e.t1);
        const idB = Number(e.t2);
        if (e.w) {
          // Note: In Sleeper Toilet Bowl (playoff_type=0), e.w is the LOWER scorer who ADVANCES toward last place!
          const advA = Number(e.w) === idA ? 1 : 0;
          const winScoreProbA = isLosersTb ? (1 - advA) : advA;
          return {
            teamA: { ...(rMap16.get(idA) || { rosterId: idA }), rosterId: idA, seed: seedByRosterId.get(idA), seriesWinProb: winScoreProbA, seriesLivePts: 0, seriesProjImp: 0 },
            teamB: { ...(rMap16.get(idB) || { rosterId: idB }), rosterId: idB, seed: seedByRosterId.get(idB), seriesWinProb: 1 - winScoreProbA, seriesLivePts: 0, seriesProjImp: 0 }
          };
        }
        if (rMap14 && rMap15 && rMap14.get(idA) && rMap14.get(idB) && rMap15.get(idA) && rMap15.get(idB)) {
          return simulateTwoWeekH2HSeries(rMap14.get(idA), rMap14.get(idB), rMap15.get(idA), rMap15.get(idB), 5000, seedSalt + e.m);
        }
        return {
          teamA: { ...(rMap16.get(idA) || { rosterId: idA }), rosterId: idA, seed: seedByRosterId.get(idA), seriesWinProb: 0.5, seriesLivePts: 0, seriesProjImp: 0 },
          teamB: { ...(rMap16.get(idB) || { rosterId: idB }), rosterId: idB, seed: seedByRosterId.get(idB), seriesWinProb: 0.5, seriesLivePts: 0, seriesProjImp: 0 }
        };
      };

      // A. WINNERS BRACKET — 4-Team Championship Odds & Projected Finals Preview
      if (sfEntries.length === 2) {
        let sf1, sf2;
        if (activeRound === 1 && winnersSeries.length === 2) {
          sf1 = winnersSeries[0];
          sf2 = winnersSeries[1];
        } else {
          sf1 = buildSemiForOdds(sfEntries[0], 20261415, false);
          sf2 = buildSemiForOdds(sfEntries[1], 20261415, false);
        }

        const sf1Teams = [sf1.teamA, sf1.teamB];
        const sf2Teams = [sf2.teamA, sf2.teamB];
        const titleProbById = new Map();
        for (const t of [...sf1Teams, ...sf2Teams]) titleProbById.set(t.rosterId, 0);

        for (const tA of sf1Teams) {
          for (const tB of sf2Teams) {
            const rA16 = rMap16.get(tA.rosterId);
            const rB16 = rMap16.get(tB.rosterId);
            const rA17 = rMap17.get(tA.rosterId);
            const rB17 = rMap17.get(tB.rosterId);
            if (!rA16 || !rB16 || !rA17 || !rB17) continue;

            const finSim = simulateTwoWeekH2HSeries(rA16, rB16, rA17, rB17, 6000, 20261617 + tA.rosterId * 31 + tB.rosterId);
            finSim.teamA.seed = seedByRosterId.get(tA.rosterId) || null;
            finSim.teamB.seed = seedByRosterId.get(tB.rosterId) || null;
            const matchupProb = Number((tA.seriesWinProb * tB.seriesWinProb).toFixed(4));

            titleProbById.set(tA.rosterId, titleProbById.get(tA.rosterId) + matchupProb * finSim.teamA.seriesWinProb);
            titleProbById.set(tB.rosterId, titleProbById.get(tB.rosterId) + matchupProb * finSim.teamB.seriesWinProb);

            possibleFinalsMatchups.push({
              seriesId: `preview_fin_${tA.rosterId}_vs_${tB.rosterId}`,
              bracketType: 'winners',
              isToiletBowl: false,
              isToiletElimination: false,
              round: 2,
              place: 1,
              isProjectedPreview: true,
              matchupProb,
              label: `Projected Final (${(matchupProb * 100).toFixed(1)}% likely)`,
              week1: 16,
              week2: 17,
              leg1Status: 16 < currentNflWeek ? 'complete' : (16 === currentNflWeek ? 'live' : 'upcoming'),
              leg2Status: 17 < currentNflWeek ? 'complete' : (17 === currentNflWeek ? 'live' : 'upcoming'),
              ...finSim
            });
          }
        }

        possibleFinalsMatchups.sort((a, b) => b.matchupProb - a.matchupProb);
        if (activeRound === 2 && !winnersSeries.length && possibleFinalsMatchups.length) {
          finalsProjectedPreviewSeries = possibleFinalsMatchups;
        }

        // If officially in Round 2 (Championship locked), read exact title odds from `winnersSeries` Championship match
        if (activeRound === 2 && winnersSeries.length) {
          const champMatch = winnersSeries.find((s) => s.place === 1) || winnersSeries[0];
          if (champMatch) {
            for (const id of titleProbById.keys()) titleProbById.set(id, 0);
            titleProbById.set(champMatch.teamA.rosterId, champMatch.teamA.seriesWinProb);
            titleProbById.set(champMatch.teamB.rosterId, champMatch.teamB.seriesWinProb);
          }
        }

        championshipOdds = [...sf1Teams, ...sf2Teams].map((t) => ({
          rosterId: t.rosterId,
          seed: seedByRosterId.get(t.rosterId) || null,
          teamName: t.teamName,
          ownerName: t.ownerName,
          avatarUrl: t.avatarUrl,
          semiWinProb: t.seriesWinProb,
          titleProb: Number((titleProbById.get(t.rosterId) || 0).toFixed(4)),
          seriesLivePts: t.seriesLivePts,
          seriesProjImp: t.seriesProjImp
        })).sort((a, b) => b.titleProb - a.titleProb || b.semiWinProb - a.semiWinProb);
      }

      // B. TOILET BOWL (LOSERS BRACKET) — 4-Team Last-Place Odds & Projected Toilet Bowl Finals Preview
      // In Sleeper Toilet Bowl (playoff_type === 0), the LOWER 2-week score advances to the Toilet Bowl Final (m:3, p:1)
      // and the LOWER 2-week score in the Toilet Bowl Final finishes Dead Last (#10 / Toilet Bowl Loser).
      if (tbSfEntries.length === 2) {
        let tb1, tb2;
        if (activeRound === 1 && losersSeries.length === 2) {
          tb1 = losersSeries[0];
          tb2 = losersSeries[1];
        } else {
          tb1 = buildSemiForOdds(tbSfEntries[0], 20262415, isToiletBowl);
          tb2 = buildSemiForOdds(tbSfEntries[1], 20262415, isToiletBowl);
        }

        const tb1Teams = [tb1.teamA, tb1.teamB];
        const tb2Teams = [tb2.teamA, tb2.teamB];
        const lastPlaceProbById = new Map();
        for (const t of [...tb1Teams, ...tb2Teams]) lastPlaceProbById.set(t.rosterId, 0);

        for (const tA of tb1Teams) {
          for (const tB of tb2Teams) {
            const rA16 = rMap16.get(tA.rosterId);
            const rB16 = rMap16.get(tB.rosterId);
            const rA17 = rMap17.get(tA.rosterId);
            const rB17 = rMap17.get(tB.rosterId);
            if (!rA16 || !rB16 || !rA17 || !rB17) continue;

            const tbFinSim = simulateTwoWeekH2HSeries(rA16, rB16, rA17, rB17, 6000, 20262617 + tA.rosterId * 37 + tB.rosterId);
            tbFinSim.teamA.seed = seedByRosterId.get(tA.rosterId) || null;
            tbFinSim.teamB.seed = seedByRosterId.get(tB.rosterId) || null;
            if (isToiletBowl) {
              tbFinSim.teamA.escapeProb = tbFinSim.teamA.seriesWinProb;
              tbFinSim.teamB.escapeProb = tbFinSim.teamB.seriesWinProb;
              tbFinSim.teamA.toiletAdvanceProb = Number((1 - tbFinSim.teamA.seriesWinProb).toFixed(4));
              tbFinSim.teamB.toiletAdvanceProb = Number((1 - tbFinSim.teamB.seriesWinProb).toFixed(4));
            }

            // For Toilet Bowl (loser advances), team enters Toilet Final with prob (1 - seriesWinProb)
            const advProbA = isToiletBowl ? (1 - tA.seriesWinProb) : tA.seriesWinProb;
            const advProbB = isToiletBowl ? (1 - tB.seriesWinProb) : tB.seriesWinProb;
            const matchupProb = Number((advProbA * advProbB).toFixed(4));

            // And finishes Dead Last (loses the Toilet Bowl Final) with prob (1 - finWinProb)
            const loseFinalA = isToiletBowl ? (1 - tbFinSim.teamA.seriesWinProb) : tbFinSim.teamA.seriesWinProb;
            const loseFinalB = isToiletBowl ? (1 - tbFinSim.teamB.seriesWinProb) : tbFinSim.teamB.seriesWinProb;

            lastPlaceProbById.set(tA.rosterId, lastPlaceProbById.get(tA.rosterId) + matchupProb * loseFinalA);
            lastPlaceProbById.set(tB.rosterId, lastPlaceProbById.get(tB.rosterId) + matchupProb * loseFinalB);

            possibleToiletFinalsMatchups.push({
              seriesId: `preview_tb_${tA.rosterId}_vs_${tB.rosterId}`,
              bracketType: 'losers',
              isToiletBowl,
              isToiletElimination: isToiletBowl,
              round: 2,
              place: 1,
              isProjectedPreview: true,
              matchupProb,
              label: isToiletBowl
                ? `Projected Toilet Bowl Final (${(matchupProb * 100).toFixed(1)}% likely)`
                : `Projected Consolation Final (${(matchupProb * 100).toFixed(1)}% likely)`,
              week1: 16,
              week2: 17,
              leg1Status: 16 < currentNflWeek ? 'complete' : (16 === currentNflWeek ? 'live' : 'upcoming'),
              leg2Status: 17 < currentNflWeek ? 'complete' : (17 === currentNflWeek ? 'live' : 'upcoming'),
              ...tbFinSim
            });
          }
        }

        possibleToiletFinalsMatchups.sort((a, b) => b.matchupProb - a.matchupProb);
        if (activeRound === 2 && !losersSeries.length && possibleToiletFinalsMatchups.length) {
          toiletFinalsProjectedPreviewSeries = possibleToiletFinalsMatchups;
        }

        // If officially in Round 2 (Toilet Bowl Final locked), read exact last-place odds from place === 1 Toilet Final
        if (activeRound === 2 && losersSeries.length) {
          const tbFinalMatch = losersSeries.find((s) => s.place === 1) || losersSeries[0];
          if (tbFinalMatch) {
            for (const id of lastPlaceProbById.keys()) lastPlaceProbById.set(id, 0);
            const loseA = isToiletBowl ? (1 - tbFinalMatch.teamA.seriesWinProb) : tbFinalMatch.teamA.seriesWinProb;
            const loseB = isToiletBowl ? (1 - tbFinalMatch.teamB.seriesWinProb) : tbFinalMatch.teamB.seriesWinProb;
            lastPlaceProbById.set(tbFinalMatch.teamA.rosterId, loseA);
            lastPlaceProbById.set(tbFinalMatch.teamB.rosterId, loseB);
          }
        }

        toiletBowlOdds = [...tb1Teams, ...tb2Teams].map((t) => {
          const escapeProb = t.seriesWinProb;
          const toiletFinalProb = isToiletBowl ? Number((1 - escapeProb).toFixed(4)) : escapeProb;
          return {
            rosterId: t.rosterId,
            seed: seedByRosterId.get(t.rosterId) || null,
            teamName: t.teamName,
            ownerName: t.ownerName,
            avatarUrl: t.avatarUrl,
            escapeProb,
            toiletFinalProb,
            lastPlaceProb: Number((lastPlaceProbById.get(t.rosterId) || 0).toFixed(4)),
            seriesLivePts: t.seriesLivePts,
            seriesProjImp: t.seriesProjImp
          };
        }).sort((a, b) => b.lastPlaceProb - a.lastPlaceProb || b.toiletFinalProb - a.toiletFinalProb);
      }
    }

    return {
      computeTimeMs: Date.now() - startMs,
      season: stateW1?.league?.season || '2026',
      currentNflWeek,
      activeRound,
      roundName: activeRound === 1 ? 'Semifinals (Weeks 14–15)' : 'Championship & 3rd Place (Weeks 16–17)',
      isToiletBowl,
      week1,
      week2,
      leg1Status,
      leg2Status,
      starterSlots,
      winnersSeries,
      losersSeries,
      finalsProjectedPreviewSeries,
      possibleFinalsMatchups,
      championshipOdds,
      toiletFinalsProjectedPreviewSeries,
      possibleToiletFinalsMatchups,
      toiletBowlOdds,
      nflGamesLeg1: stateW1?.nflGames || [],
      nflGamesLeg2: stateW2?.nflGames || [],
      stateW1,
      stateW2
    };
  }

  /**
   * 2-WEEK CUMULATIVE H2H PLAYOFF LINEUP OPTIMIZER (NO MEDIANS)
   * Optimizes `targetRosterId`'s 14-slot lineup for either Leg 1 (Wk 14 / 16) or Leg 2 (Wk 15 / 17)
   * of a 2-week playoff series against their exact playoff bracket opponent, incorporating:
   *  - Exact locked Leg 1 final score carryover (when optimizing Leg 2) OR correlated Leg 2 projection (when optimizing Leg 1)
   *  - Pure 2-Week H2H Win Probability (ZERO league medians!)
   *  - All 8 Floor & Variance-Minimization options + Live Player Locking
   *  - Smart auto-projection of an opponent's unset pre-game roster (so you never optimize against a 0.0 phantom opponent)
   */
  function runPlayoffTwoWeekLineupOptimizer(playoffState, targetRosterId = 3, options = {}) {
    if (!playoffState || !playoffState.stateW1 || !playoffState.stateW2) return null;
    const rid = Number(targetRosterId);
    const opts = options || {};
    const requestedLeg = opts.legNum ? Number(opts.legNum) : (playoffState.leg1Status === 'complete' && playoffState.leg2Status !== 'upcoming' ? 2 : 1);
    const activeLegNum = requestedLeg === 2 ? 2 : 1;
    const autoFillOppUnset = opts.autoFillOppUnset !== undefined ? Boolean(opts.autoFillOppUnset) : true;

    const allSeries = [
      ...(playoffState.winnersSeries || []),
      ...(playoffState.finalsProjectedPreviewSeries || []),
      ...(playoffState.losersSeries || []),
      ...(playoffState.toiletFinalsProjectedPreviewSeries || [])
    ];

    // Find targetRosterId's playoff series (or if not in bracket, pick primary series & warn cleanly)
    let matchedSeries = allSeries.find((s) => Number(s.teamA.rosterId) === rid || Number(s.teamB.rosterId) === rid) || null;
    const inPlayoffSeries = Boolean(matchedSeries);
    if (!matchedSeries) {
      // Fallback: let non-playoff teams still run 2-week H2H optimization against their scheduled opponent or #1 seed
      const fallbackOpp = (playoffState.stateW1.rostersData || []).find((r) => Number(r.rosterId) !== rid);
      const rMe1 = (playoffState.stateW1.rostersData || []).find((r) => Number(r.rosterId) === rid);
      const rMe2 = (playoffState.stateW2.rostersData || []).find((r) => Number(r.rosterId) === rid);
      const rOpp1 = fallbackOpp;
      const rOpp2 = (playoffState.stateW2.rostersData || []).find((r) => Number(r.rosterId) === Number(fallbackOpp?.rosterId));
      if (!rMe1 || !rOpp1) return null;
      matchedSeries = {
        seriesId: `custom_${rid}_vs_${rOpp1.rosterId}`,
        label: `2-Week H2H Simulation`,
        week1: playoffState.week1,
        week2: playoffState.week2,
        leg1Status: playoffState.leg1Status,
        leg2Status: playoffState.leg2Status,
        teamA: { rosterId: rid, teamName: rMe1.teamName, leg1: rMe1, leg2: rMe2 },
        teamB: { rosterId: rOpp1.rosterId, teamName: rOpp1.teamName, leg1: rOpp1, leg2: rOpp2 }
      };
    }

    const isTeamA = Number(matchedSeries.teamA.rosterId) === rid;
    const mySeriesTeam = isTeamA ? matchedSeries.teamA : matchedSeries.teamB;
    const oppSeriesTeam = isTeamA ? matchedSeries.teamB : matchedSeries.teamA;

    const activeState = activeLegNum === 1 ? playoffState.stateW1 : playoffState.stateW2;
    const otherState = activeLegNum === 1 ? playoffState.stateW2 : playoffState.stateW1;
    const activeLegWeek = activeLegNum === 1 ? playoffState.week1 : playoffState.week2;
    const otherLegWeek = activeLegNum === 1 ? playoffState.week2 : playoffState.week1;
    const activeLegStatus = activeLegNum === 1 ? playoffState.leg1Status : playoffState.leg2Status;
    const otherLegStatus = activeLegNum === 1 ? playoffState.leg2Status : playoffState.leg1Status;

    const slots = playoffState.starterSlots || activeState.league.starterSlots || [];
    const myActiveRaw = activeLegNum === 1 ? mySeriesTeam.leg1 : mySeriesTeam.leg2;
    const oppActiveFromSeries = activeLegNum === 1 ? oppSeriesTeam.leg1 : oppSeriesTeam.leg2;
    const myOtherLeg = activeLegNum === 1 ? mySeriesTeam.leg2 : mySeriesTeam.leg1;
    const oppOtherFromSeries = activeLegNum === 1 ? oppSeriesTeam.leg2 : oppSeriesTeam.leg1;

    // Check raw Sleeper starter counts on both legs so autoFillOppUnset toggle works cleanly regardless of how playoffState was built
    const oppActiveRawSleeper = (activeState?.rostersData || []).find((r) => Number(r.rosterId) === Number(oppSeriesTeam.rosterId)) || oppActiveFromSeries;
    const oppOtherRawSleeper = (otherState?.rostersData || []).find((r) => Number(r.rosterId) === Number(oppSeriesTeam.rosterId)) || oppOtherFromSeries;
    const oppEmptyCount = (oppActiveRawSleeper?.starters || []).filter((p) => !p || !p.playerId || String(p.playerId) === '0').length;
    const oppOtherEmptyCount = (oppOtherRawSleeper?.starters || []).filter((p) => !p || !p.playerId || String(p.playerId) === '0').length;

    let oppActiveOverride = activeLegStatus === 'upcoming' ? oppActiveFromSeries : oppActiveRawSleeper;
    let oppOtherOverride = otherLegStatus === 'upcoming' ? oppOtherFromSeries : oppOtherRawSleeper;
    let oppWasAutoFilled = false;
    if (autoFillOppUnset && activeLegStatus !== 'complete' && oppEmptyCount >= 4) {
      oppActiveOverride = prepareFutureLegRoster(oppActiveRawSleeper, slots);
      oppWasAutoFilled = true;
    }
    if (autoFillOppUnset && otherLegStatus !== 'complete' && oppOtherEmptyCount >= 4) {
      oppOtherOverride = prepareFutureLegRoster(oppOtherRawSleeper, slots);
      oppWasAutoFilled = true;
    }

    // If optimizing a future leg (e.g. Week 15/16/17), use our own prepared roster override so unset slots evaluate cleanly
    const myActiveOverride = activeLegStatus === 'upcoming' ? myActiveRaw : null;

    const optRes = runSimulationLineupOptimizer(activeState, rid, {
      ...opts,
      playoffContext: {
        round: playoffState.activeRound,
        week1: playoffState.week1,
        week2: playoffState.week2,
        activeLegNum,
        activeLegWeek,
        otherLegWeek,
        activeLegStatus,
        otherLegStatus,
        seriesLabel: matchedSeries.label,
        oppRosterId: oppSeriesTeam.rosterId,
        oppActiveRosterOverride: oppActiveOverride,
        myActiveRosterOverride: myActiveOverride,
        otherLegMyRoster: myOtherLeg,
        otherLegOppRoster: oppOtherOverride,
        oppWasAutoFilled
      }
    });

    if (!optRes) return null;

    const myOtherProj = Number((myOtherLeg?.improvedTotalProj || myOtherLeg?.currentPts || 0).toFixed(2));
    const oppOtherProj = Number((oppOtherOverride?.improvedTotalProj || oppOtherOverride?.currentPts || 0).toFixed(2));
    const myOtherAct = Number((myOtherLeg?.currentPts || 0).toFixed(2));
    const oppOtherAct = Number((oppOtherOverride?.currentPts || 0).toFixed(2));
    const oppActiveProj = Number((oppActiveOverride?.improvedTotalProj || 0).toFixed(2));
    const oppActiveAct = Number((oppActiveOverride?.currentPts || 0).toFixed(2));

    optRes.playoffMeta = {
      isPlayoffMode: true,
      inPlayoffSeries,
      round: playoffState.activeRound,
      roundName: playoffState.roundName,
      seriesId: matchedSeries.seriesId,
      seriesLabel: matchedSeries.label,
      isProjectedPreview: Boolean(matchedSeries.isProjectedPreview),
      week1: playoffState.week1,
      week2: playoffState.week2,
      activeLegNum,
      activeLegWeek,
      otherLegWeek,
      activeLegStatus,
      otherLegStatus,
      mySeed: mySeriesTeam.seed || null,
      oppSeed: oppSeriesTeam.seed || null,
      oppRosterId: oppSeriesTeam.rosterId,
      oppTeamName: oppSeriesTeam.teamName,
      oppActiveProj,
      oppActiveAct,
      oppEmptyCount,
      oppOtherEmptyCount,
      oppWasAutoFilled,
      myOtherLegProj: myOtherProj,
      oppOtherLegProj: oppOtherProj,
      myOtherLegActual: myOtherAct,
      oppOtherLegActual: oppOtherAct,
      otherLegNetDiff: Number((myOtherProj - oppOtherProj).toFixed(2)),
      combinedProjCurrent: Number((optRes.currentSetMetrics.expectedPts + myOtherProj).toFixed(2)),
      combinedProjOptimal: Number((optRes.optimalCandidate.metrics.expectedPts + myOtherProj).toFixed(2)),
      combinedProjOpp: Number((oppActiveProj + oppOtherProj).toFixed(2)),
      combinedLiveMe: Number(((myActiveRaw?.currentPts || 0) + myOtherAct).toFixed(2)),
      combinedLiveOpp: Number((oppActiveAct + oppOtherAct).toFixed(2)),
      championshipOdds: playoffState.championshipOdds || []
    };

    return optRes;
  }

  return {
    DEFAULT_LEAGUE_ID,
    clearCache,
    getLeagueLiveState,
    getPlayoffTwoWeekState,
    simulateTwoWeekH2HSeries,
    runPlayoffTwoWeekLineupOptimizer,
    getPregameHistoricalWeekState,
    runHistoricalBacktest,
    runRestOfSeasonSimulation,
    recomputeLeagueFromRosters,
    applyAutoSubForByeOrOut,
    runJointLeagueSimulation,
    runPlayInSimulation,
    fetchPlayInRecentScorers,
    formatLiveStatLine,
    describeLiveStatDelta,
    runSimulationLineupOptimizer,
    analyzeWaiverIdpUpgrades,
    computePairwisePlayerCorrelation,
    isEligibleForSlot,
    isPlayerLocked
  };
});
