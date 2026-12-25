// The scorecard and the two house-price models, computed in the browser.
// test/model.test.js checks every number here against the Python models.

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const logit = (p) => { const q = Math.min(1 - 1e-6, Math.max(1e-6, p)); return Math.log(q / (1 - q)); };
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const FACTOR = 20 / Math.log(2); // 20 points double the odds
const OFFSET = 600 - FACTOR * Math.log(20); // 600 points at 20 to 1

/** Weight of evidence for one variable: the value's bin, looked up. */
function woe(v, value) {
  if (v.groups) return v.woe[v.groups.findIndex((g) => g.includes(value))];
  let i = 0;
  while (i < v.splits.length && value >= v.splits[i]) i++;
  return v.woe[i];
}

/** Everything the scorecard says about one loan. */
export function scoreLoan(m, loan) {
  const x = { ...loan, log_upb: loan.log_upb ?? Math.log(loan.amount) };
  let z = m.scorecard.intercept;
  const lost = [];
  for (const v of m.scorecard.variables) {
    const w = woe(v, x[v.name]);
    z += v.coef * w;
    // points below the best bin: the usual basis for the reasons on a US decline letter
    const best = Math.max(...v.woe.map((u) => -v.coef * u));
    lost.push({ name: v.name, points: FACTOR * (best + v.coef * w) });
  }
  lost.sort((a, b) => b.points - a.points);
  return {
    score: OFFSET - FACTOR * z,
    pdRaw: sigmoid(z),
    pd: sigmoid(m.platt.a + m.platt.b * z),
    reasons: lost.filter((r) => r.points > 0.5),
  };
}

/** The chance of default once the 2-year change in local home prices is known. */
export function pdWithPrices(m, pd, change8q) {
  const c = m.pd_hpi, h = clamp(change8q, -0.5, 0.6);
  return sigmoid(c.intercept + c.logit_scorecard_pd * logit(pd) + c.hpa_8q * h + c.hpa_8q_decline * Math.max(0, -h));
}

/** Share of the balance lost if the loan defaults, given the 3-year change in home prices. */
export function lossShare(m, ltv, hasInsurance, judicial, change12q) {
  const c = m.lgd_hpi;
  const now = clamp(ltv / 100 / (1 + clamp(change12q, -0.6, 1.5)), 0.05, 2.5);
  return sigmoid(c.intercept + c.mtm_ltv * now + c.mtm_ltv_over_80 * Math.max(0, now - 0.8)
    + c.mtm_ltv_over_100 * Math.max(0, now - 1) + c.has_mi * (hasInsurance ? 1 : 0) + c.judicial * (judicial ? 1 : 0));
}

export function random(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
