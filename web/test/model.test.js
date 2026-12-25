import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { scoreLoan, pdWithPrices, lossShare } from '../src/model.js';

const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const m = read('../public/data/model.json'), cohorts = read('../public/data/cohorts.json'), cases = read('./cases.json');
const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

test('scores match the Python scorecard', () => {
  assert.equal(cases.length, 60);
  for (const c of cases) {
    const r = scoreLoan(m, c);
    near(r.score, c.score, 1e-6, 'score'); near(r.pdRaw, c.pd, 1e-9, 'raw chance'); near(r.pd, c.pd_cal, 1e-9, 'chance');
  }
});
test('house-price models match Python', () => {
  for (const c of cases) {
    near(pdWithPrices(m, c.pd_cal, c.hpa_8q), c.pd_hpi, 1e-9, 'chance with prices');
    near(lossShare(m, c.orig_ltv, c.mi_pct > 0, c.judicial, c.hpa_12q), c.lgd_hpi, 1e-9, 'loss share');
  }
});
test('every group has what the street needs', () => {
  for (const [place, years] of Object.entries(cohorts)) for (const [year, c] of Object.entries(years)) {
    assert.ok(c.n >= 300 && c.d >= 0 && c.d <= c.n, `${place} ${year}`);
    assert.ok(Math.abs(c.price) < 1); assert.ok(1000 * c.d / c.n < 150 && c.pd > 0 && c.pd_hpi > 0, `${place} ${year}`);
  }
});
