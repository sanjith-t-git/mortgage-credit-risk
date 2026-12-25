import './style.css';
import { createStreet } from './street.js';
import { INK, FAINT, ACCENT, fit, tally, watch } from './ink.js';
import { REPO, STATES } from './content.js';
import { scoreLoan, pdWithPrices, random } from './model.js';

const $ = (s, root = document) => root.querySelector(s);
const load = (f) => fetch(`./data/${f}.json`).then((r) => { if (!r.ok) throw new Error(f); return r.json(); });
const YEARS = Array.from({ length: 25 }, (_, i) => 1999 + i);
const per1000 = (p) => { const v = 1000 * p; return v < 9.95 ? v.toFixed(1).replace(/\.0$/, '') : Math.round(v).toString(); };
const where = (p) => (p === 'US' ? 'the whole country' : STATES[p]);
const pick = { place: 'FL', year: 2007, prices: false };
const loan = { fico: 720, down: 10, dti: 38 };
let model, cohorts, years, street;

/* ---------------------------------------------------------------- the street */
const cohort = (p = pick.place, y = pick.year) => cohorts[p]?.[y];
const rate = (c) => (1000 * c.d) / c.n, plan = (c) => 1000 * (pick.prices ? c.pd_hpi : c.pd);
function showStreet() {
  street.show(YEARS.map((y) => { const c = cohort(pick.place, y); return c ? [rate(c), plan(c)] : null; }));
  read();
}
function read() {
  const c = cohort();
  street.pick(YEARS.indexOf(pick.year));
  for (const b of $('#years').children) b.setAttribute('aria-pressed', +b.dataset.y === pick.year);
  if (!c) $('#read').textContent = `fewer than 300 loans were made in ${pick.year}, so I left that year out.`;
  else {
    const fell = c.price[8];
    $('#read').innerHTML = `my model expected <b>${Math.round(plan(c))}</b> of every 1,000 loans made in ${pick.year} to go bad within two years. The real number was <b class="${rate(c) > plan(c) ? 'red' : ''}">${Math.round(rate(c))}</b>. Home prices went ${fell < 0 ? 'down' : 'up'} ${Math.abs(100 * fell).toFixed(0)}%.${c.d < 20 ? ` Only ${c.d} loans went bad here, so read it loosely.` : ''}`;
  }
  showLoan();
}
function setupStreet() {
  $('#years').innerHTML = YEARS.map((y) => `<button data-y="${y}" aria-label="${y}"></button>`).join('');
  const places = Object.keys(STATES).filter((p) => p !== 'US' && cohorts[p] && Object.keys(cohorts[p]).length).sort((a, b) => STATES[a].localeCompare(STATES[b]));
  $('#place').innerHTML = ['US', ...places].map((p) => `<option value="${p}">${p === 'US' ? 'the whole country' : STATES[p]}</option>`).join('');
  $('#place').value = pick.place;
  street = createStreet($('.road'), $('.lots'), $('.lots canvas'), $('#years'), YEARS);
  const at = (e) => { const b = e.target.closest('[data-y]'); if (b && +b.dataset.y !== pick.year) { pick.year = +b.dataset.y; read(); } };
  $('#years').onclick = at; $('#years').onpointerover = (e) => { if (e.pointerType === 'mouse') at(e); };
  $('#place').onchange = (e) => { pick.place = e.target.value; showStreet(); };
  $('#prices').onchange = (e) => { pick.prices = e.target.checked; showStreet(); };
  street.reveal(8); showStreet();
  document.fonts?.ready.then(() => street.draw());
}

/* ---------------------------------------------------------------- try a loan */
const SLIDERS = [ // key, name, low, high, step, unit, low end, high end
  ['fico', 'Credit score', 580, 820, 5, '', 'poor', 'excellent'],
  ['down', 'Down payment', 3, 60, 1, '%', 'small', 'large'],
  ['dti', 'Income that goes to debt', 10, 60, 1, '%', 'little', 'a lot'],
];
function setupLoan() {
  $('#loan').innerHTML = `<h2>Try a loan</h2><p class="lead">Move the sliders and see how risky my model thinks you are.</p>
    <div class="try"><div class="sliders">${SLIDERS.map(([k, name, lo, hi, step, , a, b]) => `<label><span>${name}</span><output></output><input type="range" data-k="${k}" min="${lo}" max="${hi}" step="${step}" value="${loan[k]}"><small>${a}</small><small>${b}</small></label>`).join('')}</div>
    <div class="answer"><p><b id="calm"></b> of 1,000 loans like this would go bad within two years.</p><p class="red" id="crash"></p></div></div>
    <canvas class="homes" role="img"></canvas>`;
  $('#loan').oninput = (e) => { loan[e.target.dataset.k] = +e.target.value; showLoan(); };
  watch($('.homes'), drawHomes);
}
function showLoan() {
  document.querySelectorAll('.sliders label').forEach((l, i) => { $('output', l).textContent = loan[SLIDERS[i][0]] + SLIDERS[i][5]; });
  const ltv = 100 - loan.down, c = cohort(), { pd } = scoreLoan(model, {
    fico: loan.fico, orig_ltv: ltv, orig_cltv: ltv, orig_dti: loan.dti, amount: 200000, rate_spread: 0,
    mi_pct: loan.down < 20 ? 25 : 0, num_borrowers: 1, term_bucket: '>20y', channel: 'R', property_type: 'SF',
  });
  const then = c && pdWithPrices(model, pd, c.price[8]);
  $('#calm').textContent = per1000(pd);
  $('#crash').innerHTML = c ? `<b>${per1000(then)}</b> with the home prices of ${pick.year} in ${where(pick.place)}.` : '';
  homes = [Math.round(1000 * pd), Math.round(1000 * (then ?? pd))]; drawHomes();
}

let homes = [0, 0];
const rnd0 = random(5), ORDER = Array.from({ length: 1000 }, (_, i) => [rnd0(), i]).sort((a, b) => a[0] - b[0]).map(([, i]) => i);
function drawHomes() { // 1,000 small homes; black ones go bad in ordinary times, red ones once prices are known
  const canvas = $('.homes'), cols = canvas.clientWidth < 700 ? 40 : 100, { g, w, h } = fit(canvas), rows = 1000 / cols, cw = w / cols, ch = h / rows, s = Math.min(cw, ch) * 0.62;
  const [n, m] = homes, kind = new Map(ORDER.slice(0, Math.max(n, m)).map((i, k) => [i, k < Math.min(n, m) || m <= n ? INK : ACCENT]));
  g.lineWidth = 0.9;
  for (let i = 0; i < 1000; i++) {
    const x = (i % cols) * cw + (cw - s) / 2, y = Math.floor(i / cols) * ch + (ch - s) / 2, c = kind.get(i);
    g.beginPath(); g.moveTo(x, y + s * 0.42); g.lineTo(x + s / 2, y); g.lineTo(x + s, y + s * 0.42); g.lineTo(x + s, y + s); g.lineTo(x, y + s); g.closePath();
    if (c) { g.fillStyle = c; g.fill(); } else { g.strokeStyle = FAINT; g.stroke(); }
  }
  canvas.setAttribute('aria-label', `1,000 homes. ${n} are expected to go bad in ordinary times, ${m} once home prices are known.`);
}

/* ---------------------------------------------------------------- what it missed */
function setupMissed() {
  const y = years.backtest.find((r) => r.year === 2007), sums = [[y.el, 'is what my model set aside', INK], [y.el_prices, 'is what it sets aside once it sees home prices', INK], [y.loss, 'is what lenders lost', ACCENT]];
  $('#missed').innerHTML = `<h2>It knew who was risky. It had no idea how many.</h2>
    <p class="lead">Even in the crash, someone who defaulted had scored worse than someone who didn’t 78% of the time. The size of the crash is what it got wrong, and so the money too.</p>
    <h3 class="sub">For every $10,000 lent in 2007 <span class="soft">Each stroke is a dollar.</span></h3>
    ${sums.map(([v, t]) => `<div class="sum"><canvas></canvas><p><b>$${v.toFixed(0)}</b> ${t}</p></div>`).join('')}
    <p class="lead">Falling prices explain only part of it. The rest came from things the model still can’t see, such as people losing their jobs.</p>
    <h3 class="sub">When would a bank have noticed?</h3>
    <ol class="three when">
      <li><h3>During 2007</h3><p>Payments on older loans started slipping. Loans 90 days late rose about 45% between March and December. This was the earliest useful sign.</p></li>
      <li><h3>Late 2008</h3><p>New loans were failing in their first year, at more than double the expected rate.</p></li>
      <li><h3>Early 2009</h3><p>The two-year count came in for loans from late 2006. Twice as many had gone bad as expected.</p></li>
    </ol>
    <h3 class="sub">It is off again</h3>
    <p class="lead">About 1.5% of loans made from 2022 to 2024 go bad, and the model says 0.6%. Prices were rising this time. Borrowers had more debt and higher rates than the ones it learned from.</p>`;
  document.querySelectorAll('.sum canvas').forEach((c, i) => watch(c, () => tally(c, Math.round(sums[i][0]), Math.round(y.loss), sums[i][2], i + 3)));
}
/* ---------------------------------------------------------------- how it was built */
function setupBuilt() {
  const b = years.backtest;
  $('#built').innerHTML = `<h2>How I built it</h2>
    <div class="three four">
      <div><h3>The loans</h3><p>1.4 million fixed-rate home loans from Freddie Mac’s public files, with 76 million monthly payment records. A default means 90 days behind, or lost to foreclosure or a similar sale, within two years. Payment breaks for Covid or disasters don’t count.</p></div>
      <div><h3>The model</h3><p>A points scorecard, like the ones banks use. It learned from loans made from 1999 to 2004, had its level set on 2005, and was then tested only on years it had never seen. A more complex model did slightly better, but this one is easier to explain.</p></div>
      <div><h3>Home prices</h3><p>Each loan is matched to the federal price index for its area. I kept every loan from 2006 to 2008 out of that part, so it couldn’t learn the crash.</p></div>
      <div><h3>What it can’t tell you</h3><p>These are loans Freddie Mac bought, so many of the riskiest of the 2000s aren’t here. Small states jump around from year to year. The loan you try is $200,000 over 30 years for a house, with one borrower, the market rate, and mortgage insurance under 20% down. It isn’t lending advice.</p></div>
    </div>
    <details><summary>Every year, all states</summary><div class="scroll"><table><thead><tr><th>Loans made in</th><th>Defaulted</th><th>Model expected</th><th>With home prices</th><th>Prices over two years</th></tr></thead><tbody>${b.map((r) => `<tr><td>${r.year}</td><td>${r.actual.toFixed(2)}%</td><td>${r.model.toFixed(2)}%</td><td>${r.with_prices.toFixed(2)}%</td><td>${r.price_change > 0 ? '+' : ''}${r.price_change.toFixed(0)}%</td></tr>`).join('')}</tbody></table></div></details>
    <p><a href="${REPO}">Code, results and full write-up on GitHub</a></p>
    <p class="soft fine">Sources: Freddie Mac Single-Family Loan-Level Dataset, Federal Housing Finance Agency House Price Index. The loan you try is scored in your browser and sent nowhere.</p>`;
}

Promise.all(['model', 'cohorts', 'years'].map(load)).then((d) => {
  [model, cohorts, years] = d;
  setupLoan(); setupStreet(); setupMissed(); setupBuilt();
}).catch((e) => { console.error(e); $('#read').textContent = 'this page could not load its data. Please refresh and try again.'; });
