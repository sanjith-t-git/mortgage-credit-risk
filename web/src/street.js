// The street: one building for each year's loans, five windows to a floor, one window for each
// loan in 1,000 that defaulted. Black up to what the model expected, red above it. Buildings have
// whole floors, so the top one may be part empty.
import { INK, ACCENT, fit, pen, animate } from './ink.js';
const PER = 5, TOP = 150; // windows per floor; the tallest building there is room for
const ease = (t) => 1 - (1 - t) ** 4;

export function createStreet(road, lots, canvas, buttons, years) {
  let from = years.map(() => null), to = from, now = from, picked = 0, stop = () => {};
  function draw() {
    const { g, w: W, h: H } = fit(canvas), G = H - 34, lot = W / years.length, w = Math.min(44, lot * 0.76), fh = (G - 66) / (TOP / PER), base = 9;
    pen(g, 1)(0, G, W, G, INK, 1.3);
    years.forEach((year, i) => {
      const hit = buttons.children[i], r = now[i], x = lot * (i + 0.5) - w / 2, line = pen(g, year), on = i === picked;
      g.textAlign = 'center'; g.fillStyle = on ? INK : '#696357'; g.font = `${on ? 500 : 400} 16px Newsreader, Georgia, serif`;
      g.fillText(lot > 46 ? year : `’${String(year).slice(2)}`, x + w / 2, G + 23);
      if (on) line(x + w / 2 - 17, G + 29, x + w / 2 + 17, G + 29);
      hit.style.width = `${w + 8}px`; hit.style.margin = `0 ${(lot - w - 8) / 2}px`; hit.style.height = '34px';
      if (!r) return; // fewer than 300 loans: an empty lot
      const [a, e, floors, planned] = r, top = G - base - floors * fh, plan = G - base - planned * fh, n = Math.round(a), known = Math.round(e), over = n > known, c = over ? ACCENT : INK, tall = Math.min(17, w * 0.4);
      hit.style.height = `${H - top + tall}px`; // the roof down to the year
      line(x, G, x, Math.max(top, plan)); line(x + w, G, x + w, Math.max(top, plan));
      if (top < plan - 1) { line(x, plan, x, top, c); line(x + w, plan, x + w, top, c); line(x - 3, plan, x + w + 3, plan, INK, 1.3); }
      line(x - 3, top, x + w / 2, top - tall, c); line(x + w / 2, top - tall, x + w + 3, top, c); line(x - 3, top, x + w + 3, top, c);
      const cell = (w - 7) / PER;
      for (let k = 0; k < n; k++) {
        const y = G - base - (Math.floor(k / PER) + 0.78) * fh, q = k < known ? INK : ACCENT;
        if (y < top - 1) break;
        g.lineWidth = 0.9; g.strokeStyle = g.fillStyle = q; g.beginPath(); g.rect(x + 4.5 + (k % PER) * cell, y, cell * 0.58, fh * 0.56); (k * 7 + year) % 11 < 2 ? g.fill() : g.stroke();
      }
      if (over) for (let y = top + 4; y < plan - 3; y += 5) line(x + w + 1, y, x + w + Math.min(7, lot - w - 2), y + 4, c, 0.65);
      if (on || a > 35) { g.fillStyle = INK; g.font = `400 ${on ? 34 : 18}px Newsreader, Georgia, serif`; g.fillText(String(n), x + w / 2, top - tall - 9); }
    });
  }
  function size() { lots.style.width = `${Math.max(road.clientWidth, years.length * 40)}px`; draw(); }
  new ResizeObserver(size).observe(road); size();
  return {
    /** rows: [defaults per 1,000, expected per 1,000] for each year, or null where there are too few loans. */
    show(rows) {
      stop(); from = now; to = rows.map((r) => r && [...r, ...r.map((v) => Math.max(1, Math.ceil(Math.round(v) / PER)))]);
      stop = animate(1300, (t) => {
        now = to.map((b, i) => { if (!b) return null; const a = from[i] ?? [0, 0, 0, 0], k = ease(Math.min(1, Math.max(0, t * 1.6 - (i / years.length) * 0.6))); return b.map((v, n) => a[n] + (v - a[n]) * k); });
        draw();
      });
    },
    pick(i) { picked = i; draw(); }, draw,
    reveal(i) { road.scrollTo({ left: (lots.clientWidth / years.length) * (i + 0.5) - road.clientWidth / 2 }); },
  };
}
