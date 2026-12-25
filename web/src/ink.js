// Pen strokes on a canvas: sharp on any screen, slightly uneven like a hand-drawn line.
import { random } from './model.js';
export const INK = '#23211d', FAINT = '#9a9382', ACCENT = '#c2331b';
export const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Fit a canvas to its box and return its pen and size. */
export function fit(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight, d = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
  const g = canvas.getContext('2d'); g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h); g.lineCap = 'round';
  return { g, w, h };
}
/** Draw now, and again whenever the canvas changes size, so strokes are never stretched. */
export function watch(canvas, draw) { new ResizeObserver(draw).observe(canvas); draw(); }
/** A pen whose wobble is the same every time for the same seed. */
export function pen(g, seed) {
  const rnd = random(seed), j = (a) => (rnd() - 0.5) * a;
  return (x1, y1, x2, y2, color = INK, width = 1.15) => {
    g.strokeStyle = color; g.lineWidth = width; g.beginPath(); g.moveTo(x1 + j(0.7), y1 + j(0.7));
    g.quadraticCurveTo((x1 + x2) / 2 + j(1.5), (y1 + y2) / 2 + j(1.5), x2 + j(0.7), y2 + j(0.7)); g.stroke();
  };
}
/** Run draw(0..1) over some milliseconds. Always finishes, even in a background tab. */
export function animate(ms, draw) {
  let raf = 0, end = 0; const t0 = performance.now();
  if (still()) { draw(1); return () => {}; }
  const step = (t) => { const k = Math.min(1, Math.max(0, (t - t0) / ms)); draw(k); if (k < 1) raf = requestAnimationFrame(step); else clearTimeout(end); };
  raf = requestAnimationFrame(step); end = setTimeout(() => { cancelAnimationFrame(raf); draw(1); }, ms + 250);
  return () => { cancelAnimationFrame(raf); clearTimeout(end); };
}
/** Rows of pen strokes, one stroke for each unit, filling the width. */
export function tally(canvas, count, most, color, seed = 1) {
  const { g, w, h } = fit(canvas), line = pen(g, seed), gap = (w - 4) / most;
  for (let i = 0; i < count; i++) line(2 + i * gap, 3, 2 + i * gap, h - 3, color, Math.min(1.5, gap * 0.45));
}
