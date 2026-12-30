// Finds things that lie on plain paper.
const LIN = Float32Array.from({ length: 256 }, (_, i) => { const c = i / 255; return c <= .04045 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4; }), F = t => t > .008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
/** Lab colours after a small median-like blur; three planes. */
export function lab(img) {
  const { w, h, data } = img, n = w * h, L = new Float32Array(n), A = new Float32Array(n), B = new Float32Array(n);
  for (let i = 0; i < n; i++) { const r = LIN[data[i * 4]], g = LIN[data[i * 4 + 1]], b = LIN[data[i * 4 + 2]], x = F((.4124 * r + .3576 * g + .1805 * b) / .95047), y = F(.2126 * r + .7152 * g + .0722 * b), z = F((.0193 * r + .1192 * g + .9505 * b) / 1.08883); L[i] = 116 * y - 16; A[i] = 500 * (x - y); B[i] = 200 * (y - z); }
  return [L, A, B].map(P => blur(P, w, h));
}
function blur(P, w, h) { const T = new Float32Array(P.length), O = new Float32Array(P.length); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; T[i] = (P[x ? i - 1 : i] + 2 * P[i] + P[x < w - 1 ? i + 1 : i]) / 4; } for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; O[i] = (T[y ? i - w : i] + 2 * T[i] + T[y < h - 1 ? i + w : i]) / 4; } return O; }
const median = a => { const s = Float32Array.from(a).sort(); return s.length ? s[s.length >> 1] : 0; };
function solve(M, v) { const n = v.length; for (let i = 0; i < n; i++) { let p = i; for (let r = i + 1; r < n; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r; [M[i], M[p]] = [M[p], M[i]]; [v[i], v[p]] = [v[p], v[i]]; const d = M[i][i] || 1e-9; for (let r = 0; r < n; r++) if (r !== i) { const f = M[r][i] / d; for (let c = i; c < n; c++) M[r][c] -= f * M[i][c]; v[r] -= f * v[i]; } } return v.map((x, i) => x / (M[i][i] || 1e-9)); }

/** The surface under the tablet: a smooth change of colour, fitted to the edge of the photo and then to everything that agrees with it. */
export function surface(P, w, h) {
  const at = (x, y) => { const u = x / w - .5, v = y / h - .5; return [1, u, v, u * u, u * v, v * v]; }, pts = []; const m = Math.max(4, Math.round(Math.min(w, h) * .06)), step = Math.max(1, Math.round(Math.sqrt(w * h / 9000)));
  for (let y = 0; y < h; y += step) for (let x = 0; x < w; x += step) pts.push([x, y, x < m || y < m || x >= w - m || y >= h - m]);
  const dist = (c, [x, y]) => { const f = at(x, y), i = y * w + x; let s = 0; for (let k = 0; k < 3; k++) { let e = P[k][i]; for (let j = 0; j < 6; j++) e -= c[k][j] * f[j]; s += e * e * (k ? 1.7 : .4); } return Math.sqrt(s); };
  let use = pts.filter(p => p[2]), c, noise = 1;
  for (let round = 0; round < 6; round++) {
    const M = Array.from({ length: 6 }, () => new Float64Array(6)), V = [0, 1, 2].map(() => new Float64Array(6)); for (const [x, y] of use) { const f = at(x, y), i = y * w + x; for (let a = 0; a < 6; a++) { for (let b = 0; b < 6; b++) M[a][b] += f[a] * f[b]; for (let k = 0; k < 3; k++) V[k][a] += f[a] * P[k][i]; } } for (let a = 0; a < 6; a++) M[a][a] += use.length * 1e-4;
    c = V.map(v => solve(M.map(r => [...r]), [...v])); const ds = use.map(p => dist(c, p)); noise = Math.max(.7, median(ds)); const pool = round < 2 ? pts.filter(p => p[2]) : pts; const next = pool.filter(p => dist(c, p) < noise * 3); if (next.length > 60) use = next;
  }
  const D = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) D[y * w + x] = dist(c, [x, y]); return { D, noise, at: (x, y) => { const f = at(x, y); return c.map(v => v.reduce((s, u, j) => s + u * f[j], 0)); }, light: (x, y) => { const f = at(x, y); return c[0].reduce((s, v, j) => s + v * f[j], 0); } };
}
export function otsu(D, top) { const H = new Float64Array(256); for (const d of D) H[Math.min(255, Math.floor(d / top * 255))]++; let s = 0, n = 0, S = 0, N = D.length, best = 0, at = 0; for (let i = 0; i < 256; i++) S += i * H[i]; for (let i = 0; i < 256; i++) { n += H[i]; s += i * H[i]; if (!n || n === N) continue; const v = (s / n - (S - s) / (N - n)) ** 2 * n * (N - n); if (v > best) { best = v; at = i; } } return (at + 1) / 255 * top; }
export function parts(M, w, h, x0 = 0, y0 = 0, x1 = w, y1 = h) {
  const seen = new Uint8Array(w * h), out = [], q = new Int32Array(w * h);
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const s = y * w + x; if (!M[s] || seen[s]) continue; let a = 0, b = 0; q[b++] = s; seen[s] = 1; let l = x, r = x, t = y, u = y; while (a < b) { const i = q[a++], X = i % w, Y = (i - X) / w; if (X < l) l = X; if (X > r) r = X; if (Y < t) t = Y; if (Y > u) u = Y; if (X > x0 && M[i - 1] && !seen[i - 1]) { seen[i - 1] = 1; q[b++] = i - 1; } if (X < x1 - 1 && M[i + 1] && !seen[i + 1]) { seen[i + 1] = 1; q[b++] = i + 1; } if (Y > y0 && M[i - w] && !seen[i - w]) { seen[i - w] = 1; q[b++] = i - w; } if (Y < y1 - 1 && M[i + w] && !seen[i + w]) { seen[i + w] = 1; q[b++] = i + w; } } out.push({ px: q.slice(0, b), l, r, t, b: u }); }
  return out;
}
/** Outline as the outermost pixels per row, good for convex pieces; returns convex hull corners. */
export function hull(p, w) {
  const L = new Map(), R = new Map(); for (const i of p.px) { const x = i % w, y = (i - x) / w; if (!(L.get(y) <= x)) L.set(y, x); if (!(R.get(y) >= x)) R.set(y, x); } const pts = []; for (const [y, x] of L) pts.push([x, y], [x, y + 1]); for (const [y, x] of R) pts.push([x + 1, y], [x + 1, y + 1]); pts.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = s => { const o = []; for (const c of s) { while (o.length > 1 && (o.at(-1)[0] - o.at(-2)[0]) * (c[1] - o.at(-2)[1]) - (o.at(-1)[1] - o.at(-2)[1]) * (c[0] - o.at(-2)[0]) <= 0) o.pop(); o.push(c); } o.pop(); return o; }; return [...half(pts), ...half([...pts].reverse())];
}
const areaOf = q => Math.abs(q.reduce((s, [x, y], i) => { const [a, b] = q[(i + 1) % q.length]; return s + x * b - a * y; }, 0)) / 2;

export function fill(p, w) { // glare or a printed mark inside does not make the piece smaller
  const W = p.r - p.l + 3, H = p.b - p.t + 3, M = new Uint8Array(W * H); for (const i of p.px) { const x = i % w; M[(((i - x) / w) - p.t + 1) * W + x - p.l + 1] = 1; } const q = [0]; M[0] = 2; while (q.length) { const i = q.pop(), x = i % W; for (const j of [x ? i - 1 : -1, x < W - 1 ? i + 1 : -1, i - W, i + W]) if (j >= 0 && j < W * H && !M[j]) { M[j] = 2; q.push(j); } } const px = []; for (let i = 0; i < W * H; i++) if (M[i] !== 2) { const x = i % W; px.push((((i - x) / W) + p.t - 1) * w + x + p.l - 1); } return { ...p, px: Int32Array.from(px) };
}
/** Distance from the paper when a shadow, the same colour but darker, counts as paper. */
export function unshadowed(P, S, w, h) {
  const O = new Float32Array(w * h); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x, [l, a, b] = S.at(x, y), L = P[0][i] + 16, A = P[1][i], B = P[2][i], l0 = l + 16, f = Math.min(1.02, Math.max(.6, (.4 * L * l0 + 1.7 * (A * a + B * b)) / (.4 * l0 * l0 + 1.7 * (a * a + b * b)))); O[i] = Math.sqrt(.4 * (L - f * l0) ** 2 + 1.7 * ((A - f * a) ** 2 + (B - f * b) ** 2)); } return O;
}
