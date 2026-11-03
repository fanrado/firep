// firep functional field response: JavaScript runtime (ES module, no dependencies).
//
// A spec (a JSON document written by firep) holds fitted parameters; this
// module holds the logic that turns them into functions of position.  The same
// spec drives the Python (firep_function.py) and C++ (firep_function.hpp)
// runtimes, which implement the same terms with the same formulas.
//
// Units: mm, V, us, and the electron charge e.  y is the drift coordinate and
// increases toward the cathode.  A point is [x, y] in 2D, [x, y, z] in 3D.
//
// A field response is split into three parts, and only the first is data:
//   1. fields: the drift potential V (its gradient, through the mobility,
//      gives the velocity u(r)), one weighting potential phi_k per sensing
//      electrode, and the absorbing conductors;
//   2. flow: any integrator of dr/dt = u(r) giving a path {t: [...], p: [...]},
//      steps need not be equal.  FieldResponse.drift is a reference stepper;
//   3. Ramo in charge form: Q_k = -q phi_k(r(t)) along the path, interpolated
//      at tick edges and differenced.  No weighting field or v.E_w product is
//      needed.  FieldResponse.ramo does this for any path.
//
//   const fr = new FieldResponse(spec);
//   const V = fr.potential("drift").value([0, 50]);
//   const path = fr.drift([1.0, 100.0]);           // or your own stepper
//   const i = fr.ramo(path, "w", [-1, 0, 1]);       // e/us per tick
//   const fr1 = new FieldResponse(spec, "slice1");  // one of several responses

export const VERSION = 1;
const LN2 = Math.log(2.0);

// ---------------------------------------------------------------------------
// potential terms
// ---------------------------------------------------------------------------

class LinearY {
  constructor(t) {
    this.y0 = t.y0; this.v0 = t.v0;
    this.slope = (t.v1 - t.v0) / (t.y1 - t.y0);
  }
  value(p) { return this.v0 + this.slope * (p[1] - this.y0); }
  grad(p) { return [0, this.slope, 0]; }
}

// Periodic rows of line charges and dipoles (2D), plus the wall terms that
// zero them on both faces.  See firep_function.py for the formulas.
class WireRows {
  constructor(t) {
    this.k = t.k;
    Object.assign(this, { x: t.rows.x, y: t.rows.y, r: t.rows.r, c: t.rows.c, dx: t.rows.dx, dy: t.rows.dy });
    const w = t.wall || {};
    this.q = w.q || [];
    if (this.q.length) Object.assign(this, { ylo: w.ylo, yhi: w.yhi, w1: w.w1, w2: w.w2, w3: w.w3, w4: w.w4 });
  }
  eval(p, wantGrad) {
    const k = this.k;
    let val = 0, gx = 0, gy = 0;
    for (let i = 0; i < this.x.length; i++) {
      const dyk = k * (p[1] - this.y[i]);
      const s = dyk >= 0 ? 1 : -1;
      const a = Math.abs(dyk), v = k * (p[0] - this.x[i]);
      const em = Math.exp(-a), cv = Math.cos(v), sv = Math.sin(v);
      const core = Math.max(1 - 2 * em * cv + em * em, 1e-30);
      const psi = -0.5 * (a - LN2 + Math.log(core));
      const px = -k * em * sv / core;
      const py = -0.5 * k * s * (1 - em * em) / core;
      const r = this.r[i];
      val += this.c[i] * psi - this.dx[i] * r * px - this.dy[i] * r * py;
      if (wantGrad) {
        const er = em * cv, ei = em * sv;
        const dr = 1 - er, di = -ei;
        const d2r = dr * dr - di * di, d2i = 2 * dr * di;
        const den = core * core;
        const fr = (er * d2r + ei * d2i) / den, fi = (ei * d2r - er * d2i) / den;
        const pxx = -k * k * fr, pxy = s * k * k * fi, pyy = k * k * fr;
        gx += this.c[i] * px - r * (this.dx[i] * pxx + this.dy[i] * pxy);
        gy += this.c[i] * py - r * (this.dx[i] * pxy + this.dy[i] * pyy);
      }
    }
    if (this.q.length) {
      const H = this.yhi - this.ylo;
      for (let j = 0; j < this.q.length; j++) {
        const qk = this.q[j] * k, cc = qk * H;
        const den = -Math.expm1(-2 * cc);
        const a1 = qk * (this.yhi - p[1]), a2 = qk * (p[1] - this.ylo);
        const e1p = Math.exp(a1 - cc), e1m = Math.exp(-a1 - cc);
        const e2p = Math.exp(a2 - cc), e2m = Math.exp(-a2 - cc);
        const glo = (e1p - e1m) / den, ghi = (e2p - e2m) / den;
        const ca = Math.cos(qk * p[0]), sa = Math.sin(qk * p[0]);
        const flo = ca * this.w1[j] + sa * this.w2[j], fhi = ca * this.w3[j] + sa * this.w4[j];
        val += glo * flo + ghi * fhi;
        if (wantGrad) {
          gx += glo * qk * (-sa * this.w1[j] + ca * this.w2[j]) + ghi * qk * (-sa * this.w3[j] + ca * this.w4[j]);
          gy += -qk * (e1p + e1m) / den * flo + qk * (e2p + e2m) / den * fhi;
        }
      }
    }
    return wantGrad ? [gx, gy, 0] : val;
  }
  value(p) { return this.eval(p, false); }
  grad(p) { return this.eval(p, true); }
}

// scale * (head . h_L + b), h_l = sin(omega_l (W_l h_{l-1} + b_l)), on the
// periodic encoding [sin(m K x), cos(m K x), (y - yc)/ys], m = 1..harmonics.
class Siren {
  constructor(t) {
    this.K = 2 * Math.PI / t.period;
    this.nh = t.harmonics;
    this.yc = t.y_center; this.ys = t.y_scale;
    this.layers = t.layers.map((L) => ({ omega: L.omega, W: L.W.map((r) => Float64Array.from(r)), b: Float64Array.from(L.b) }));
    this.hw = Float64Array.from(t.head.w);
    this.hb = t.head.b;
    this.scale = t.scale;
  }
  eval(p, wantGrad) {
    const nh = this.nh, n0 = 2 * nh + 1, K = this.K;
    let h = new Float64Array(n0), gx = new Float64Array(n0), gy = new Float64Array(n0);
    for (let m = 1; m <= nh; m++) {
      const ph = K * m * p[0];
      h[m - 1] = Math.sin(ph); h[nh + m - 1] = Math.cos(ph);
      gx[m - 1] = K * m * Math.cos(ph); gx[nh + m - 1] = -K * m * Math.sin(ph);
    }
    h[n0 - 1] = (p[1] - this.yc) / this.ys;
    gy[n0 - 1] = 1 / this.ys;
    for (const L of this.layers) {
      const nout = L.W.length;
      const hn = new Float64Array(nout), gxn = new Float64Array(nout), gyn = new Float64Array(nout);
      for (let o = 0; o < nout; o++) {
        const w = L.W[o];
        let z = L.b[o], zx = 0, zy = 0;
        for (let i = 0; i < w.length; i++) {
          z += w[i] * h[i];
          if (wantGrad) { zx += w[i] * gx[i]; zy += w[i] * gy[i]; }
        }
        z *= L.omega;
        hn[o] = Math.sin(z);
        if (wantGrad) { const cz = Math.cos(z) * L.omega; gxn[o] = cz * zx; gyn[o] = cz * zy; }
      }
      h = hn; gx = gxn; gy = gyn;
    }
    let val = this.hb, vx = 0, vy = 0;
    for (let i = 0; i < h.length; i++) {
      val += this.hw[i] * h[i];
      if (wantGrad) { vx += this.hw[i] * gx[i]; vy += this.hw[i] * gy[i]; }
    }
    return wantGrad ? [this.scale * vx, this.scale * vy, 0] : this.scale * val;
  }
  value(p) { return this.eval(p, false); }
  grad(p) { return this.eval(p, true); }
}

// The slab Green's function g_kappa(y, yp) of firep.pixel.
function makeGreen(g) {
  const drift = g.kind === "drift", top = g.top;
  if (g.pcb === null || g.pcb === undefined) {
    return (k, y, yp) => {
      const ylo = Math.min(y, yp), yhi = Math.max(y, yp);
      if (k <= 0) return drift ? 2 * (top - yhi) : 2 * ylo;
      const e = Math.exp(-k * (yhi - ylo)), a = Math.exp(-2 * k * ylo);
      const b = Math.exp(-2 * k * (top - yhi)), c = Math.exp(-2 * k * top);
      return drift ? e * (1 + a) * (1 - b) / (1 + c) / k : e * (1 - a) * (1 + b) / (1 + c) / k;
    };
  }
  const pcb = g.pcb, y0 = g.y0;
  return (k, y, yp) => {
    const below = y < y0;
    const ye = below ? y0 : y;
    const ylo = Math.min(ye, yp), yhi = Math.max(ye, yp);
    if (k <= 0) {
      const g0 = drift ? 2 * (top - yhi) : 2 * (y0 / pcb + (ylo - y0));
      return below ? g0 * (drift ? 1 : y / y0) : g0;
    }
    const t = drift ? Math.tanh(k * y0) : 1 / Math.tanh(k * y0);
    const rho = pcb * t;
    const e = Math.exp(-k * (yhi - ylo));
    const low = (1 + rho) + (1 - rho) * Math.exp(-2 * k * (ylo - y0));
    const b = Math.exp(-2 * k * (top - yhi)), c = Math.exp(-2 * k * (top - y0));
    const gk = drift ? e * low * (1 - b) / ((1 + rho) + (1 - rho) * c) / k
      : e * low * (1 + b) / ((1 + rho) - (1 - rho) * c) / k;
    if (!below) return gk;
    const ratio = drift
      ? Math.exp(-k * (y0 - y)) * (1 + Math.exp(-2 * k * y)) / (1 + Math.exp(-2 * k * y0))
      : Math.exp(-k * (y0 - y)) * (1 - Math.exp(-2 * k * y)) / (1 - Math.exp(-2 * k * y0));
    return gk * ratio;
  };
}

// 3D: offset + sum_p sum_mn cos(k m x) cos(k n z) g(kappa_mn; y, y_p) A_p[m][n]
class SlabCosine {
  constructor(t) {
    this.k = t.k; this.M = t.M;
    this.planes = t.planes;
    this.A = t.A.map((a) => Float64Array.from(a));
    this.green = makeGreen(t.green);
    this.offset = t.offset || 0;
    this.h_y = t.h_y || 1e-4;
  }
  series(cx, cz, y) {
    const M = this.M, k = this.k;
    let out = 0;
    this.planes.forEach((yp, ip) => {
      const a = this.A[ip];
      for (let m = 0; m <= M; m++) {
        let row = 0;
        for (let n = 0; n <= M; n++) {
          const an = a[m * (M + 1) + n];
          if (an === 0) continue;
          row += cz[n] * this.green(k * Math.sqrt(m * m + n * n), y, yp) * an;
        }
        out += cx[m] * row;
      }
    });
    return out;
  }
  tables(u) {
    const M = this.M, k = this.k, c = new Float64Array(M + 1), s = new Float64Array(M + 1);
    for (let m = 0; m <= M; m++) { c[m] = Math.cos(k * m * u); s[m] = -k * m * Math.sin(k * m * u); }
    return [c, s];
  }
  value(p) {
    const [cx] = this.tables(p[0]), [cz] = this.tables(p[2]);
    return this.series(cx, cz, p[1]) + this.offset;
  }
  grad(p) {
    const [cx, sx] = this.tables(p[0]), [cz, sz] = this.tables(p[2]);
    const h = this.h_y;
    const gy = (this.series(cx, cz, p[1] + h) - this.series(cx, cz, p[1] - h)) / (2 * h);
    return [this.series(sx, cz, p[1]), gy, this.series(cx, sz, p[1])];
  }
}

// ---------------------------------------------------------------------------
// crossed wire planes and strip sheets between grounded plates
// ---------------------------------------------------------------------------

// The 1D Green's function between grounded plates at ylo and yhi,
// g = sinh(kappa A) sinh(kappa B) / (kappa sinh(kappa H)), A = y_< - ylo,
// B = yhi - y_>, in decaying exponentials (kappa -> 0 gives A B / H).
// Returns {g, gy: dg/dy, gp: dg/dyp, gyp: d2g/dy dyp} (derivatives if asked),
// in `o` if given.
export function plateGreen(kappa, y, yp, ylo, yhi, dy = false, dp = false, o = null) {
  const H = yhi - ylo, above = y > yp;
  const A = above ? yp - ylo : y - ylo, B = above ? yhi - y : yhi - yp;
  if (o) { o.g = 0; o.gy = 0; o.gp = 0; o.gyp = 0; } else o = { g: 0, gy: 0, gp: 0, gyp: 0 };
  if (kappa < 1e-12) {
    o.g = A * B / H;
    if (dy) o.gy = above ? -A / H : B / H;
    if (dp) o.gp = above ? B / H : -A / H;
    if (dy && dp) o.gyp = -1 / H;
    return o;
  }
  const k = kappa;
  const e1 = Math.exp(-k * Math.abs(y - yp));
  const oA = -Math.expm1(-2 * k * A), oB = -Math.expm1(-2 * k * B), oH = -Math.expm1(-2 * k * H);
  const pA = 2 - oA, pB = 2 - oB, den = 2 * oH;
  o.g = e1 * oA * oB / (k * den);
  if (dy) o.gy = (above ? -e1 * oA * pB : e1 * pA * oB) / den;
  if (dp) o.gp = (above ? e1 * pA * oB : -e1 * oA * pB) / den;
  if (dy && dp) o.gyp = -k * e1 * pA * pB / den;
  return o;
}

const flat = (a) => (Array.isArray(a) ? a.flat(Infinity) : []);

// Crossed periodic wire planes between grounded plates (firep.wires3d): per
// plane the de-trended row psi, its dipoles X, Y (with wall terms), and per
// Bloch mode (q, beta) the real and imaginary parts of e^{i(q xi' + beta t)} A
// for A in psi + R, X - i q r (psi + R) - r R_xi, Y + r R_p.  coeff is
// (ncols, nrhs) per plane in the column order psi, X, Y, Re a, Im a, Re x,
// Im x, Re y, Im y.  See firep_function.py for the formulas.  Complex numbers
// are [re, im] pairs.
class WireRows3D {
  constructor(t) {
    this.ylo = t.ylo; this.yhi = t.yhi;
    this.nterms = t.nterms; this.nterms_near = t.nterms_near; this.near_dy = t.near_dy;
    this.nrhs = t.nrhs || 1;
    this.planes = t.planes.map((P) => {
      const a = P.angle * (Math.PI / 180);
      const modes = flat(P.modes);
      const d = {
        ca: Math.cos(a), sa: Math.sin(a), pitch: P.pitch, offset: P.offset, y: P.y, r: P.r,
        k: 2 * Math.PI / P.pitch, lo: P.detrend.lo, hi: P.detrend.hi,
        mq: modes.filter((_, i) => i % 2 === 0), mb: modes.filter((_, i) => i % 2 === 1),
        coeff: Float64Array.from(flat(P.coeff)),
      };
      if (d.coeff.length !== (3 + 6 * d.mq.length) * this.nrhs) throw new Error("spec: bad wire_rows_3d coeff");
      const w = P.wall || {};
      d.q = w.q || [];
      if (d.q.length) d.m = ["m1", "m2", "m3", "m4"].map((n) => flat(w[n]));
      return d;
    });
  }

  // psi, X, Y at plane coordinates xi (absolute) and y, and (with grad)
  // their xi and y derivatives
  base(P, xi, y, grad) {
    const k = P.k, r = P.r, H = this.yhi - this.ylo;
    const dyk = k * (y - P.y);
    const s = dyk >= 0 ? 1 : -1;
    const a = Math.abs(dyk), v = k * (xi - P.offset);
    const em = Math.exp(-a), cv = Math.cos(v), sv = Math.sin(v);
    const core = Math.max(1 - 2 * em * cv + em * em, 1e-30);
    const psi = -0.5 * (a - LN2 + Math.log(core));
    const px = -k * em * sv / core;
    const py = -0.5 * k * s * (1 - em * em) / core;
    const tau = (y - this.ylo) / H;
    const b = [psi, -r * px, -r * py];
    const val = b.map((bj, j) => bj - (P.lo[j] + (P.hi[j] - P.lo[j]) * tau));
    let gxi = null, gy = null;
    if (grad) {
      const er = em * cv, ei = em * sv;
      const dr = 1 - er, di = -ei;
      const d2r = dr * dr - di * di, d2i = 2 * dr * di;
      const den = core * core;
      const fr = (er * d2r + ei * d2i) / den, fi = (ei * d2r - er * d2i) / den;
      const pxx = -k * k * fr, pxy = s * k * k * fi, pyy = k * k * fr;
      gxi = [px, -r * pxx, -r * pxy];
      gy = [py, -r * pxy, -r * pyy].map((g, j) => g - (P.hi[j] - P.lo[j]) / H);
    }
    for (let j = 0; j < P.q.length; j++) {
      const qk = P.q[j] * k, c = qk * H;
      const dn = -Math.expm1(-2 * c);
      const a1 = qk * (this.yhi - y), a2 = qk * (y - this.ylo);
      const e1p = Math.exp(a1 - c), e1m = Math.exp(-a1 - c);
      const e2p = Math.exp(a2 - c), e2m = Math.exp(-a2 - c);
      const glo = (e1p - e1m) / dn, ghi = (e2p - e2m) / dn;
      const ph = qk * xi, ca = Math.cos(ph), sa = Math.sin(ph);
      const dglo = -qk * (e1p + e1m) / dn, dghi = qk * (e2p + e2m) / dn;
      const [M1, M2, M3, M4] = P.m;
      for (let i = 0; i < 3; i++) {
        const m1 = M1[3 * j + i], m2 = M2[3 * j + i], m3 = M3[3 * j + i], m4 = M4[3 * j + i];
        val[i] -= glo * ca * m1 + glo * sa * m2 + ghi * ca * m3 + ghi * sa * m4;
        if (grad) {
          gxi[i] -= glo * -sa * qk * m1 + glo * ca * qk * m2 + ghi * -sa * qk * m3 + ghi * ca * qk * m4;
          gy[i] -= dglo * ca * m1 + dglo * sa * m2 + dghi * ca * m3 + dghi * sa * m4;
        }
      }
    }
    return [val, gxi, gy];
  }

  // one plane's contribution: adds to val (nrhs) and, with g (nrhs == 1), to g
  plane(P, p, val, g) {
    const ca = P.ca, sa = P.sa, r = P.r, nr = this.nrhs, cf = P.coeff;
    const z = p.length > 2 ? p[2] : 0;
    const xi = p[0] * ca - z * sa, t = p[0] * sa + z * ca, y = p[1];
    const grad = !!g;
    const [bv, bxi, by] = this.base(P, xi, y, grad);
    for (let c = 0; c < nr; c++) for (let j = 0; j < 3; j++) val[c] += bv[j] * cf[j * nr + c];
    let gxi = 0, gy = 0, gt = 0;
    if (grad) for (let j = 0; j < 3; j++) { gxi += bxi[j] * cf[j * nr]; gy += by[j] * cf[j * nr]; }
    const M = P.mq.length;
    if (M) {
      const k = P.k, xr = xi - P.offset;
      const N = Math.abs(y - P.y) < this.near_dy ? this.nterms_near : this.nterms;
      const L = 2 * N + 1;
      // per term n: k_n, e^{i k_n xi'} and the k_n -> |k_n| subtraction
      const kn = new Float64Array(L), Er = new Float64Array(L), Ei = new Float64Array(L), G0 = new Array(L);
      for (let l = 0; l < L; l++) {
        kn[l] = k * (l - N);
        Er[l] = Math.cos(kn[l] * xr); Ei[l] = Math.sin(kn[l] * xr);
        G0[l] = plateGreen(Math.abs(kn[l]), y, P.y, this.ylo, this.yhi, grad, true);
      }
      for (let m = 0; m < M; m++) {
        const q = P.mq[m], beta = P.mb[m];
        // R, Rxi, Rp, Rxixi, Ry, Rxiy, Rpxi, Rpy as [re, im]
        const S = new Float64Array(16), G = { g: 0, gy: 0, gp: 0, gyp: 0 };
        for (let l = 0; l < L; l++) {
          const u = kn[l] + q;
          plateGreen(Math.sqrt(u * u + beta * beta), y, P.y, this.ylo, this.yhi, grad, true, G);
          const g0 = G0[l];
          const Dg = G.g - g0.g, Dp = G.gp - g0.gp;
          const er = Er[l], ei = Ei[l], ir = -ei * kn[l], ii = er * kn[l];
          S[0] += er * Dg; S[1] += ei * Dg;
          S[2] += ir * Dg; S[3] += ii * Dg;
          S[4] += er * Dp; S[5] += ei * Dp;
          if (grad) {
            const Dy = G.gy - g0.gy, Dyp = G.gyp - g0.gyp, f = -(kn[l] * kn[l]) * Dg;
            S[6] += er * f; S[7] += ei * f;
            S[8] += er * Dy; S[9] += ei * Dy;
            S[10] += ir * Dy; S[11] += ii * Dy;
            S[12] += ir * Dp; S[13] += ii * Dp;
            S[14] += er * Dyp; S[15] += ei * Dyp;
          }
        }
        for (let i = 0; i < 16; i++) S[i] *= k;
        const qr = q * r;
        // a = psi + R; A = (a, X - i q r a - r Rxi, Y + r Rp)
        const ar = bv[0] + S[0], ai = S[1];
        const A = [[ar, ai], [bv[1] + qr * ai - r * S[2], -qr * ar - r * S[3]], [bv[2] + r * S[4], r * S[5]]];
        const ph = q * xr + beta * t, cr0 = Math.cos(ph), ci0 = Math.sin(ph);
        for (let j = 0; j < 3; j++) {
          const re = cr0 * A[j][0] - ci0 * A[j][1], im = cr0 * A[j][1] + ci0 * A[j][0];
          const o1 = (3 + 2 * j * M + m) * nr, o2 = (3 + (2 * j + 1) * M + m) * nr;
          for (let c = 0; c < nr; c++) val[c] += re * cf[o1 + c] + im * cf[o2 + c];
        }
        if (grad) {
          const axr = bxi[0] + S[2], axi = S[3], ayr = by[0] + S[8], ayi = S[9];
          const Axi = [[axr, axi], [bxi[1] + qr * axi - r * S[6], -qr * axr - r * S[7]], [bxi[2] + r * S[12], r * S[13]]];
          const Ay = [[ayr, ayi], [by[1] + qr * ayi - r * S[10], -qr * ayr - r * S[11]], [by[2] + r * S[14], r * S[15]]];
          const mul = (xr_, xi_) => [cr0 * xr_ - ci0 * xi_, cr0 * xi_ + ci0 * xr_];   // e * x
          for (let j = 0; j < 3; j++) {
            const cr = cf[(3 + 2 * j * M + m) * nr], ci = cf[(3 + (2 * j + 1) * M + m) * nr];
            const [Ar, Ai] = A[j];
            const dxi = mul(-q * Ai + Axi[j][0], q * Ar + Axi[j][1]);
            const dt = mul(-beta * Ai, beta * Ar);
            const dy = mul(Ay[j][0], Ay[j][1]);
            gxi += dxi[0] * cr + dxi[1] * ci;
            gt += dt[0] * cr + dt[1] * ci;
            gy += dy[0] * cr + dy[1] * ci;
          }
        }
      }
    }
    if (grad) {
      g[0] += ca * gxi + sa * gt;
      g[1] += gy;
      g[2] += -sa * gxi + ca * gt;
    }
  }

  // a number (nrhs == 1) or an array of nrhs
  value(p) {
    const v = new Float64Array(this.nrhs);
    for (const P of this.planes) this.plane(P, p, v, null);
    return this.nrhs === 1 ? v[0] : Array.from(v);
  }
  grad(p) {
    if (this.nrhs !== 1) throw new Error("gradients need a single right-hand side");
    const g = [0, 0, 0], v = new Float64Array(1);
    for (const P of this.planes) this.plane(P, p, v, g);
    return g;
  }
}

// Planar source sheets between grounded plates (firep.strips):
// V = sum_s sum_m Re(c_sm e^{i(kx_m x + kz_m z)}) g(|k_m|; y, y_s).  Modes are
// sorted by |k|; at a point d from a sheet the modes with |k| d > cut
// (below double precision) are skipped.
class Sheets {
  constructor(t) {
    this.ylo = t.ylo; this.yhi = t.yhi;
    this.cut = t.cut === undefined || t.cut === null ? 36 : t.cut;
    this.kx = Float64Array.from(t.kx);
    this.kz = t.kz ? Float64Array.from(t.kz) : new Float64Array(this.kx.length);
    this.kappa = this.kx.map((kx, i) => Math.hypot(kx, this.kz[i]));
    // (sorted by C's hypot: allow a rounding difference from Math.hypot)
    for (let i = 1; i < this.kappa.length; i++)
      if (this.kappa[i] < this.kappa[i - 1] * (1 - 1e-12)) throw new Error("spec: sheet modes must be sorted by |k|");
    this.sheets = t.sheets.map((s) => ({ y: s.y, re: Float64Array.from(s.re), im: Float64Array.from(s.im) }));
  }
  // modes with kappa <= u
  count(u) {
    let lo = 0, hi = this.kappa.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (this.kappa[mid] <= u) lo = mid + 1; else hi = mid; }
    return lo;
  }
  eval(p, wantGrad) {
    const x = p[0], y = p[1], z = p.length > 2 ? p[2] : 0;
    let v = 0, gx = 0, gy = 0, gz = 0;
    const G = { g: 0, gy: 0, gp: 0, gyp: 0 };
    for (const S of this.sheets) {
      const d = Math.abs(y - S.y);
      const n = d <= 0 ? this.kappa.length : this.count(this.cut / d);
      for (let m = 0; m < n; m++) {
        const ph = x * this.kx[m] + z * this.kz[m];
        const cp = Math.cos(ph), sp = Math.sin(ph);
        plateGreen(this.kappa[m], y, S.y, this.ylo, this.yhi, wantGrad, false, G);
        const w = S.re[m] * cp - S.im[m] * sp;
        v += w * G.g;
        if (wantGrad) {
          const wd = -(S.re[m] * sp + S.im[m] * cp) * G.g;
          gx += wd * this.kx[m];
          gz += wd * this.kz[m];
          gy += w * G.gy;
        }
      }
    }
    return wantGrad ? [gx, gy, gz] : v;
  }
  value(p) { return this.eval(p, false); }
  grad(p) { return this.eval(p, true); }
}

const TERMS = { linear_y: LinearY, wire_rows: WireRows, siren: Siren, slab_cosine: SlabCosine,
  wire_rows_3d: WireRows3D, sheets: Sheets };

// A sum of terms.  A potential with nrhs > 1 holds several (the wires of a
// Bloch supercell) sharing one basis: value(p) then gives an array of nrhs,
// value(p, col) one of them.
export class Potential {
  constructor(spec) {
    this.dim = spec.dim;
    this.nrhs = spec.nrhs || 1;
    this.terms = spec.terms.map((t) => {
      const T = TERMS[t.type];
      if (!T) throw new Error(`spec: unknown term ${t.type}`);
      return new T(t);
    });
  }
  inDim(p) { return this.dim === 2 ? [p[0], p[1], 0] : p; }
  value(p, col = null) {
    const q = this.inDim(p);
    if (this.nrhs === 1) { let v = 0; for (const t of this.terms) v += t.value(q); return v; }
    const v = new Array(this.nrhs).fill(0);
    for (const t of this.terms) {
      const a = t.value(q);
      if (typeof a === "number") for (let i = 0; i < v.length; i++) v[i] += a;
      else for (let i = 0; i < v.length; i++) v[i] += a[i];
    }
    return col === null || col === undefined ? v : v[col];
  }
  grad(p) {
    const q = this.inDim(p), g = [0, 0, 0];
    for (const t of this.terms) { const h = t.grad(q); g[0] += h[0]; g[1] += h[1]; g[2] += h[2]; }
    return g.slice(0, this.dim);
  }
  field(p) { return this.grad(p).map((v) => -v); }   // E = -grad V
}

// ---------------------------------------------------------------------------
// drift velocity: speed in mm/us for a field magnitude in V/mm
// ---------------------------------------------------------------------------

export function driftSpeed(eVPerMm, vel) {
  if (vel.model === "table") {
    // piecewise linear; linear through the origin below the table and
    // extrapolated from its last segment above
    const E = vel.e, S = vel.v, n = E.length, e = eVPerMm;
    if (e < E[0]) return S[0] * e / E[0];
    if (e > E[n - 1]) return S[n - 1] + (e - E[n - 1]) * (S[n - 1] - S[n - 2]) / (E[n - 1] - E[n - 2]);
    let j = 0;
    while (j < n - 1 && E[j + 1] <= e) j++;
    if (j >= n - 1 || E[j] === e) return S[j];
    const slope = (S[j + 1] - S[j]) / (E[j + 1] - E[j]);
    return slope * (e - E[j]) + S[j];
  }
  const e = eVPerMm * 0.01;  // kV/cm
  if (vel.model === "walkowiak") {
    const T0 = 90.371, P1 = -0.01481, P2 = -0.0075, P3 = 0.141, P4 = 12.4, P5 = 1.627, P6 = 0.317;
    if (e <= 1e-9) return 0;
    const dt = vel.temperature - T0;
    const body = P3 * e * Math.log1p(P4 / e) + P5 * Math.pow(e, P6);
    return Math.max((P1 * dt + 1) * body + P2 * dt, 0);
  }
  if (vel.model === "constant") return vel.mobility * 1e3 * e * 10 / 1e6;
  if (vel.model === "bnl") {
    const a0 = 551.6, a1 = 7158.3, a2 = 4440.43, a3 = 4.29, a4 = 43.63, a5 = 0.2053;
    const trel = vel.temperature / 89;
    const mu = (a0 + a1 * e + a2 * Math.pow(e, 1.5) + a3 * Math.pow(e, 2.5)) /
      ((1 + (a1 / a0) * e + a4 * e * e + a5 * e * e * e) * Math.pow(trel, 1.5));
    return mu * (e * 1000) * 1e-5;
  }
  throw new Error(`unknown drift velocity model ${vel.model}`);
}

// ---------------------------------------------------------------------------
// absorbers
// ---------------------------------------------------------------------------
//
// Each kind gives gap(p), the distance to the nearest absorbing surface (it
// sets the step), and land(p, nw, eps) for a step from p to nw:
// {f: the fraction of the step at which it stopped, label: what stopped it
// ("" if nothing), index: the sensor it landed on (a number, [i, j] for pads,
// or null)}.  A label names a conductor (an electrode, or a face) except
// "board": an insulator, where the electron's charge stays and keeps inducing.

export const INSULATORS = ["board"];

export function padSdf(shape, x, z) {
  const half = shape.half, rad = shape.radius || 0;
  if (shape.kind === "rounded_square") {
    const qx = Math.abs(x) - (half - rad), qz = Math.abs(z) - (half - rad);
    return Math.hypot(Math.max(qx, 0), Math.max(qz, 0)) + Math.min(Math.max(qx, qz), 0) - rad;
  }
  if (shape.kind === "disk") return Math.hypot(x, z) - half;
  if (shape.kind === "annulus") { const r = Math.hypot(x, z); return Math.max(r - half, rad - r); }
  throw new Error(`pad kind ${shape.kind} not supported`);
}

const mod = (a, n) => { const w = a % n; return w !== 0 && (w < 0) !== (n < 0) ? w + n : w; };
const wrapCentred = (u, L) => mod(u + 0.5 * L, L) - 0.5 * L;
// round half to even, as NumPy and C's nearbyint
const rint = (v) => { const r = Math.round(v); return r - v === 0.5 && r % 2 !== 0 ? r - 1 : r; };
const zOf = (p) => (p.length > 2 ? p[2] : 0);
const clamp01 = (v) => Math.min(Math.max(v, 0), 1);

// 2D: round conductors, periodic in x with `period`
class Wires {
  constructor(a) { this.a = a; this.min_step = 0; }
  dist(p, i) {
    const a = this.a;
    let dx = p[0] - a.x[i];
    dx -= a.period * rint(dx / a.period);
    return Math.hypot(dx, p[1] - a.y[i]) - a.r[i];
  }
  gap(p) { let b = Infinity; for (let i = 0; i < this.a.x.length; i++) b = Math.min(b, this.dist(p, i)); return b; }
  land(p, nw, eps) {
    let best = Infinity, ib = 0;
    for (let i = 0; i < this.a.x.length; i++) { const d = this.dist(nw, i); if (d < best) { best = d; ib = i; } }
    if (best > eps) return { f: 1, label: "", index: null };
    return { f: 1, label: this.a.electrode[ib], index: rint((nw[0] - this.a.x[ib]) / this.a.period) };
  }
}

// Planes of round wires, 2D or 3D; wire j of a plane sits at
// xi = x cos a - z sin a = offset + j pitch
class Rows {
  constructor(a) {
    this.min_step = 0;
    this.planes = a.planes.map((P) => {
      const ang = P.angle * (Math.PI / 180);
      return { name: P.name, ca: Math.cos(ang), sa: Math.sin(ang), pitch: P.pitch, offset: P.offset, y: P.y, r: P.r };
    });
  }
  xi(P, p) { return p[0] * P.ca - zOf(p) * P.sa - P.offset; }
  dist(P, p) {
    let u = this.xi(P, p);
    u -= P.pitch * rint(u / P.pitch);
    return Math.hypot(u, p[1] - P.y) - P.r;
  }
  gap(p) { let b = Infinity; for (const P of this.planes) b = Math.min(b, this.dist(P, p)); return b; }
  land(p, nw, eps) {
    let best = Infinity, ib = 0;
    this.planes.forEach((P, i) => { const d = this.dist(P, nw); if (d < best) { best = d; ib = i; } });
    if (best > eps) return { f: 1, label: "", index: null };
    const P = this.planes[ib];
    return { f: 1, label: P.name, index: rint(this.xi(P, nw) / P.pitch) };
  }
}

// 3D: flat pads filling y_floor <= y <= y_top on a square lattice of pitch;
// a path lands on reaching a pad's top face; pad [i, j] is at (i pitch, j pitch)
class Pads {
  constructor(a, electrodes) {
    this.a = a; this.min_step = 0;
    this.name = a.electrode || electrodes[0].name;
  }
  sdf(p) { const a = this.a; return padSdf(a.shape, wrapCentred(p[0], a.pitch), wrapCentred(p[2], a.pitch)); }
  gap(p) {
    const sd = this.sdf(p), above = Math.max(p[1] - this.a.y_top, 0);
    return sd <= 0 ? above : Math.hypot(sd, above);
  }
  onPad(p) { return this.sdf(p) < 0 && p[1] <= this.a.y_top; }
  land(p, nw) {
    if (!this.onPad(nw)) return { f: 1, label: "", index: null };
    const yt = this.a.y_top, L = this.a.pitch;
    const f = clamp01((p[1] - yt) / Math.max(p[1] - nw[1], 1e-12));
    const cx = p[0] + f * (nw[0] - p[0]), cz = p[2] + f * (nw[2] - p[2]);
    return { f, label: this.name, index: [rint(cx / L), rint(cz / L)] };
  }
}

// Signed distance to the openings of a perforated layer or board, negative
// inside one.  holes: radius R on a triangular lattice, rows along z spaced D
// in x, A apart along a row, odd rows shifted by A/2; slots: one per row, of
// `width` (2D); chords: the cut of the holes at one z, half-width
// half[parity] per row (0: closed); none.
export function openingSdf(o, x, z) {
  const kind = o.kind;
  if (kind === "none") return Infinity;
  const D = o.D;
  if (kind === "slots") return Math.abs(x - D * rint(x / D)) - 0.5 * o.width;
  if (kind !== "holes" && kind !== "chords") throw new Error(`opening kind ${kind} not supported`);
  const k0 = rint(x / D);
  let best = Infinity;
  for (let dk = -1; dk <= 1; dk++) {
    const k = k0 + dk, par = mod(k, 2);
    if (kind === "holes") {
      const j = rint(z / o.A - 0.5 * par);
      best = Math.min(best, Math.hypot(x - k * D, z - (j + 0.5 * par) * o.A));
    } else {
      const half = par === 0 ? o.half[0] : o.half[1];
      best = Math.min(best, half > 0 ? Math.abs(x - k * D) - half : Infinity);
    }
  }
  return kind === "holes" ? best - o.R : best;
}

// Thin copper layers at heights y (strips, or solid with strips: null),
// perforated by openings, and insulating boards [y0, y1] that an electron
// crosses only through an opening.  Strip j of a layer is centred at
// xi = offset + j pitch.
class Layers {
  constructor(a) {
    this.openings = a.openings || { kind: "none" };
    this.boards = a.boards || [];
    const num = (v, d) => (v === undefined || v === null ? d : v);
    this.land_tol = num(a.land_tol, 0.005);
    this.min_step = num(a.min_step, 0.002);
    this.reach = num(a.reach, 5.0);
    this.layers = a.layers.map((L) => {
      const s = L.strips;
      const l = { name: L.name, y: L.y, strips: s || null };
      if (s) { const ang = (s.angle || 0) * (Math.PI / 180); l.ca = Math.cos(ang); l.sa = Math.sin(ang); }
      return l;
    });
  }
  openSdf(x, z) { return openingSdf(this.openings, x, z); }
  xi(L, x, z) { return x * L.ca - z * L.sa; }
  copperSdf(L, x, z) {
    const cu = -this.openSdf(x, z), s = L.strips;
    if (!s) return cu;
    const d = wrapCentred(this.xi(L, x, z) - s.offset, s.pitch);
    return Math.max(Math.abs(d) - 0.5 * s.width, cu);
  }
  gap(p) {
    const x = p[0], y = p[1], z = zOf(p);
    let gap = Infinity;
    for (const L of this.layers) {
      const dy = y - L.y, sd = Math.max(this.copperSdf(L, x, z), 0);
      gap = Math.min(gap, Math.abs(dy) < this.reach ? Math.hypot(dy, sd) : Math.abs(dy));
    }
    if (this.boards.length) {
      const o = Math.abs(this.openSdf(x, z));
      for (const [b0, b1] of this.boards) if (y > b0 - 0.25 && y < b1 + 0.25) gap = Math.min(gap, o);
    }
    return gap;
  }
  land(p, nw) {
    const x0 = p[0], y0 = p[1], z0 = zOf(p), x1 = nw[0], y1 = nw[1], z1 = zOf(nw);
    for (const L of this.layers) {
      const yl = L.y;
      const cross = (y0 - yl) * (y1 - yl) <= 0;
      const den = y1 !== y0 ? y1 - y0 : 1;
      const fc = cross ? clamp01((yl - y0) / den) : 1;
      let xc = x0 + fc * (x1 - x0), zc = z0 + fc * (z1 - z0);
      const close = !cross && Math.abs(y1 - yl) < this.land_tol;
      if (close) { xc = x1; zc = z1; }
      if ((cross || close) && this.copperSdf(L, xc, zc) < 0) {
        const s = L.strips;
        return { f: cross ? fc : 1, label: L.name, index: s ? rint((this.xi(L, xc, zc) - s.offset) / s.pitch) : null };
      }
    }
    const inb = this.boards.some(([b0, b1]) => y1 > b0 && y1 < b1);
    return { f: 1, label: inb && this.openSdf(x1, z1) >= 0 ? "board" : "", index: null };
  }
}

const ABSORBERS = { wires: Wires, rows: Rows, pads: Pads, layers: Layers };

// interpolate q(t) at x like np.interp, holding the end values outside t
function interp(t, q, x) {
  const n = t.length;
  if (x < t[0]) return q[0];
  if (x >= t[n - 1]) return q[n - 1];
  let lo = 0, hi = n;   // the last j with t[j] <= x
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (t[mid] <= x) lo = mid; else hi = mid; }
  if (t[lo] === x) return q[lo];
  const slope = (q[lo + 1] - q[lo]) / (t[lo + 1] - t[lo]);
  return slope * (x - t[lo]) + q[lo];
}

// ---------------------------------------------------------------------------
// the field response
// ---------------------------------------------------------------------------

// The functional field response of one response block of a spec.  A spec
// holds one block (`response`) or several (`responses`, e.g. the phase slices
// of a model, each with a `weight`); `which` picks one by index or name.
export class FieldResponse {
  constructor(spec, which = null) {
    if (spec.format !== "firep-function") throw new Error("not a firep-function spec");
    if (spec.version > VERSION) throw new Error("spec version is newer than this runtime");
    this.spec = spec;
    this.potentials = {};
    for (const [n, s] of Object.entries(spec.potentials)) this.potentials[n] = new Potential(s);
    let blocks = spec.responses;
    if (!blocks) blocks = spec.response ? [Object.assign({ name: "response" }, spec.response)] : [];
    this.names = blocks.map((b) => b.name);
    this.r = null;
    if (!blocks.length) return;
    const w = which === null || which === undefined ? 0 : typeof which === "number" ? which : this.names.indexOf(which);
    const r = blocks[w];
    if (!r) throw new Error(`spec: no response ${which}`);
    this.r = r;
    this.name = r.name;
    this.weight = r.weight === undefined || r.weight === null ? 1 : r.weight;
    this.dim = r.dim;
    this.vel = r.velocity;
    this.driftV = this.potentials[r.drift];
    this.ylo = r.faces.ylo; this.yhi = r.faces.yhi;
    this.wrap = r.wrap || null;
    const A = ABSORBERS[r.absorbers.kind];
    if (!A) throw new Error(`spec: unknown absorber kind ${r.absorbers.kind}`);
    this.absorbers = new A(r.absorbers, r.electrodes);
    this.electrodes = Object.fromEntries(r.electrodes.map((e) => [e.name, e]));
    this.defaults = Object.assign({ tick: 0.1, max_time: 200, substeps: 4, land_eps: 1e-3 }, r.defaults || {});
    if (this.defaults.y_start === undefined || this.defaults.y_start === null) this.defaults.y_start = this.yhi - 1e-6;
  }

  potential(name) { return this.potentials[name]; }
  offsets(name) { return this.electrodes[name].offsets; }

  // -- fields ----------------------------------------------------------------

  wrapped(p) {
    const q = p.slice(), w = this.wrap;
    if (!w) return q;
    if (this.dim === 2) q[0] = w.xlo + mod(p[0] - w.xlo, w.width);
    else { q[0] = wrapCentred(p[0], w.width); q[2] = wrapCentred(p[2], w.width); }
    return q;
  }

  // electron velocity, mm/us: along -E = +grad V
  velocity(p) {
    const g = this.driftV.grad(this.wrapped(p));
    let s = 0;
    for (const v of g) s += v * v;
    const mag = Math.sqrt(s);
    if (!(mag > 0)) return g.map(() => 0);
    const sp = driftSpeed(mag, this.vel);
    return g.map((v) => sp * (v / mag));
  }

  // p moved so that sensor `o` of electrode `e` sits where sensor 0 does
  shifted(e, p, o) {
    const q = p.slice(), m = e.map;
    if (!m) {
      if (this.dim === 2) q[0] -= o * e.pitch;
      else { q[0] -= o[0] * e.pitch; q[2] -= o[1] * e.pitch; }
    } else if (m.kind === "translate") {
      q[0] -= o * m.step[0];
      if (this.dim === 3) q[2] -= o * m.step[1];
    }
    return q;
  }

  // phi of electrode `name`'s sensor `off` (a number, or [ox, oz] for pads)
  weighting(name, p, off = 0) {
    const e = this.electrodes[name], V = this.potentials[e.weighting];
    if (e.map && e.map.kind === "columns") return V.value(p, mod(off, e.map.images));  // a Bloch supercell
    return V.value(this.shifted(e, p, off));
  }

  // phi of several sensors along points ps: [offset][point]
  weightings(name, ps, offsets) {
    const e = this.electrodes[name];
    if (e.map && e.map.kind === "columns") {
      const all = ps.map((p) => this.potentials[e.weighting].value(p));
      return offsets.map((o) => all.map((a) => a[mod(o, e.map.images)]));
    }
    return offsets.map((o) => ps.map((p) => this.weighting(name, p, o)));
  }

  // phi where a path stopped, exactly: 1 on the sensor (or one sharing its
  // potential), 0 on any other conductor; null if it did not stop on a
  // conductor (stalled, or on an insulator)
  landedValue(name, offset, landed, index) {
    if (!landed || landed === "stalled" || INSULATORS.includes(landed)) return null;
    if (landed !== name || index === null || index === undefined) return 0;
    const e = this.electrodes[name];
    if (Array.isArray(index) || Array.isArray(offset))
      return index.length === offset.length && index.every((v, i) => v === offset[i]) ? 1 : 0;
    const period = e.period || (e.map || {}).images;
    const d = index - offset;
    return (period ? d % period === 0 : d === 0) ? 1 : 0;
  }

  // distance to the nearest absorber
  gap(p) { return this.absorbers.gap(p); }

  // -- flow: a reference stepper ------------------------------------------------

  // Midpoint (RK2) steps, each capped at tick/substeps and at the time to
  // cross 0.3 of the distance to the nearest absorber (and at least the
  // absorber's min_step).  Returns {t, p, landed, index}.
  drift(p0, opts = {}) {
    const o = Object.assign({}, this.defaults, opts);
    const dtCap = o.tick / Math.max(1, o.substeps);
    const maxSteps = o.max_steps || 200000;
    const ab = this.absorbers;
    let p = p0.slice(0, this.dim), t = 0;
    const path = { t: [0], p: [p.slice()], landed: "stalled", index: null };
    for (let step = 0; step < maxSteps && t < o.max_time; step++) {
      const v1 = this.velocity(p);
      let s2 = 0;
      for (const v of v1) s2 += v * v;
      const speed = Math.sqrt(s2);
      const g = ab.gap(p);
      let dt = speed > 0 ? 0.3 * Math.max(g, 1e-6) / speed : dtCap;
      const dmin = speed > 0 ? ab.min_step / speed : 0;
      dt = Math.max(Math.max(Math.min(dt, dtCap), dmin), 1e-9);
      const v2 = this.velocity(p.map((v, i) => v + 0.5 * dt * v1[i]));
      let nw = p.map((v, i) => v + dt * v2[i]);
      const L = ab.land(p, nw, o.land_eps);
      nw = p.map((v, i) => v + L.f * (nw[i] - v));
      const tn = t + L.f * dt;
      let stop = L.label;
      if (!stop && nw[1] <= this.ylo) stop = "ylo";
      if (!stop && nw[1] >= this.yhi) stop = "yhi";
      p = nw; t = tn;
      path.t.push(t); path.p.push(p.slice());
      if (stop) {
        path.landed = stop;
        path.index = L.label ? L.index : null;
        return path;
      }
    }
    return path;
  }

  // -- Ramo, charge form -----------------------------------------------------------

  // Current (e/us) per tick on each sensor in `offsets` (default all), from
  // any path {t, p}.  Q = phi is interpolated at the tick edges 0, tick,
  // 2 tick, ... (held after the end) and differenced; tick n covers
  // [n tick, (n+1) tick).  If the path says where it stopped (landed,
  // index), its last Q is exact: 1 on the sensor it landed on, 0 on every
  // other conductor.
  ramo(path, name, offsets = null, tick = null, nticks = null) {
    tick = tick || this.defaults.tick;
    offsets = offsets || this.offsets(name);
    const t = path.t;
    const nt = nticks || Math.ceil(t[t.length - 1] / tick - 1e-12);
    const Qs = this.weightings(name, path.p, offsets);
    return offsets.map((off, io) => {
      const Q = Qs[io];
      const end = this.landedValue(name, off, path.landed, path.index === undefined ? null : path.index);
      if (end !== null) Q[Q.length - 1] = end;
      const out = new Float64Array(nt);
      let prev = interp(t, Q, 0);
      for (let n = 0; n < nt; n++) {
        const next = interp(t, Q, (n + 1) * tick);
        out[n] = (next - prev) / tick;
        prev = next;
      }
      return out;
    });
  }

  response(p0, name, offsets = null, opts = {}) {
    return this.ramo(this.drift(p0, opts), name, offsets, opts.tick);
  }
}
