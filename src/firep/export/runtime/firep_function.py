"""firep functional field response: Python runtime.

A *spec* (a JSON document written by firep) holds fitted parameters; this
module holds the logic that turns them into functions of position.  The same
spec drives the C++ (``firep_function.hpp``) and JavaScript
(``firep_function.mjs``) runtimes, which implement the same terms with the same
formulas.  NumPy is the only dependency.

Units: mm, V, us, and the electron charge e.  ``y`` is the drift coordinate and
increases toward the cathode, so electrons drift toward -y.  In 2D a point is
``(x, y)``; in 3D it is ``(x, y, z)`` with ``x, z`` transverse.

A field response is split into three parts, and only the first is data:

1. **Fields** -- pure functions of position.  The drift potential ``V`` (whose
   gradient, through the mobility model, gives the electron velocity
   ``u(r)``), one weighting potential ``phi_k`` per sensing electrode, and the
   absorbing conductors that end a path.
2. **Flow** -- any ODE integrator ``dr/dt = u(r)`` producing a path, a list of
   times and positions.  Steps need not be equal.  :meth:`FieldResponse.drift`
   is a reference stepper; replace it freely.
3. **Ramo, in charge form** -- ``Q_k(t) = -q phi_k(r(t))`` sampled along the
   path, interpolated at tick edges and differenced.  No weighting field and no
   ``v . E_w`` product are needed, and the integral of the current is exactly
   ``Q_k(end) - Q_k(start)`` whatever the path or stepper did in between.
   :meth:`FieldResponse.ramo` does this for any path.

Usage::

    import json, firep_function as ff
    fr = ff.FieldResponse(json.load(open("pdsp.json")))
    V = fr.potential("drift").value([[0.0, 50.0]])
    path = fr.drift([1.0, 100.0])                 # or your own stepper
    i = fr.ramo(path, "w", offsets=[-1, 0, 1])    # (3, nticks) e/us
"""

from __future__ import annotations

import math

import numpy as np

FORMAT = "firep-function"
VERSION = 1
LN2 = math.log(2.0)


# --------------------------------------------------------------------------
# potential terms
# --------------------------------------------------------------------------


class LinearY:
    """``V = v0 + (v1 - v0) (y - y0) / (y1 - y0)``."""

    def __init__(self, t):
        self.y0, self.y1 = float(t["y0"]), float(t["y1"])
        self.v0, self.v1 = float(t["v0"]), float(t["v1"])
        self.slope = (self.v1 - self.v0) / (self.y1 - self.y0)

    def value(self, p):
        return self.v0 + self.slope * (p[:, 1] - self.y0)

    def grad(self, p):
        g = np.zeros_like(p)
        g[:, 1] = self.slope
        return g


class WireRows:
    """Periodic rows of line charges and dipoles (2D), plus the hyperbolic
    wall terms that zero them on the two faces.

    Per conductor ``i`` with ``a = k |y - y_i|``, ``v = k (x - x_i)``,
    ``E = e^{-a} e^{iv}``, the monopole is
    ``psi = -(a - ln 2 + ln|1 - E|^2) / 2`` and the two dipole columns are
    ``-r psi_x`` and ``-r psi_y``.  Second derivatives come from
    ``f'' = E / (1 - E)^2`` with ``f = ln(1 - E)``.  The wall term is
    ``sum_q [g_lo(y) (cos(qkx) w1 + sin(qkx) w2) + g_hi(y) (cos(qkx) w3 + sin(qkx) w4)]``
    with ``g_lo = sinh(qk(y_hi - y)) / sinh(qkH)`` and ``g_hi`` its mirror.
    """

    def __init__(self, t):
        self.k = float(t["k"])
        r = t["rows"]
        self.x, self.y, self.r = (np.asarray(r[n], float) for n in ("x", "y", "r"))
        self.c, self.dx, self.dy = (np.asarray(r[n], float) for n in ("c", "dx", "dy"))
        w = t.get("wall") or {}
        self.q = np.asarray(w.get("q", []), float)
        if len(self.q):
            self.ylo, self.yhi = float(w["ylo"]), float(w["yhi"])
            self.w = [np.asarray(w[n], float) for n in ("w1", "w2", "w3", "w4")]

    def _parts(self, p, second):
        k = self.k
        dy = k * (p[:, 1:2] - self.y[None, :])
        s = np.where(dy >= 0, 1.0, -1.0)
        a = np.abs(dy)
        v = k * (p[:, 0:1] - self.x[None, :])
        em = np.exp(-a)
        cv, sv = np.cos(v), np.sin(v)
        core = np.maximum(1.0 - 2.0 * em * cv + em * em, 1e-30)
        out = dict(psi=-0.5 * (a - LN2 + np.log(core)),
                   px=-k * em * sv / core,
                   py=-0.5 * k * s * (1.0 - em * em) / core)
        if second:
            er, ei = em * cv, em * sv
            dr, di = 1.0 - er, -ei
            d2r, d2i = dr * dr - di * di, 2.0 * dr * di
            den = core * core
            fr = (er * d2r + ei * d2i) / den      # E conj(D^2) / |D|^4
            fi = (ei * d2r - er * d2i) / den
            out.update(pxx=-k * k * fr, pxy=s * k * k * fi, pyy=k * k * fr)
        return out

    def _wall(self, p, grad):
        k, q = self.k, self.q[None, :]
        y = p[:, 1:2]
        c = q * k * (self.yhi - self.ylo)
        den = -np.expm1(-2.0 * c)
        a1 = q * k * (self.yhi - y)
        a2 = q * k * (y - self.ylo)
        e1p, e1m = np.exp(a1 - c), np.exp(-a1 - c)
        e2p, e2m = np.exp(a2 - c), np.exp(-a2 - c)
        glo, ghi = (e1p - e1m) / den, (e2p - e2m) / den
        ph = q * k * p[:, 0:1]
        ca, sa = np.cos(ph), np.sin(ph)
        w1, w2, w3, w4 = self.w
        flo = ca * w1 + sa * w2
        fhi = ca * w3 + sa * w4
        if not grad:
            return (glo * flo + ghi * fhi).sum(1)
        qk = q * k
        dflo = qk * (-sa * w1 + ca * w2)
        dfhi = qk * (-sa * w3 + ca * w4)
        dglo = -qk * (e1p + e1m) / den
        dghi = qk * (e2p + e2m) / den
        return np.column_stack(((glo * dflo + ghi * dfhi).sum(1),
                                (dglo * flo + dghi * fhi).sum(1)))

    def value(self, p):
        f = self._parts(p, False)
        r = self.r[None, :]
        out = (self.c * f["psi"] - self.dx * r * f["px"] - self.dy * r * f["py"]).sum(1)
        if len(self.q):
            out = out + self._wall(p, False)
        return out

    def grad(self, p):
        f = self._parts(p, True)
        r = self.r[None, :]
        gx = self.c * f["px"] - r * (self.dx * f["pxx"] + self.dy * f["pxy"])
        gy = self.c * f["py"] - r * (self.dx * f["pxy"] + self.dy * f["pyy"])
        g = np.column_stack((gx.sum(1), gy.sum(1)))
        if len(self.q):
            g = g + self._wall(p, True)
        return g


class Siren:
    """``scale * (head . h_L + b)`` with ``h_l = sin(omega_l (W_l h_{l-1} + b_l))``
    on the periodic encoding ``h_0 = [sin(m K x), cos(m K x), (y - yc)/ys]``,
    ``m = 1..harmonics``, ``K = 2 pi / period``.  The gradient is propagated
    forward through the layers."""

    def __init__(self, t):
        self.K = 2.0 * math.pi / float(t["period"])
        self.m = np.arange(1, int(t["harmonics"]) + 1, dtype=float)
        self.yc, self.ys = float(t["y_center"]), float(t["y_scale"])
        self.layers = [(float(L["omega"]), np.asarray(L["W"], float), np.asarray(L["b"], float))
                       for L in t["layers"]]
        self.head_w = np.asarray(t["head"]["w"], float)
        self.head_b = float(t["head"]["b"])
        self.scale = float(t["scale"])

    def _forward(self, p, grad):
        ph = self.K * p[:, 0:1] * self.m[None, :]
        s, c = np.sin(ph), np.cos(ph)
        h = np.concatenate((s, c, (p[:, 1:2] - self.yc) / self.ys), 1)
        if grad:
            km = self.K * self.m[None, :]
            gx = np.concatenate((km * c, -km * s, np.zeros_like(p[:, :1])), 1)
            gy = np.zeros_like(h)
            gy[:, -1] = 1.0 / self.ys
        for omega, W, b in self.layers:
            z = omega * (h @ W.T + b)
            if grad:
                cz = np.cos(z)
                gx, gy = cz * (omega * gx @ W.T), cz * (omega * gy @ W.T)
            h = np.sin(z)
        val = self.scale * (h @ self.head_w + self.head_b)
        if not grad:
            return val
        return np.column_stack((gx @ self.head_w, gy @ self.head_w)) * self.scale

    def value(self, p):
        return self._forward(p, False)

    def grad(self, p):
        return self._forward(p, True)


def slab_green(kappa, y, yp, g):
    """``g_kappa(y, yp)`` for points (rows) and modes (columns): the slab Green's
    function of firep.pixel, with an optional dielectric below ``y0``."""
    kind, top = g["kind"], float(g["top"])
    pcb = g.get("pcb")
    y = np.asarray(y, float)[:, None]
    k = np.asarray(kappa, float)[None, :]
    pos = k > 0
    safe = np.where(pos, k, 1.0)
    if pcb is None:
        ylo, yhi = np.minimum(y, yp), np.maximum(y, yp)
        e = np.exp(-safe * (yhi - ylo))
        a = np.exp(-2.0 * safe * ylo)
        b = np.exp(-2.0 * safe * (top - yhi))
        c = np.exp(-2.0 * safe * top)
        if kind == "drift":
            gk = e * (1.0 + a) * (1.0 - b) / (1.0 + c) / safe
            g0 = 2.0 * (top - yhi)
        else:
            gk = e * (1.0 - a) * (1.0 + b) / (1.0 + c) / safe
            g0 = 2.0 * ylo
        return np.where(pos, gk, g0)
    with np.errstate(over="ignore", invalid="ignore"):
        return _slab_green_pcb(kind, top, float(pcb), float(g["y0"]), y, float(yp), safe, pos)


def _slab_green_pcb(kind, top, pcb, y0, y, yp, safe, pos):
    below = y < y0
    ye = np.where(below, y0, y)
    ylo, yhi = np.minimum(ye, yp), np.maximum(ye, yp)
    t = np.tanh(safe * y0) if kind == "drift" else 1.0 / np.tanh(safe * y0)
    rho = pcb * t
    e = np.exp(-safe * (yhi - ylo))
    low = (1 + rho) + (1 - rho) * np.exp(-2 * safe * (ylo - y0))
    b = np.exp(-2.0 * safe * (top - yhi))
    c = np.exp(-2.0 * safe * (top - y0))
    if kind == "drift":
        gk = e * low * (1 - b) / ((1 + rho) + (1 - rho) * c) / safe
        g0 = 2.0 * (top - yhi)
        ratio = np.exp(-safe * (y0 - y)) * (1 + np.exp(-2 * safe * y)) / (1 + np.exp(-2 * safe * y0))
        ratio0 = np.ones_like(y)
    else:
        gk = e * low * (1 + b) / ((1 + rho) - (1 - rho) * c) / safe
        g0 = 2.0 * (y0 / pcb + (ylo - y0))
        ratio = np.exp(-safe * (y0 - y)) * (1 - np.exp(-2 * safe * y)) / (1 - np.exp(-2 * safe * y0))
        ratio0 = y / y0
    out = np.where(pos, gk, g0)
    fac = np.where(pos, ratio, ratio0)
    return np.where(below, out * fac, out)


class SlabCosine:
    """3D: ``offset + sum_p sum_mn cos(k m x) cos(k n z) g(kappa_mn; y, y_p) A_p[m, n]``,
    ``kappa_mn = k sqrt(m^2 + n^2)``.  ``dV/dy`` is a central difference with
    step ``h_y`` (as firep.pixel does)."""

    def __init__(self, t):
        self.k = float(t["k"])
        M = int(t["M"])
        self.mm = np.arange(M + 1, dtype=float)
        self.kappa = (self.k * np.sqrt(self.mm[:, None] ** 2 + self.mm[None, :] ** 2)).ravel()
        self.planes = [float(y) for y in t["planes"]]
        self.A = [np.asarray(a, float).ravel() for a in t["A"]]
        self.green = t["green"]
        self.offset = float(t.get("offset", 0.0))
        self.h_y = float(t.get("h_y", 1e-4))
        n = len(self.kappa)
        self.chunk = max(16, int(2.0e7 // n))

    def _series(self, cx, cz, y):
        n = len(self.mm)
        out = np.zeros(len(y))
        for yp, A in zip(self.planes, self.A):
            G = slab_green(self.kappa, y, yp, self.green) * A[None, :]
            out += np.einsum("pm,pmn,pn->p", cx, G.reshape(-1, n, n), cz)
        return out

    def _eval(self, p, grad):
        vals, grads = [], []
        km = self.k * self.mm[None, :]
        for s in range(0, len(p), self.chunk):
            q = p[s:s + self.chunk]
            x, y, z = q[:, 0:1], q[:, 1], q[:, 2:3]
            cx, cz = np.cos(km * x), np.cos(km * z)
            vals.append(self._series(cx, cz, y) + self.offset)
            if grad:
                sx, sz = -km * np.sin(km * x), -km * np.sin(km * z)
                h = self.h_y
                gy = (self._series(cx, cz, y + h) - self._series(cx, cz, y - h)) / (2 * h)
                grads.append(np.column_stack((self._series(sx, cz, y), gy, self._series(cx, sz, y))))
        return np.concatenate(grads) if grad else np.concatenate(vals)

    def value(self, p):
        return self._eval(p, False)

    def grad(self, p):
        return self._eval(p, True)




# --------------------------------------------------------------------------
# crossed wire planes and strip sheets between grounded plates
# --------------------------------------------------------------------------


def plate_green(kappa, y, yp, ylo, yhi, dy=False, dp=False):
    """The 1D Green's function between grounded plates at ``ylo`` and ``yhi``,
    ``g = sinh(kappa A) sinh(kappa B) / (kappa sinh(kappa H))`` with
    ``A = y_< - ylo``, ``B = yhi - y_>``, written with decaying exponentials
    (``kappa -> 0`` gives ``A B / H``).  ``kappa`` and ``y`` broadcast; ``yp``
    is the source height.

    Returns ``[g]``, then ``dg/dy`` if ``dy``, ``dg/dyp`` if ``dp``, and
    ``d2g/dy dyp`` if both."""
    H = yhi - ylo
    above = y > yp
    A = np.where(above, yp - ylo, y - ylo)
    B = np.where(above, yhi - y, yhi - yp)
    small = kappa < 1e-12
    k = np.where(small, 1.0, kappa)
    e1 = np.exp(-k * np.abs(y - yp))
    oA, oB, oH = -np.expm1(-2.0 * k * A), -np.expm1(-2.0 * k * B), -np.expm1(-2.0 * k * H)
    pA, pB = 2.0 - oA, 2.0 - oB
    den = 2.0 * oH
    out = [np.where(small, A * B / H, e1 * oA * oB / (k * den))]
    if dy:
        out.append(np.where(small, np.where(above, -A / H, B / H),
                            np.where(above, -e1 * oA * pB, e1 * pA * oB) / den))
    if dp:
        out.append(np.where(small, np.where(above, B / H, -A / H),
                            np.where(above, e1 * pA * oB, -e1 * oA * pB) / den))
    if dy and dp:
        out.append(np.where(small, -1.0 / H, -k * e1 * pA * pB / den))
    return out


def _xyz(p):
    """``x, y, z`` columns of points (n, 2) or (n, 3); ``z = 0`` in 2D."""
    z = p[:, 2] if p.shape[1] > 2 else np.zeros(len(p))
    return p[:, 0], p[:, 1], z


class WireRows3D:
    """Crossed periodic wire planes between grounded plates (firep.wires3d).

    A plane at angle ``a`` (from +z) has ``xi = x cos a - z sin a`` across its
    wires and ``t = x sin a + z cos a`` along them.  Its basis is the
    de-trended row ``psi`` and the two dipoles ``X = -r psi_xi`` and
    ``Y = -r psi_y`` (the columns of ``wire_rows``, here unfolded, with their
    linear de-trending and wall terms), and, for each Bloch mode
    ``(q, beta)``, the real and imaginary parts of ``e^{i(q xi' + beta t)} A``
    for ``A`` in ``psi + R``, ``X - i q r (psi + R) - r R_xi`` and
    ``Y + r R_p``.  Here ``xi' = xi - offset``,
    ``R = k sum_{|n| <= N} e^{i k_n xi'} (g(kappa_n) - g(|k_n|))`` with
    ``k_n = n k``, ``kappa_n = sqrt((k_n + q)^2 + beta^2)``, ``g`` the plate
    Green's function and ``R_p`` its derivative in the source height.  ``N``
    is ``nterms``, or ``nterms_near`` within ``near_dy`` of the plane.

    ``coeff`` is (ncols, nrhs) per plane, in the column order
    ``psi, X, Y, Re a, Im a, Re x, Im x, Re y, Im y`` (each mode block over
    the modes); ``nrhs > 1`` holds several potentials sharing one basis (the
    wires of a Bloch supercell).  In 2D, ``z = 0``."""

    def __init__(self, t):
        self.ylo, self.yhi = float(t["ylo"]), float(t["yhi"])
        self.nterms, self.nterms_near = int(t["nterms"]), int(t["nterms_near"])
        self.near_dy = float(t["near_dy"])
        self.nrhs = int(t.get("nrhs", 1))
        self.planes = []
        for P in t["planes"]:
            a = math.radians(float(P["angle"]))
            d = dict(ca=math.cos(a), sa=math.sin(a), pitch=float(P["pitch"]),
                     offset=float(P["offset"]), y=float(P["y"]), r=float(P["r"]),
                     lo=np.asarray(P["detrend"]["lo"], float), hi=np.asarray(P["detrend"]["hi"], float),
                     modes=np.asarray(P["modes"], float).reshape(-1, 2),
                     coeff=np.asarray(P["coeff"], float).reshape(-1, self.nrhs))
            d["k"] = 2.0 * math.pi / d["pitch"]
            w = P.get("wall") or {}
            d["q"] = np.asarray(w.get("q", []), float)
            if len(d["q"]):
                d["m"] = [np.asarray(w[n], float).reshape(len(d["q"]), 3) for n in ("m1", "m2", "m3", "m4")]
            self.planes.append(d)

    def _base(self, P, xi, y, grad):
        """``psi, X, Y`` (n, 3) at plane coordinates ``xi`` (absolute) and ``y``,
        and their ``xi`` and ``y`` derivatives."""
        k, r = P["k"], P["r"]
        H = self.yhi - self.ylo
        dy = k * (y - P["y"])
        s = np.where(dy >= 0, 1.0, -1.0)
        a = np.abs(dy)
        v = k * (xi - P["offset"])
        em = np.exp(-a)
        cv, sv = np.cos(v), np.sin(v)
        core = np.maximum(1.0 - 2.0 * em * cv + em * em, 1e-30)
        psi = -0.5 * (a - LN2 + np.log(core))
        px = -k * em * sv / core
        py = -0.5 * k * s * (1.0 - em * em) / core
        tau = (y - self.ylo) / H
        lo, hi = P["lo"], P["hi"]
        val = np.column_stack((psi, -r * px, -r * py)) - (lo[None, :] + (hi - lo)[None, :] * tau[:, None])
        gxi = gy = None
        if grad:
            er, ei = em * cv, em * sv
            dr, di = 1.0 - er, -ei
            d2r, d2i = dr * dr - di * di, 2.0 * dr * di
            den = core * core
            fr = (er * d2r + ei * d2i) / den
            fi = (ei * d2r - er * d2i) / den
            pxx, pxy, pyy = -k * k * fr, s * k * k * fi, k * k * fr
            gxi = np.column_stack((px, -r * pxx, -r * pxy))
            gy = np.column_stack((py, -r * pxy, -r * pyy)) - ((hi - lo) / H)[None, :]
        if len(P["q"]):
            qk = P["q"][None, :] * k
            c = qk * H
            dn = -np.expm1(-2.0 * c)
            a1 = qk * (self.yhi - y)[:, None]
            a2 = qk * (y - self.ylo)[:, None]
            e1p, e1m = np.exp(a1 - c), np.exp(-a1 - c)
            e2p, e2m = np.exp(a2 - c), np.exp(-a2 - c)
            glo, ghi = (e1p - e1m) / dn, (e2p - e2m) / dn
            ph = qk * xi[:, None]
            ca, sa = np.cos(ph), np.sin(ph)
            m1, m2, m3, m4 = P["m"]
            val = val - ((glo * ca) @ m1 + (glo * sa) @ m2 + (ghi * ca) @ m3 + (ghi * sa) @ m4)
            if grad:
                gxi = gxi - ((glo * -sa * qk) @ m1 + (glo * ca * qk) @ m2
                             + (ghi * -sa * qk) @ m3 + (ghi * ca * qk) @ m4)
                dglo = -qk * (e1p + e1m) / dn
                dghi = qk * (e2p + e2m) / dn
                gy = gy - ((dglo * ca) @ m1 + (dglo * sa) @ m2 + (dghi * ca) @ m3 + (dghi * sa) @ m4)
        return val, gxi, gy

    def _remainder(self, P, xi, y, grad):
        """``R``, ``R_xi``, ``R_p`` (n, modes), complex, at ``xi`` relative to
        the plane's wire; with ``grad`` also ``R_xi xi``, ``R_y``, ``R_xi y``,
        ``R_p xi`` and ``R_p y``."""
        k = P["k"]
        q, beta = P["modes"][:, 0], P["modes"][:, 1]
        M = len(q)
        names = ["R", "Rxi", "Rp"] + (["Rxixi", "Ry", "Rxiy", "Rpxi", "Rpy"] if grad else [])
        out = {n: np.zeros((len(xi), M), complex) for n in names}
        near = np.abs(y - P["y"]) < self.near_dy
        for mask, N in ((~near, self.nterms), (near, self.nterms_near)):
            idx = np.flatnonzero(mask)
            if not len(idx):
                continue
            kn = k * np.arange(-N, N + 1, dtype=float)
            kap = np.sqrt((kn[None, :] + q[:, None]) ** 2 + beta[:, None] ** 2)       # (M, L)
            step = max(1, int(4.0e6 // max(1, kap.size)))
            for s in range(0, len(idx), step):
                ii = idx[s:s + step]
                yy = y[ii][:, None, None]
                G = plate_green(kap[None], yy, P["y"], self.ylo, self.yhi, dy=grad, dp=True)
                G0 = plate_green(np.abs(kn)[None, None, :], yy, P["y"], self.ylo, self.yhi, dy=grad, dp=True)
                D = [a - b for a, b in zip(G, G0)]          # g, (gy), gp, (gyp)
                E = np.exp(1j * kn[None, :] * xi[ii][:, None])                       # (b, L)
                iE = E * (1j * kn)[None, :]
                Dg, Dp = D[0], D[2] if grad else D[1]
                o = out
                o["R"][ii] = k * np.einsum("bl,bml->bm", E, Dg)
                o["Rxi"][ii] = k * np.einsum("bl,bml->bm", iE, Dg)
                o["Rp"][ii] = k * np.einsum("bl,bml->bm", E, Dp)
                if grad:
                    Dy, Dyp = D[1], D[3]
                    o["Rxixi"][ii] = k * np.einsum("bl,bml->bm", E * -(kn ** 2)[None, :], Dg)
                    o["Ry"][ii] = k * np.einsum("bl,bml->bm", E, Dy)
                    o["Rxiy"][ii] = k * np.einsum("bl,bml->bm", iE, Dy)
                    o["Rpxi"][ii] = k * np.einsum("bl,bml->bm", iE, Dp)
                    o["Rpy"][ii] = k * np.einsum("bl,bml->bm", E, Dyp)
        return out

    def _plane(self, P, x, y, z, grad):
        ca, sa, r = P["ca"], P["sa"], P["r"]
        xi = x * ca - z * sa
        t = x * sa + z * ca
        base, bxi, by = self._base(P, xi, y, grad)
        C = P["coeff"]
        val = base @ C[:3]
        if grad:
            gxi, gy = bxi @ C[:3], by @ C[:3]
            gt = np.zeros_like(gxi)
        M = len(P["modes"])
        if M:
            q, beta = P["modes"][:, 0][None, :], P["modes"][:, 1][None, :]
            R = self._remainder(P, xi - P["offset"], y, grad)
            psi, X, Y = base[:, 0:1], base[:, 1:2], base[:, 2:3]
            a = psi + R["R"]
            A = (a, X - 1j * q * r * a - r * R["Rxi"], Y + r * R["Rp"])
            e = np.exp(1j * (q * (xi - P["offset"])[:, None] + beta * t[:, None]))
            c = C[3:].reshape(6, M, self.nrhs)
            for j, Aj in enumerate(A):
                Cj = e * Aj
                val = val + Cj.real @ c[2 * j] + Cj.imag @ c[2 * j + 1]
            if grad:
                a_xi = bxi[:, 0:1] + R["Rxi"]
                a_y = by[:, 0:1] + R["Ry"]
                Axi = (a_xi, bxi[:, 1:2] - 1j * q * r * a_xi - r * R["Rxixi"], bxi[:, 2:3] + r * R["Rpxi"])
                Ay = (a_y, by[:, 1:2] - 1j * q * r * a_y - r * R["Rxiy"], by[:, 2:3] + r * R["Rpy"])
                for j in range(3):
                    cr, ci = c[2 * j], c[2 * j + 1]
                    dxi = e * (1j * q * A[j] + Axi[j])
                    dt = e * (1j * beta * A[j])
                    dy = e * Ay[j]
                    gxi = gxi + dxi.real @ cr + dxi.imag @ ci
                    gt = gt + dt.real @ cr + dt.imag @ ci
                    gy = gy + dy.real @ cr + dy.imag @ ci
        if not grad:
            return val
        return ca * gxi + sa * gt, gy, -sa * gxi + ca * gt

    def _eval(self, p, grad):
        out = []
        for s in range(0, len(p), 256):
            x, y, z = _xyz(p[s:s + 256])
            if not grad:
                out.append(sum(self._plane(P, x, y, z, False) for P in self.planes))
                continue
            g = [self._plane(P, x, y, z, True) for P in self.planes]
            gx, gy, gz = (sum(a[i] for a in g)[:, 0] for i in range(3))
            out.append(np.column_stack((gx, gy, gz) if p.shape[1] > 2 else (gx, gy)))
        v = np.concatenate(out)
        return v[:, 0] if (not grad and self.nrhs == 1) else v

    def value(self, p):
        return self._eval(p, False)

    def grad(self, p):
        if self.nrhs != 1:
            raise ValueError("gradients need a single right-hand side")
        return self._eval(p, True)


class Sheets:
    """Planar source sheets between grounded plates (firep.strips):
    ``V = sum_s sum_m Re(c_sm e^{i(kx_m x + kz_m z)}) g(kappa_m; y, y_s)``,
    ``kappa_m = |k_m|``, ``g`` the plate Green's function.  A density is real,
    so only one of each ``+-k`` pair is kept (its coefficient doubled).  Modes
    are sorted by ``kappa``; at a point ``d`` from a sheet the modes with
    ``kappa d > cut`` (``e^{-kappa d}`` below double precision) are skipped.
    In 2D ``kz`` is absent."""

    def __init__(self, t):
        self.ylo, self.yhi = float(t["ylo"]), float(t["yhi"])
        self.kx = np.asarray(t["kx"], float)
        self.kz = np.asarray(t["kz"], float) if t.get("kz") is not None else np.zeros_like(self.kx)
        self.kappa = np.hypot(self.kx, self.kz)
        if np.any(np.diff(self.kappa) < 0):
            raise ValueError("sheet modes must be sorted by |k|")
        self.sheets = [(float(s["y"]), np.asarray(s["re"], float), np.asarray(s["im"], float))
                       for s in t["sheets"]]
        self.cut = float(t.get("cut", 36.0))
        self.chunk = max(16, int(4.0e6 // max(1, len(self.kx))))

    def _eval(self, p, grad):
        vals, grads = [], []
        for s in range(0, len(p), self.chunk):
            x, y, z = _xyz(p[s:s + self.chunk])
            v = np.zeros(len(x))
            gx, gy, gz = np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x))
            for ys, re, im in self.sheets:
                dmin = float(np.min(np.abs(y - ys)))
                m = len(self.kappa) if dmin <= 0 else int(np.searchsorted(self.kappa, self.cut / dmin, "right"))
                if m == 0:
                    continue
                kx, kz = self.kx[:m], self.kz[:m]
                ph = x[:, None] * kx[None, :] + z[:, None] * kz[None, :]
                cp, sp = np.cos(ph), np.sin(ph)
                G = plate_green(self.kappa[None, :m], y[:, None], ys, self.ylo, self.yhi, dy=grad)
                w = re[None, :m] * cp - im[None, :m] * sp
                v += (w * G[0]).sum(1)
                if grad:
                    wd = -(re[None, :m] * sp + im[None, :m] * cp) * G[0]
                    gx += (wd * kx[None, :]).sum(1)
                    gz += (wd * kz[None, :]).sum(1)
                    gy += (w * G[1]).sum(1)
            vals.append(v)
            if grad:
                grads.append(np.column_stack((gx, gy, gz) if p.shape[1] > 2 else (gx, gy)))
        return np.concatenate(grads) if grad else np.concatenate(vals)

    def value(self, p):
        return self._eval(p, False)

    def grad(self, p):
        return self._eval(p, True)


TERMS = {"linear_y": LinearY, "wire_rows": WireRows, "siren": Siren, "slab_cosine": SlabCosine,
         "wire_rows_3d": WireRows3D, "sheets": Sheets}


class Potential:
    """A sum of terms: ``value(P)`` for points ``P`` of shape (n, dim) gives
    (n,), ``grad(P)`` gives (n, dim).  A single point may be given as a flat
    sequence, and then a scalar or a (dim,) vector comes back.

    A potential with ``nrhs > 1`` holds several (the wires of a Bloch
    supercell) sharing one basis: ``value`` then gives (n, nrhs), or (n,) for
    one column ``col``."""

    def __init__(self, spec):
        self.dim = int(spec["dim"])
        self.nrhs = int(spec.get("nrhs", 1))
        self.terms = [TERMS[t["type"]](t) for t in spec["terms"]]

    def _pts(self, p):
        p = np.asarray(p, float)
        return (p[None, :], True) if p.ndim == 1 else (p, False)

    def value(self, p, col=None):
        p, one = self._pts(p)
        v = sum(t.value(p) for t in self.terms)
        if self.nrhs > 1 and col is not None:
            v = v[:, int(col)]
        if one:
            return float(v[0]) if np.ndim(v) == 1 else v[0]
        return v

    def grad(self, p):
        p, one = self._pts(p)
        g = sum(t.grad(p) for t in self.terms)
        return g[0] if one else g

    def field(self, p):
        """``E = -grad V``."""
        return -self.grad(p)


# --------------------------------------------------------------------------
# drift velocity
# --------------------------------------------------------------------------


def drift_speed(e_v_per_mm, vel):
    """Electron speed in mm/us for a field magnitude in V/mm."""
    model = vel["model"]
    if model == "table":
        # piecewise linear in a tabulated (field V/mm, speed mm/us) law; linear
        # through the origin below it and extrapolated from its last segment above
        E, S = np.asarray(vel["e"], float), np.asarray(vel["v"], float)
        e = np.asarray(e_v_per_mm, float)
        out = np.interp(e, E, S)
        out = np.where(e > E[-1], S[-1] + (e - E[-1]) * (S[-1] - S[-2]) / (E[-1] - E[-2]), out)
        return np.where(e < E[0], S[0] * e / E[0], out)
    e = np.asarray(e_v_per_mm, float) * 0.01  # kV/cm
    if model == "walkowiak":
        T0, P1, P2, P3, P4, P5, P6 = 90.371, -0.01481, -0.0075, 0.141, 12.4, 1.627, 0.317
        dt = float(vel["temperature"]) - T0
        safe = np.maximum(e, 1e-12)
        body = P3 * safe * np.log1p(P4 / safe) + P5 * safe ** P6
        v = (P1 * dt + 1.0) * body + P2 * dt
        return np.where(e > 1e-9, np.maximum(v, 0.0), 0.0)
    if model == "constant":
        return float(vel["mobility"]) * 1e3 * e * 10.0 / 1e6
    if model == "bnl":
        a0, a1, a2, a3, a4, a5 = 551.6, 7158.3, 4440.43, 4.29, 43.63, 0.2053
        trel = float(vel["temperature"]) / 89.0
        mu = (a0 + a1 * e + a2 * e ** 1.5 + a3 * e ** 2.5) / (
            (1 + (a1 / a0) * e + a4 * e ** 2 + a5 * e ** 3) * trel ** 1.5)
        return mu * (e * 1000.0) * 1e-5
    raise ValueError(f"unknown drift velocity model {model!r}")


# --------------------------------------------------------------------------
# absorbers
# --------------------------------------------------------------------------
#
# Each kind gives ``gap(p)``, the distance to the nearest absorbing surface
# (it sets the step), and ``land(p, new, eps)`` for a step from ``p`` to
# ``new``: per point the fraction of the step at which it stopped, the label
# of what stopped it ("" if nothing) and the index of the sensor it landed on
# (None if not a sensor).  A label names a conductor (an electrode, or a face)
# except "board": an insulator, where the electron's charge stays and keeps
# inducing.


def pad_sdf(shape, x, z):
    """Signed distance in the pad plane to a pad outline, negative inside."""
    kind, half, rad = shape["kind"], float(shape["half"]), float(shape.get("radius", 0.0))
    if kind == "rounded_square":
        qx, qz = np.abs(x) - (half - rad), np.abs(z) - (half - rad)
        return (np.hypot(np.maximum(qx, 0.0), np.maximum(qz, 0.0))
                + np.minimum(np.maximum(qx, qz), 0.0) - rad)
    if kind == "disk":
        return np.hypot(x, z) - half
    if kind == "annulus":
        r = np.hypot(x, z)
        return np.maximum(r - half, rad - r)
    raise ValueError(f"pad kind {kind!r} not supported")


def _none(n):
    return np.full(n, None, dtype=object)


class Wires:
    """2D: round conductors, periodic in x with ``period``."""

    min_step = 0.0

    def __init__(self, a, electrodes):
        self.period = float(a["period"])
        self.x, self.y, self.r = (np.asarray(a[n], float) for n in ("x", "y", "r"))
        self.names = list(a["electrode"])

    def _d(self, p):
        dx = p[:, None, 0] - self.x[None, :]
        dx = dx - self.period * np.round(dx / self.period)
        return np.hypot(dx, p[:, None, 1] - self.y[None, :]) - self.r[None, :]

    def gap(self, p):
        return self._d(p).min(1)

    def land(self, p, new, eps):
        d = self._d(new)
        i = d.argmin(1)
        hit = d[np.arange(len(new)), i] <= eps
        label = np.where(hit, np.array(self.names, dtype=object)[i], "")
        index = _none(len(new))
        for j in np.flatnonzero(hit):
            index[j] = int(np.round((new[j, 0] - self.x[i[j]]) / self.period))
        return np.ones(len(new)), label, index


class Rows:
    """Planes of round wires, 2D or 3D: per plane ``name``, ``angle`` (degrees
    from +z), ``pitch``, ``offset`` (a wire's ``xi``), height ``y`` and radius
    ``r``.  Wire ``j`` of a plane sits at ``xi = offset + j pitch``."""

    min_step = 0.0

    def __init__(self, a, electrodes):
        self.planes = []
        for P in a["planes"]:
            ang = math.radians(float(P["angle"]))
            self.planes.append(dict(name=P["name"], ca=math.cos(ang), sa=math.sin(ang),
                                    pitch=float(P["pitch"]), offset=float(P["offset"]),
                                    y=float(P["y"]), r=float(P["r"])))

    def _xi(self, P, p):
        x, _, z = _xyz(p)
        return x * P["ca"] - z * P["sa"] - P["offset"]

    def _d(self, p):
        out = np.empty((len(p), len(self.planes)))
        for i, P in enumerate(self.planes):
            xi = self._xi(P, p)
            xi = xi - P["pitch"] * np.round(xi / P["pitch"])
            out[:, i] = np.hypot(xi, p[:, 1] - P["y"]) - P["r"]
        return out

    def gap(self, p):
        return self._d(p).min(1)

    def land(self, p, new, eps):
        d = self._d(new)
        i = d.argmin(1)
        hit = d[np.arange(len(new)), i] <= eps
        label = np.full(len(new), "", dtype=object)
        index = _none(len(new))
        for j in np.flatnonzero(hit):
            P = self.planes[i[j]]
            label[j] = P["name"]
            index[j] = int(np.round(self._xi(P, new[j:j + 1])[0] / P["pitch"]))
        return np.ones(len(new)), label, index


class Pads:
    """3D: flat pads with outline ``shape`` filling ``y_floor <= y <= y_top``,
    on a square lattice of ``pitch``.  A path lands on reaching a pad's top
    face from above; pad ``(i, j)`` is centred at ``(i pitch, j pitch)``."""

    min_step = 0.0

    def __init__(self, a, electrodes):
        self.pitch = float(a["pitch"])
        self.shape = a["shape"]
        self.y_top, self.y_floor = float(a["y_top"]), float(a["y_floor"])
        self.name = a.get("electrode") or electrodes[0]["name"]

    def _local(self, p):
        L = self.pitch
        return (np.mod(p[:, 0] + 0.5 * L, L) - 0.5 * L, np.mod(p[:, 2] + 0.5 * L, L) - 0.5 * L)

    def gap(self, p):
        wx, wz = self._local(p)
        sd = pad_sdf(self.shape, wx, wz)
        above = np.maximum(p[:, 1] - self.y_top, 0.0)
        return np.where(sd <= 0, above, np.hypot(sd, above))

    def on_pad(self, p):
        wx, wz = self._local(p)
        return (pad_sdf(self.shape, wx, wz) < 0) & (p[:, 1] <= self.y_top)

    def land(self, p, new, eps):
        hit = self.on_pad(new)
        f = np.ones(len(new))
        label = np.full(len(new), "", dtype=object)
        index = _none(len(new))
        if hit.any():
            f[hit] = np.clip((p[hit, 1] - self.y_top) / np.maximum(p[hit, 1] - new[hit, 1], 1e-12), 0, 1)
            for j in np.flatnonzero(hit):
                c = p[j] + f[j] * (new[j] - p[j])
                label[j] = self.name
                index[j] = (int(np.round(c[0] / self.pitch)), int(np.round(c[2] / self.pitch)))
        return f, label, index


def opening_sdf(o, x, z):
    """Signed distance to the openings of a perforated layer or board,
    negative inside one.  ``holes``: round holes of radius ``R`` on a
    triangular lattice, rows along z spaced ``D`` in x, holes ``A`` apart
    along a row, odd rows shifted by ``A/2``; ``slots``: slots of ``width``
    along z, one per row (a 2D model); ``chords``: the cut of the holes at one
    z, half-width ``half[parity]`` per row (0: closed); ``none``."""
    kind = o["kind"]
    if kind == "none":
        return np.full(np.shape(x), np.inf)
    D = float(o["D"])
    if kind == "slots":
        return np.abs(x - D * np.round(x / D)) - 0.5 * float(o["width"])
    k0 = np.round(np.asarray(x, float) / D)
    best = np.full(np.shape(x), np.inf)
    for dk in (-1, 0, 1):
        k = k0 + dk
        par = np.mod(k, 2)
        if kind == "holes":
            A = float(o["A"])
            j = np.round(z / A - 0.5 * par)
            best = np.minimum(best, np.hypot(x - k * D, z - (j + 0.5 * par) * A))
        elif kind == "chords":
            half = np.where(par == 0, float(o["half"][0]), float(o["half"][1]))
            best = np.minimum(best, np.where(half > 0, np.abs(x - k * D) - half, np.inf))
        else:
            raise ValueError(f"opening kind {kind!r} not supported")
    return best - float(o["R"]) if kind == "holes" else best


class Layers:
    """Thin copper layers at heights ``y`` (strips, or solid with
    ``strips: null``), perforated by ``openings``, and insulating ``boards``
    (``[y0, y1]``) that an electron may cross only through an opening.

    Strip ``j`` of a layer is centred at ``xi = offset + j pitch``, with
    ``xi = x cos a - z sin a``.  A path lands on a layer where it crosses
    (or comes within ``land_tol`` of) the layer's height over copper, and on
    a board ("board") where it enters board material."""

    def __init__(self, a, electrodes):
        self.layers = a["layers"]
        self.openings = a.get("openings") or {"kind": "none"}
        self.boards = [(float(b0), float(b1)) for b0, b1 in a.get("boards", [])]
        self.land_tol = float(a.get("land_tol", 0.005))
        self.min_step = float(a.get("min_step", 0.002))
        self.reach = float(a.get("reach", 5.0))

    def open_sdf(self, x, z):
        return opening_sdf(self.openings, x, z)

    def _xi(self, L, x, z):
        a = math.radians(float(L["strips"].get("angle", 0.0)))
        return x * math.cos(a) - z * math.sin(a)

    def copper_sdf(self, L, x, z):
        cu = -self.open_sdf(x, z)
        s = L.get("strips")
        if s is None:
            return cu
        p, w = float(s["pitch"]), float(s["width"])
        d = np.mod(self._xi(L, x, z) - float(s["offset"]) + 0.5 * p, p) - 0.5 * p
        return np.maximum(np.abs(d) - 0.5 * w, cu)

    def gap(self, p):
        x, y, z = _xyz(p)
        gap = np.full(len(p), np.inf)
        for L in self.layers:
            dy = y - float(L["y"])
            sd = np.maximum(self.copper_sdf(L, x, z), 0.0)
            gap = np.minimum(gap, np.where(np.abs(dy) < self.reach, np.hypot(dy, sd), np.abs(dy)))
        if self.boards:
            o = np.abs(self.open_sdf(x, z))
            for b0, b1 in self.boards:
                inb = (y > b0 - 0.25) & (y < b1 + 0.25)
                gap = np.where(inb, np.minimum(gap, o), gap)
        return gap

    def land(self, p, new, eps):
        n = len(new)
        f = np.ones(n)
        label = np.full(n, "", dtype=object)
        index = _none(n)
        x0, y0, z0 = _xyz(p)
        x1, y1, z1 = _xyz(new)
        for L in self.layers:
            yl = float(L["y"])
            free = label == ""
            cross = free & ((y0 - yl) * (y1 - yl) <= 0)
            den = np.where(y1 != y0, y1 - y0, 1.0)
            fc = np.where(cross, np.clip((yl - y0) / den, 0.0, 1.0), 1.0)
            xc, zc = x0 + fc * (x1 - x0), z0 + fc * (z1 - z0)
            close = free & ~cross & (np.abs(y1 - yl) < self.land_tol)
            xc, zc = np.where(close, x1, xc), np.where(close, z1, zc)
            hit = (cross | close) & (self.copper_sdf(L, xc, zc) < 0)
            for j in np.flatnonzero(hit):
                label[j] = L["name"]
                f[j] = fc[j] if cross[j] else 1.0
                s = L.get("strips")
                if s is not None:
                    xi = self._xi(L, xc[j], zc[j])
                    index[j] = int(np.round((xi - float(s["offset"])) / float(s["pitch"])))
        if self.boards:
            inb = np.zeros(n, bool)
            for b0, b1 in self.boards:
                inb |= (y1 > b0) & (y1 < b1)
            w = (label == "") & inb
            w[w] = self.open_sdf(x1[w], z1[w]) >= 0
            label[w] = "board"
        return f, label, index


ABSORBERS = {"wires": Wires, "rows": Rows, "pads": Pads, "layers": Layers}
INSULATORS = ("board",)


# --------------------------------------------------------------------------
# the field response
# --------------------------------------------------------------------------


class Path:
    """``t`` (n,) us and ``p`` (n, dim) mm, ending where the electron stopped;
    ``landed`` names what stopped it ("stalled" if nothing did) and ``index``
    is the sensor it landed on (an int, a pair for pads, or None)."""

    def __init__(self, t, p, landed, index=None):
        self.t, self.p, self.landed, self.index = np.asarray(t, float), np.asarray(p, float), landed, index


class FieldResponse:
    """The functional field response of one ``response`` block of a spec.

    A spec holds one block (``response``) or several (``responses``, e.g. the
    phase slices of a model, each with a ``weight`` for averaging); ``which``
    picks one by index or name."""

    def __init__(self, spec, which=None):
        if spec.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} spec")
        if int(spec.get("version", 0)) > VERSION:
            raise ValueError(f"spec version {spec['version']} is newer than this runtime ({VERSION})")
        self.spec = spec
        self.potentials = {n: Potential(s) for n, s in spec["potentials"].items()}
        blocks = spec.get("responses")
        if blocks is None:
            r = spec.get("response")
            blocks = [] if r is None else [dict(r, name=r.get("name", "response"))]
        self.names = [b["name"] for b in blocks]
        self.r = None
        if not blocks:
            return
        if which is None:
            which = 0
        r = blocks[which] if isinstance(which, int) else blocks[self.names.index(which)]
        self.r = r
        self.name = r["name"]
        self.weight = float(r.get("weight", 1.0))
        self.dim = int(r["dim"])
        self.vel = r["velocity"]
        self.drift_V = self.potentials[r["drift"]]
        self.ylo, self.yhi = float(r["faces"]["ylo"]), float(r["faces"]["yhi"])
        self.wrap = r.get("wrap")
        a = r["absorbers"]
        self.absorbers = ABSORBERS[a["kind"]](a, r["electrodes"])
        self.electrodes = {e["name"]: e for e in r["electrodes"]}
        self.defaults = r.get("defaults", {})

    def potential(self, name):
        return self.potentials[name]

    # -- fields ---------------------------------------------------------------

    def _wrapped(self, p):
        q = np.array(p, float)
        w = self.wrap
        if not w:
            return q
        if self.dim == 2:
            q[:, 0] = w["xlo"] + np.mod(q[:, 0] - w["xlo"], w["width"])
        else:
            L = w["width"]
            q[:, 0] = np.mod(q[:, 0] + 0.5 * L, L) - 0.5 * L
            q[:, 2] = np.mod(q[:, 2] + 0.5 * L, L) - 0.5 * L
        return q

    def velocity(self, p):
        """Electron velocity (mm/us) and field magnitude (V/mm) at points (n, dim)."""
        g = np.atleast_2d(self.drift_V.grad(self._wrapped(np.atleast_2d(p))))  # grad V = -E
        mag = np.linalg.norm(g, axis=1)
        sp = drift_speed(mag, self.vel)
        unit = g / np.maximum(mag, 1e-30)[:, None]
        return np.where(mag[:, None] > 0, sp[:, None] * unit, 0.0), mag  # along -E = +grad V

    def _shifted(self, e, p, o):
        """Points moved so that sensor ``o`` of electrode ``e`` sits where
        sensor 0 does (sensor 0's weighting potential is the one stored)."""
        q = np.array(p, float)
        m = e.get("map")
        if m is None:                        # sensors a pitch apart along x (and z)
            if self.dim == 2:
                q[..., 0] -= o * e["pitch"]
            else:
                q[..., 0] -= o[0] * e["pitch"]
                q[..., 2] -= o[1] * e["pitch"]
        elif m["kind"] == "translate":       # sensor o is sensor 0 moved by o * step
            st = m["step"]
            q[..., 0] -= o * float(st[0])
            if self.dim == 3:
                q[..., 2] -= o * float(st[1])
        return q

    def weighting(self, name, p, offset=0):
        """``phi`` of electrode ``name``'s sensor ``offset`` (an int, or a
        pair for pads) at points (n, dim)."""
        e = self.electrodes[name]
        V = self.potentials[e["weighting"]]
        m = e.get("map")
        if m is not None and m["kind"] == "columns":
            # a Bloch supercell: sensors offset + j * images share a column
            return V.value(p, int(offset) % int(m["images"]))
        return V.value(self._shifted(e, p, offset))

    def weightings(self, name, p, offsets):
        """``phi`` of several sensors along points ``p``: (len(offsets), n)."""
        e = self.electrodes[name]
        m = e.get("map")
        if m is not None and m["kind"] == "columns":
            allc = np.atleast_2d(self.potentials[e["weighting"]].value(p))
            return np.stack([allc[:, int(o) % int(m["images"])] for o in offsets])
        return np.stack([np.atleast_1d(self.weighting(name, p, o)) for o in offsets])

    def landed_value(self, name, offset, landed, index):
        """The weighting potential where a path stopped, exactly: 1 on the
        sensor (or a sensor sharing its potential), 0 on any other conductor;
        None if it did not stop on a conductor (stalled, or on an insulator,
        where the induced charge is whatever ``phi`` is there)."""
        if not landed or landed == "stalled" or landed in INSULATORS:
            return None
        if landed != name or index is None:
            return 0.0
        e = self.electrodes[name]
        if isinstance(index, tuple) or np.ndim(offset):
            return 1.0 if tuple(index) == tuple(offset) else 0.0
        period = e.get("period") or (e.get("map") or {}).get("images")
        d = int(index) - int(offset)
        return 1.0 if (d == 0 if not period else d % int(period) == 0) else 0.0

    def offsets(self, name):
        o = self.electrodes[name]["offsets"]
        return [int(v) if np.ndim(v) == 0 else tuple(int(a) for a in v) for v in o]

    def y_start(self):
        y = self.defaults.get("y_start")
        return float(y) if y is not None else self.yhi - 1e-6

    # -- flow: a reference stepper ------------------------------------------------

    def drift(self, p0, tick=None, max_time=None, substeps=None, land_eps=None,
              max_steps=200000):
        """Integrate ``dr/dt = u(r)`` from each start in ``p0`` (dim,) or (n, dim).

        Midpoint (RK2) steps, each capped at ``tick / substeps`` and at the time
        to cross 0.3 of the distance to the nearest absorber, so the approach
        to a conductor is resolved.  Each path keeps its own step.  Returns a
        :class:`Path` (or a list, for several starts).
        """
        d = self.defaults
        tick = float(tick if tick is not None else d.get("tick", 0.1))
        max_time = float(max_time if max_time is not None else d.get("max_time", 200.0))
        substeps = int(substeps if substeps is not None else d.get("substeps", 4))
        land_eps = float(land_eps if land_eps is not None else d.get("land_eps", 1e-3))
        p0 = np.asarray(p0, float)
        one = p0.ndim == 1
        pos = np.atleast_2d(p0).copy()
        n = len(pos)
        ts = [[0.0] for _ in range(n)]
        ps = [[pos[i].copy()] for i in range(n)]
        landed = ["" for _ in range(n)]
        index = [None] * n
        t = np.zeros(n)
        alive = np.ones(n, bool)
        dt_cap = tick / max(1, substeps)
        ab = self.absorbers
        for _ in range(max_steps):
            alive &= t < max_time
            idx = np.flatnonzero(alive)
            if not len(idx):
                break
            p = pos[idx]
            v1, _ = self.velocity(p)
            speed = np.linalg.norm(v1, axis=1)
            gap = ab.gap(p)
            with np.errstate(divide="ignore", invalid="ignore"):
                dt = np.where(speed > 0, 0.3 * np.maximum(gap, 1e-6) / speed, dt_cap)
                dmin = np.where(speed > 0, ab.min_step / speed, 0.0)
            dt = np.maximum(np.maximum(np.minimum(dt, dt_cap), dmin), 1e-9)
            v2, _ = self.velocity(p + 0.5 * dt[:, None] * v1)
            new = p + dt[:, None] * v2
            f, stop, sidx = ab.land(p, new, land_eps)
            new = p + f[:, None] * (new - p)
            tn = t[idx] + f * dt
            stop = np.where((stop == "") & (new[:, 1] <= self.ylo), "ylo", stop)
            stop = np.where((stop == "") & (new[:, 1] >= self.yhi), "yhi", stop)
            pos[idx], t[idx] = new, tn
            for j, i in enumerate(idx):
                ts[i].append(float(tn[j]))
                ps[i].append(new[j].copy())
                if stop[j]:
                    landed[i] = str(stop[j])
                    index[i] = sidx[j]
                    alive[i] = False
        for i in range(n):
            landed[i] = landed[i] or "stalled"
        paths = [Path(ts[i], ps[i], landed[i], index[i]) for i in range(n)]
        return paths[0] if one else paths

    # -- Ramo, charge form ----------------------------------------------------------

    def ramo(self, path, name, offsets=None, tick=None, nticks=None):
        """Induced current (e/us) per tick on electrode ``name``'s sensors at
        ``offsets`` (default: all), from any path with ``.t`` and ``.p``.

        ``Q = -q phi = phi`` (the electron's ``q = -1``) is sampled at the path
        points, linearly interpolated at the tick edges ``0, tick, 2 tick, ...``
        (and held after the end), and differenced.  Tick ``n`` covers
        ``[n tick, (n + 1) tick)``.  If the path says where it stopped
        (``landed``, ``index``, as :meth:`drift` gives them), its last ``Q`` is
        exact: 1 on the sensor it landed on and 0 on every other conductor.
        Returns (noffsets, nticks)."""
        tick = float(tick if tick is not None else self.defaults.get("tick", 0.1))
        offsets = self.offsets(name) if offsets is None else offsets
        t = np.asarray(path.t, float)
        nt = int(nticks) if nticks is not None else int(math.ceil(t[-1] / tick - 1e-12))
        edges = np.arange(nt + 1) * tick
        landed, index = getattr(path, "landed", None), getattr(path, "index", None)
        Qs = self.weightings(name, path.p, offsets)
        out = np.zeros((len(offsets), nt))
        for i, o in enumerate(offsets):
            Q = np.array(Qs[i], float)
            end = self.landed_value(name, o, landed, index)
            if end is not None:
                Q[-1] = end
            qe = np.interp(edges, t, Q, left=Q[0], right=Q[-1])
            out[i] = np.diff(qe) / tick
        return out

    def response(self, p0, name, offsets=None, tick=None, **kw):
        """Drift from ``p0`` with the reference stepper, then Ramo."""
        path = self.drift(p0, tick=tick, **kw)
        return self.ramo(path, name, offsets, tick)
