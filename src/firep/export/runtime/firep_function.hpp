// firep functional field response: C++ runtime (header only, C++17).
//
// A spec (a JSON document written by firep) holds fitted parameters; this
// header holds the logic that turns them into functions of position.  The same
// spec drives the Python (firep_function.py) and JavaScript (firep_function.mjs)
// runtimes, which implement the same terms with the same formulas.
//
// Units: mm, V, us, and the electron charge e.  y is the drift coordinate and
// increases toward the cathode.  A point is {x, y, z}; z is ignored in 2D.
//
// A field response is split into three parts, and only the first is data:
//   1. fields: the drift potential V (its gradient, through the mobility,
//      gives the velocity u(r)), one weighting potential phi_k per sensing
//      electrode, and the absorbing conductors;
//   2. flow: any integrator of dr/dt = u(r) giving a path of (t, r) samples,
//      steps need not be equal.  FieldResponse::drift is a reference stepper;
//   3. Ramo in charge form: Q_k = -q phi_k(r(t)) along the path, interpolated
//      at tick edges and differenced.  No weighting field or v.E_w product is
//      needed.  FieldResponse::ramo does this for any path.
//
//   auto fr = firep_function::FieldResponse::from_json(text);
//   double V = fr.potential("drift").value({0, 50, 0});
//   auto path = fr.drift({1.0, 100.0, 0});            // or your own stepper
//   auto i = fr.ramo(path, "w", {{-1,0},{0,0},{1,0}});  // e/us per tick
//   auto fr1 = firep_function::FieldResponse::from_json(text, "slice1");  // one of several responses
#ifndef FIREP_FUNCTION_HPP
#define FIREP_FUNCTION_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace firep_function {

constexpr int VERSION = 1;
constexpr double PI = 3.14159265358979323846;
using Point = std::array<double, 3>;

// ---------------------------------------------------------------------------
// a minimal JSON reader, enough for a spec
// ---------------------------------------------------------------------------

struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    bool has(const std::string& k) const { return kind == Object && obj.count(k) && obj.at(k).kind != Null; }
    const Json& operator[](const std::string& k) const {
        auto it = obj.find(k);
        if (it == obj.end()) throw std::runtime_error("spec: missing key " + k);
        return it->second;
    }
    const Json& operator[](size_t i) const { return arr.at(i); }
    size_t size() const { return kind == Array ? arr.size() : obj.size(); }
    double d() const { return num; }
    std::vector<double> vec() const {
        std::vector<double> v;
        v.reserve(arr.size());
        for (auto& a : arr) v.push_back(a.num);
        return v;
    }
    // every number of a nested array, in order (a row-major flattening)
    std::vector<double> flat() const {
        std::vector<double> v;
        flatten(v);
        return v;
    }
    void flatten(std::vector<double>& v) const {
        if (kind == Number) v.push_back(num);
        else for (auto& a : arr) a.flatten(v);
    }

    static Json parse(const std::string& s) {
        size_t i = 0;
        Json j = parse_value(s, i);
        skip(s, i);
        if (i != s.size()) throw std::runtime_error("spec: trailing characters");
        return j;
    }

  private:
    static void skip(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }
    static std::string parse_string(const std::string& s, size_t& i) {
        std::string out;
        ++i;  // opening quote
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') {
                ++i;
                char c = s.at(i);
                if (c == 'n') out += '\n';
                else if (c == 't') out += '\t';
                else if (c == 'u') { out += '?'; i += 4; }
                else out += c;
            } else {
                out += s[i];
            }
            ++i;
        }
        ++i;  // closing quote
        return out;
    }
    static Json parse_value(const std::string& s, size_t& i) {
        skip(s, i);
        if (i >= s.size()) throw std::runtime_error("spec: unexpected end");
        Json j;
        char c = s[i];
        if (c == '{') {
            j.kind = Object;
            ++i;
            skip(s, i);
            if (s[i] == '}') { ++i; return j; }
            for (;;) {
                skip(s, i);
                std::string k = parse_string(s, i);
                skip(s, i);
                ++i;  // ':'
                j.obj[k] = parse_value(s, i);
                skip(s, i);
                if (s[i] == ',') { ++i; continue; }
                ++i;  // '}'
                return j;
            }
        }
        if (c == '[') {
            j.kind = Array;
            ++i;
            skip(s, i);
            if (s[i] == ']') { ++i; return j; }
            for (;;) {
                j.arr.push_back(parse_value(s, i));
                skip(s, i);
                if (s[i] == ',') { ++i; continue; }
                ++i;  // ']'
                return j;
            }
        }
        if (c == '"') { j.kind = String; j.str = parse_string(s, i); return j; }
        if (s.compare(i, 4, "true") == 0) { j.kind = Bool; j.b = true; i += 4; return j; }
        if (s.compare(i, 5, "false") == 0) { j.kind = Bool; i += 5; return j; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return j; }
        char* end = nullptr;
        j.kind = Number;
        j.num = std::strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) throw std::runtime_error("spec: bad number");
        i = end - s.c_str();
        return j;
    }
};

// ---------------------------------------------------------------------------
// potential terms
// ---------------------------------------------------------------------------

struct Term {
    virtual ~Term() = default;
    virtual double value(const Point& p) const = 0;
    virtual Point grad(const Point& p) const = 0;
    // a term may hold several potentials sharing one basis (nrhs > 1);
    // values() writes all of them
    virtual std::size_t nrhs() const { return 1; }
    virtual void values(const Point& p, double* out) const { out[0] = value(p); }
};

// V = v0 + (v1 - v0) (y - y0) / (y1 - y0)
struct LinearY : Term {
    double y0, v0, slope;
    explicit LinearY(const Json& t)
        : y0(t["y0"].d()), v0(t["v0"].d()), slope((t["v1"].d() - t["v0"].d()) / (t["y1"].d() - t["y0"].d())) {}
    double value(const Point& p) const override { return v0 + slope * (p[1] - y0); }
    Point grad(const Point&) const override { return {0.0, slope, 0.0}; }
};

// Periodic rows of line charges and dipoles (2D), plus the wall terms that
// zero them on both faces.  See firep_function.py for the formulas.
struct WireRows : Term {
    double k;
    std::vector<double> x, y, r, c, dx, dy;
    std::vector<double> q, w1, w2, w3, w4;
    double ylo = 0, yhi = 0;

    explicit WireRows(const Json& t) : k(t["k"].d()) {
        const Json& rows = t["rows"];
        x = rows["x"].vec(); y = rows["y"].vec(); r = rows["r"].vec();
        c = rows["c"].vec(); dx = rows["dx"].vec(); dy = rows["dy"].vec();
        if (t.has("wall")) {
            const Json& w = t["wall"];
            q = w["q"].vec();
            if (!q.empty()) {
                ylo = w["ylo"].d(); yhi = w["yhi"].d();
                w1 = w["w1"].vec(); w2 = w["w2"].vec(); w3 = w["w3"].vec(); w4 = w["w4"].vec();
            }
        }
    }

    // value and (optionally) gradient in one pass
    double eval(const Point& p, Point* g) const {
        const double LN2 = std::log(2.0);
        double val = 0, gx = 0, gy = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            double dyk = k * (p[1] - y[i]);
            double s = dyk >= 0 ? 1.0 : -1.0;
            double a = std::fabs(dyk), v = k * (p[0] - x[i]);
            double em = std::exp(-a), cv = std::cos(v), sv = std::sin(v);
            double core = std::max(1.0 - 2.0 * em * cv + em * em, 1e-30);
            double psi = -0.5 * (a - LN2 + std::log(core));
            double px = -k * em * sv / core;
            double py = -0.5 * k * s * (1.0 - em * em) / core;
            val += c[i] * psi - dx[i] * r[i] * px - dy[i] * r[i] * py;
            if (g) {
                double er = em * cv, ei = em * sv;
                double dr = 1.0 - er, di = -ei;
                double d2r = dr * dr - di * di, d2i = 2.0 * dr * di;
                double den = core * core;
                double fr = (er * d2r + ei * d2i) / den, fi = (ei * d2r - er * d2i) / den;
                double pxx = -k * k * fr, pxy = s * k * k * fi, pyy = k * k * fr;
                gx += c[i] * px - r[i] * (dx[i] * pxx + dy[i] * pxy);
                gy += c[i] * py - r[i] * (dx[i] * pxy + dy[i] * pyy);
            }
        }
        if (!q.empty()) {
            double H = yhi - ylo;
            for (size_t j = 0; j < q.size(); ++j) {
                double qk = q[j] * k, cc = qk * H;
                double den = -std::expm1(-2.0 * cc);
                double a1 = qk * (yhi - p[1]), a2 = qk * (p[1] - ylo);
                double e1p = std::exp(a1 - cc), e1m = std::exp(-a1 - cc);
                double e2p = std::exp(a2 - cc), e2m = std::exp(-a2 - cc);
                double glo = (e1p - e1m) / den, ghi = (e2p - e2m) / den;
                double ca = std::cos(qk * p[0]), sa = std::sin(qk * p[0]);
                double flo = ca * w1[j] + sa * w2[j], fhi = ca * w3[j] + sa * w4[j];
                val += glo * flo + ghi * fhi;
                if (g) {
                    gx += glo * qk * (-sa * w1[j] + ca * w2[j]) + ghi * qk * (-sa * w3[j] + ca * w4[j]);
                    gy += -qk * (e1p + e1m) / den * flo + qk * (e2p + e2m) / den * fhi;
                }
            }
        }
        if (g) *g = {gx, gy, 0.0};
        return val;
    }
    double value(const Point& p) const override { return eval(p, nullptr); }
    Point grad(const Point& p) const override { Point g; eval(p, &g); return g; }
};

// scale * (head . h_L + b), h_l = sin(omega_l (W_l h_{l-1} + b_l)), on the
// periodic encoding [sin(m K x), cos(m K x), (y - yc)/ys], m = 1..harmonics.
struct Siren : Term {
    struct Layer { double omega; size_t nin, nout; std::vector<double> W, b; };
    double K, yc, ys, head_b, scale;
    int nh;
    std::vector<Layer> layers;
    std::vector<double> head_w;

    explicit Siren(const Json& t)
        : K(2.0 * PI / t["period"].d()), yc(t["y_center"].d()), ys(t["y_scale"].d()),
          head_b(t["head"]["b"].d()), scale(t["scale"].d()), nh(int(t["harmonics"].d())) {
        for (auto& L : t["layers"].arr) {
            Layer l;
            l.omega = L["omega"].d();
            l.nout = L["W"].size();
            l.nin = L["W"][0].size();
            for (auto& row : L["W"].arr)
                for (auto& w : row.arr) l.W.push_back(w.num);
            l.b = L["b"].vec();
            layers.push_back(std::move(l));
        }
        head_w = t["head"]["w"].vec();
    }

    double eval(const Point& p, Point* g) const {
        size_t n0 = 2 * nh + 1;
        std::vector<double> h(n0), gx(n0, 0.0), gy(n0, 0.0);
        for (int m = 1; m <= nh; ++m) {
            double ph = K * m * p[0];
            h[m - 1] = std::sin(ph);
            h[nh + m - 1] = std::cos(ph);
            gx[m - 1] = K * m * std::cos(ph);
            gx[nh + m - 1] = -K * m * std::sin(ph);
        }
        h[n0 - 1] = (p[1] - yc) / ys;
        gy[n0 - 1] = 1.0 / ys;
        for (auto& L : layers) {
            std::vector<double> hn(L.nout), gxn(L.nout), gyn(L.nout);
            for (size_t o = 0; o < L.nout; ++o) {
                const double* w = &L.W[o * L.nin];
                double z = L.b[o], zx = 0, zy = 0;
                for (size_t i = 0; i < L.nin; ++i) {
                    z += w[i] * h[i];
                    if (g) { zx += w[i] * gx[i]; zy += w[i] * gy[i]; }
                }
                z *= L.omega;
                hn[o] = std::sin(z);
                if (g) { double cz = std::cos(z) * L.omega; gxn[o] = cz * zx; gyn[o] = cz * zy; }
            }
            h.swap(hn); gx.swap(gxn); gy.swap(gyn);
        }
        double val = head_b, vx = 0, vy = 0;
        for (size_t i = 0; i < h.size(); ++i) {
            val += head_w[i] * h[i];
            if (g) { vx += head_w[i] * gx[i]; vy += head_w[i] * gy[i]; }
        }
        if (g) *g = {scale * vx, scale * vy, 0.0};
        return scale * val;
    }
    double value(const Point& p) const override { return eval(p, nullptr); }
    Point grad(const Point& p) const override { Point g; eval(p, &g); return g; }
};

// The slab Green's function g_kappa(y, yp) of firep.pixel.
struct Green {
    bool drift, has_pcb;
    double top, pcb = 0, y0 = 0;
    explicit Green(const Json& g)
        : drift(g["kind"].str == "drift"), has_pcb(g.has("pcb")), top(g["top"].d()) {
        if (has_pcb) { pcb = g["pcb"].d(); y0 = g["y0"].d(); }
    }
    double operator()(double k, double y, double yp) const {
        if (!has_pcb) {
            double ylo = std::min(y, yp), yhi = std::max(y, yp);
            if (k <= 0) return drift ? 2.0 * (top - yhi) : 2.0 * ylo;
            double e = std::exp(-k * (yhi - ylo)), a = std::exp(-2.0 * k * ylo);
            double b = std::exp(-2.0 * k * (top - yhi)), c = std::exp(-2.0 * k * top);
            return drift ? e * (1.0 + a) * (1.0 - b) / (1.0 + c) / k
                         : e * (1.0 - a) * (1.0 + b) / (1.0 + c) / k;
        }
        bool below = y < y0;
        double ye = below ? y0 : y;
        double ylo = std::min(ye, yp), yhi = std::max(ye, yp);
        if (k <= 0) {
            double g0 = drift ? 2.0 * (top - yhi) : 2.0 * (y0 / pcb + (ylo - y0));
            return below ? g0 * (drift ? 1.0 : y / y0) : g0;
        }
        double t = drift ? std::tanh(k * y0) : 1.0 / std::tanh(k * y0);
        double rho = pcb * t;
        double e = std::exp(-k * (yhi - ylo));
        double low = (1 + rho) + (1 - rho) * std::exp(-2 * k * (ylo - y0));
        double b = std::exp(-2.0 * k * (top - yhi)), c = std::exp(-2.0 * k * (top - y0));
        double g = drift ? e * low * (1 - b) / ((1 + rho) + (1 - rho) * c) / k
                         : e * low * (1 + b) / ((1 + rho) - (1 - rho) * c) / k;
        if (!below) return g;
        double ratio = drift
            ? std::exp(-k * (y0 - y)) * (1 + std::exp(-2 * k * y)) / (1 + std::exp(-2 * k * y0))
            : std::exp(-k * (y0 - y)) * (1 - std::exp(-2 * k * y)) / (1 - std::exp(-2 * k * y0));
        return g * ratio;
    }
};

// 3D: offset + sum_p sum_mn cos(k m x) cos(k n z) g(kappa_mn; y, y_p) A_p[m][n]
struct SlabCosine : Term {
    double k, offset, h_y;
    int M;
    std::vector<double> planes;
    std::vector<std::vector<double>> A;
    Green green;

    explicit SlabCosine(const Json& t)
        : k(t["k"].d()), offset(t.has("offset") ? t["offset"].d() : 0.0),
          h_y(t.has("h_y") ? t["h_y"].d() : 1e-4), M(int(t["M"].d())),
          planes(t["planes"].vec()), green(t["green"]) {
        for (auto& a : t["A"].arr) A.push_back(a.vec());
    }

    double series(const std::vector<double>& cx, const std::vector<double>& cz, double y) const {
        double out = 0;
        for (size_t ip = 0; ip < planes.size(); ++ip) {
            const double* a = A[ip].data();
            for (int m = 0; m <= M; ++m) {
                double row = 0;
                for (int n = 0; n <= M; ++n) {
                    double an = a[m * (M + 1) + n];
                    if (an == 0.0) continue;
                    row += cz[n] * green(k * std::sqrt(double(m * m + n * n)), y, planes[ip]) * an;
                }
                out += cx[m] * row;
            }
        }
        return out;
    }
    void tables(double u, std::vector<double>& c, std::vector<double>* s) const {
        c.resize(M + 1);
        if (s) s->resize(M + 1);
        for (int m = 0; m <= M; ++m) {
            c[m] = std::cos(k * m * u);
            if (s) (*s)[m] = -k * m * std::sin(k * m * u);
        }
    }
    double value(const Point& p) const override {
        std::vector<double> cx, cz;
        tables(p[0], cx, nullptr);
        tables(p[2], cz, nullptr);
        return series(cx, cz, p[1]) + offset;
    }
    Point grad(const Point& p) const override {
        std::vector<double> cx, cz, sx, sz;
        tables(p[0], cx, &sx);
        tables(p[2], cz, &sz);
        double gy = (series(cx, cz, p[1] + h_y) - series(cx, cz, p[1] - h_y)) / (2 * h_y);
        return {series(sx, cz, p[1]), gy, series(cx, sz, p[1])};
    }
};

// ---------------------------------------------------------------------------
// crossed wire planes and strip sheets between grounded plates
// ---------------------------------------------------------------------------

// The 1D Green's function between grounded plates at ylo and yhi,
// g = sinh(kappa A) sinh(kappa B) / (kappa sinh(kappa H)), A = y_< - ylo,
// B = yhi - y_>, in decaying exponentials (kappa -> 0 gives A B / H), with
// dg/dy (if dy), dg/dyp (if dp) and d2g/dy dyp (if both).
struct PlateGreen { double g = 0, gy = 0, gp = 0, gyp = 0; };

inline PlateGreen plate_green(double kappa, double y, double yp, double ylo, double yhi, bool dy, bool dp) {
    PlateGreen o;
    double H = yhi - ylo;
    bool above = y > yp;
    double A = above ? yp - ylo : y - ylo, B = above ? yhi - y : yhi - yp;
    if (kappa < 1e-12) {
        o.g = A * B / H;
        if (dy) o.gy = above ? -A / H : B / H;
        if (dp) o.gp = above ? B / H : -A / H;
        if (dy && dp) o.gyp = -1.0 / H;
        return o;
    }
    double k = kappa;
    double e1 = std::exp(-k * std::fabs(y - yp));
    double oA = -std::expm1(-2.0 * k * A), oB = -std::expm1(-2.0 * k * B), oH = -std::expm1(-2.0 * k * H);
    double pA = 2.0 - oA, pB = 2.0 - oB, den = 2.0 * oH;
    o.g = e1 * oA * oB / (k * den);
    if (dy) o.gy = (above ? -e1 * oA * pB : e1 * pA * oB) / den;
    if (dp) o.gp = (above ? e1 * pA * oB : -e1 * oA * pB) / den;
    if (dy && dp) o.gyp = -k * e1 * pA * pB / den;
    return o;
}

// Crossed periodic wire planes between grounded plates (firep.wires3d): per
// plane the de-trended row psi, its dipoles X, Y (with wall terms), and per
// Bloch mode (q, beta) the real and imaginary parts of e^{i(q xi' + beta t)} A
// for A in psi + R, X - i q r (psi + R) - r R_xi, Y + r R_p.  coeff is
// (ncols, nrhs) per plane in the column order psi, X, Y, Re a, Im a, Re x,
// Im x, Re y, Im y.  See firep_function.py for the formulas.
struct WireRows3D : Term {
    using C = std::complex<double>;
    struct Plane {
        double ca, sa, pitch, offset, y, r, k;
        std::array<double, 3> lo, hi;
        std::vector<double> mq, mb;      // modes: q, beta
        std::vector<double> coeff;       // (ncols, nrhs), row major
        std::vector<double> q;           // wall harmonics
        std::array<std::vector<double>, 4> m;  // (nq, 3) each, row major
    };
    double ylo, yhi, near_dy;
    int nterms, nterms_near;
    std::size_t nr;
    std::vector<Plane> planes;

    explicit WireRows3D(const Json& t)
        : ylo(t["ylo"].d()), yhi(t["yhi"].d()), near_dy(t["near_dy"].d()), nterms(int(t["nterms"].d())),
          nterms_near(int(t["nterms_near"].d())), nr(t.has("nrhs") ? std::size_t(t["nrhs"].d()) : 1) {
        for (auto& P : t["planes"].arr) {
            Plane pl;
            double a = P["angle"].d() * (PI / 180.0);
            pl.ca = std::cos(a); pl.sa = std::sin(a);
            pl.pitch = P["pitch"].d(); pl.offset = P["offset"].d();
            pl.y = P["y"].d(); pl.r = P["r"].d();
            pl.k = 2.0 * PI / pl.pitch;
            std::vector<double> lo = P["detrend"]["lo"].vec(), hi = P["detrend"]["hi"].vec();
            for (int j = 0; j < 3; ++j) { pl.lo[j] = lo.at(j); pl.hi[j] = hi.at(j); }
            std::vector<double> modes = P["modes"].flat();
            for (std::size_t i = 0; i + 1 < modes.size(); i += 2) { pl.mq.push_back(modes[i]); pl.mb.push_back(modes[i + 1]); }
            pl.coeff = P["coeff"].flat();
            if (pl.coeff.size() != (3 + 6 * pl.mq.size()) * nr) throw std::runtime_error("spec: bad wire_rows_3d coeff");
            if (P.has("wall")) {
                const Json& w = P["wall"];
                if (w.has("q")) pl.q = w["q"].vec();
                if (!pl.q.empty()) {
                    const char* names[4] = {"m1", "m2", "m3", "m4"};
                    for (int j = 0; j < 4; ++j) pl.m[j] = w[names[j]].flat();
                }
            }
            planes.push_back(std::move(pl));
        }
    }

    std::size_t nrhs() const override { return nr; }

    // psi, X, Y at plane coordinates xi (absolute) and y, and (with grad)
    // their xi and y derivatives
    void base(const Plane& P, double xi, double y, bool grad, double* val, double* gxi, double* gy) const {
        const double LN2 = std::log(2.0);
        double k = P.k, r = P.r, H = yhi - ylo;
        double dyk = k * (y - P.y);
        double s = dyk >= 0 ? 1.0 : -1.0;
        double a = std::fabs(dyk), v = k * (xi - P.offset);
        double em = std::exp(-a), cv = std::cos(v), sv = std::sin(v);
        double core = std::max(1.0 - 2.0 * em * cv + em * em, 1e-30);
        double psi = -0.5 * (a - LN2 + std::log(core));
        double px = -k * em * sv / core;
        double py = -0.5 * k * s * (1.0 - em * em) / core;
        double tau = (y - ylo) / H;
        double b[3] = {psi, -r * px, -r * py};
        for (int j = 0; j < 3; ++j) val[j] = b[j] - (P.lo[j] + (P.hi[j] - P.lo[j]) * tau);
        if (grad) {
            double er = em * cv, ei = em * sv;
            double dr = 1.0 - er, di = -ei;
            double d2r = dr * dr - di * di, d2i = 2.0 * dr * di;
            double den = core * core;
            double fr = (er * d2r + ei * d2i) / den, fi = (ei * d2r - er * d2i) / den;
            double pxx = -k * k * fr, pxy = s * k * k * fi, pyy = k * k * fr;
            gxi[0] = px; gxi[1] = -r * pxx; gxi[2] = -r * pxy;
            gy[0] = py; gy[1] = -r * pxy; gy[2] = -r * pyy;
            for (int j = 0; j < 3; ++j) gy[j] -= (P.hi[j] - P.lo[j]) / H;
        }
        for (std::size_t j = 0; j < P.q.size(); ++j) {
            double qk = P.q[j] * k, c = qk * H;
            double dn = -std::expm1(-2.0 * c);
            double a1 = qk * (yhi - y), a2 = qk * (y - ylo);
            double e1p = std::exp(a1 - c), e1m = std::exp(-a1 - c);
            double e2p = std::exp(a2 - c), e2m = std::exp(-a2 - c);
            double glo = (e1p - e1m) / dn, ghi = (e2p - e2m) / dn;
            double ph = qk * xi, ca = std::cos(ph), sa = std::sin(ph);
            double dglo = -qk * (e1p + e1m) / dn, dghi = qk * (e2p + e2m) / dn;
            for (int i = 0; i < 3; ++i) {
                double m1 = P.m[0][3 * j + i], m2 = P.m[1][3 * j + i], m3 = P.m[2][3 * j + i], m4 = P.m[3][3 * j + i];
                val[i] -= glo * ca * m1 + glo * sa * m2 + ghi * ca * m3 + ghi * sa * m4;
                if (grad) {
                    gxi[i] -= glo * -sa * qk * m1 + glo * ca * qk * m2 + ghi * -sa * qk * m3 + ghi * ca * qk * m4;
                    gy[i] -= dglo * ca * m1 + dglo * sa * m2 + dghi * ca * m3 + dghi * sa * m4;
                }
            }
        }
    }

    // one plane's contribution: val (nr) is added to; g (nr == 1) too
    void plane(const Plane& P, const Point& p, double* val, Point* g) const {
        double ca = P.ca, sa = P.sa, r = P.r;
        double xi = p[0] * ca - p[2] * sa, t = p[0] * sa + p[2] * ca;
        bool grad = g != nullptr;
        double bv[3], bxi[3] = {0, 0, 0}, by[3] = {0, 0, 0};
        base(P, xi, p[1], grad, bv, bxi, by);
        const double* cf = P.coeff.data();
        for (std::size_t c = 0; c < nr; ++c)
            for (int j = 0; j < 3; ++j) val[c] += bv[j] * cf[j * nr + c];
        double gxi = 0, gy = 0, gt = 0;
        if (grad)
            for (int j = 0; j < 3; ++j) { gxi += bxi[j] * cf[j * nr]; gy += by[j] * cf[j * nr]; }
        std::size_t M = P.mq.size();
        if (M) {
            double k = P.k, xr = xi - P.offset, y = p[1];
            int N = std::fabs(y - P.y) < near_dy ? nterms_near : nterms;
            std::size_t L = 2 * std::size_t(N) + 1;
            // per term n: k_n, e^{i k_n xi'} and the k_n -> |k_n| subtraction
            std::vector<double> kn(L);
            std::vector<C> E(L);
            std::vector<PlateGreen> G0(L);
            for (std::size_t l = 0; l < L; ++l) {
                kn[l] = k * double(long(l) - N);
                E[l] = C(std::cos(kn[l] * xr), std::sin(kn[l] * xr));
                G0[l] = plate_green(std::fabs(kn[l]), y, P.y, ylo, yhi, grad, true);
            }
            for (std::size_t m = 0; m < M; ++m) {
                double q = P.mq[m], beta = P.mb[m];
                C R, Rxi, Rp, Rxixi, Ry, Rxiy, Rpxi, Rpy;
                for (std::size_t l = 0; l < L; ++l) {
                    double u = kn[l] + q;
                    PlateGreen G = plate_green(std::sqrt(u * u + beta * beta), y, P.y, ylo, yhi, grad, true);
                    double Dg = G.g - G0[l].g, Dp = G.gp - G0[l].gp;
                    C e = E[l], ie(-e.imag() * kn[l], e.real() * kn[l]);
                    R += e * Dg; Rxi += ie * Dg; Rp += e * Dp;
                    if (grad) {
                        double Dy = G.gy - G0[l].gy, Dyp = G.gyp - G0[l].gyp;
                        Rxixi += e * (-(kn[l] * kn[l]) * Dg);
                        Ry += e * Dy; Rxiy += ie * Dy; Rpxi += ie * Dp; Rpy += e * Dyp;
                    }
                }
                R *= k; Rxi *= k; Rp *= k;
                const C iqr(0.0, q * r);
                C a = bv[0] + R;
                C A[3] = {a, bv[1] - iqr * a - r * Rxi, bv[2] + r * Rp};
                double ph = q * xr + beta * t;
                C e(std::cos(ph), std::sin(ph));
                for (int j = 0; j < 3; ++j) {
                    C cj = e * A[j];
                    const double* cr = cf + (3 + (2 * j) * M + m) * nr;
                    const double* ci = cf + (3 + (2 * j + 1) * M + m) * nr;
                    for (std::size_t c = 0; c < nr; ++c) val[c] += cj.real() * cr[c] + cj.imag() * ci[c];
                }
                if (grad) {
                    Rxixi *= k; Ry *= k; Rxiy *= k; Rpxi *= k; Rpy *= k;
                    C a_xi = bxi[0] + Rxi, a_y = by[0] + Ry;
                    C Axi[3] = {a_xi, bxi[1] - iqr * a_xi - r * Rxixi, bxi[2] + r * Rpxi};
                    C Ay[3] = {a_y, by[1] - iqr * a_y - r * Rxiy, by[2] + r * Rpy};
                    for (int j = 0; j < 3; ++j) {
                        double cr = cf[(3 + (2 * j) * M + m) * nr], ci = cf[(3 + (2 * j + 1) * M + m) * nr];
                        C dxi = e * (C(0.0, q) * A[j] + Axi[j]);
                        C dt = e * (C(0.0, beta) * A[j]);
                        C dy = e * Ay[j];
                        gxi += dxi.real() * cr + dxi.imag() * ci;
                        gt += dt.real() * cr + dt.imag() * ci;
                        gy += dy.real() * cr + dy.imag() * ci;
                    }
                }
            }
        }
        if (grad) {
            (*g)[0] += ca * gxi + sa * gt;
            (*g)[1] += gy;
            (*g)[2] += -sa * gxi + ca * gt;
        }
    }

    void values(const Point& p, double* out) const override {
        std::fill(out, out + nr, 0.0);
        for (auto& P : planes) plane(P, p, out, nullptr);
    }
    double value(const Point& p) const override {
        std::vector<double> v(nr);
        values(p, v.data());
        return v[0];
    }
    Point grad(const Point& p) const override {
        if (nr != 1) throw std::runtime_error("gradients need a single right-hand side");
        Point g{0, 0, 0};
        std::vector<double> v(1);
        for (auto& P : planes) plane(P, p, v.data(), &g);
        return g;
    }
};

// Planar source sheets between grounded plates (firep.strips):
// V = sum_s sum_m Re(c_sm e^{i(kx_m x + kz_m z)}) g(|k_m|; y, y_s).  Modes are
// sorted by |k|; at a point d from a sheet the modes with |k| d > cut
// (below double precision) are skipped.
struct Sheets : Term {
    struct Sheet { double y; std::vector<double> re, im; };
    double ylo, yhi, cut;
    std::vector<double> kx, kz, kappa;
    std::vector<Sheet> sheets;

    explicit Sheets(const Json& t)
        : ylo(t["ylo"].d()), yhi(t["yhi"].d()), cut(t.has("cut") ? t["cut"].d() : 36.0), kx(t["kx"].vec()) {
        kz = t.has("kz") ? t["kz"].vec() : std::vector<double>(kx.size(), 0.0);
        for (std::size_t m = 0; m < kx.size(); ++m) {
            kappa.push_back(std::hypot(kx[m], kz[m]));
            if (m && kappa[m] < kappa[m - 1]) throw std::runtime_error("spec: sheet modes must be sorted by |k|");
        }
        for (auto& s : t["sheets"].arr) sheets.push_back({s["y"].d(), s["re"].vec(), s["im"].vec()});
    }

    double eval(const Point& p, Point* g) const {
        double x = p[0], y = p[1], z = p[2];
        double v = 0, gx = 0, gy = 0, gz = 0;
        for (auto& S : sheets) {
            double d = std::fabs(y - S.y);
            std::size_t n = d <= 0 ? kappa.size()
                                   : std::size_t(std::upper_bound(kappa.begin(), kappa.end(), cut / d) - kappa.begin());
            for (std::size_t m = 0; m < n; ++m) {
                double ph = x * kx[m] + z * kz[m];
                double cp = std::cos(ph), sp = std::sin(ph);
                PlateGreen G = plate_green(kappa[m], y, S.y, ylo, yhi, g != nullptr, false);
                double w = S.re[m] * cp - S.im[m] * sp;
                v += w * G.g;
                if (g) {
                    double wd = -(S.re[m] * sp + S.im[m] * cp) * G.g;
                    gx += wd * kx[m];
                    gz += wd * kz[m];
                    gy += w * G.gy;
                }
            }
        }
        if (g) *g = {gx, gy, gz};
        return v;
    }
    double value(const Point& p) const override { return eval(p, nullptr); }
    Point grad(const Point& p) const override { Point g; eval(p, &g); return g; }
};

// A sum of terms.  A potential with nrhs > 1 holds several (the wires of a
// Bloch supercell) sharing one basis: values() gives all, value(p, col) one.
class Potential {
  public:
    int dim = 2;
    std::size_t nrhs = 1;
    std::vector<std::shared_ptr<Term>> terms;

    Potential() = default;
    explicit Potential(const Json& s) : dim(int(s["dim"].d())), nrhs(s.has("nrhs") ? std::size_t(s["nrhs"].d()) : 1) {
        for (auto& t : s["terms"].arr) {
            const std::string& ty = t["type"].str;
            if (ty == "linear_y") terms.push_back(std::make_shared<LinearY>(t));
            else if (ty == "wire_rows") terms.push_back(std::make_shared<WireRows>(t));
            else if (ty == "siren") terms.push_back(std::make_shared<Siren>(t));
            else if (ty == "slab_cosine") terms.push_back(std::make_shared<SlabCosine>(t));
            else if (ty == "wire_rows_3d") terms.push_back(std::make_shared<WireRows3D>(t));
            else if (ty == "sheets") terms.push_back(std::make_shared<Sheets>(t));
            else throw std::runtime_error("spec: unknown term " + ty);
        }
    }
    // all nrhs potentials at p
    std::vector<double> values(const Point& p) const {
        Point q = in_dim(p);
        std::vector<double> v(nrhs, 0.0), tmp;
        for (auto& t : terms) {
            if (t->nrhs() == 1) {
                double a = t->value(q);
                for (auto& x : v) x += a;
            } else {
                tmp.assign(t->nrhs(), 0.0);
                t->values(q, tmp.data());
                for (std::size_t i = 0; i < nrhs && i < tmp.size(); ++i) v[i] += tmp[i];
            }
        }
        return v;
    }
    // potential `col` (the only one, if nrhs == 1)
    double value(const Point& p, std::size_t col = 0) const {
        if (nrhs != 1) return values(p).at(col);
        Point q = in_dim(p);
        double v = 0;
        for (auto& t : terms) v += t->value(q);
        return v;
    }
    Point grad(const Point& p) const {
        Point q = in_dim(p);
        Point g{0, 0, 0};
        for (auto& t : terms) {
            Point h = t->grad(q);
            for (int i = 0; i < 3; ++i) g[i] += h[i];
        }
        if (dim == 2) g[2] = 0.0;
        return g;
    }
    // E = -grad V
    Point field(const Point& p) const {
        Point g = grad(p);
        return {-g[0], -g[1], -g[2]};
    }

  private:
    Point in_dim(const Point& p) const { return dim == 2 ? Point{p[0], p[1], 0.0} : p; }
};

// ---------------------------------------------------------------------------
// drift velocity: speed in mm/us for a field magnitude in V/mm
// ---------------------------------------------------------------------------

struct Velocity {
    std::string model;
    double temperature = 87.3, mobility = 320.0;
    std::vector<double> te, tv;  // table: field (V/mm), speed (mm/us)
    Velocity() = default;
    explicit Velocity(const Json& v) : model(v["model"].str) {
        if (v.has("temperature")) temperature = v["temperature"].d();
        if (v.has("mobility")) mobility = v["mobility"].d();
        if (model == "table") { te = v["e"].vec(); tv = v["v"].vec(); }
    }
    double speed(double e_v_per_mm) const {
        if (model == "table") {
            // piecewise linear; linear through the origin below the table and
            // extrapolated from its last segment above
            double e = e_v_per_mm;
            std::size_t n = te.size();
            if (e < te[0]) return tv[0] * e / te[0];
            if (e > te[n - 1]) return tv[n - 1] + (e - te[n - 1]) * (tv[n - 1] - tv[n - 2]) / (te[n - 1] - te[n - 2]);
            std::size_t j = std::upper_bound(te.begin(), te.end(), e) - te.begin() - 1;
            if (j >= n - 1 || te[j] == e) return tv[j];
            double slope = (tv[j + 1] - tv[j]) / (te[j + 1] - te[j]);
            return slope * (e - te[j]) + tv[j];
        }
        double e = e_v_per_mm * 0.01;  // kV/cm
        if (model == "walkowiak") {
            const double T0 = 90.371, P1 = -0.01481, P2 = -0.0075, P3 = 0.141, P4 = 12.4, P5 = 1.627, P6 = 0.317;
            if (e <= 1e-9) return 0.0;
            double dt = temperature - T0;
            double body = P3 * e * std::log1p(P4 / e) + P5 * std::pow(e, P6);
            return std::max((P1 * dt + 1.0) * body + P2 * dt, 0.0);
        }
        if (model == "constant") return mobility * 1e3 * e * 10.0 / 1e6;
        if (model == "bnl") {
            const double a0 = 551.6, a1 = 7158.3, a2 = 4440.43, a3 = 4.29, a4 = 43.63, a5 = 0.2053;
            double trel = temperature / 89.0;
            double mu = (a0 + a1 * e + a2 * std::pow(e, 1.5) + a3 * std::pow(e, 2.5)) /
                        ((1 + (a1 / a0) * e + a4 * e * e + a5 * e * e * e) * std::pow(trel, 1.5));
            return mu * (e * 1000.0) * 1e-5;
        }
        throw std::runtime_error("unknown drift velocity model " + model);
    }
};

// ---------------------------------------------------------------------------
// absorbers
// ---------------------------------------------------------------------------
//
// Each kind gives gap(p), the distance to the nearest absorbing surface (it
// sets the step), and land(p, nw, eps) for a step from p to nw: the fraction
// of the step at which it stopped, the label of what stopped it ("" if
// nothing) and the index of the sensor it landed on (none if not a sensor).
// A label names a conductor (an electrode, or a face) except "board": an
// insulator, where the electron's charge stays and keeps inducing.

using Offset = std::array<int, 2>;  // {o} for a row of sensors (second unused), {i, j} for pads

inline bool is_insulator(const std::string& label) { return label == "board"; }

struct Landing {
    double f = 1.0;
    std::string label;
    std::optional<Offset> index;
};

struct Absorber {
    double min_step = 0.0;
    virtual ~Absorber() = default;
    virtual double gap(const Point& p) const = 0;
    virtual Landing land(const Point& p, const Point& nw, double eps) const = 0;
};

inline double pad_sdf(const std::string& kind, double half, double rad, double x, double z) {
    if (kind == "rounded_square") {
        double qx = std::fabs(x) - (half - rad), qz = std::fabs(z) - (half - rad);
        return std::hypot(std::max(qx, 0.0), std::max(qz, 0.0)) + std::min(std::max(qx, qz), 0.0) - rad;
    }
    if (kind == "disk") return std::hypot(x, z) - half;
    if (kind == "annulus") {
        double r = std::hypot(x, z);
        return std::max(r - half, rad - r);
    }
    throw std::runtime_error("pad kind " + kind + " not supported");
}

// u mod L (the sign of L, as NumPy's mod)
inline double fmod_pos(double u, double L) {
    double w = std::fmod(u, L);
    if (w != 0 && ((w < 0) != (L < 0))) w += L;
    return w;
}

inline double wrap_centred(double u, double L) { return fmod_pos(u + 0.5 * L, L) - 0.5 * L; }

// 2D: round conductors, periodic in x with `period`
struct Wires : Absorber {
    double period;
    std::vector<double> x, y, r;
    std::vector<std::string> names;
    explicit Wires(const Json& a) : period(a["period"].d()), x(a["x"].vec()), y(a["y"].vec()), r(a["r"].vec()) {
        for (auto& n : a["electrode"].arr) names.push_back(n.str);
    }
    double dist(const Point& p, std::size_t i) const {
        double dx = p[0] - x[i];
        dx -= period * std::nearbyint(dx / period);
        return std::hypot(dx, p[1] - y[i]) - r[i];
    }
    double gap(const Point& p) const override {
        double best = HUGE_VAL;
        for (std::size_t i = 0; i < x.size(); ++i) best = std::min(best, dist(p, i));
        return best;
    }
    Landing land(const Point&, const Point& nw, double eps) const override {
        Landing L;
        double best = HUGE_VAL;
        std::size_t ib = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            double d = dist(nw, i);
            if (d < best) { best = d; ib = i; }
        }
        if (best <= eps) {
            L.label = names.at(ib);
            L.index = Offset{int(std::nearbyint((nw[0] - x[ib]) / period)), 0};
        }
        return L;
    }
};

// Planes of round wires, 2D or 3D; wire j of a plane sits at
// xi = x cos a - z sin a = offset + j pitch
struct Rows : Absorber {
    struct Plane { std::string name; double ca, sa, pitch, offset, y, r; };
    std::vector<Plane> planes;
    explicit Rows(const Json& a) {
        for (auto& P : a["planes"].arr) {
            double ang = P["angle"].d() * (PI / 180.0);
            planes.push_back({P["name"].str, std::cos(ang), std::sin(ang), P["pitch"].d(), P["offset"].d(),
                              P["y"].d(), P["r"].d()});
        }
    }
    static double xi(const Plane& P, const Point& p) { return p[0] * P.ca - p[2] * P.sa - P.offset; }
    static double dist(const Plane& P, const Point& p) {
        double u = xi(P, p);
        u -= P.pitch * std::nearbyint(u / P.pitch);
        return std::hypot(u, p[1] - P.y) - P.r;
    }
    double gap(const Point& p) const override {
        double best = HUGE_VAL;
        for (auto& P : planes) best = std::min(best, dist(P, p));
        return best;
    }
    Landing land(const Point&, const Point& nw, double eps) const override {
        Landing L;
        double best = HUGE_VAL;
        std::size_t ib = 0;
        for (std::size_t i = 0; i < planes.size(); ++i) {
            double d = dist(planes[i], nw);
            if (d < best) { best = d; ib = i; }
        }
        if (best <= eps) {
            const Plane& P = planes[ib];
            L.label = P.name;
            L.index = Offset{int(std::nearbyint(xi(P, nw) / P.pitch)), 0};
        }
        return L;
    }
};

// 3D: flat pads filling y_floor <= y <= y_top on a square lattice of pitch;
// a path lands on reaching a pad's top face; pad (i, j) is at (i pitch, j pitch)
struct Pads : Absorber {
    double pitch, half, rad, y_top;
    std::string kind, name;
    Pads(const Json& a, const std::string& first)
        : pitch(a["pitch"].d()), half(a["shape"]["half"].d()),
          rad(a["shape"].has("radius") ? a["shape"]["radius"].d() : 0.0), y_top(a["y_top"].d()),
          kind(a["shape"]["kind"].str), name(a.has("electrode") ? a["electrode"].str : first) {}
    double sdf(const Point& p) const { return pad_sdf(kind, half, rad, wrap_centred(p[0], pitch), wrap_centred(p[2], pitch)); }
    double gap(const Point& p) const override {
        double sd = sdf(p), above = std::max(p[1] - y_top, 0.0);
        return sd <= 0 ? above : std::hypot(sd, above);
    }
    bool on_pad(const Point& p) const { return sdf(p) < 0 && p[1] <= y_top; }
    Landing land(const Point& p, const Point& nw, double) const override {
        Landing L;
        if (!on_pad(nw)) return L;
        L.f = std::clamp((p[1] - y_top) / std::max(p[1] - nw[1], 1e-12), 0.0, 1.0);
        double cx = p[0] + L.f * (nw[0] - p[0]), cz = p[2] + L.f * (nw[2] - p[2]);
        L.label = name;
        L.index = Offset{int(std::nearbyint(cx / pitch)), int(std::nearbyint(cz / pitch))};
        return L;
    }
};

// Openings of a perforated layer or board.  holes: radius R on a triangular
// lattice, rows along z spaced D in x, A apart along a row, odd rows shifted
// by A/2; slots: one per row, of `width` (2D); chords: the cut of the holes at
// one z, half-width half[parity] per row (0: closed); none.
struct Openings {
    std::string kind = "none";
    double D = 1, A = 1, R = 0, width = 0, half0 = 0, half1 = 0;
    Openings() = default;
    explicit Openings(const Json& o) : kind(o["kind"].str) {
        if (kind == "none") return;
        D = o["D"].d();
        if (kind == "slots") width = o["width"].d();
        else if (kind == "holes") { A = o["A"].d(); R = o["R"].d(); }
        else if (kind == "chords") { half0 = o["half"][0].d(); half1 = o["half"][1].d(); }
        else throw std::runtime_error("opening kind " + kind + " not supported");
    }
    // signed distance, negative inside an opening
    double sdf(double x, double z) const {
        if (kind == "none") return HUGE_VAL;
        if (kind == "slots") return std::fabs(x - D * std::nearbyint(x / D)) - 0.5 * width;
        double k0 = std::nearbyint(x / D), best = HUGE_VAL;
        for (int dk = -1; dk <= 1; ++dk) {
            double k = k0 + dk, par = fmod_pos(k, 2.0);
            if (kind == "holes") {
                double j = std::nearbyint(z / A - 0.5 * par);
                best = std::min(best, std::hypot(x - k * D, z - (j + 0.5 * par) * A));
            } else {
                double half = par == 0 ? half0 : half1;
                best = std::min(best, half > 0 ? std::fabs(x - k * D) - half : HUGE_VAL);
            }
        }
        return kind == "holes" ? best - R : best;
    }
};

// Thin copper layers at heights y (strips, or solid), perforated by openings,
// and insulating boards [y0, y1] that an electron crosses only through an
// opening.  Strip j of a layer is centred at xi = offset + j pitch.
struct Layers : Absorber {
    struct Layer { std::string name; double y; bool strips; double pitch, width, offset, ca, sa; };
    std::vector<Layer> layers;
    Openings openings;
    std::vector<std::array<double, 2>> boards;
    double land_tol, reach;

    explicit Layers(const Json& a)
        : land_tol(a.has("land_tol") ? a["land_tol"].d() : 0.005), reach(a.has("reach") ? a["reach"].d() : 5.0) {
        min_step = a.has("min_step") ? a["min_step"].d() : 0.002;
        if (a.has("openings")) openings = Openings(a["openings"]);
        if (a.has("boards"))
            for (auto& b : a["boards"].arr) boards.push_back({b[0].d(), b[1].d()});
        for (auto& L : a["layers"].arr) {
            Layer l{L["name"].str, L["y"].d(), L.has("strips"), 0, 0, 0, 1, 0};
            if (l.strips) {
                const Json& s = L["strips"];
                double ang = (s.has("angle") ? s["angle"].d() : 0.0) * (PI / 180.0);
                l.pitch = s["pitch"].d(); l.width = s["width"].d(); l.offset = s["offset"].d();
                l.ca = std::cos(ang); l.sa = std::sin(ang);
            }
            layers.push_back(l);
        }
    }
    static double xi(const Layer& L, double x, double z) { return x * L.ca - z * L.sa; }
    double copper_sdf(const Layer& L, double x, double z) const {
        double cu = -openings.sdf(x, z);
        if (!L.strips) return cu;
        double d = wrap_centred(xi(L, x, z) - L.offset, L.pitch);
        return std::max(std::fabs(d) - 0.5 * L.width, cu);
    }
    double gap(const Point& p) const override {
        double x = p[0], y = p[1], z = p[2], gap = HUGE_VAL;
        for (auto& L : layers) {
            double dy = y - L.y, sd = std::max(copper_sdf(L, x, z), 0.0);
            gap = std::min(gap, std::fabs(dy) < reach ? std::hypot(dy, sd) : std::fabs(dy));
        }
        if (!boards.empty()) {
            double o = std::fabs(openings.sdf(x, z));
            for (auto& b : boards)
                if (y > b[0] - 0.25 && y < b[1] + 0.25) gap = std::min(gap, o);
        }
        return gap;
    }
    Landing land(const Point& p, const Point& nw, double) const override {
        Landing out;
        double x0 = p[0], y0 = p[1], z0 = p[2], x1 = nw[0], y1 = nw[1], z1 = nw[2];
        for (auto& L : layers) {
            double yl = L.y;
            bool cross = (y0 - yl) * (y1 - yl) <= 0;
            double den = y1 != y0 ? y1 - y0 : 1.0;
            double fc = cross ? std::clamp((yl - y0) / den, 0.0, 1.0) : 1.0;
            double xc = x0 + fc * (x1 - x0), zc = z0 + fc * (z1 - z0);
            bool close = !cross && std::fabs(y1 - yl) < land_tol;
            if (close) { xc = x1; zc = z1; }
            if ((cross || close) && copper_sdf(L, xc, zc) < 0) {
                out.label = L.name;
                out.f = cross ? fc : 1.0;
                if (L.strips) out.index = Offset{int(std::nearbyint((xi(L, xc, zc) - L.offset) / L.pitch)), 0};
                return out;
            }
        }
        for (auto& b : boards) {
            if (y1 > b[0] && y1 < b[1]) {
                if (openings.sdf(x1, z1) >= 0) out.label = "board";
                break;
            }
        }
        return out;
    }
};

inline std::unique_ptr<Absorber> make_absorber(const Json& a, const std::string& first_electrode) {
    const std::string& kind = a["kind"].str;
    if (kind == "wires") return std::make_unique<Wires>(a);
    if (kind == "rows") return std::make_unique<Rows>(a);
    if (kind == "pads") return std::make_unique<Pads>(a, first_electrode);
    if (kind == "layers") return std::make_unique<Layers>(a);
    throw std::runtime_error("spec: unknown absorber kind " + kind);
}

// ---------------------------------------------------------------------------
// the field response
// ---------------------------------------------------------------------------

struct Path {
    std::vector<double> t;         // us
    std::vector<Point> p;          // mm
    std::string landed;            // what stopped it ("stalled" if nothing; "" if unknown)
    std::optional<Offset> index;   // the sensor it landed on
};

struct DriftOptions {
    double tick = -1, max_time = -1, land_eps = -1;
    int substeps = -1;
    long max_steps = 200000;
};

// The functional field response of one response block of a spec.  A spec
// holds one block ("response") or several ("responses", e.g. the phase slices
// of a model, each with a weight); `which` picks one by index or name.
class FieldResponse {
  public:
    std::map<std::string, Potential> potentials;
    bool has_response = false;
    int dim = 2;
    std::vector<std::string> names;  // of the response blocks
    std::string name;
    double weight = 1.0;

    static FieldResponse from_json(const std::string& text, std::size_t which = 0) {
        return FieldResponse(Json::parse(text), which);
    }
    static FieldResponse from_json(const std::string& text, const std::string& which) {
        return FieldResponse(Json::parse(text), which);
    }

    explicit FieldResponse(const Json& spec, std::size_t which = 0) { init(spec, &which, nullptr); }
    FieldResponse(const Json& spec, const std::string& which) { init(spec, nullptr, &which); }

    const Potential& potential(const std::string& name) const { return potentials.at(name); }
    const std::string& drift_name() const { return drift_; }
    double y_start() const { return y_start_; }
    double tick() const { return tick_; }
    const std::vector<Offset>& offsets(const std::string& name) const { return electrodes_.at(name).offsets; }

    // -- fields ----------------------------------------------------------------

    Point wrapped(const Point& p) const {
        Point q = p;
        if (!wrap_) return q;
        if (dim == 2) {
            q[0] = wrap_xlo_ + fmod_pos(p[0] - wrap_xlo_, wrap_width_);
        } else {
            q[0] = wrap_centred(p[0], wrap_width_);
            q[2] = wrap_centred(p[2], wrap_width_);
        }
        return q;
    }

    // electron velocity, mm/us: along -E = +grad V
    Point velocity(const Point& p) const {
        Point g = potentials.at(drift_).grad(wrapped(p));
        double mag = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        if (!(mag > 0)) return {0, 0, 0};
        double sp = vel_.speed(mag);
        return {sp * (g[0] / mag), sp * (g[1] / mag), sp * (g[2] / mag)};
    }

    // phi of electrode `name`'s sensor `off`
    double weighting(const std::string& name, const Point& p, const Offset& off) const {
        const Electrode& e = electrodes_.at(name);
        const Potential& V = potentials.at(e.weighting);
        if (e.images) return V.value(p, std::size_t(fmod_int(off[0], e.images)));  // a Bloch supercell column
        return V.value(shifted(e, p, off));
    }

    // phi of several sensors along points ps: [offset][point]
    std::vector<std::vector<double>> weightings(const std::string& name, const std::vector<Point>& ps,
                                                const std::vector<Offset>& offs) const {
        const Electrode& e = electrodes_.at(name);
        std::vector<std::vector<double>> out(offs.size(), std::vector<double>(ps.size()));
        if (e.images) {
            const Potential& V = potentials.at(e.weighting);
            for (std::size_t i = 0; i < ps.size(); ++i) {
                std::vector<double> all = V.values(ps[i]);
                for (std::size_t io = 0; io < offs.size(); ++io) out[io][i] = all.at(fmod_int(offs[io][0], e.images));
            }
            return out;
        }
        for (std::size_t io = 0; io < offs.size(); ++io)
            for (std::size_t i = 0; i < ps.size(); ++i) out[io][i] = weighting(name, ps[i], offs[io]);
        return out;
    }

    // phi where a path stopped, exactly: 1 on the sensor (or one sharing its
    // potential), 0 on any other conductor; none if it did not stop on a
    // conductor (stalled, or on an insulator)
    std::optional<double> landed_value(const std::string& name, const Offset& off, const std::string& landed,
                                       const std::optional<Offset>& index) const {
        if (landed.empty() || landed == "stalled" || is_insulator(landed)) return std::nullopt;
        if (landed != name || !index) return 0.0;
        const Electrode& e = electrodes_.at(name);
        if (e.paired) return *index == off ? 1.0 : 0.0;
        int d = (*index)[0] - off[0];
        return (e.period ? d % e.period == 0 : d == 0) ? 1.0 : 0.0;
    }

    // distance to the nearest absorber
    double gap(const Point& p) const { return absorber_->gap(p); }
    const Absorber& absorber() const { return *absorber_; }

    // -- flow: a reference stepper ------------------------------------------------

    // Midpoint (RK2) steps, each capped at tick/substeps and at the time to
    // cross 0.3 of the distance to the nearest absorber (and at least the
    // absorber's min_step).
    Path drift(const Point& p0, DriftOptions o = {}) const {
        double tick = o.tick > 0 ? o.tick : tick_;
        double max_time = o.max_time > 0 ? o.max_time : max_time_;
        int substeps = o.substeps > 0 ? o.substeps : substeps_;
        double land_eps = o.land_eps > 0 ? o.land_eps : land_eps_;
        double dt_cap = tick / std::max(1, substeps);
        const Absorber& ab = *absorber_;
        Path path;
        Point p = p0;
        if (dim == 2) p[2] = 0.0;
        double t = 0;
        path.t.push_back(t);
        path.p.push_back(p);
        for (long step = 0; step < o.max_steps && t < max_time; ++step) {
            Point v1 = velocity(p);
            double speed = std::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
            double g = ab.gap(p);
            double dt = speed > 0 ? 0.3 * std::max(g, 1e-6) / speed : dt_cap;
            double dmin = speed > 0 ? ab.min_step / speed : 0.0;
            dt = std::max(std::max(std::min(dt, dt_cap), dmin), 1e-9);
            Point mid{p[0] + 0.5 * dt * v1[0], p[1] + 0.5 * dt * v1[1], p[2] + 0.5 * dt * v1[2]};
            Point v2 = velocity(mid);
            Point nw{p[0] + dt * v2[0], p[1] + dt * v2[1], p[2] + dt * v2[2]};
            Landing L = ab.land(p, nw, land_eps);
            for (int i = 0; i < 3; ++i) nw[i] = p[i] + L.f * (nw[i] - p[i]);
            double tn = t + L.f * dt;
            std::string stop = L.label;
            if (stop.empty() && nw[1] <= ylo_) stop = "ylo";
            if (stop.empty() && nw[1] >= yhi_) stop = "yhi";
            p = nw;
            t = tn;
            path.t.push_back(t);
            path.p.push_back(p);
            if (!stop.empty()) {
                path.landed = stop;
                if (!L.label.empty()) path.index = L.index;
                return path;
            }
        }
        path.landed = "stalled";
        return path;
    }

    // -- Ramo, charge form -----------------------------------------------------------

    // Current (e/us) per tick on each sensor in `offs`, from any path.  Q = phi
    // is interpolated at the tick edges 0, tick, 2 tick, ... (held after the
    // end) and differenced; tick n covers [n tick, (n+1) tick).  If the path
    // says where it stopped (landed, index), its last Q is exact: 1 on the
    // sensor it landed on, 0 on every other conductor.  nticks <= 0 covers
    // the path.
    std::vector<std::vector<double>> ramo(const Path& path, const std::string& name,
                                          std::vector<Offset> offs = {}, double tick = -1,
                                          long nticks = -1) const {
        if (tick <= 0) tick = tick_;
        if (offs.empty()) offs = offsets(name);
        long nt = nticks > 0 ? nticks : long(std::ceil(path.t.back() / tick - 1e-12));
        std::vector<std::vector<double>> out(offs.size(), std::vector<double>(nt));
        std::vector<std::vector<double>> Qs = weightings(name, path.p, offs);
        for (std::size_t io = 0; io < offs.size(); ++io) {
            std::vector<double>& Q = Qs[io];
            std::optional<double> end = landed_value(name, offs[io], path.landed, path.index);
            if (end) Q.back() = *end;
            double prev = interp(path.t, Q, 0.0);
            for (long n = 0; n < nt; ++n) {
                double next = interp(path.t, Q, (n + 1) * tick);
                out[io][n] = (next - prev) / tick;
                prev = next;
            }
        }
        return out;
    }

    std::vector<std::vector<double>> response(const Point& p0, const std::string& name,
                                              std::vector<Offset> offs = {}, DriftOptions o = {}) const {
        return ramo(drift(p0, o), name, offs, o.tick);
    }

  private:
    struct Electrode {
        std::string weighting;
        double pitch = 0;
        std::vector<Offset> offsets;
        bool paired = false;          // offsets are pairs (pads)
        bool translate = false;       // map: sensor o is sensor 0 moved by o * step
        double step0 = 0, step1 = 0;
        int images = 0;               // map: columns of a Bloch supercell
        int period = 0;               // sensors this far apart share a potential
    };

    static long fmod_int(long a, long n) { return ((a % n) + n) % n; }

    // like np.interp(x, t, q) with q held outside t
    static double interp(const std::vector<double>& t, const std::vector<double>& q, double x) {
        if (x < t.front()) return q.front();
        if (x >= t.back()) return q.back();
        std::size_t j = std::upper_bound(t.begin(), t.end(), x) - t.begin() - 1;
        if (t[j] == x) return q[j];
        double slope = (q[j + 1] - q[j]) / (t[j + 1] - t[j]);
        return slope * (x - t[j]) + q[j];
    }

    // points moved so that sensor `off` sits where sensor 0 does
    Point shifted(const Electrode& e, const Point& p, const Offset& off) const {
        Point q = p;
        if (e.translate) {
            q[0] -= off[0] * e.step0;
            if (dim == 3) q[2] -= off[0] * e.step1;
        } else if (dim == 2) {
            q[0] -= off[0] * e.pitch;
        } else {
            q[0] -= off[0] * e.pitch;
            q[2] -= off[1] * e.pitch;
        }
        return q;
    }

    void init(const Json& spec, const std::size_t* which_index, const std::string* which_name) {
        if (!spec.has("format") || spec["format"].str != "firep-function")
            throw std::runtime_error("not a firep-function spec");
        if (spec.has("version") && spec["version"].d() > VERSION)
            throw std::runtime_error("spec version is newer than this runtime");
        for (auto& kv : spec["potentials"].obj) potentials.emplace(kv.first, Potential(kv.second));
        std::vector<const Json*> blocks;
        if (spec.has("responses")) {
            for (auto& b : spec["responses"].arr) {
                blocks.push_back(&b);
                names.push_back(b["name"].str);
            }
        } else if (spec.has("response")) {
            const Json& r = spec["response"];
            blocks.push_back(&r);
            names.push_back(r.has("name") ? r["name"].str : "response");
        }
        if (blocks.empty()) return;
        std::size_t w = 0;
        if (which_name) {
            auto it = std::find(names.begin(), names.end(), *which_name);
            if (it == names.end()) throw std::runtime_error("spec: no response named " + *which_name);
            w = std::size_t(it - names.begin());
        } else if (which_index) {
            w = *which_index;
        }
        if (w >= blocks.size()) throw std::runtime_error("spec: no response block " + std::to_string(w));
        const Json& r = *blocks[w];
        has_response = true;
        name = names[w];
        weight = r.has("weight") ? r["weight"].d() : 1.0;
        dim = int(r["dim"].d());
        vel_ = Velocity(r["velocity"]);
        drift_ = r["drift"].str;
        ylo_ = r["faces"]["ylo"].d();
        yhi_ = r["faces"]["yhi"].d();
        if (r.has("wrap")) {
            wrap_ = true;
            wrap_width_ = r["wrap"]["width"].d();
            if (dim == 2) wrap_xlo_ = r["wrap"]["xlo"].d();
        }
        const Json& els = r["electrodes"];
        absorber_ = make_absorber(r["absorbers"], els.size() ? els[0]["name"].str : std::string());
        for (auto& e : els.arr) {
            Electrode el;
            el.weighting = e["weighting"].str;
            el.pitch = e.has("pitch") ? e["pitch"].d() : 0.0;
            for (auto& o : e["offsets"].arr) {
                if (o.kind == Json::Array) { el.offsets.push_back({int(o[0].num), int(o[1].num)}); el.paired = true; }
                else el.offsets.push_back({int(o.num), 0});
            }
            if (e.has("map")) {
                const Json& m = e["map"];
                if (m["kind"].str == "translate") {
                    el.translate = true;
                    el.step0 = m["step"][0].d();
                    if (dim == 3) el.step1 = m["step"][1].d();
                } else if (m["kind"].str == "columns") {
                    el.images = int(m["images"].d());
                } else {
                    throw std::runtime_error("spec: unknown electrode map " + m["kind"].str);
                }
            }
            el.period = e.has("period") ? int(e["period"].d()) : el.images;
            electrodes_[e["name"].str] = el;
        }
        if (r.has("defaults")) {
            const Json& d = r["defaults"];
            if (d.has("y_start")) y_start_ = d["y_start"].d();
            if (d.has("tick")) tick_ = d["tick"].d();
            if (d.has("max_time")) max_time_ = d["max_time"].d();
            if (d.has("substeps")) substeps_ = int(d["substeps"].d());
            if (d.has("land_eps")) land_eps_ = d["land_eps"].d();
        }
        if (y_start_ != y_start_) y_start_ = yhi_ - 1e-6;
    }

    Velocity vel_;
    std::string drift_;
    double ylo_ = 0, yhi_ = 0, wrap_xlo_ = 0, wrap_width_ = 0;
    bool wrap_ = false;
    std::shared_ptr<const Absorber> absorber_;
    std::map<std::string, Electrode> electrodes_;
    double y_start_ = std::nan(""), tick_ = 0.1, max_time_ = 200.0, land_eps_ = 1e-3;
    int substeps_ = 4;
};

}  // namespace firep_function

#endif
