// All crossings of two geodesics of WGS84 in 128-bit arithmetic, numbered as in Theorem 24 of
// docs/derivation.md (Theorem 2 of paper/two_geodesics.tex).
//
// Let A be the steeper geodesic. The positions with equal latitudes are
//
//   sigma_A = n pi + rho(t),   sigma_B = t - n pi,   C_A sin(rho) = C_B sin(t),
//
// and L(t) = lambda_B(t) - lambda_A(rho(t)) increases with t. Each solution of
// L(t) = 2 pi k + n (P_A + P_B) - lambda_0 is one crossing, for all integers n and k. The program solves
// these equations one after the other. It shares no code and no formula of a solution with dromic, and
// it does not need GeographicLib. independent_check.py compares both.
//
//   independent_check within N    reads lat1 lon1 azi1 lat2 lon2 azi2, the ranges of s1 and s2, and the
//                                 largest |s1| + |s2|
//   independent_check segments N  reads the coordinates of four points, and how far beyond the ends of
//                                 the segments crossings are reported
//
// Input and output are 64-bit numbers. For each of the N problems the output has the number of
// crossings, the lengths of both segments, and a number that is not 0 if a segment has no length or is
// not the only shortest path. Then s1, s2, the sine of the angle, and the position of each crossing
// follow.
//
//   g++ -O3 -march=native independent_check.cpp -lquadmath -o independent_check
#include <quadmath.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Q = __float128;

static const Q PI = M_PIq, DEG = M_PIq / 180;
static const Q A = 6378137, F = 1 / 298.257223563Q, E2 = F * (2 - F);
// Nodes and terms of the Fourier series. Their coefficients decrease by more than 1000 for each term.
static const int N = 32, M = 14;
static Q cosines[N][M + 1], squares[N];

static void prepare() {
  for (int j = 0; j < N; ++j) {
    Q x = PI * (2 * j + 1) / (2 * N);
    squares[j] = sinq(x) * sinq(x);
    for (int l = 0; l <= M; ++l) cosines[j][l] = cosq(2 * l * x);
  }
}

// The nearest multiple of 2 pi is removed
static Q small_angle(Q x) { return x - 2 * PI * rintq(x / (2 * PI)); }

// Sine and cosine of an angle in degrees. Multiples of 90 degrees are exact.
static void sincosdeg(Q x, Q &s, Q &c) {
  Q r = fmodq(x, 360), q = rintq(r / 90);
  r = (r - 90 * q) * DEG;
  Q sr = sinq(r), cr = cosq(r);
  switch (((int)q % 4 + 4) % 4) {
    case 0: s = sr, c = cr; break;
    case 1: s = cr, c = -sr; break;
    case 2: s = -sr, c = -cr; break;
    default: s = -cr, c = sr;
  }
}

// A point and a direction: reduced latitude, azimuth, and longitude
struct Start {
  Q sin_beta, cos_beta, sin_alpha, cos_alpha, lon;
};

static void reduced(Q lat, Q &s, Q &c) {
  if (fabsq(lat) == 90) {
    s = lat > 0 ? 1 : -1, c = 0;
    return;
  }
  sincosdeg(lat, s, c);
  s *= 1 - F;
  Q r = hypotq(s, c);
  s /= r, c /= r;
}

// A geodesic that leads to the east. Arcs count from a crossing of the equator to the north.
struct Geodesic {
  Q S, C;
  Q lost[M + 1], ways[M + 1];  // Fourier series of e^2 S / (1 + w) and of a w
  Q arc, way, node;            // The given point, and the longitude of the crossing of the equator
  Q P, H;                      // Longitude and length of a pass
  bool turned;                 // Whether the given direction was the opposite one

  // x a_0 + sum a_l sin(2 l x) / (2 l)
  static Q integral(const Q *a, Q x) {
    Q s = sinq(2 * x), c = cosq(2 * x), b1 = 0, b2 = 0;
    for (int l = M; l >= 1; --l) {
      Q b = a[l] / (2 * l) + 2 * c * b1 - b2;
      b2 = b1, b1 = b;
    }
    return a[0] * x + b1 * s;
  }
  // The equator and the meridians, which Theorem 24 excludes, are turned by the angle `tiny`
  Geodesic(const Start &p, Q tiny) {
    Q sa = p.sin_alpha, ca = p.cos_alpha;
    turned = sa < 0;
    if (turned) sa = -sa, ca = -ca;
    S = p.cos_beta * sa;
    C = hypotq(ca, sa * p.sin_beta);
    for (int l = 0; l <= M; ++l) lost[l] = ways[l] = 0;
    for (int j = 0; j < N; ++j) {
      Q w = sqrtq(1 - E2 * (1 - C * C * squares[j]));
      for (int l = 0; l <= M; ++l) {
        lost[l] += cosines[j][l] / (1 + w);
        ways[l] += cosines[j][l] * w;
      }
    }
    for (int l = 0; l <= M; ++l) {
      Q share = (l ? 2 : 1) / (Q)N;
      lost[l] *= share * E2 * S;
      ways[l] *= share * A;
    }
    arc = atan2q(p.sin_beta, p.cos_beta * ca);
    way = length(arc);
    // The longitude on the sphere. This form also holds at a pole
    node = p.lon - (atan2q(sa * p.sin_beta, ca) - integral(lost, arc));
    P = PI - lost[0] * PI;
    H = ways[0] * PI;
    S = fmaxq(S, tiny), C = fmaxq(C, tiny);
  }
  Q length(Q x) const { return integral(ways, x); }
  // Longitude from the crossing of the equator on. Whole passes are kept apart to save digits
  Q lambda(Q x) const {
    Q n = rintq(x / PI), r = x - n * PI;
    return n * P + atan2q(S * sinq(r), cosq(r)) - integral(lost, r);
  }
};

struct Hit {
  Q s1, s2, sine, lat, lon;
};
static Q largest_gap = 0;

// S_B^2 - S_A^2 without cancellation
static Q difference(const Geodesic &a, const Geodesic &b) {
  return b.S > 0.7Q ? (a.C - b.C) * (a.C + b.C) : (b.S - a.S) * (b.S + a.S);
}

// All crossings with s1 and s2 in two ranges
static std::vector<Hit> crossings(const Start &p, const Start &q, Q low1, Q high1, Q low2, Q high2) {
  Geodesic g1(p, 3e-25Q), g2(q, 5e-25Q);
  if (fabsq(difference(g1, g2)) < 1e-26Q * g2.S * g2.C) {
    // Two geodesics with the same S are turned by a tiny angle
    Q s = g2.S, c = g2.C;
    g2.S = s + 1e-24Q * c, g2.C = c - 1e-24Q * s;
  }
  bool first = difference(g1, g2) > 0;
  const Geodesic &a = first ? g1 : g2, &b = first ? g2 : g1;
  Q ranges[2][2] = {{low1, high1}, {low2, high2}};
  Q *ra = ranges[!first], *rb = ranges[first];
  for (auto [g, r] : {std::pair{&a, ra}, std::pair{&b, rb}}) {
    Q low = g->turned ? -r[1] : r[0], high = g->turned ? -r[0] : r[1];
    r[0] = low + g->way, r[1] = high + g->way;
  }
  Q zero = small_angle(b.node - a.node), square = difference(a, b);
  auto rho = [&](Q t) {
    Q c = b.C * cosq(t);
    return atan2q(b.C * sinq(t), sqrtq(square + c * c));
  };
  auto L = [&](Q t) { return b.lambda(t) - a.lambda(rho(t)); };
  auto slope = [&](Q t) {
    Q c = b.C * cosq(t), s = b.C * sinq(t), D = 1 - s * s;
    return sqrtq(1 - E2 * D) * (b.S - c / sqrtq(square + c * c) * a.S) / D;
  };
  std::vector<Hit> hits;
  long n0 = (long)floorq(ra[0] / a.H - 0.5Q) - 1, n1 = (long)ceilq(ra[1] / a.H + 0.5Q) + 1;
  for (long n = n0; n <= n1; ++n) {
    // The places of B for this n lie in its range, or a little beside it
    Q from = (rb[0] / b.H - 0.01Q + n) * PI, to = (rb[1] / b.H + 0.01Q + n) * PI;
    Q base = n * (a.P + b.P) - zero;
    long k0 = (long)ceilq((L(from) - base) / (2 * PI)), k1 = (long)floorq((L(to) - base) / (2 * PI));
    for (long k = k0; k <= k1; ++k) {
      // L(t) - P_B t / pi lies between -pi and pi
      Q goal = 2 * PI * k + base, t = goal * PI / b.P;
      Q low = (goal - 4) * PI / b.P - 1, high = (goal + 4) * PI / b.P + 1;
      for (int step = 0; step < 500; ++step) {
        Q d = L(t) - goal;
        if (d == 0) break;
        (d > 0 ? high : low) = t;
        Q next = t - d / slope(t);
        if (!(next > low && next < high) || step % 8 == 7) next = (low + high) / 2;
        bool end = fabsq(next - t) < 1e-32Q * (1 + fabsq(t)) || next == low || next == high;
        t = next;
        if (end) break;
      }
      Q p = rho(t), arc_a = n * PI + p, arc_b = t - n * PI;
      Q sa = n * a.H + a.length(p), m = rintq(arc_b / PI), sb = m * b.H + b.length(arc_b - m * PI);
      if (sa < ra[0] || sa > ra[1] || sb < rb[0] || sb > rb[1]) continue;
      Q sin_beta = b.C * sinq(arc_b), cos_beta = hypotq(b.S * sinq(arc_b), cosq(arc_b));
      Q lon = b.node + b.lambda(arc_b), turn = small_angle(lon - a.node - a.lambda(arc_a));
      largest_gap = fmaxq(largest_gap, fmaxq(fabsq(turn) * cos_beta, fabsq(a.C * sinq(arc_a) - sin_beta)));
      Q xa = a.C * cosq(arc_a), xb = b.C * cosq(arc_b);
      Hit h;
      h.sine = fabsq(b.S * xa - xb * a.S) / (hypotq(xa, a.S) * hypotq(xb, b.S));
      h.lat = atan2q(sin_beta, (1 - F) * cos_beta) / DEG;
      h.lon = small_angle(lon) / DEG;
      Q wa = a.turned ? a.way - sa : sa - a.way, wb = b.turned ? b.way - sb : sb - b.way;
      h.s1 = first ? wa : wb, h.s2 = first ? wb : wa;
      hits.push_back(h);
    }
  }
  return hits;
}

// The shortest path between two points. The result is 0 if there is exactly one, 1 if there are several,
// and 2 if the points are the same.
static int shortest(Q lat1, Q lon1, Q lat2, Q lon2, Start &start, Q &length) {
  Q d = lon2 - lon1, s1, c1, s2, c2;
  d -= 360 * rintq(d / 360);
  reduced(lat1, s1, c1), reduced(lat2, s2, c2);
  start = {s1, c1, 0, 1, lon1 * DEG};
  Geodesic meridian({0, 1, 0, 1, 0}, 0);
  auto height = [&](Q s, Q c) { return meridian.length(atan2q(s, c)); };
  if (c1 == 0 || c2 == 0 || d == 0) {
    if (lat1 == lat2) return 2;
    if (c1 != 0) start.cos_alpha = lat2 > lat1 ? 1 : -1;
    else sincosdeg(lat1 > 0 ? 180 - d : d, start.sin_alpha, start.cos_alpha);
    length = fabsq(height(s2, c2) - height(s1, c1));
    return c1 == 0 && c2 == 0;
  }
  Q east = d < 0 ? -1 : 1, goal = fabsq(d) * DEG;
  if (s1 == 0 && s2 == 0 && goal <= (1 - F) * PI) {
    start.sin_alpha = east, start.cos_alpha = 0;
    length = A * goal;
    return 0;
  }
  // From now on point 1 is farther from the equator than point 2, and in the south
  bool swap = fabsq(s1) < fabsq(s2);
  if (swap) std::swap(s1, s2), std::swap(c1, c2);
  bool mirror = s1 > 0;
  if (mirror) s1 = -s1, s2 = -s2;
  Q sa1, ca1, sa2, ca2;
  auto lambda = [&](Q azimuth, Q *way) {
    Q sa = sinq(azimuth), ca = cosq(azimuth);
    Geodesic g({s1, c1, sa, ca, 0}, 0);
    Q r = sqrtq(c1 * ca * c1 * ca + (s1 - s2) * (s1 + s2)), arc = atan2q(s2, r);
    sa2 = c1 * sa / c2, ca2 = r / c2;
    Q o = atan2q(sa2 * s2, ca2) - atan2q(sa * s1, ca);
    if (o < 0) o += 2 * PI;
    if (way) *way = g.length(arc) - g.length(g.arc);
    return o - (Geodesic::integral(g.lost, arc) - Geodesic::integral(g.lost, g.arc));
  };
  int several = 0;
  if (fabsq(d) == 180 && lambda(PI - 1e-12Q, nullptr) <= PI) {
    // Over the pole
    sa1 = 0, ca1 = -1, sa2 = 0, ca2 = 1;
    length = meridian.H + height(s1, c1) + height(s2, c2);
    several = s1 == -s2;
  } else {
    // The longitude passes the right value once while the azimuth grows from 0 to pi
    Q low = 0, high = PI, x = PI / 2, h = 1e-17Q;
    for (int i = 0; i < 500; ++i) {
      Q v = lambda(x, nullptr) - goal;
      if (v == 0) break;
      (v > 0 ? high : low) = x;
      Q next = x - v * h / (lambda(x + h, nullptr) - goal - v);
      if (!(next > low && next < high) || i % 6 == 5) next = (low + high) / 2;
      bool end = fabsq(next - x) < 1e-32Q || next == low || next == high;
      x = next;
      if (end) break;
    }
    lambda(x, &length);
    sa1 = sinq(x), ca1 = cosq(x);
    several = fabsq(d) == 180 || (s1 == -s2 && ca1 < -1e-20Q);
  }
  if (swap) sa1 = sa2, ca1 = -ca2;
  start.sin_alpha = east * sa1, start.cos_alpha = mirror ? -ca1 : ca1;
  return several;
}

int main(int argc, char **argv) {
  if (argc != 3) return 1;
  prepare();
  bool within = !strcmp(argv[1], "within");
  size_t n = strtoull(argv[2], nullptr, 10), columns = within ? 11 : 9;
  std::vector<double> input(n * columns);
  if (fread(input.data(), 8, input.size(), stdin) != input.size()) return 1;
  for (size_t i = 0; i < n; ++i) {
    const double *x = &input[i * columns];
    std::vector<Hit> hits;
    double head[4] = {0, 0, 0, 0};
    Start p, q;
    if (within) {
      reduced(x[0], p.sin_beta, p.cos_beta), reduced(x[3], q.sin_beta, q.cos_beta);
      sincosdeg(x[2], p.sin_alpha, p.cos_alpha), sincosdeg(x[5], q.sin_alpha, q.cos_alpha);
      p.lon = fmodq(x[1], 360) * DEG, q.lon = fmodq(x[4], 360) * DEG;
      for (const Hit &h : crossings(p, q, x[6], x[7], x[8], x[9]))
        if (fabsq(h.s1) + fabsq(h.s2) <= x[10]) hits.push_back(h);
    } else {
      Q length1 = 0, length2 = 0, more = x[8];
      int one = shortest(x[0], x[1], x[2], x[3], p, length1), two = shortest(x[4], x[5], x[6], x[7], q, length2);
      head[1] = (double)length1, head[2] = (double)length2, head[3] = one + 4 * two;
      if (one != 2 && two != 2) hits = crossings(p, q, -more, length1 + more, -more, length2 + more);
    }
    head[0] = (double)hits.size();
    fwrite(head, 8, 4, stdout);
    for (const Hit &h : hits) {
      double row[5] = {(double)h.s1, (double)h.s2, (double)h.sine, (double)h.lat, (double)h.lon};
      fwrite(row, 8, 5, stdout);
    }
  }
  // Both geodesics have to lead to the same place
  fprintf(stderr, "%.3e\n", (double)largest_gap);
  return largest_gap < 1e-25Q ? 0 : 2;
}
