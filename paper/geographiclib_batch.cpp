// Karney's GeographicLib for lists of problems on WGS84, in double precision.
//
// Used by geographiclib_comparison.py. Usage: geographiclib_batch PROBLEM INPUT OUTPUT PASSES.
// INPUT and OUTPUT contain raw doubles, one problem after the other. The program prints the time per
// problem in nanoseconds, the best of PASSES passes over the list.

#include <GeographicLib/Constants.hpp>
#include <GeographicLib/Geodesic.hpp>
#include <GeographicLib/GeodesicLine.hpp>
#include <GeographicLib/Intersect.hpp>
#include <GeographicLib/Rhumb.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace GeographicLib;

template <class Solve>
double run(const std::vector<double>& in, std::vector<double>& out, int inputs, int results,
           int passes, Solve solve) {
  const size_t count = in.size() / inputs;
  out.assign(count * results, 0.0);
  double best = std::numeric_limits<double>::infinity();
  for (int pass = 0; pass < passes; ++pass) {
    const auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < count; ++i) solve(&in[i * inputs], &out[i * results]);
    const std::chrono::duration<double, std::nano> time = std::chrono::steady_clock::now() - start;
    best = std::min(best, time.count() / static_cast<double>(count));
  }
  return best;
}

int main(int argc, char** argv) {
  if (argc != 5) return 1;
  const std::string problem = argv[1];
  std::ifstream file(argv[2], std::ios::binary | std::ios::ate);
  std::vector<double> in(static_cast<size_t>(file.tellg()) / sizeof(double)), out;
  file.seekg(0);
  file.read(reinterpret_cast<char*>(in.data()),
            static_cast<std::streamsize>(in.size() * sizeof(double)));
  const int passes = std::stoi(argv[4]);

  const Geodesic& earth = Geodesic::WGS84();
  const Rhumb& rhumb = Rhumb::WGS84();
  const Intersect intersect(earth);
  double time = 0;
  if (problem == "geodesic_inverse") {
    time = run(in, out, 4, 3, passes, [&](const double* x, double* y) {
      earth.Inverse(x[0], x[1], x[2], x[3], y[2], y[0], y[1]);
    });
  } else if (problem == "geodesic_direct") {
    time = run(in, out, 4, 3, passes, [&](const double* x, double* y) {
      earth.Direct(x[0], x[1], x[2], x[3], y[0], y[1], y[2]);
    });
  } else if (problem == "geodesic_intersect") {
    time = run(in, out, 6, 4, passes, [&](const double* x, double* y) {
      const GeodesicLine first = earth.Line(x[0], x[1], x[2], Intersect::LineCaps);
      const GeodesicLine second = earth.Line(x[3], x[4], x[5], Intersect::LineCaps);
      const Intersect::Point lengths = intersect.Closest(first, second);
      first.Position(lengths.first, y[0], y[1]);
      y[2] = lengths.first;
      y[3] = lengths.second;
    });
  } else if (problem == "rhumb_inverse") {
    time = run(in, out, 4, 2, passes, [&](const double* x, double* y) {
      rhumb.Inverse(x[0], x[1], x[2], x[3], y[1], y[0]);
    });
  } else if (problem == "rhumb_direct") {
    time = run(in, out, 4, 2, passes, [&](const double* x, double* y) {
      rhumb.Direct(x[0], x[1], x[2], x[3], y[0], y[1]);
    });
  } else {
    return 1;
  }
  std::ofstream(argv[3], std::ios::binary)
      .write(reinterpret_cast<const char*>(out.data()),
             static_cast<std::streamsize>(out.size() * sizeof(double)));
  std::printf("%d.%d %.17g\n", GEOGRAPHICLIB_VERSION_MAJOR, GEOGRAPHICLIB_VERSION_MINOR, time);
  return 0;
}
