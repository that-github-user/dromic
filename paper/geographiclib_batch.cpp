// Karney's GeographicLib for lists of problems on WGS84, in double precision.
//
// Used by geographiclib_comparison.py and two_geodesics.py. Usage: geographiclib_batch PROBLEM INPUT
// OUTPUT PASSES. INPUT and OUTPUT contain raw doubles, one problem after the other. The program prints
// the time per problem in nanoseconds, the best of PASSES passes over the list.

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

// Number of crossings of a pair of geodesics for which the output has room
constexpr size_t MOST = 128;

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
  } else if (problem == "geodesic_segment_intersect") {
    // Both lengths, and 0 if the crossing lies on both segments
    time = run(in, out, 8, 3, passes, [&](const double* x, double* y) {
      int outside = 0;
      const Intersect::Point lengths =
          intersect.Segment(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], outside);
      y[0] = lengths.first;
      y[1] = lengths.second;
      y[2] = outside;
    });
  } else if (problem == "geodesic_intersections_within") {
    // The number of crossings with |s1| + |s2| up to a limit, and both lengths of each of them
    time = run(in, out, 7, 1 + 2 * MOST, passes, [&](const double* x, double* y) {
      const GeodesicLine first = earth.Line(x[0], x[1], x[2], Intersect::LineCaps);
      const GeodesicLine second = earth.Line(x[3], x[4], x[5], Intersect::LineCaps);
      const std::vector<Intersect::Point> list = intersect.All(first, second, x[6]);
      y[0] = static_cast<double>(list.size());
      for (size_t i = 0; i < std::min(list.size(), MOST); ++i) {
        y[1 + 2 * i] = list[i].first;
        y[2 + 2 * i] = list[i].second;
      }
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
