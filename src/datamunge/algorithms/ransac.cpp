/// @file ransac.cpp
/// @brief C++ API over the C RANSAC line fitter (datamunge/algorithms/ransac.h).
#include <datamunge/algorithms/ransac.h>
#include <datamunge/algorithms/ransac.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
/// @brief Canonical robust line estimation implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Converts one C line.
/// @param l C line.
/// @return The C++ line.
RansacLine convert(const datamunge_algorithms_RansacLine& l) {
  RansacLine out;
  out.a = l.a;
  out.b = l.b;
  out.c = l.c;
  if (l.inliers)
    out.inliers.assign(l.inliers, l.inliers + l.mask_size);
  out.inlier_count = l.inlier_count;
  out.trials       = l.trials;
  return out;
}
/// @brief Runs the C producer and converts its result.
/// @param x X coordinates.
/// @param y Y coordinates.
/// @param threshold Residual threshold.
/// @param iterations Trials.
/// @param seed Seed.
/// @param o Policies.
/// @param capture Record trials.
/// @return The run.
RansacRun solve(
    const std::vector<double>& x,
    const std::vector<double>& y,
    double                     threshold,
    std::size_t                iterations,
    std::uint64_t              seed,
    const RansacOptions&       o,
    bool                       capture) {
  if (x.size() != y.size())
    throw std::invalid_argument("RANSAC: shape/threshold");
  const datamunge_algorithms_RansacOptions c{o.max_points, o.max_trials, o.max_distance_tests, o.max_trace_entries};
  datamunge_algorithms_RansacRun           r{};
  base::check(
      datamunge_algorithms_ransac_line(x.data(), y.data(), x.size(), threshold, iterations, seed, &c, capture, &r));
  struct Owner {
    datamunge_algorithms_RansacRun* p;
    ~Owner() { datamunge_algorithms_RansacRun_free(p); }
  } owner{&r};
  RansacRun out;
  out.hypothesis         = convert(r.hypothesis);
  out.line               = convert(r.line);
  out.found              = r.found;
  out.refitted           = r.refitted;
  out.winning_trial      = r.winning_trial;
  out.draws              = r.draws;
  out.distance_tests     = r.distance_tests;
  out.skipped_duplicates = r.skipped_duplicates;
  out.skipped_coincident = r.skipped_coincident;
  out.trials.reserve(r.trial_count);
  for (std::size_t i = 0; i < r.trial_count; ++i) {
    const auto& t = r.trials[i];
    RansacTrial rec;
    rec.iteration = t.iteration;
    rec.first     = t.first;
    rec.second    = t.second;
    rec.kind      = static_cast<RansacTrialKind>(t.kind);
    rec.a         = t.a;
    rec.b         = t.b;
    rec.c         = t.c;
    if (t.mask_size)
      rec.inliers.assign(r.trial_masks + t.mask_offset, r.trial_masks + t.mask_offset + t.mask_size);
    rec.count    = t.count;
    rec.improved = t.improved;
    out.trials.push_back(std::move(rec));
  }
  return out;
}
} // namespace
RansacRun ransac_line_run(
    const std::vector<double>& x,
    const std::vector<double>& y,
    double                     threshold,
    std::size_t                iterations,
    std::uint64_t              seed,
    const RansacOptions&       o) {
  return solve(x, y, threshold, iterations, seed, o, false);
}
RansacRun ransac_line_trace(
    const std::vector<double>& x,
    const std::vector<double>& y,
    double                     threshold,
    std::size_t                iterations,
    std::uint64_t              seed,
    const RansacOptions&       o) {
  return solve(x, y, threshold, iterations, seed, o, true);
}
RansacLine ransac_line(
    const std::vector<double>& x,
    const std::vector<double>& y,
    double                     threshold,
    std::size_t                iterations,
    std::uint64_t              seed) {
  return ransac_line_run(x, y, threshold, iterations, seed).line;
}
std::size_t ransac_required_iterations(double w, std::size_t sample, double p) {
  std::size_t n = 0;
  base::check(datamunge_algorithms_ransac_required_iterations(w, sample, p, &n));
  return n;
}
std::size_t ransac_pair_iterations(std::size_t inliers, std::size_t total, double p) {
  std::size_t n = 0;
  base::check(datamunge_algorithms_ransac_pair_iterations(inliers, total, p, &n));
  return n;
}
RansacPoints ransac_example_points(
    std::size_t   inliers,
    std::size_t   outliers,
    std::uint64_t seed,
    std::size_t   max_points) {
  double* x = nullptr;
  double* y = nullptr;
  char*   l = nullptr;
  base::check(datamunge_algorithms_ransac_example_points(inliers, outliers, seed, max_points, &x, &y, &l));
  struct Owner {
    double* x;
    double* y;
    char*   l;
    ~Owner() {
      datamunge_free(x);
      datamunge_free(y);
      datamunge_free(l);
    }
  } owner{x, y, l};
  const std::size_t n = inliers + outliers;
  RansacPoints      p;
  if (n) {
    p.x.assign(x, x + n);
    p.y.assign(y, y + n);
    p.generated_inlier.assign(l, l + n);
  }
  return p;
}
} // namespace datamunge::algorithms
