/// @file kernel_density.cpp
/// @brief C++ wrappers over the C kernel density API (stats/kernel_density.h).

#include <datamunge/stats/kernel_density.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/kernel_density.h>

namespace datamunge::stats {

namespace {

/// @brief The C boundary for an optional C++ one.
struct CBoundary {
  datamunge_stats_KdeBoundary value{};
  const datamunge_stats_KdeBoundary* ptr = nullptr;
  explicit CBoundary(const std::optional<KdeBoundary>& b) {
    if (b) {
      value = {b->location, b->lower ? 1 : 0};
      ptr   = &value;
    }
  }
};

} // namespace

GaussianKernelDensity::GaussianKernelDensity(std::vector<double> sample, double bandwidth,
                                             std::optional<KdeBoundary> boundary)
    : sample_(std::move(sample)), bandwidth_(bandwidth), boundary_(boundary) {
  const CBoundary b(boundary_);
  base::check(datamunge_stats_gaussian_kde_check(sample_.data(), sample_.size(), bandwidth_, b.ptr));
}

double GaussianKernelDensity::density(double value) const {
  const CBoundary b(boundary_);
  double out;
  base::check(datamunge_stats_gaussian_kde_density(sample_.data(), sample_.size(), bandwidth_, b.ptr, value, &out));
  return out;
}

double GaussianKernelDensity::probability(double lower, double upper) const {
  const CBoundary b(boundary_);
  double out;
  base::check(datamunge_stats_gaussian_kde_probability(sample_.data(), sample_.size(), bandwidth_, b.ptr, lower,
                                                       upper, &out));
  return out;
}

double kde_sheather_jones_bandwidth(const std::vector<double>& sample) {
  double out;
  base::check(datamunge_stats_kde_sheather_jones_bandwidth(sample.data(), sample.size(), &out));
  return out;
}

KdeLscvResult kde_lscv_bandwidth(const std::vector<double>& sample,
                                std::optional<std::pair<double, double>> range) {
  const double r[2] = {range ? range->first : 0.0, range ? range->second : 0.0};
  datamunge_stats_KdeLscvResult c{};
  base::check(datamunge_stats_kde_lscv_bandwidth(sample.data(), sample.size(), range ? r : nullptr, &c));
  return {c.bandwidth, c.objective, c.at_boundary != 0};
}

} // namespace datamunge::stats
