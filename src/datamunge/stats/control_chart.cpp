/// @file control_chart.cpp
/// @brief C++ wrappers over the C API in control_chart.h.
#include <datamunge/stats/control_chart.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/control_chart.h>

#include "../plot/detail/builder.hpp"

#include <cstddef>
#include <utility>

namespace datamunge::stats {

static_assert(sizeof(ControlChartPoint) == sizeof(datamunge_stats_ControlChartPoint));
static_assert(offsetof(ControlChartPoint, index) == offsetof(datamunge_stats_ControlChartPoint, index));
static_assert(offsetof(ControlChartPoint, value) == offsetof(datamunge_stats_ControlChartPoint, value));
static_assert(offsetof(ControlChartPoint, center) == offsetof(datamunge_stats_ControlChartPoint, center));
static_assert(offsetof(ControlChartPoint, lower) == offsetof(datamunge_stats_ControlChartPoint, lower));
static_assert(offsetof(ControlChartPoint, upper) == offsetof(datamunge_stats_ControlChartPoint, upper));
static_assert(offsetof(ControlChartPoint, outside) == offsetof(datamunge_stats_ControlChartPoint, outside));

/// @brief Conversions between the C and C++ records.
namespace {

/// @brief C options of C++ options.
datamunge_stats_ControlChartOptions c_options(ControlChartOptions o) noexcept {
  return datamunge_stats_ControlChartOptions{o.sigma_multiplier, o.baseline_size};
}

/// @brief A C chart released on scope exit.
struct CChart {
  datamunge_stats_ControlChart c{}; ///< The C record.
  CChart() = default;
  CChart(const CChart&) = delete;
  CChart& operator=(const CChart&) = delete;
  ~CChart() { datamunge_stats_ControlChart_clear(&c); }
  /// @brief The owned C++ chart.
  ControlChart take() const {
    ControlChart out{c.title ? c.title : "", c.statistic ? c.statistic : "", {}};
    const auto* first = reinterpret_cast<const ControlChartPoint*>(c.points);
    if (c.n_points) out.points.assign(first, first + c.n_points);
    return out;
  }
};

/// @brief Runs a C chart function and converts its result.
template <class F>
ControlChart run(F&& call) {
  CChart chart;
  base::check(call(&chart.c));
  return chart.take();
}

/// @brief Vector views of subgroups or observation rows.
std::vector<datamunge_cvec_f64> views(const std::vector<std::vector<double>>& rows) {
  std::vector<datamunge_cvec_f64> out;
  out.reserve(rows.size());
  for (const auto& r : rows) out.push_back(datamunge_cvec_f64{r.data(), r.size(), 1});
  return out;
}

} // namespace

graphics::RPlot ControlChart::plot() const {
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_ControlChart_plot(b.c(), base::text(title), base::text(statistic),
                                                reinterpret_cast<const datamunge_stats_ControlChartPoint*>(points.data()),
                                                points.size()));
  return result;
}

ControlChart c_chart(const std::vector<std::size_t>& counts, ControlChartOptions options) {
  return run([&](auto* out) { return datamunge_stats_c_chart(counts.data(), counts.size(), c_options(options), out); });
}

ControlChart u_chart(const std::vector<std::size_t>& counts, const std::vector<double>& exposure,
                     ControlChartOptions options) {
  return run([&](auto* out) {
    return datamunge_stats_u_chart(counts.data(), counts.size(), exposure.data(), exposure.size(), c_options(options), out);
  });
}

ControlChart p_chart(const std::vector<std::size_t>& counts, const std::vector<std::size_t>& sizes,
                     ControlChartOptions options) {
  return run([&](auto* out) {
    return datamunge_stats_p_chart(counts.data(), counts.size(), sizes.data(), sizes.size(), c_options(options), out);
  });
}

ControlChart np_chart(const std::vector<std::size_t>& counts, std::size_t size, ControlChartOptions options) {
  return run([&](auto* out) { return datamunge_stats_np_chart(counts.data(), counts.size(), size, c_options(options), out); });
}

ControlChart laney_p_chart(const std::vector<std::size_t>& counts, const std::vector<std::size_t>& sizes,
                           ControlChartOptions options) {
  return run([&](auto* out) {
    return datamunge_stats_laney_p_chart(counts.data(), counts.size(), sizes.data(), sizes.size(), c_options(options),
                                         out);
  });
}

ControlChart laney_u_chart(const std::vector<std::size_t>& counts, const std::vector<double>& exposure,
                           ControlChartOptions options) {
  return run([&](auto* out) {
    return datamunge_stats_laney_u_chart(counts.data(), counts.size(), exposure.data(), exposure.size(),
                                         c_options(options), out);
  });
}

ControlChart individuals_chart(const std::vector<double>& values, ControlChartOptions options) {
  return run([&](auto* out) {
    return datamunge_stats_individuals_chart(values.data(), values.size(), c_options(options), out);
  });
}

ControlChart moving_range_chart(const std::vector<double>& values, ControlChartOptions options) {
  return run([&](auto* out) {
    return datamunge_stats_moving_range_chart(values.data(), values.size(), c_options(options), out);
  });
}

ControlChart xbar_chart(const std::vector<std::vector<double>>& groups, ControlChartOptions options) {
  const auto g = views(groups);
  return run([&](auto* out) { return datamunge_stats_xbar_chart(g.data(), g.size(), c_options(options), out); });
}

ControlChart r_chart(const std::vector<std::vector<double>>& groups, ControlChartOptions options) {
  const auto g = views(groups);
  return run([&](auto* out) { return datamunge_stats_r_chart(g.data(), g.size(), c_options(options), out); });
}

ControlChart xbar_s_chart(const std::vector<std::vector<double>>& groups, ControlChartOptions options) {
  const auto g = views(groups);
  return run([&](auto* out) { return datamunge_stats_xbar_s_chart(g.data(), g.size(), c_options(options), out); });
}

ControlChart s_chart(const std::vector<std::vector<double>>& groups, ControlChartOptions options) {
  const auto g = views(groups);
  return run([&](auto* out) { return datamunge_stats_s_chart(g.data(), g.size(), c_options(options), out); });
}

ControlChart ewma_chart(const std::vector<double>& values, double target, double sigma, double lambda, double k) {
  return run([&](auto* out) {
    return datamunge_stats_ewma_chart(values.data(), values.size(), target, sigma, lambda, k, out);
  });
}

ControlChart moving_average_chart(const std::vector<double>& values, std::size_t window,
                                  double target, double sigma, double k) {
  return run([&](auto* out) {
    return datamunge_stats_moving_average_chart(values.data(), values.size(), window, target, sigma, k, out);
  });
}

ControlChart moving_sd_chart(const std::vector<double>& values, std::size_t window, double sigma, double k) {
  return run([&](auto* out) {
    return datamunge_stats_moving_sd_chart(values.data(), values.size(), window, sigma, k, out);
  });
}

std::pair<ControlChart, ControlChart> cusum_chart(const std::vector<double>& values, double target, double sigma,
                                                 double reference, double decision) {
  CChart up, down;
  base::check(datamunge_stats_cusum_chart(values.data(), values.size(), target, sigma, reference, decision, &up.c,
                                          &down.c));
  return {up.take(), down.take()};
}

ControlChart g_chart(const std::vector<std::size_t>& gaps, ControlChartOptions options) {
  return run([&](auto* out) { return datamunge_stats_g_chart(gaps.data(), gaps.size(), c_options(options), out); });
}

ControlChart t_chart(const std::vector<double>& intervals, ControlChartOptions options) {
  return run([&](auto* out) {
    return datamunge_stats_t_chart(intervals.data(), intervals.size(), c_options(options), out);
  });
}

ControlChart hotelling_t2_chart(const std::vector<std::vector<double>>& observations,
                                const std::vector<double>& target,
                                const linalg::DenseMatrix<double>& covariance, double alpha) {
  const auto rows = views(observations);
  return run([&](auto* out) {
    return datamunge_stats_hotelling_t2_chart(rows.data(), rows.size(), target.data(), target.size(),
                                              datamunge_cmat_f64_of(covariance.data().data(), covariance.rows(),
                                                                    covariance.cols()),
                                              alpha, out);
  });
}

} // namespace datamunge::stats
