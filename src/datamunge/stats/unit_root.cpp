/// @file unit_root.cpp
/// @brief C++ API over the C implementation (datamunge/stats/unit_root.h).

#include <datamunge/stats/unit_root.h>
#include <datamunge/stats/unit_root.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
namespace {

/// @brief The C trend enumerator.
/// @param trend C++ trend.
/// @return Same enumerator in C.
datamunge_stats_UnitRootTrend c_trend(UnitRootTrend trend) { return static_cast<datamunge_stats_UnitRootTrend>(trend); }

/// @brief Converts critical values.
/// @param c C values.
/// @return C++ values.
UnitRootCriticalValues from_c(const datamunge_stats_UnitRootCriticalValues& c) {
  return {c.one_percent, c.five_percent, c.ten_percent};
}

/// @brief Converts a test result.
/// @param c C result.
/// @return C++ result.
UnitRootTest from_c(const datamunge_stats_UnitRootTest& c) {
  UnitRootTest r;
  r.statistic = c.statistic;
  r.p_value = c.p_value;
  r.z_alpha = c.z_alpha;
  r.coefficient = c.coefficient;
  r.lags = c.lags;
  r.observations = c.observations;
  r.critical = from_c(c.critical);
  return r;
}

} // namespace

double unit_root_p_value(double tau, UnitRootTrend trend) { return datamunge_stats_unit_root_p_value(tau, c_trend(trend)); }

UnitRootCriticalValues unit_root_critical_values(UnitRootTrend trend, std::size_t observations) {
  datamunge_stats_UnitRootCriticalValues c{};
  base::check(datamunge_stats_unit_root_critical_values(c_trend(trend), observations, &c));
  return from_c(c);
}

UnitRootTest augmented_dickey_fuller(const std::vector<double>& y, const AdfOptions& options) {
  const datamunge_stats_AdfOptions c{c_trend(options.trend),
                                     static_cast<datamunge_stats_LagSelection>(options.selection),
                                     options.lags.has_value(), options.lags.value_or(0)};
  datamunge_stats_UnitRootTest r{};
  base::check(datamunge_stats_augmented_dickey_fuller(y.data(), y.size(), &c, &r));
  return from_c(r);
}

UnitRootTest phillips_perron(const std::vector<double>& y, const PhillipsPerronOptions& options) {
  const datamunge_stats_PhillipsPerronOptions c{c_trend(options.trend), options.lags.has_value(),
                                                options.lags.value_or(0)};
  datamunge_stats_UnitRootTest r{};
  base::check(datamunge_stats_phillips_perron(y.data(), y.size(), &c, &r));
  return from_c(r);
}

KpssTest kpss_test(const std::vector<double>& y, const KpssOptions& options) {
  const datamunge_stats_KpssOptions c{c_trend(options.trend), options.lags.has_value(), options.lags.value_or(0)};
  datamunge_stats_KpssTest r{};
  base::check(datamunge_stats_kpss_test(y.data(), y.size(), &c, &r));
  KpssTest out;
  out.statistic = r.statistic;
  out.p_value = r.p_value;
  out.p_value_truncated = r.p_value_truncated;
  out.lags = r.lags;
  out.critical = {r.critical.ten_percent, r.critical.five_percent, r.critical.two_and_a_half_percent,
                  r.critical.one_percent};
  return out;
}

} // namespace datamunge::stats
