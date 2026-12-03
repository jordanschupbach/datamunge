/// @file stl.cpp
/// @brief STL decomposition (wrapper over the C API in stl.h).

#include <datamunge/stats/stl.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/stl.h>

namespace datamunge::stats {

StlDecomposition stl_decomposition(const std::vector<double>& y, const StlOptions& options) {
    datamunge_stats_StlOptions o = datamunge_stats_stl_options_default();
    o.period = options.period;
    o.has_seasonal_window = options.seasonal_window.has_value();
    o.seasonal_window = options.seasonal_window.value_or(0);
    o.seasonal_degree = options.seasonal_degree;
    o.has_trend_window = options.trend_window.has_value();
    o.trend_window = options.trend_window.value_or(0);
    o.trend_degree = options.trend_degree;
    o.has_lowpass_window = options.lowpass_window.has_value();
    o.lowpass_window = options.lowpass_window.value_or(0);
    o.has_lowpass_degree = options.lowpass_degree.has_value();
    o.lowpass_degree = options.lowpass_degree.value_or(0);
    o.has_seasonal_jump = options.seasonal_jump.has_value();
    o.seasonal_jump = options.seasonal_jump.value_or(0);
    o.has_trend_jump = options.trend_jump.has_value();
    o.trend_jump = options.trend_jump.value_or(0);
    o.has_lowpass_jump = options.lowpass_jump.has_value();
    o.lowpass_jump = options.lowpass_jump.value_or(0);
    o.robust = options.robust;
    o.has_inner = options.inner.has_value();
    o.inner = options.inner.value_or(0);
    o.has_outer = options.outer.has_value();
    o.outer = options.outer.value_or(0);
    const std::size_t n = y.size();
    StlDecomposition d;
    d.seasonal.resize(n);
    d.trend.resize(n);
    d.remainder.resize(n);
    d.weights.resize(n);
    datamunge_stats_StlWindows windows{};
    base::check(datamunge_stats_stl_decomposition(y.data(), n, &o, d.seasonal.data(), d.trend.data(),
                                                  d.remainder.data(), d.weights.data(), &windows));
    d.seasonal_window = windows.seasonal_window;
    d.trend_window = windows.trend_window;
    d.lowpass_window = windows.lowpass_window;
    return d;
}

} // namespace datamunge::stats
