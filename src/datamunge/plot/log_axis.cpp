/// @file log_axis.cpp
/// @brief Decade ticks for log-transformed axes: wrapper over datamunge_plot_log10_ticks().

#include <datamunge/plot/log_axis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/plot/log_axis.h>

namespace datamunge::graphics {

AxisTicks log10_ticks(double lo, double hi) {
  datamunge_plot_AxisTicks c{};
  base::check(datamunge_plot_log10_ticks(lo, hi, &c));
  struct Release {
    datamunge_plot_AxisTicks* t;
    ~Release() { datamunge_plot_AxisTicks_free(t); }
  } release{&c};
  AxisTicks t;
  t.positions.assign(c.positions, c.positions + c.n);
  t.labels.reserve(c.n);
  for (std::size_t i = 0; i < c.n; ++i) t.labels.emplace_back(c.labels[i]);
  return t;
}

} // namespace datamunge::graphics
