/// @file membership_plots.cpp
/// @brief Shaded membership scatter and stacked membership bars (wrapper over membership_plots.h).

#include <datamunge/stats/membership_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/membership_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

graphics::RGBA membership_color(const std::vector<double>& u) {
  datamunge_plot_RGB out{};
  base::check(datamunge_stats_membership_color(u.data(), u.size(), &out));
  return graphics::detail::cpp(out);
}

graphics::RPlot plot_membership_points(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::vector<double>>& U,
                                       const std::vector<double>& cx, const std::vector<double>& cy, double crisp, const std::string& x_label,
                                       const std::string& y_label) {
  const auto rows = graphics::detail::rows(U);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_membership_points(b.c(), x.data(), x.size(), y.data(), y.size(), rows.data(), rows.size(),
                                                     cx.data(), cx.size(), cy.data(), cy.size(), crisp, base::text(x_label),
                                                     base::text(y_label)));
  return plot;
}

graphics::RPlot plot_membership_bars(const std::vector<std::vector<double>>& U) {
  const auto rows = graphics::detail::rows(U);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_membership_bars(b.c(), rows.data(), rows.size()));
  return plot;
}

} // namespace datamunge::stats
