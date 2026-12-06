/// @file jackknife_analysis.cpp
/// @brief C++ callback and graphics ownership for the native jackknife analysis.
#include <datamunge/stats/jackknife_analysis.hpp>
#include <datamunge/stats/jackknife_analysis.h>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::stats {

SampleStatistic jackknife_statistic(JackknifeStatistic kind) {
  datamunge_stats_SampleStatistic statistic = nullptr;
  base::check(datamunge_stats_jackknife_statistic(static_cast<int>(kind), &statistic));
  return [statistic](const std::vector<double>& values) {
    double out;
    base::check(statistic(values.data(), values.size(), &out, nullptr));
    return out;
  };
}

graphics::Diagram jackknife_deletion_diagram(const std::vector<double>& sample, const JackknifeResult& result,
                                             std::size_t deleted, std::size_t max_elements) {
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_stats_jackknife_deletion_diagram(base::cview(sample), result.estimate,
      base::cview(result.leave_one_out), base::cview(result.pseudo_values), deleted, max_elements, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

graphics::RPlot jackknife_influence_plot(const std::vector<double>& sample, const JackknifeResult& result,
                                        std::size_t max_elements) {
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_jackknife_influence_plot(builder.c(), base::cview(sample), result.estimate,
        base::cview(result.leave_one_out), max_elements));
  }
  return plot;
}

} // namespace datamunge::stats
