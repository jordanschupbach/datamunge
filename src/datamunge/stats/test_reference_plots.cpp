/// @file test_reference_plots.cpp
/// @brief Null distribution, rejection region and observed statistic (wrapper over the C API in
///        test_reference_plots.h).

#include <datamunge/stats/test_reference_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/test_reference_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

graphics::RPlot test_reference_plot(const NullReference& reference, double statistic, Alternative alternative,
                                    double alpha, const std::string& statistic_name) {
  const datamunge_stats_NullReference r{static_cast<datamunge_stats_NullReferenceFamily>(reference.family),
                                        reference.df1,
                                        reference.df2,
                                        reference.support.data(),
                                        reference.support.size(),
                                        reference.mass.data(),
                                        reference.mass.size(),
                                        reference.symmetric ? 1 : 0};
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_test_reference_plot(b.c(), &r, statistic,
                                                  static_cast<datamunge_stats_Alternative>(alternative), alpha,
                                                  base::text(statistic_name)));
  return result;
}

} // namespace datamunge::stats
