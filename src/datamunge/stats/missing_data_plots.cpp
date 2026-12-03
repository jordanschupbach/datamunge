/// @file missing_data_plots.cpp
/// @brief Missingness pattern matrix and observed-against-imputed densities: wrappers over
/// missing_data_plots.h.

#include <datamunge/stats/missing_data_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/missing_data_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RPlot;

namespace {

datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

RPlot plot_missing_pattern(const linalg::DenseMatrix<double>& data, const std::vector<std::string>& names) {
  const graphics::detail::TextArray nm(names);
  auto plot = RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_missing_pattern(b.c(), cview(data), nm.data(), nm.size()));
  return plot;
}

RPlot plot_imputed_distributions(const linalg::DenseMatrix<double>& data, const MiceResult& result, std::size_t column,
                                 const std::string& name) {
  std::vector<datamunge_cmat_f64> completed;
  completed.reserve(result.completed.size());
  for (const auto& c : result.completed) completed.push_back(cview(c));
  auto p = RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_imputed_distributions(b.c(), cview(data), completed.data(), completed.size(),
                                                         column, datamunge_text{name.data(), name.size()}));
  return p;
}

} // namespace datamunge::stats
