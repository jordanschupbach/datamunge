/// @file consensus_plots.cpp
/// @brief Consensus matrix ordering, CDF, delta area and PAC (wrapper over consensus_plots.h).

#include <datamunge/stats/consensus_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/consensus_plots.h>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::stats {

namespace {
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}
std::vector<datamunge_cmat_f64> cviews(const std::vector<linalg::DenseMatrix<double>>& ms) {
  std::vector<datamunge_cmat_f64> out;
  out.reserve(ms.size());
  for (const auto& m : ms) out.push_back(cview(m));
  return out;
}
} // namespace

std::vector<std::size_t> consensus_order(const linalg::DenseMatrix<double>& M) {
  std::vector<std::size_t> order(M.rows());
  base::check(datamunge_stats_consensus_order(cview(M), order.data()));
  return order;
}

std::pair<std::vector<double>, std::vector<double>> consensus_cdf(const linalg::DenseMatrix<double>& M) {
  double* x = nullptr;
  double* y = nullptr;
  std::size_t n = 0;
  base::check(datamunge_stats_consensus_cdf(cview(M), &x, &y, &n));
  const std::unique_ptr<double, decltype(&datamunge_free)> hx(x, &datamunge_free), hy(y, &datamunge_free);
  return {std::vector<double>(x, x + n), std::vector<double>(y, y + n)};
}

double consensus_cdf_area(const linalg::DenseMatrix<double>& M) {
  double a = 0;
  base::check(datamunge_stats_consensus_cdf_area(cview(M), &a));
  return a;
}

std::vector<double> consensus_delta_area(const std::vector<double>& A) {
  std::vector<double> d(A.size());
  base::check(datamunge_stats_consensus_delta_area(A.data(), A.size(), d.data()));
  return d;
}

double proportion_ambiguous(const linalg::DenseMatrix<double>& M, double lo, double hi) {
  double out = 0;
  base::check(datamunge_stats_proportion_ambiguous(cview(M), lo, hi, &out));
  return out;
}

graphics::RPlot plot_consensus_matrix(const linalg::DenseMatrix<double>& M, const std::string& title, const std::vector<std::string>& names) {
  const graphics::detail::TextArray n(names);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_consensus_matrix(b.c(), cview(M), base::text(title), n.data(), n.size()));
  return plot;
}

graphics::RPlot plot_consensus_cdf(const std::vector<std::size_t>& ks, const std::vector<linalg::DenseMatrix<double>>& ms) {
  const auto v = cviews(ms);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_consensus_cdf(b.c(), ks.data(), ks.size(), v.data(), v.size()));
  return plot;
}

graphics::RPlot plot_consensus_delta_area(const std::vector<std::size_t>& ks, const std::vector<linalg::DenseMatrix<double>>& ms) {
  const auto v = cviews(ms);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_consensus_delta_area(b.c(), ks.data(), ks.size(), v.data(), v.size()));
  return plot;
}

} // namespace datamunge::stats
