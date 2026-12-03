/// @file mixture_plots.cpp
/// @brief Gaussian mixture ellipses, information-criterion curves and classification uncertainty
///        (wrapper over mixture_plots.h).

#include <datamunge/stats/mixture_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/mixture_plots.h>

#include "../plot/detail/builder.hpp"

#include <cstddef>
#include <memory>

namespace datamunge::stats {

static_assert(sizeof(GaussianComponent2D) == sizeof(datamunge_stats_GaussianComponent2D));
static_assert(offsetof(GaussianComponent2D, weight) == offsetof(datamunge_stats_GaussianComponent2D, weight));
static_assert(offsetof(GaussianComponent2D, mean_x) == offsetof(datamunge_stats_GaussianComponent2D, mean_x));
static_assert(offsetof(GaussianComponent2D, mean_y) == offsetof(datamunge_stats_GaussianComponent2D, mean_y));
static_assert(offsetof(GaussianComponent2D, var_x) == offsetof(datamunge_stats_GaussianComponent2D, var_x));
static_assert(offsetof(GaussianComponent2D, cov_xy) == offsetof(datamunge_stats_GaussianComponent2D, cov_xy));
static_assert(offsetof(GaussianComponent2D, var_y) == offsetof(datamunge_stats_GaussianComponent2D, var_y));

namespace {
const datamunge_stats_GaussianComponent2D* c(const GaussianComponent2D* p) noexcept {
  return reinterpret_cast<const datamunge_stats_GaussianComponent2D*>(p);
}
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}
} // namespace

std::pair<std::vector<double>, std::vector<double>> gaussian_ellipse(const GaussianComponent2D& comp, double mass, std::size_t segments) {
  double* x = nullptr;
  double* y = nullptr;
  base::check(datamunge_stats_gaussian_ellipse(c(&comp), mass, segments, &x, &y));
  const std::unique_ptr<double, decltype(&datamunge_free)> hx(x, &datamunge_free), hy(y, &datamunge_free);
  return {std::vector<double>(x, x + segments + 1), std::vector<double>(y, y + segments + 1)};
}

graphics::RPlot plot_mixture_components(const std::vector<double>& x, const std::vector<double>& y, const std::vector<GaussianComponent2D>& comps,
                                        const linalg::DenseMatrix<double>& resp, const std::string& x_label, const std::string& y_label) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_mixture_components(b.c(), x.data(), x.size(), y.data(), y.size(), c(comps.data()), comps.size(),
                                                      cview(resp), base::text(x_label), base::text(y_label)));
  return plot;
}

graphics::RPlot plot_information_criterion(const std::vector<ModelScore>& scores, const std::string& criterion, bool lower, const std::string& size_label) {
  std::vector<datamunge_stats_ModelScore> s;
  s.reserve(scores.size());
  for (const auto& m : scores) s.push_back({base::text(m.family), m.size, m.score});
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_information_criterion(b.c(), s.data(), s.size(), base::text(criterion), lower,
                                                         base::text(size_label)));
  return plot;
}

std::vector<double> classification_uncertainty(const linalg::DenseMatrix<double>& r) {
  std::vector<double> u(r.rows());
  base::check(datamunge_stats_classification_uncertainty(cview(r), u.data()));
  return u;
}

graphics::RPlot plot_classification_uncertainty(const std::vector<double>& x, const std::vector<double>& y, const linalg::DenseMatrix<double>& resp,
                                                double threshold, const std::string& x_label, const std::string& y_label) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_classification_uncertainty(b.c(), x.data(), x.size(), y.data(), y.size(), cview(resp), threshold,
                                                              base::text(x_label), base::text(y_label)));
  return plot;
}

} // namespace datamunge::stats
