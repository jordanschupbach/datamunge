/// @file recommender_plots.cpp
/// @brief Latent-factor maps and precision at k (wrapper over recommender_plots.h).

#include <datamunge/stats/recommender_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/recommender_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

namespace {
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}
} // namespace

graphics::RPlot plot_latent_factors(const linalg::DenseMatrix<double>& U, const linalg::DenseMatrix<double>& V, const LatentFactorPlotOptions& o) {
  const graphics::detail::TextArray labels(o.item_labels);
  datamunge_stats_LatentFactorPlotOptions c = datamunge_stats_LatentFactorPlotOptions_default();
  c.factor_x = o.factor_x;
  c.factor_y = o.factor_y;
  c.item_values = o.item_values.data();
  c.n_item_values = o.item_values.size();
  c.item_value_label = base::text(o.item_value_label);
  c.item_labels = labels.data();
  c.n_item_labels = labels.size();
  c.title = base::text(o.title);
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_latent_factors(b.c(), view(U), view(V), &c));
  return p;
}

PrecisionAtK precision_at_k(const std::string& name, const std::vector<std::vector<double>>& S, const std::vector<std::vector<int>>& R, std::size_t K) {
  const auto scores = graphics::detail::rows(S);
  std::vector<datamunge_cvec_i32> relevant;
  relevant.reserve(R.size());
  for (const auto& r : R) relevant.push_back(datamunge_cvec_i32_of(r.data(), r.size()));
  struct Owner {
    datamunge_stats_PrecisionAtK c{};
    ~Owner() { datamunge_stats_PrecisionAtK_free(&c); }
  } owner;
  base::check(datamunge_stats_precision_at_k(scores.data(), scores.size(), relevant.data(), relevant.size(), K, &owner.c));
  return PrecisionAtK{name, std::vector<double>(owner.c.precision, owner.c.precision + owner.c.max_k),
                      std::vector<std::size_t>(owner.c.users, owner.c.users + owner.c.max_k)};
}

graphics::RPlot plot_precision_at_k(const std::vector<PrecisionAtK>& curves, double baseline) {
  std::vector<datamunge_stats_PrecisionAtKView> views;
  views.reserve(curves.size());
  for (const auto& c : curves) views.push_back({base::text(c.name), c.precision.data(), c.precision.size()});
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_stats_plot_precision_at_k(b.c(), views.data(), views.size(), baseline));
  return p;
}

} // namespace datamunge::stats
