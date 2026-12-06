/// @file margin_plots.cpp
/// @brief DataFrame, option and layout adapters for native margin diagnostics.

#include <datamunge/stats/margin_plots.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/margin_plots.h>

#include "../plot/detail/builder.hpp"

#include <array>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

/// @brief Container and DataFrame adaptations shared by the figure wrappers.
namespace {

/// @brief Copies signs into the C view's exact integer type.
std::vector<std::int32_t> signs(const std::vector<int>& sign) {
  return {sign.begin(), sign.end()};
}

/// @brief Copies nonzero update or support flags without depending on char signedness.
std::vector<std::uint8_t> flags(const std::vector<char>& values) {
  return {values.begin(), values.end()};
}

/// @brief Copies a packed grid into the public C++ row representation.
std::vector<std::vector<double>> matrix_rows(const linalg::DenseMatrix<double>& matrix) {
  std::vector<std::vector<double>> result;
  result.reserve(matrix.rows());
  for (std::size_t i = 0; i < matrix.rows(); ++i) result.push_back(matrix.row(i));
  return result;
}

/// @brief Cached fold frames, so each candidate uses exactly the same input rows.
struct SVMFolds {
  const dstruct::DataFrame& data; ///< Complete source frame.
  const std::string& formula;    ///< Formula resolved independently in each training fold.
  SVMOptions options;            ///< Shared fit controls before applying cost and gamma.
  std::vector<std::pair<dstruct::DataFrame, dstruct::DataFrame>> frames; ///< Training and test frames by fold.
};

/// @brief Converts fold row views and fits the C-backed SVM on a formula-specific DataFrame.
datamunge_status svm_fit(void* user, double cost, double gamma, std::size_t fold, datamunge_cvec_sz train,
                        datamunge_cvec_sz test, double* error, std::size_t* support) noexcept {
  return base::guard([&] {
    auto& state = *static_cast<SVMFolds*>(user);
    if (fold == state.frames.size()) {
      auto tr = state.data.take_rows(std::vector<std::size_t>(train.data, train.data + train.size));
      auto te = state.data.take_rows(std::vector<std::size_t>(test.data, test.data + test.size));
      state.frames.emplace_back(std::move(tr), std::move(te));
    }
    const auto& [tr, te] = state.frames[fold];
    auto opt = state.options;
    opt.cost = cost;
    opt.gamma = gamma;
    const SVM model(tr, state.formula, opt);
    *error = model.error(te);
    *support = model.num_support_vectors();
  });
}

/// @brief Carries DataFrame and formula inputs for fold-specific k-NN fitting.
struct KNNFolds {
  const dstruct::DataFrame& data; ///< Full training frame.
  const std::string& formula;    ///< Model formula.
  const std::string& response;   ///< Response column name.
  KNNClassifierOptions options;  ///< Base fit options.
};

/// @brief Computes label mismatches using the established string-column extraction.
double knn_error(const KNNClassifier& model, const dstruct::DataFrame& data, const std::string& response) {
  const auto predicted = model.predict(data);
  const auto actual = data.get_column<std::string>(response).values();
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < predicted.size(); ++i) wrong += predicted[i] != actual[i];
  return static_cast<double>(wrong) / static_cast<double>(predicted.size());
}

/// @brief Fits one formula-based k-NN configuration and supplies the fold errors.
datamunge_status knn_fit(void* user, double k, const std::size_t* train, std::size_t n_train,
                         const std::size_t* test, std::size_t n_test, double scores[2]) noexcept {
  return base::guard([&] {
    const auto& state = *static_cast<KNNFolds*>(user);
    auto opt = state.options;
    opt.k = static_cast<std::size_t>(k);
    const auto tr = state.data.take_rows(std::vector<std::size_t>(train, train + n_train));
    const auto te = state.data.take_rows(std::vector<std::size_t>(test, test + n_test));
    const KNNClassifier model(tr, state.formula, opt);
    scores[0] = knn_error(model, tr, state.response);
    scores[1] = knn_error(model, te, state.response);
  });
}

} // namespace

RPlot plot_margin(const std::vector<double>& gx, const std::vector<double>& gy, const std::vector<std::vector<double>>& f,
                  const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& sign,
                  const std::vector<char>& support, const std::vector<double>& point_f, const MarginPlotOptions& o) {
  const auto rows = graphics::detail::rows(f);
  const auto class_signs = signs(sign);
  const auto marked = flags(support);
  const datamunge_stats_MarginPlot in{base::cview(gx), base::cview(gy), rows.data(), rows.size(),
      base::cview(x), base::cview(y), base::cview(class_signs), base::cview(marked), base::cview(point_f),
      base::cview(o.extra_levels), base::text(o.negative_name), base::text(o.positive_name), base::text(o.x_label),
      base::text(o.y_label), base::text(o.title)};
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_margin(builder.c(), &in));
  return plot;
}

SVMGridSearch svm_grid_search(const dstruct::DataFrame& data, const std::string& formula, const std::vector<double>& costs,
                              const std::vector<double>& gammas, SVMOptions base, std::size_t folds, std::uint64_t seed) {
  const std::size_t rows = gammas.size(), cols = costs.size();
  linalg::DenseMatrix<double> accuracy(rows, cols, 0.0), se(rows, cols, 0.0), support(rows, cols, 0.0);
  datamunge_stats_SVMGrid grid{datamunge_cvec_f64_of(costs.data(), cols), datamunge_cvec_f64_of(gammas.data(), rows),
      datamunge_mat_f64_of(accuracy.data().data(), rows, cols), datamunge_mat_f64_of(se.data().data(), rows, cols),
      datamunge_mat_f64_of(support.data().data(), rows, cols), 0, 0};
  SVMFolds state{data, formula, base, {}};
  base::check(datamunge_stats_svm_grid_search(data.nrows(), folds, seed, svm_fit, &state, &grid));
  return {costs, gammas, matrix_rows(accuracy), matrix_rows(se), matrix_rows(support), grid.best_gamma, grid.best_cost};
}

RLayout plot_svm_grid(const SVMGridSearch& s) {
  const auto accuracy_rows = graphics::detail::rows(s.accuracy), support_rows = graphics::detail::rows(s.support);
  const datamunge_stats_SVMGridView in{base::cview(s.costs), base::cview(s.gammas),
      accuracy_rows.data(), accuracy_rows.size(), support_rows.data(), support_rows.size(), s.best_gamma, s.best_cost};
  auto a = RPlot::create(), b = RPlot::create();
  graphics::detail::Builder first(a), second(b);
  base::check(datamunge_stats_plot_svm_grid(first.c(), second.c(), &in));
  auto layout = RLayout::create(1, 2);
  layout.add(a).add(b).size(1300, 520).fit_panels();
  return layout;
}

RPlot plot_kernel_matrix(const linalg::DenseMatrix<double>& K, const std::vector<std::string>& labels, const std::string& title) {
  const graphics::detail::TextArray text(labels);
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_kernel_matrix(builder.c(), datamunge_cmat_f64_of(K.data().data(), K.rows(), K.cols()),
      text.data(), text.size(), base::text(title)));
  return plot;
}

RLayout plot_neighbors(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::string>& labels,
                       double qx, double qy, const std::vector<std::size_t>& nb, const std::vector<double>& dist,
                       const NeighborPlotOptions& o) {
  const graphics::detail::TextArray text(labels);
  const datamunge_stats_NeighborPlot in{base::cview(x), base::cview(y), text.data(), text.size(), qx, qy,
      datamunge_cvec_sz_of(nb.data(), nb.size()), base::cview(dist), o.x_scale, o.y_scale, o.zoom, o.weighted,
      base::text(o.x_label), base::text(o.y_label), base::text(o.title)};
  auto left = RPlot::create(), right = RPlot::create();
  graphics::detail::Builder points(left), votes(right);
  base::check(datamunge_stats_plot_neighbors(points.c(), votes.c(), &in));
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).size(1150, 500).fit_panels();
  return layout;
}

ValidationCurve knn_validation_curve(const dstruct::DataFrame& data, const std::string& formula, const std::vector<double>& ks,
                                     KNNClassifierOptions base, std::size_t folds, std::uint64_t seed) {
  base::check(datamunge_stats_knn_values_check(base::cview(ks)));
  const std::string response = Formula(formula).response_name();
  KNNFolds state{data, formula, response, base};
  datamunge_stats_ValidationCurve c{};
  base::Handle<datamunge_stats_ValidationCurve, datamunge_stats_ValidationCurve_free> arrays(&c);
  base::check(datamunge_stats_knn_validation_curve(data.nrows(), base::cview(ks), folds, seed, knn_fit, &state, &c));
  const auto n = c.count;
  return {{c.params, c.params + n}, {c.train_mean, c.train_mean + n}, {c.train_sd, c.train_sd + n},
      {c.valid_mean, c.valid_mean + n}, {c.valid_se, c.valid_se + n}, c.best, c.one_se};
}

RPlot plot_linear_boundary(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& label,
                           const std::vector<LinearBoundary>& bs, const std::string& x_label, const std::string& y_label,
                           const std::string& negative_name, const std::string& positive_name) {
  const auto class_signs = signs(label);
  std::vector<datamunge_stats_LinearBoundary> boundaries;
  boundaries.reserve(bs.size());
  for (const auto& b : bs) boundaries.push_back({base::text(b.name), b.w1, b.w2, b.b});
  const std::array names{base::text(x_label), base::text(y_label), base::text(negative_name), base::text(positive_name)};
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_linear_boundary(builder.c(), base::cview(x), base::cview(y), base::cview(class_signs),
      boundaries.data(), boundaries.size(), names.data()));
  return plot;
}

RPlot plot_linear_weights(const std::vector<std::string>& names, const std::vector<LinearWeights>& models, bool normalize) {
  const graphics::detail::TextArray text(names);
  std::vector<datamunge_stats_LinearWeights> weights;
  weights.reserve(models.size());
  for (const auto& model : models) weights.push_back({base::text(model.name), base::cview(model.values)});
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_stats_plot_linear_weights(builder.c(), text.data(), text.size(), weights.data(), weights.size(), normalize));
  return plot;
}

RLayout plot_online_learning(const std::vector<char>& mistake, const std::vector<std::vector<double>>& w, const OnlineLearningOptions& o) {
  const auto updates = flags(mistake);
  const auto rows = graphics::detail::rows(w);
  const graphics::detail::TextArray names(o.weight_names);
  const datamunge_stats_OnlineLearningPlot in{base::cview(updates), rows.data(), rows.size(), names.data(), names.size(),
      o.examples_per_epoch, o.max_points};
  auto a = RPlot::create(), b = RPlot::create(), c = RPlot::create();
  graphics::detail::Builder ma(a), wb(b), dc(c);
  base::check(datamunge_stats_plot_online_learning(ma.c(), wb.c(), dc.c(), &in));
  auto layout = RLayout::create(1, 3);
  layout.add(a).add(b).add(c).size(1500, 460).fit_panels();
  return layout;
}

} // namespace datamunge::stats
