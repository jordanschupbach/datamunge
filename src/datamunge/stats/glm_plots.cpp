/// @file glm_plots.cpp
/// @brief Figures for generalized linear, count, ordinal, multinomial, beta, Dirichlet, Tweedie and GEE fits.

#include <datamunge/stats/glm_plots.h>
#include <datamunge/stats/glm_plots.hpp>

#include "glm_family.hpp"
#include "glm_impl.hpp"
#include "model_plot_helpers.hpp"

#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/lowess.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Borrows and exposes GLM state used by formula probability plots.
struct GLMPlotAccess {
  /// @brief Borrows the fitted inverse information without copying.
  static datamunge_cmat_f64 inverse(const GLM& fit) {
    const auto& matrix = fit.xtx_inverse_;
    return datamunge_cmat_f64_of(matrix.data().data(), matrix.rows(), matrix.cols());
  }
};

namespace plot_detail {

/// @brief Borrows the native classifier for the duration of a decision plot.
struct DiscriminantPlotAccess {
  /// @brief Returns the fitted classifier without transferring ownership.
  static const datamunge_stats_RegularizedDiscriminantFit* native(const RegularizedDiscriminantFit& model) {
    return model.fit_.get();
  }
};

} // namespace plot_detail

namespace {

using namespace plot_detail;
using linalg::DenseMatrix;

/// @brief Uniform value in (0, 1) from a 64-bit Mersenne twister (portable across standard libraries).
double uniform01(std::mt19937_64& rng) {
  return (static_cast<double>(rng() >> 11) + 0.5) * 0x1.0p-53;
}

/// @brief Builds a diagnostic panel through its C builder.
template <class F>
RPlot build_panel(F&& draw) {
  auto plot = RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(draw(builder.c()));
  }
  return plot;
}

/// @brief Borrows a contiguous model column or residual vector for the native diagnostics.
datamunge_cvec_f64 view(const std::vector<double>& values) {
  return datamunge_cvec_f64_of(values.data(), values.size());
}

/// @brief Adapts fitted GLM columns and separately retained prior weights.
datamunge_stats_GLMResidualData diagnostic_data(const GLM& fit, const std::vector<double>& prior_weight) {
  static_assert(static_cast<int>(GLMFamily::Gaussian) == DATAMUNGE_STATS_GLM_GAUSSIAN &&
                static_cast<int>(GLMFamily::Binomial) == DATAMUNGE_STATS_GLM_BINOMIAL &&
                static_cast<int>(GLMFamily::Poisson) == DATAMUNGE_STATS_GLM_POISSON &&
                static_cast<int>(GLMFamily::Gamma) == DATAMUNGE_STATS_GLM_GAMMA);
  return {view(fit.fitted_values()), view(fit.response()), view(prior_weight),
          static_cast<datamunge_stats_GLMFamily>(fit.family()), fit.dispersion()};
}

/// @brief Draws a normal QQ plot and its identity line using the native panel builder.
RPlot normal_qq(const std::vector<double>& values, const std::string& title) {
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_normal_qq(plot, values.data(), values.size(), base::text(title));
  });
}

/// @brief Borrows the row-major design of a fitted model.
datamunge_cmat_f64 view(const DenseMatrix<double>& design) {
  return datamunge_cmat_f64_of(design.data().data(), design.rows(), design.cols());
}

/// @brief Borrows the proportional-odds data used by the C diagnostics.
datamunge_stats_OrdinalPlotFit ordinal_plot_fit(const OrdinalRegressionResult& fit) {
  return {view(fit.cutpoints), view(fit.coefficients), fit.levels.size(), view(fit.covariance)};
}

/// @brief Borrows the formula fit until its marginal probability plot has been built.
datamunge_stats_GLMFormulaPlotFit probability_fit(const GLM& fit) {
  return {nullptr, view(fit.coefficients()), GLMPlotAccess::inverse(fit), view(fit.response()), fit.kept_rows().data(),
          fit.dispersion(), fit.degrees_of_freedom(), detail::native_family(fit.family()),
          detail::native_link(fit.options().binomial_link)};
}

} // namespace

// ---------------------------------------------------------------- binned residuals

BinnedResiduals binned_residuals(const std::vector<double>& fitted, const std::vector<double>& observed,
                                 std::size_t bins, const std::vector<double>& variance) {
  datamunge_stats_BinnedResiduals b{};
  const base::Handle<datamunge_stats_BinnedResiduals, datamunge_stats_BinnedResiduals_clear> guard(&b);
  base::check(datamunge_stats_binned_residuals(view(fitted), view(observed), bins, view(variance), &b));
  const auto n = b.count;
  return {{b.fitted, b.fitted + n}, {b.residual, b.residual + n},
          {b.bound, b.bound + n}, {b.size, b.size + n}};
}

RPlot plot_binned_residuals(const BinnedResiduals& b) {
  const auto n = b.fitted.size();
  if (b.residual.size() < n || b.bound.size() < n)
    throw std::invalid_argument("plot_binned_residuals: one residual and bound per bin");
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_binned_residuals(plot, b.fitted.data(), b.residual.data(), b.bound.data(), n);
  });
}

RPlot plot_binned_residuals(const GLM& fit, std::size_t bins) {
  const auto weight = fit.prior_weights();
  const auto data = diagnostic_data(fit, weight);
  datamunge_stats_BinnedResiduals b{};
  const base::Handle<datamunge_stats_BinnedResiduals, datamunge_stats_BinnedResiduals_clear> guard(&b);
  base::check(datamunge_stats_glm_binned_residuals(&data, bins, &b));
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_binned_residuals(plot, b.fitted, b.residual, b.bound, b.count);
  });
}

// ---------------------------------------------------------------- randomized quantile residuals

std::vector<double> randomized_quantile_residuals(const std::vector<double>& cdf_below,
                                                  const std::vector<double>& cdf_at, std::uint64_t seed) {
  std::vector<double> out(cdf_at.size());
  base::check(datamunge_stats_randomized_quantile_residuals(view(cdf_below), view(cdf_at), seed, out.data()));
  return out;
}

std::vector<double> randomized_quantile_residuals(const GLM& fit, std::uint64_t seed) {
  const auto weight = fit.prior_weights();
  const auto data = diagnostic_data(fit, weight);
  std::vector<double> out(data.fitted.size);
  base::check(datamunge_stats_glm_quantile_residuals(&data, seed, out.data()));
  return out;
}

RLayout plot_quantile_residuals(const std::vector<double>& fitted, const std::vector<double>& residuals) {
  if (fitted.size() != residuals.size())
    throw std::invalid_argument("plot_quantile_residuals: need at least three matching values");
  auto a = build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_quantile_residuals(plot, fitted.data(), residuals.data(), fitted.size());
  });
  auto b = normal_qq(residuals, "Normal QQ of quantile residuals");
  auto layout = RLayout::create(1, 2);
  layout.add(a).add(b).size(1100, 460).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- half-normal envelope

/// @brief Callback adapters for half-normal envelopes.
namespace {
/// @brief Borrows a C++ residual simulation and translates its exceptions through the C boundary.
struct ResidualSimulation {
  const std::function<std::vector<double>(std::size_t)>& simulate; ///< User simulation.

  /// @brief Writes one simulated sample into the C envelope builder's borrowed buffer.
  static datamunge_status run(void* context, std::size_t index, double* values, std::size_t count) {
    return base::guard([&] {
      const auto sample = static_cast<ResidualSimulation*>(context)->simulate(index);
      if (sample.size() != count)
        throw std::invalid_argument("half_normal_envelope: a simulation returned the wrong number of residuals");
      std::copy(sample.begin(), sample.end(), values);
    });
  }
};

/// @brief Supplies identical draws for callers of the historical C++ overload.
datamunge_status legacy_glm_draw(void* context, datamunge_stats_GLMFamily family, int grouped,
    double mean, double weight, double dispersion, double* out) {
  return base::guard([&] {
    auto& rng = *static_cast<std::mt19937_64*>(context);
    switch (family) {
      case DATAMUNGE_STATS_GLM_BINOMIAL:
        *out = grouped ? static_cast<double>(std::binomial_distribution<long>(std::lround(weight), mean)(rng))
                       : (uniform01(rng) < mean ? 1.0 : 0.0);
        break;
      case DATAMUNGE_STATS_GLM_POISSON:
        *out = static_cast<double>(std::poisson_distribution<long>(mean)(rng));
        break;
      case DATAMUNGE_STATS_GLM_GAMMA:
        *out = std::gamma_distribution<double>(weight / dispersion, mean * dispersion / weight)(rng);
        break;
      default:
        *out = std::normal_distribution<double>(mean, std::sqrt(dispersion / weight))(rng);
        break;
    }
  });
}

/// @brief Copies an owned native envelope into its public C++ result.
HalfNormalEnvelope copy_envelope(const datamunge_stats_HalfNormalEnvelope& e) {
  const auto n = e.count;
  return {.quantile = {e.quantile, e.quantile + n}, .observed = {e.observed, e.observed + n},
          .lower = {e.lower, e.lower + n}, .median = {e.median, e.median + n},
          .upper = {e.upper, e.upper + n}, .order = {e.order, e.order + n}, .level = e.level};
}
} // namespace

HalfNormalEnvelope half_normal_envelope(const std::vector<double>& residuals,
                                        const std::function<std::vector<double>(std::size_t)>& simulate,
                                        std::size_t simulations, double level) {
  datamunge_stats_HalfNormalEnvelope e{};
  const base::Handle<datamunge_stats_HalfNormalEnvelope, datamunge_stats_HalfNormalEnvelope_clear> guard(&e);
  ResidualSimulation call{simulate};
  base::check(datamunge_stats_half_normal_envelope(residuals.data(), residuals.size(), ResidualSimulation::run,
      &call, simulations, level, &e));
  return copy_envelope(e);
}

HalfNormalEnvelope half_normal_envelope(const GLM& fit, const dstruct::DataFrame& data, std::size_t simulations,
                                        std::uint64_t seed) {
  const auto& response = fit.design().response_name;
  if (response.empty() || !data.has_column(response))
    throw std::invalid_argument("half_normal_envelope: response column not found in data");
  static_cast<void>(data.get_column(response));
  const auto& options = fit.options();
  const auto weights = fit.prior_weights();
  const auto model = diagnostic_data(fit, weights);
  const datamunge_stats_GLMOptions native{detail::native_family(options.family),
      detail::native_link(options.binomial_link), options.max_iter, options.tol, 0, nullptr, nullptr};
  const datamunge_text trials = options.trials_column ? base::text(*options.trials_column) : datamunge_text{};
  const datamunge_text prior = options.weights_column ? base::text(*options.weights_column) : datamunge_text{};
  const datamunge_stats_GLMEnvelopeRefit refit{nullptr, nullptr, &native, options.trials_column ? &trials : nullptr,
      options.weights_column ? &prior : nullptr, fit.kept_rows().data()};
  std::mt19937_64 rng(seed);
  datamunge_stats_HalfNormalEnvelope envelope{};
  const base::Handle<datamunge_stats_HalfNormalEnvelope, datamunge_stats_HalfNormalEnvelope_clear> guard(&envelope);
  detail::refit_glm_envelope_frame(data, base::text(fit.formula_text()), refit, model,
      fit.standardized_residuals().data(), simulations, legacy_glm_draw, &rng, &envelope);
  return copy_envelope(envelope);
}

RPlot plot_half_normal(const HalfNormalEnvelope& e, const std::vector<std::string>& labels) {
  const auto n = e.observed.size();
  if (e.quantile.size() < n || e.lower.size() < n || e.median.size() < n || e.upper.size() < n ||
      (!labels.empty() && e.order.size() < n))
    throw std::invalid_argument("plot_half_normal: one quantile and interval per residual");
  const graphics::detail::TextArray text(labels);
  const datamunge_stats_HalfNormalEnvelopeView plot_data{e.quantile.data(), e.observed.data(), e.lower.data(),
      e.median.data(), e.upper.data(), e.order.data(), n, e.level};
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_half_normal(plot, &plot_data, text.data(), text.size());
  });
}

// ---------------------------------------------------------------- fitted probabilities

RPlot plot_logistic_curve(const GLM& fit, const dstruct::DataFrame& data, const std::string& x, double level) {
  auto plot = RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    detail::plot_glm_formula_frame(builder.c(), data, fit.design(), probability_fit(fit), base::text(x),
                                   nullptr, 0, level);
  }
  return plot;
}

RPlot plot_logistic_surface(const GLM& fit, const dstruct::DataFrame& data, const std::string& x,
                            const std::string& y, std::size_t resolution) {
  auto plot = RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    const auto vertical = base::text(y);
    detail::plot_glm_formula_frame(builder.c(), data, fit.design(), probability_fit(fit), base::text(x),
                                   &vertical, resolution, 0);
  }
  return plot;
}

// ---------------------------------------------------------------- odds ratios

/// @brief Copies native terms and their borrowed labels into the public C++ result.
static CoefficientSet copy_coefficient_set(std::string model,
    const std::vector<datamunge_stats_CoefficientEstimateView>& terms, std::size_t count) {
  CoefficientSet result{std::move(model), {}};
  result.terms.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& term = terms[i];
    result.terms.push_back({std::string(term.term.data, term.term.size), term.estimate, term.lower, term.upper});
  }
  return result;
}

CoefficientSet coefficient_set(const GLM& fit, std::string model, double level, bool intercept) {
  const graphics::detail::TextArray labels(fit.coefficient_names());
  std::vector<datamunge_stats_CoefficientEstimateView> terms(labels.size());
  std::size_t count;
  base::check(datamunge_stats_glm_interval_terms(labels.data(), view(fit.coefficients()), view(fit.standard_errors()),
      detail::native_family(fit.family()), fit.degrees_of_freedom(), level, intercept, terms.data(), &count));
  return copy_coefficient_set(std::move(model), terms, count);
}

CoefficientSet coefficient_set(const FirthLogisticResult& fit, const std::vector<std::string>& names,
                               std::string model, bool intercept) {
  if (names.size() != fit.coefficients.size()) throw std::invalid_argument("coefficient_set: one name per coefficient");
  const graphics::detail::TextArray labels(names);
  std::vector<datamunge_stats_ProfileLikelihoodInterval> intervals;
  intervals.reserve(fit.intervals.size());
  for (const auto& interval : fit.intervals) {
    datamunge_stats_ProfileLikelihoodInterval native{};
    native.lower.value = interval.lower.value;
    native.upper.value = interval.upper.value;
    intervals.push_back(native);
  }
  std::vector<datamunge_stats_CoefficientEstimateView> terms(names.size());
  std::size_t count;
  base::check(datamunge_stats_firth_interval_terms(labels.data(), view(fit.coefficients), intervals.data(),
                                                   intervals.size(), intercept, terms.data(), &count));
  return copy_coefficient_set(std::move(model), terms, count);
}

CoefficientSet coefficient_set(const ConditionalLogisticResult& fit, const std::vector<std::string>& names,
                               std::string model, double level) {
  if (names.size() != fit.coefficients.size()) throw std::invalid_argument("coefficient_set: one name per coefficient");
  const graphics::detail::TextArray labels(names);
  std::vector<datamunge_stats_CoefficientEstimateView> terms(names.size());
  base::check(datamunge_stats_glm_wald_terms(labels.data(), view(fit.coefficients), view(fit.covariance),
                                            level, terms.data()));
  return copy_coefficient_set(std::move(model), terms, terms.size());
}

RPlot plot_odds_ratios(const std::vector<CoefficientSet>& models, const std::string& x_label) {
  std::vector<std::vector<datamunge_stats_CoefficientEstimateView>> terms(models.size());
  std::vector<datamunge_stats_CoefficientSetView> sets;
  sets.reserve(models.size());
  for (std::size_t i = 0; i < models.size(); ++i) {
    terms[i].reserve(models[i].terms.size());
    for (const auto& term : models[i].terms)
      terms[i].push_back({base::text(term.term), term.estimate, term.lower, term.upper});
    sets.push_back({base::text(models[i].model), terms[i].data(), terms[i].size()});
  }
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_odds_ratios(plot, sets.data(), sets.size(), base::text(x_label));
  });
}

// ---------------------------------------------------------------- count models

CountProbability poisson_probabilities(std::vector<double> mean) {
  return [mean = std::move(mean)](std::size_t i, std::size_t k) {
    return random::poisson_pdf(k, mean.at(i));
  };
}

CountProbability negative_binomial_probabilities(std::vector<double> mean, double alpha) {
  if (!(alpha >= 0)) throw std::invalid_argument("negative_binomial_probabilities: alpha must be nonnegative");
  return [mean = std::move(mean), parameters = datamunge_stats_glm_nb2_parameters(alpha)](std::size_t i, std::size_t k) {
    double p;
    base::check(datamunge_stats_glm_nb2_probability(k, mean.at(i), parameters, &p));
    return p;
  };
}

CountProbability zero_augmented_probabilities(const ZeroAugmentedCountResult& fit) {
  const auto mean = fit.fitted.count_mean;
  const auto pi = fit.fitted.zero_component_probability;
  const auto parameters = datamunge_stats_glm_nb2_parameters(fit.dispersion);
  const bool hurdle = fit.model == ZeroAugmentedCountModel::Hurdle;
  return [mean, pi, parameters, hurdle](std::size_t i, std::size_t k) {
    const double mu = mean.at(i), zero = pi.at(i);
    double p;
    base::check(datamunge_stats_glm_zero_augmented_probability(k, mu, parameters, zero, hurdle, &p));
    return p;
  };
}

/// @brief Adapters for count probabilities and rootogram data.
namespace {
/// @brief Borrows the C++ count callback and translates its exceptions through the C boundary.
struct CountProbabilityAdapter {
  const CountProbability& probability; ///< Probability of a count at a given observation.

  /// @brief Computes one probability for the C frequency accumulator.
  static datamunge_status run(void* context, std::size_t observation, std::size_t count, double* out) {
    return base::guard([&] {
      *out = static_cast<CountProbabilityAdapter*>(context)->probability(observation, count);
    });
  }
};

/// @brief Borrows rootogram arrays with matching lengths.
datamunge_stats_RootogramView rootogram_view(const Rootogram& r) {
  const auto n = r.count.size();
  if (r.observed.size() < n || r.expected.size() < n)
    throw std::invalid_argument("plot_rootogram: one observed and expected frequency per count");
  return {r.count.data(), r.observed.data(), r.expected.data(), n, base::text(r.model)};
}
} // namespace

Rootogram rootogram(const std::vector<std::size_t>& counts, const CountProbability& probability, std::string model,
                    std::size_t max_count) {
  datamunge_stats_Rootogram r{};
  const base::Handle<datamunge_stats_Rootogram, datamunge_stats_Rootogram_clear> guard(&r);
  CountProbabilityAdapter call{probability};
  base::check(datamunge_stats_rootogram(counts.data(), counts.size(), CountProbabilityAdapter::run, &call, max_count, &r));
  const auto n = r.size;
  return {std::move(model), {r.count, r.count + n}, {r.observed, r.observed + n}, {r.expected, r.expected + n}};
}

RPlot plot_rootogram(const Rootogram& r) {
  const auto input = rootogram_view(r);
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_rootogram(plot, &input);
  });
}

RLayout plot_rootograms(const std::vector<Rootogram>& rs) {
  std::vector<datamunge_stats_RootogramView> panels;
  panels.reserve(rs.size());
  for (const auto& r : rs) panels.push_back(rootogram_view(r));
  double lo, hi;
  base::check(datamunge_stats_rootogram_limits(panels.data(), panels.size(), &lo, &hi));
  const std::size_t cols = grid_cols(rs.size());
  const std::size_t rows = (rs.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (const auto& panel : panels) {
    auto p = build_panel([&](datamunge_plot_PlotBuilder* plot) {
      return datamunge_stats_plot_rootogram(plot, &panel);
    });
    p.y_limits(lo, hi);
    layout.add(p);
  }
  layout.title("Hanging rootograms: bars hang from the expected frequencies")
      .size(380 * cols + 40, 420 * rows + 40)
      .fit_panels();
  return layout;
}

MeanVariance mean_variance(const std::vector<double>& observed, const std::vector<double>& fitted, std::size_t groups) {
  if (observed.size() != fitted.size()) throw std::invalid_argument("mean_variance: sizes differ");
  if (groups == 0 || fitted.size() < groups) throw std::invalid_argument("mean_variance: fewer observations than groups");
  MeanVariance m{std::vector<double>(groups), std::vector<double>(groups), std::vector<std::size_t>(groups)};
  base::check(datamunge_stats_mean_variance(view(observed), view(fitted), groups, m.mean.data(), m.variance.data(),
                                           m.size.data()));
  return m;
}

/// @brief Bridge for the optional variance function overlays.
namespace {
/// @brief Evaluates a borrowed C++ variance function, preserving callback exceptions.
datamunge_status variance_at(void* context, double mean, double* out) {
  return base::guard([&] { *out = static_cast<const VarianceFunction*>(context)->variance(mean); });
}
} // namespace

RPlot plot_mean_variance(const MeanVariance& m, const std::vector<VarianceFunction>& curves) {
  std::vector<datamunge_stats_VarianceCurveView> native;
  native.reserve(curves.size());
  for (const auto& curve : curves)
    native.push_back({base::text(curve.label), variance_at, const_cast<VarianceFunction*>(&curve)});
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_mean_variance(plot, view(m.mean), view(m.variance), native.data(), native.size());
  });
}

// ---------------------------------------------------------------- separation

RPlot plot_coefficient_iterations(const GLM& fit, const std::vector<double>& reference,
                                  const std::string& reference_label) {
  const auto& names = fit.coefficient_names();
  if (!reference.empty() && reference.size() != names.size())
    throw std::invalid_argument("plot_coefficient_iterations: one reference value per coefficient");
  const auto h = fit.iteration_history();
  const auto it = h.get_column("iteration").values();
  std::vector<std::vector<double>> coefficients;
  coefficients.reserve(names.size());
  for (const auto& name : names) coefficients.push_back(h.get_column("beta:" + name).values());
  std::vector<datamunge_cvec_f64> history;
  history.reserve(coefficients.size());
  for (const auto& values : coefficients) history.push_back(view(values));
  const graphics::detail::TextArray labels(names);
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_glm_iterations(plot, view(it), history.data(), labels.data(), labels.size(), view(reference),
        base::text(reference_label), fit.iterations(), fit.converged(), fit.boundary());
  });
}

// ---------------------------------------------------------------- multinomial and ordinal

DesignSweep sweep_design(const DenseMatrix<double>& design, std::size_t column, std::size_t points) {
  if (design.rows() == 0 || column >= design.cols() || points < 2)
    throw std::invalid_argument("sweep_design: empty design, column out of range or fewer than two points");
  if (design.cols() > std::vector<double>{}.max_size() / points)
    throw std::length_error("sweep_design: design is too large");
  DesignSweep sweep{std::vector<double>(points), DenseMatrix<double>(points, design.cols())};
  base::check(datamunge_stats_glm_sweep_design(view(design), column,
      datamunge_mat_f64_of(sweep.design.data().data(), points, design.cols()), sweep.values.data()));
  return sweep;
}

RPlot plot_class_probabilities(const std::vector<double>& x, const DenseMatrix<double>& probabilities,
                               const std::vector<std::string>& classes, bool stacked, const std::string& x_label) {
  const graphics::detail::TextArray names(classes);
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_class_probabilities(plot, view(x), view(probabilities), names.data(), names.size(),
                                                   stacked, base::text(x_label));
  });
}

RPlot plot_multinomial_regions(const MultinomialLogisticResult& fit, const DenseMatrix<double>& design,
                               const std::vector<std::size_t>& labels, std::size_t x_column, std::size_t y_column,
                               const std::vector<std::string>& classes, const std::array<std::string, 2>& axis_names,
                               std::size_t resolution) {
  const datamunge_stats_GLMRegionView region{view(design), x_column, y_column, base::text(axis_names[0]),
                                             base::text(axis_names[1]), resolution};
  const datamunge_stats_MultinomialPlotFit model{fit.classes.data(), fit.classes.size(), fit.baseline, view(fit.coefficients)};
  const graphics::detail::TextArray names(classes);
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_multinomial_regions(plot, &region, &model, labels.data(), labels.size(), names.data(), names.size());
  });
}

RPlot plot_discriminant_regions(const RegularizedDiscriminantFit& fit, const DenseMatrix<double>& predictors,
                                const std::vector<std::string>& labels, std::size_t x_column, std::size_t y_column,
                                const std::array<std::string, 2>& axis_names, std::size_t resolution) {
  const datamunge_stats_GLMRegionView region{view(predictors), x_column, y_column, base::text(axis_names[0]),
                                             base::text(axis_names[1]), resolution};
  const graphics::detail::TextArray sample_labels(labels);
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_discriminant_regions(plot, &region, DiscriminantPlotAccess::native(fit),
        sample_labels.data(), sample_labels.size());
  });
}

RLayout plot_ordinal_probabilities(const OrdinalRegressionResult& fit, const DenseMatrix<double>& design,
                                   std::size_t column, const std::vector<std::string>& levels,
                                   const std::string& x_label) {
  const auto model = ordinal_plot_fit(fit);
  const graphics::detail::TextArray names(levels);
  auto cumulative = RPlot::create();
  auto categories = RPlot::create();
  {
    graphics::detail::Builder cum(cumulative), cat(categories);
    base::check(datamunge_stats_plot_ordinal_probabilities(cum.c(), cat.c(), view(design), column, &model,
        names.data(), names.size(), base::text(x_label)));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(cumulative).add(categories).size(1100, 460).fit_panels();
  return layout;
}

ThresholdSlopes threshold_slopes(const DenseMatrix<double>& design, const std::vector<std::int64_t>& labels,
                                 const OrdinalRegressionResult& pooled, const std::vector<std::string>& names,
                                 const std::vector<std::string>& levels, double level,
                                 const std::vector<double>& weights) {
  if (names.size() != design.cols()) throw std::invalid_argument("threshold_slopes: sizes do not match");
  if (levels.size() != pooled.cutpoints.size() + 1)
    throw std::invalid_argument("threshold_slopes: one level name per category");
  const auto model = ordinal_plot_fit(pooled);
  datamunge_stats_ThresholdSlopes native{};
  const base::Handle<datamunge_stats_ThresholdSlopes, datamunge_stats_ThresholdSlopes_clear> guard(&native);
  base::check(datamunge_stats_threshold_slopes(view(design), labels.data(), labels.size(), &model, view(weights), level, &native));
  ThresholdSlopes out;
  out.names = names;
  out.level = level;
  const auto q = native.splits, p = native.coefficients;
  out.splits.reserve(q);
  out.estimate.reserve(q);
  out.lower.reserve(q);
  out.upper.reserve(q);
  for (std::size_t i = 0; i < q; ++i) {
    out.splits.push_back("> " + levels[i]);
    out.estimate.emplace_back(native.estimate + i * p, native.estimate + (i + 1) * p);
    out.lower.emplace_back(native.lower + i * p, native.lower + (i + 1) * p);
    out.upper.emplace_back(native.upper + i * p, native.upper + (i + 1) * p);
  }
  out.pooled.assign(native.pooled, native.pooled + p);
  out.pooled_lower.assign(native.pooled_lower, native.pooled_lower + p);
  out.pooled_upper.assign(native.pooled_upper, native.pooled_upper + p);
  return out;
}

RLayout plot_threshold_slopes(const ThresholdSlopes& t) {
  if (t.names.empty() || t.splits.empty()) throw std::invalid_argument("plot_threshold_slopes: nothing to draw");
  const auto cols = grid_cols(t.names.size()), rows = (t.names.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  const graphics::detail::TextArray splits(t.splits);
  std::vector<double> estimate(splits.size()), lower(splits.size()), upper(splits.size());
  for (std::size_t j = 0; j < t.names.size(); ++j) {
    for (std::size_t i = 0; i < splits.size(); ++i) {
      estimate[i] = t.estimate.at(i).at(j);
      lower[i] = t.lower.at(i).at(j);
      upper[i] = t.upper.at(i).at(j);
    }
    const datamunge_stats_ThresholdSlopePanel panel{base::text(t.names[j]), splits.data(), view(estimate), view(lower),
        view(upper), t.pooled.at(j), t.pooled_lower.at(j), t.pooled_upper.at(j)};
    layout.add(build_panel([&](datamunge_plot_PlotBuilder* plot) {
      return datamunge_stats_plot_threshold_slope(plot, &panel);
    }));
  }
  layout.title(std::format("Slopes by split ({:.0f}% intervals); red band: proportional-odds slope", 100 * t.level))
      .size(std::max<std::size_t>(520, 420 * cols), 420 * rows + 40)
      .fit_panels();
  return layout;
}

// ---------------------------------------------------------------- beta, Dirichlet, Tweedie

std::vector<double> beta_weighted_residuals(const BetaRegressionResult& fit, const std::vector<double>& response) {
  std::vector<double> residual(response.size());
  base::check(datamunge_stats_beta_weighted_residuals(view(fit.fitted.mean), view(fit.fitted.precision), view(response),
                                                     residual.data()));
  return residual;
}

RLayout plot_beta_regression(const BetaRegressionResult& fit, const DenseMatrix<double>& mean_design,
                             const DenseMatrix<double>& precision_design, const std::vector<double>& response,
                             std::size_t column, const std::string& x_label,
                             const std::vector<double>& precision_row) {
  const datamunge_stats_BetaPlotFit model{view(fit.mean_coefficients), view(fit.precision_coefficients),
                                        view(fit.fitted.mean), view(fit.fitted.precision)};
  auto a = RPlot::create();
  auto b = RPlot::create();
  auto c = RPlot::create();
  {
    graphics::detail::Builder fitted(a), residuals(b), qq(c);
    base::check(datamunge_stats_plot_beta_regression(fitted.c(), residuals.c(), qq.c(), &model, view(mean_design),
        view(precision_design), view(response), column, base::text(x_label), view(precision_row)));
  }
  auto layout = RLayout::create(1, 3);
  layout.add(a).add(b).add(c).size(1380, 460).fit_panels();
  return layout;
}

std::array<double, 2> ternary_xy(double a, double b, double c) {
  std::array<double, 2> xy{};
  base::check(datamunge_stats_ternary_xy(a, b, c, xy.data()));
  return xy;
}

RPlot ternary_frame(const std::array<std::string, 3>& parts) {
  const datamunge_text labels[] = {base::text(parts[0]), base::text(parts[1]), base::text(parts[2])};
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_ternary_frame(plot, labels);
  });
}

RPlot plot_dirichlet_path(const DirichletRegression& fit, const DenseMatrix<double>& response,
                          const DenseMatrix<double>& path_mean_design, const DenseMatrix<double>& path_precision_design,
                          const std::vector<double>& values, const std::array<std::string, 3>& parts,
                          const std::string& x_label) {
  const datamunge_stats_DirichletPlotFit native{view(fit.mean_coefficients), view(fit.precision_coefficients), fit.base};
  const datamunge_text labels[] = {base::text(parts[0]), base::text(parts[1]), base::text(parts[2])};
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_dirichlet_path(plot, &native, view(response), view(path_mean_design),
        view(path_precision_design), view(values), labels, base::text(x_label));
  });
}

RPlot plot_dirichlet_paths(const DirichletRegression& fit, const DenseMatrix<double>& mean_design,
                           const DenseMatrix<double>& precision_design, const DenseMatrix<double>& response,
                           std::size_t column, const std::array<std::string, 3>& parts, const std::string& x_label) {
  const datamunge_stats_DirichletPlotFit native{view(fit.mean_coefficients), view(fit.precision_coefficients), fit.base};
  const datamunge_text labels[] = {base::text(parts[0]), base::text(parts[1]), base::text(parts[2])};
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_dirichlet_paths(plot, &native, view(mean_design), view(precision_design), view(response),
                                               column, labels, base::text(x_label));
  });
}

RPlot plot_tweedie_profile(const TweedieRegressionResult& fit, double level) {
  std::vector<datamunge_stats_TweedieProfilePoint> points;
  points.reserve(fit.profile.size());
  for (const auto& point : fit.profile) points.push_back({point.power, point.dispersion, point.log_likelihood});
  // Keep the ordering of legacy, manually assembled C++ profiles, including ties.
  std::ranges::sort(points, {}, &datamunge_stats_TweedieProfilePoint::power);
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_tweedie_profile(plot, fit.power, points.data(), points.size(), level);
  });
}

// ---------------------------------------------------------------- profile likelihood

LikelihoodProfile likelihood_profile(std::string parameter, double estimate, double standard_error,
                                     const std::function<double(double)>& profile, double level, std::size_t points,
                                     double width, double lower_bound, double upper_bound) {
  LikelihoodProfile result;
  result.parameter = std::move(parameter);
  datamunge_stats_LikelihoodPlotSummary summary{};
  const auto evaluate = [](void* context, double value, double* out) -> datamunge_status {
    return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(context))(value); });
  };
  double* trace = nullptr;
  base::check(datamunge_stats_likelihood_profile(estimate, standard_error, evaluate,
      const_cast<std::function<double(double)>*>(&profile), level, points, width, lower_bound, upper_bound,
      &summary, &trace));
  const base::CBuffer<double> guard(trace);
  result.value.assign(trace, trace + points);
  result.log_likelihood.assign(trace + points, trace + points + points);
  result.estimate = summary.estimate;
  result.standard_error = summary.standard_error;
  result.max_log_likelihood = summary.max_log_likelihood;
  result.lower = summary.lower;
  result.upper = summary.upper;
  result.wald_lower = summary.wald_lower;
  result.wald_upper = summary.wald_upper;
  result.level = summary.level;
  return result;
}

RPlot plot_likelihood_profile(const LikelihoodProfile& p) {
  const datamunge_stats_LikelihoodPlotSummary summary{p.estimate, p.standard_error, p.max_log_likelihood,
      p.lower, p.upper, p.wald_lower, p.wald_upper, p.level};
  return build_panel([&](datamunge_plot_PlotBuilder* plot) {
    return datamunge_stats_plot_likelihood_profile(plot, base::text(p.parameter), &summary, view(p.value),
                                                  view(p.log_likelihood));
  });
}

// ---------------------------------------------------------------- GEE

RLayout plot_gee_correlation(const GEEFit& fit, GEECorrelation correlation, std::size_t cluster_size,
                             const std::vector<std::string>& names) {
  if (cluster_size == 0) throw std::invalid_argument("plot_gee_correlation: cluster size must be positive");
  if (names.size() != fit.coefficients.size())
    throw std::invalid_argument("plot_gee_correlation: one name per coefficient, with both covariances");
  static_assert(static_cast<int>(GEECorrelation::Independence) == DATAMUNGE_STATS_GEE_INDEPENDENCE &&
                static_cast<int>(GEECorrelation::Exchangeable) == DATAMUNGE_STATS_GEE_EXCHANGEABLE &&
                static_cast<int>(GEECorrelation::AR1) == DATAMUNGE_STATS_GEE_AR1);
  std::vector<datamunge_text> labels;
  labels.reserve(names.size());
  for (const auto& name : names) labels.push_back(base::text(name));
  auto a = RPlot::create();
  auto b = RPlot::create();
  {
    graphics::detail::Builder working(a), standard_errors(b);
    base::check(datamunge_stats_plot_gee_correlation(working.c(), standard_errors.c(),
        static_cast<datamunge_stats_GEECorrelation>(correlation), fit.correlation_parameter, cluster_size,
        view(fit.model_covariance), view(fit.sandwich_covariance), labels.data(), labels.size()));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(a).add(b).size(1100, 480).fit_panels();
  return layout;
}

} // namespace datamunge::stats
